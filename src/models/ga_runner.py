"""
src/models/ga_runner.py

Responsible for:
Running optimization on a given QUBO with a Genetic Algorithm (GA), both a plain
energy-minimizing variant and an ML-validation variant that selects the best
subset across a pool of evolved candidates.

"""
import time
import numpy as np
from src.features.qubo import decode_sa_solution
from src.evaluation.metrics import validation_f1


# ----------------------------------------------------------------------------
# Internal helpers
# ----------------------------------------------------------------------------
def _upper_triangular(Q_matrix: np.ndarray) -> np.ndarray:
    """
    Return the upper-triangular part (including the diagonal) of Q.

    This reproduces the exact energy convention used by the SA path, where
    Q_dict = {(i, j): Q[i, j] for j >= i}. With Q_ut = triu(Q), the energy
    x^T Q_ut x = sum_{i <= j} Q[i, j] x_i x_j matches neal's QUBO energy, so GA
    and SA energies are on the same scale and directly comparable.
    """
    return np.triu(Q_matrix)


def _population_energies(X: np.ndarray, Q_ut: np.ndarray) -> np.ndarray:
    """
    Vectorized QUBO energy for a whole population.

    Parameters
    ----------
    X     : (pop, n) int/float binary population
    Q_ut  : (n, n) upper-triangular QUBO

    Returns
    -------
    (pop,) array of energies, energy_p = x_p^T Q_ut x_p
    """
    XQ = X @ Q_ut                      # (pop, n)  -- BLAS matmul
    return np.einsum("pi,pi->p", XQ, X)  # row-wise dot with X


def _tournament_select(energies: np.ndarray, k: int, n_sel: int,
                       rng: np.random.Generator) -> np.ndarray:
    """
    Tournament selection for a MINIMIZATION problem: draw k competitors at
    random, the lowest-energy one wins. Returns n_sel winner indices.
    """
    contenders = rng.integers(0, len(energies), size=(n_sel, k))
    winners = contenders[np.arange(n_sel), np.argmin(energies[contenders], axis=1)]
    return winners


def _sample_to_dict(x: np.ndarray) -> dict[int, int]:
    """
    Convert a binary vector into the {var_index: 0/1} sample dict that
    decode_sa_solution expects (same format neal returns), so the GA reuses the
    identical decoder as SA with no special-casing.
    """
    return {i: int(v) for i, v in enumerate(x)}


# ----------------------------------------------------------------------------
# Core GA (energy minimization)
# ----------------------------------------------------------------------------


# ----------------------------------------------------------------------------
# ML-validation wrapper
# ----------------------------------------------------------------------------
def run_ga_wrapper(
    model,
    Q_matrix: np.ndarray,
    relevance: np.ndarray,
    cfg: dict,
    feature_names: list[str],
    artifacts: list[str],
    target_k: int,
) -> tuple[list[str], float, list[dict]]:
    """
    Run a Genetic Algorithm on the QUBO, harvest a pool of DISTINCT low-energy
    candidate subsets from across the evolution, evaluate each with 3-fold macro
    F1 CV on the training data, and return the highest-F1 subset.
    """
    # ... [Keep the top part of the function exactly the same until the ML loop] ...
    n = len(feature_names)
    opt = cfg["optimizer"]

    pop_size     = opt.get("ga_population_size", 60)
    generations  = opt.get("ga_generations", 80)
    tourn_k      = opt.get("ga_tournament_size", 3)
    elite        = opt.get("ga_elite", 2)
    mut_rate     = opt.get("ga_mutation_rate", 1.0 / n)
    # Pulls the dynamic seed from the outer loop, falls back to ga_seed, then 42
    seed         = cfg.get("seed", opt.get("ga_seed", 42))
    # Number of distinct candidates to ML-validate. Reuse the same knob SA uses
    # for its restart count so the two methods run the same number of RF-CV
    # evaluations and the comparison stays fair.
    n_candidates = opt.get("number_of_experiments", 10)
    keep_per_gen = opt.get("ga_keep_per_gen", 3)  # best-k archived each generation

    print(f"\n[Classical] Running GA (pop={pop_size}, gens={generations}) "
          f"with ML-validation selection...")

    rng = np.random.default_rng(seed)
    Q_ut = _upper_triangular(Q_matrix)

    # --- Evolve, archiving the best distinct individuals seen each generation ---
    p_active = min(1.0, target_k / n)
    X = (rng.random((pop_size, n)) < p_active).astype(np.int8)

    archive: dict[bytes, float] = {}  # bitstring bytes -> energy (distinct genotypes)

    start = time.time()
    for _ in range(generations):
        energies = _population_energies(X, Q_ut)

        # Archive the best `keep_per_gen` individuals of this generation.
        for idx in np.argsort(energies)[:keep_per_gen]:
            key = X[idx].tobytes()
            e = float(energies[idx])
            if key not in archive or e < archive[key]:
                archive[key] = e

        elite_idx = np.argsort(energies)[:elite]
        elites = X[elite_idx].copy()

        n_children = pop_size - elite
        pa = X[_tournament_select(energies, tourn_k, n_children, rng)]
        pb = X[_tournament_select(energies, tourn_k, n_children, rng)]
        cx_mask = rng.random((n_children, n)) < 0.5
        children = np.where(cx_mask, pa, pb)
        flip = rng.random((n_children, n)) < mut_rate
        children = np.where(flip, 1 - children, children).astype(np.int8)

        X = np.vstack([elites, children])
    ga_elapsed = time.time() - start

    # --- Build a candidate pool: lowest-energy genotypes first, deduped by the
    #     DECODED subset (different bitstrings can decode to the same k-subset) ---
    ranked = sorted(archive.items(), key=lambda kv: kv[1])  # by energy ascending

    candidates: list[tuple[list[str], float]] = []  # (selected, energy)
    seen_subsets: set[frozenset] = set()
    for key, energy in ranked:
        x = np.frombuffer(key, dtype=np.int8)
        selected = decode_sa_solution(
            _sample_to_dict(x),
            feature_names,
            relevance,
            target_k,
        )
        fs = frozenset(selected)
        if fs in seen_subsets:
            continue
        seen_subsets.add(fs)
        candidates.append((selected, energy))
        if len(candidates) >= n_candidates:
            break

    # --- ML-validation selection: identical logic to run_cvqa_wrapper ---
    best_f1 = -1.0
    best_selected: list[str] = []
    total_elapsed = ga_elapsed
    candidate_pool = []

    for i, (selected, energy) in enumerate(candidates):
        t0 = time.time()
        val_f1 = validation_f1(model, selected)
        total_elapsed += (time.time() - t0)

        print(f"  -> Cand {i+1:02d}/{len(candidates)} | "
              f"GA Energy: {energy:7.2f} | Val F1: {val_f1:.4f}")

        candidate_pool.append({
            'solver': 'GA', 
            'energy': energy, 
            'f1': val_f1,
            'features': list(selected)
        })

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_selected = selected

    best_key = tuple(sorted(best_selected))
    for c in candidate_pool:
        c["selected"] = (tuple(sorted(c["features"])) == best_key)
    print(f"[GA] ML pool complete. Selected subset with Val F1: {best_f1:.4f}")

    return best_selected, total_elapsed, candidate_pool
