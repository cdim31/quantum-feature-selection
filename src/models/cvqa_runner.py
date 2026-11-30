"""
src/models/cvqa_runner.py

Responsible for:
Instantiating CompressedVQA, running optimization, decoding the result.
"""

import time
import numpy as np
from src.features.qubo import decode_solution
from src.models.noise_models import build_noise_model, verify_noise_applies
from src.models import CompressedVQA
from src.evaluation.metrics import validation_f1

def _pad_to_multiple(
    Q_matrix: np.ndarray,
    feature_names: list[str],
    relevance: np.ndarray,
    na: int,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """
    Pad QUBO matrix, feature names, and relevance to nearest multiple of na.

    With na=2, each register covers na=2 indices but the chunk value
    (int of na bits) ranges from 0 to 2^na-1=3. When nc is odd, the last
    register's higher chunk values point out of bounds and get dropped,
    causing shortfall in the decoder.

    Padding adds zero-relevance dummy features so nc becomes a multiple
    of na, ensuring all registers have valid indices for all chunk values.

    Example: nc=7, na=2 → pad to nc=8 (add 1 dummy)
             nc=9, na=2 → pad to nc=10 (add 1 dummy)
    """
    nc = len(feature_names)
    remainder = nc % na
    if remainder == 0:
        print(f"[CVQA] nc={nc} is already a multiple of na={na}, no padding needed")
        return Q_matrix, feature_names, relevance

    pad = na - remainder
    nc_padded = nc + pad

    # Pad QUBO matrix with zeros — dummy features have no relevance
    # and no correlation with real features
    Q_padded = np.zeros((nc_padded, nc_padded))
    Q_padded[:nc, :nc] = Q_matrix
    
    # Pad feature names with identifiable dummy names
    names_padded = list(feature_names) + [f"__pad_{i}__" for i in range(pad)]

    # Pad relevance with zeros — dummy features have zero importance
    relevance_padded = np.concatenate([relevance, np.zeros(pad)])

    print(f"[CVQA] Padding nc={nc} → {nc_padded} "
          f"(added {pad} dummy feature(s) to align with na={na})")

    return Q_padded, names_padded, relevance_padded


def run_cvqa_wrapper(
    model,
    feature_names: list[str],
    artifacts: dict,
    cfg: dict,
    layers: int,
    na: int,
    target_k: int,
    Q_matrix: np.ndarray,
    relevance: np.ndarray,
    return_all_evolutions: bool = False,
) -> tuple[list[str], float, np.ndarray, list[dict]]:
    """
    Run CompressedVQA multiple times, return the subset with the best
    validation F1.

    Trajectories are the mean-field surrogate (what COBYLA minimises).
    Cross-na comparison must use decoded_energy / jaccard in candidate_pool,
    not the surrogate, whose offset to the deliverable differs per arm.
    """
    from itertools import combinations

    Q_padded, names_padded, relevance_padded = _pad_to_multiple(
        Q_matrix, feature_names, relevance, na
    )

    n_starts = cfg["optimizer"]["number_of_experiments"]
    print(f"\n[Quantum] Running CVQA ({n_starts} starts) with ML-validation selection...")

    best_f1 = -1.0
    best_selected = []
    best_cost_evolution = np.zeros((1, 1))
    all_cost_evolutions = []
    total_elapsed = 0.0
    candidate_pool = []

    for i in range(n_starts):
        cvqa = CompressedVQA(qubo_matrix=Q_padded, layers=layers, na=na)
        cvqa.noise_model = build_noise_model(**cfg["cvqa"]["noise"])

        theta0 = np.full(cvqa.nq * cvqa.layers, 0.1)
        print(verify_noise_applies(cvqa.noise_model, cvqa.circuit(theta0)))

        start = time.time()
        cvqa.optimize(
            n_measurements        = cfg["optimizer"]["n_measurements"],
            number_of_experiments = 1,
            maxiter               = cfg["optimizer"]["maxiter"],
        )
        total_elapsed += (time.time() - start)

        traj = np.asarray(cvqa.cost_evolution[0], dtype=float).ravel()
        all_cost_evolutions.append(traj)

        decode_shots = 100 * 2**cvqa.nr
        diag = cvqa.diagnose(shots=decode_shots)
        raw_bitstring = cvqa.show_solution(shots=decode_shots)

        selected = decode_solution(
            raw_bitstring,
            names_padded,
            relevance_padded,
            target_n=target_k,
            artifacts=artifacts,
        )
        selected = [f for f in selected if not f.startswith("__pad_")]

        sel_set = set(selected)
        x = np.array([1 if n in sel_set else 0 for n in names_padded])
        decoded_energy = float(x @ Q_padded @ x)

        val_f1 = validation_f1(model, selected)

        qubo_min = float(np.min(traj)) if traj.size else 0.0
        print(f"  -> Start {i+1:02d}/{n_starts} | surrogate {qubo_min:7.2f} | "
              f"decoded {decoded_energy:7.2f} | corr {diag['corr']:.4f} | "
              f"pol {diag['pol']:.3f} | Val F1: {val_f1:.4f}")

        candidate_pool.append({
            "solver": "CVQA",
            "energy": qubo_min,
            "decoded_energy": decoded_energy,
            "corr": diag["corr"],
            "pol": diag["pol"],
            "f1": val_f1,
            "features": list(selected),
            "theta": cvqa.optimal_params.copy(),
        })


        if val_f1 > best_f1:
            best_f1 = val_f1
            best_selected = selected
            best_cost_evolution = traj.reshape(1, -1)

    best_key = tuple(sorted(best_selected))
    for c in candidate_pool:
        c["selected"] = (tuple(sorted(c["features"])) == best_key)

    sets = [set(c["features"]) for c in candidate_pool]
    if len(sets) > 1:
        jaccard = float(np.mean([len(a & b) / len(a | b)
                                 for a, b in combinations(sets, 2)]))
    else:
        jaccard = 1.0
    for c in candidate_pool:
        c["jaccard"] = jaccard

    energies = np.array([c["decoded_energy"] for c in candidate_pool])
    print(f"[CVQA] na={na} L={layers} | decoded E {energies.mean():7.3f} "
          f"(best {energies.min():7.3f}, spread {np.ptp(energies):.3f}) | "
          f"stability {jaccard:.3f} | Val F1 {best_f1:.4f}")

    if return_all_evolutions:
        L = max(len(t) for t in all_cost_evolutions)
        cost_evolution_out = np.vstack([
            np.pad(t, (0, L - len(t)), mode="edge") for t in all_cost_evolutions
        ])
    else:
        cost_evolution_out = best_cost_evolution

    # after the loop:
    import os
    fname = f"theta_best_na{na}_L{layers}.npy"
    np.save(fname, next(c["theta"] for c in candidate_pool if c["selected"]))
    print("saved θ to", os.path.abspath(fname))
    return best_selected, total_elapsed, cost_evolution_out, candidate_pool
