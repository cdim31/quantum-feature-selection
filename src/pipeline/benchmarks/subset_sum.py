"""
================================================================================
 Chapter 3.7.2 -- Subset Sum via Qubit-Efficient (Compressed) Encoding
================================================================================
A self-contained benchmark for the thesis. It demonstrates how a textbook
combinatorial problem (Subset Sum) is:

    1. cast as a QUBO,
    2. solved with FULL encoding   (one qubit per variable), and
    3. solved with COMPRESSED encoding (Tan et al. 2021 qubit-efficient scheme,
       using `na` ancilla qubits to pack many variables into few qubits).
================================================================================
"""

import numpy as np
from itertools import product
from pathlib import Path
from tqdm import tqdm
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from src.models import CompressedVQA

# ----------------------------------------------------------------------------
# Reproducibility + a single shared simulator
# ----------------------------------------------------------------------------
SEED = 7
rng = np.random.default_rng(SEED)
SIM = AerSimulator()
OUTPUT_DIR = Path("subsetsum_outputs")

# ----------------------------------------------------------------------------
# Problem instance
# ----------------------------------------------------------------------------
A = [8, 6, 5, 4, 3]   # the numbers
S = 11                # the target  (optimal subsets: {8,3} and {6,5}, both = 11)


# ============================================================================
# 1. QUBO construction + classical helpers
# ============================================================================
def subset_sum_qubo(a, S):
    """Return (Q, offset) with cost(x) = x^T Q x + offset = (S - sum a_i x_i)^2."""
    n = len(a)
    Q = np.zeros((n, n))
    for i in range(n):
        Q[i, i] = a[i] ** 2 - 2 * S * a[i]
        for j in range(i + 1, n):
            Q[i, j] = 2 * a[i] * a[j]
    return Q, S ** 2


def cost_of(x, Q, offset):
    x = np.asarray(x)
    return float(x @ Q @ x + offset)


def brute_force(a, S):
    """Exhaustively find the optimum -- ground truth for a small instance."""
    Q, off = subset_sum_qubo(a, S)
    best_c, best, sols = np.inf, None, []
    for bits in product([0, 1], repeat=len(a)):
        c = cost_of(bits, Q, off)
        if c < best_c - 1e-9:
            best_c, best, sols = c, bits, [bits]
        elif abs(c - best_c) < 1e-9:
            sols.append(bits)
    return best, best_c, sols


def cost_upper_bound(a, S):
    """Exact worst-case cost (S - sum a_i x_i)^2 -- since the cost is convex in
    the partial sum t = sum a_i x_i, its max over the achievable range [0, sum(a)]
    is attained at one of the two endpoints (x = all-0 or x = all-1), both always
    achievable, so this is exact rather than just a bound."""
    total = sum(a)
    return max(S ** 2, (S - total) ** 2)


# ============================================================================
# 2. A shared hardware-efficient ansatz (RY rotations + linear CX entangling)
#    Used for BOTH full and compressed encodings; only the qubit count differs.
# ============================================================================
def ansatz(nq, theta, layers):
    qc = QuantumCircuit(nq)
    for L in range(layers):
        for q in range(nq):
            qc.ry(theta[L * nq + q], q)
        if L < layers - 1:                      # entangle between layers
            for q in range(0, nq - 1, 2):
                qc.cx(q, q + 1)
            for q in range(1, nq - 1, 2):
                qc.cx(q, q + 1)
    qc.measure_all()
    return qc


def sample(qc, shots):
    return SIM.run(transpile(qc, SIM), shots=shots).result().get_counts()


# ============================================================================
# 3. FULL ENCODING  (1 qubit per variable)
#    Expectation is the plain QUBO average over sampled bitstrings.
# ============================================================================
def full_expectation(counts, Q, offset, shots):
    tot = 0.0
    for bs, c in counts.items():
        x = np.array([int(b) for b in bs[::-1]])   # qiskit is little-endian
        tot += c * (x @ Q @ x + offset)
    return tot / shots


def shannon_entropy(counts, shots):
    """Shannon entropy (bits) of the sampled measurement distribution."""
    probs = np.array(list(counts.values())) / shots
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def solve_full(Q, offset, layers=2, shots=100000, maxiter=400, restarts=3):
    nq = Q.shape[0]
    best_x, best_f, best_hist, best_entropy = None, np.inf, [], []
    for _ in range(restarts):
        history, entropy_hist = [], []

        def objective(theta):
            c = sample(ansatz(nq, theta, layers), shots)
            v = full_expectation(c, Q, offset, shots)
            history.append(v)
            entropy_hist.append(shannon_entropy(c, shots))
            return v

        res = minimize(objective, rng.uniform(0, 2 * np.pi, layers * nq),
                       method="COBYLA", options={"maxiter": maxiter})
        if res.fun < best_f:
            best_f, best_x, best_hist, best_entropy = res.fun, res.x, history, entropy_hist

    counts = sample(ansatz(nq, best_x, layers), shots)
    top = max(counts, key=counts.get)
    decoded = [int(b) for b in top[::-1]]
    return dict(name="HEA", nq=nq, exp=best_f, x=decoded, history=best_hist, entropy_history=best_entropy)


# ============================================================================
# 3b. QAOA  (1 qubit per variable, problem-structured cost layer)
#     The QUBO  x^T Q x + offset  is rewritten in spin variables x_i=(1-z_i)/2
#     as a linear + quadratic Ising Hamiltonian; the cost unitary applies
#     RZ(2*gamma*h_i) per qubit and RZZ(2*gamma*J_ij) per coupled pair.
# ============================================================================
def qubo_to_ising(Q):
    """Linear/quadratic Ising coefficients, rescaled so max(|h|, |J|) = 1.

    Subset-Sum QUBO entries grow with a_i*S (tens to hundreds), unlike Max-Cut's
    unit edge weights. Without rescaling, RZ(2*gamma*coeff) sweeps many full
    turns across gamma's natural [0, pi] search range, making the cost landscape
    wildly oscillatory in gamma and impossible for COBYLA to climb down. Scaling
    is just a reparametrisation of gamma -- it doesn't change which unitaries
    are reachable, only how well-conditioned the search over them is.
    """
    nc = Q.shape[0]
    h = np.zeros(nc)
    J = {}
    for i in range(nc):
        h[i] -= Q[i, i] / 2
    for i in range(nc):
        for j in range(i + 1, nc):
            if Q[i, j] == 0:
                continue
            h[i] -= Q[i, j] / 4
            h[j] -= Q[i, j] / 4
            J[(i, j)] = Q[i, j] / 4
    scale = max(np.max(np.abs(h), initial=0), max((abs(v) for v in J.values()), default=0), 1e-12)
    h /= scale
    J = {k: v / scale for k, v in J.items()}
    return h, J


def qaoa_circuit(nq, h, J, gammas, betas):
    p = len(gammas)
    qc = QuantumCircuit(nq)
    qc.h(range(nq))                                 # uniform superposition
    for L in range(p):
        for i in range(nq):                         # cost: linear bias terms
            if h[i] != 0:
                qc.rz(2 * gammas[L] * h[i], i)
        for (i, j), Jij in J.items():                # cost: e^{-i gamma J Z_i Z_j}
            qc.cx(i, j)
            qc.rz(2 * gammas[L] * Jij, j)
            qc.cx(i, j)
        for q in range(nq):                          # mixer: e^{-i beta X}
            qc.rx(2 * betas[L], q)
    qc.measure_all()
    return qc


def solve_qaoa(Q, offset, p=10, shots=100000, maxiter=400, restarts=3):
    nq = Q.shape[0]
    h, J = qubo_to_ising(Q)
    best_x, best_f, best_hist, best_entropy = None, np.inf, [], []
    for _ in range(restarts):
        history, entropy_hist = [], []

        def objective(params):
            g, b = params[:p], params[p:]
            c = sample(qaoa_circuit(nq, h, J, g, b), shots)
            v = full_expectation(c, Q, offset, shots)
            history.append(v)
            entropy_hist.append(shannon_entropy(c, shots))
            return v

        res = minimize(objective, rng.uniform(0, np.pi, 2 * p),
                       method="COBYLA", options={"maxiter": maxiter})
        if res.fun < best_f:
            best_f, best_x, best_hist, best_entropy = res.fun, res.x, history, entropy_hist

    g, b = best_x[:p], best_x[p:]
    counts = sample(qaoa_circuit(nq, h, J, g, b), shots)
    top = max(counts, key=counts.get)
    decoded = [int(bit) for bit in top[::-1]]
    return dict(name=f"QAOA (p={p})", nq=nq, exp=best_f, x=decoded, history=best_hist, entropy_history=best_entropy)


# ============================================================================
# 4. COMPRESSED (QUBIT-EFFICIENT) ENCODING  -- Tan et al. 2021
#    nc variables are split into registers of `na` variables each. A register
#    is addressed by nr = ceil(log2(nc/na)) "register" qubits; `na` "ancilla"
#    qubits hold the marginal probabilities of the variables in that register.
#    Total qubits nq = nr + na  <<  nc.
#
#    The cost is reconstructed from measured marginals:
#      - within a register: pairwise probabilities P_ij are observed directly,
#      - across registers : P_ij is approximated by P_ii * P_jj (independence).
#    => more ancillas  =>  more correlations captured  =>  better, but more qubits
# ============================================================================
def compressed_expectation(counts, Q, na, shots):
    nc = Q.shape[0]
    num_reg = int(np.ceil(nc / na))
    P = np.zeros((nc, nc))
    seen = np.zeros((nc, nc))
    for bs, c in counts.items():
        b = bs[::-1]                              # logical order
        aux = b[:na]                              # ancilla bits
        reg_bits = b[na:]
        reg = int(reg_bits[::-1], 2) if reg_bits else 0
        if reg >= num_reg:
            continue                              # unused register address
        for i in range(na):
            for j in range(i, na):
                ii = min(reg * na + i, nc - 1)
                jj = min(reg * na + j, nc - 1)
                if aux[i] == "1" and aux[j] == "1":
                    P[ii, jj] += c
                seen[ii, jj] += c
    seen[seen == 0] = 1
    P /= seen
    # cross-register pairs: mean-field independence approximation
    for i in range(nc - 1):
        for j in range(i + 1, nc):
            if i // na != j // na:
                P[i, j] = P[i, i] * P[j, j]
    return float(np.sum(P * Q))


def decode_compressed(counts, nc, na):
    """Threshold each variable's marginal probability at 0.5 -> bitstring."""
    num_reg = int(np.ceil(nc / na))
    P, seen = np.zeros(nc), np.zeros(nc)
    for bs, c in counts.items():
        b = bs[::-1]
        aux, reg_bits = b[:na], b[na:]
        reg = int(reg_bits[::-1], 2) if reg_bits else 0
        if reg >= num_reg:
            continue
        for i in range(na):
            ii = min(reg * na + i, nc - 1)
            if aux[i] == "1":
                P[ii] += c
            seen[ii] += c
    seen[seen == 0] = 1
    return (P / seen > 0.5).astype(int).tolist()


def solve_compressed(Q, offset, na=1, layers=3, shots=100000, maxiter=250, restarts=5):
    nc = Q.shape[0]
    nr = int(np.ceil(np.log2(nc / na)))
    nq = nr + na
    best_x, best_f, best_hist = None, np.inf, []
    for _ in range(restarts):
        history = []

        def objective(theta):
            v = compressed_expectation(sample(ansatz(nq, theta, layers), shots), Q, na, shots) + offset
            history.append(v)
            return v

        res = minimize(objective, rng.uniform(0, 2 * np.pi, layers * nq),
                       method="COBYLA", options={"maxiter": maxiter})
        if res.fun < best_f:
            best_f, best_x, best_hist = res.fun, res.x, history

    final_circuit = ansatz(nq, best_x, layers)
    final_counts = sample(final_circuit, shots)
    decoded = decode_compressed(final_counts, nc, na)
    return dict(name=f"Compressed HEA (na={na})", nq=nq, na=na, nr=nr, exp=best_f, x=decoded,
                history=best_hist, counts=final_counts, circuit=final_circuit, params=best_x)


# =====================================================
# Scaling Study
# =====================================================
def make_instance(nc, seed):
    """Instance a = [1, ..., nc] with target S = nc (Section 3.8.4); `seed` is
    unused and kept for a stable call signature. Returns (a, S, mask)."""
    a = np.arange(1, nc + 1, dtype=int)
    return a.tolist(), int(nc), np.ones(nc, dtype=int)

def qubits_for(nc, na):
    return int(np.ceil(np.log2(max(nc / na, 1)))) + na

def _run_cvqa_seed(Q, offset, na, seed, layers=3, shots=100000, maxiter=400):
    """One CVQA run through the thesis CompressedVQA module.
    Returns (cost history incl. offset, decoded bitstring as list of ints)."""
    np.random.seed(seed)                                # optimize() draws its init from np.random
    cvqa = CompressedVQA(qubo_matrix=Q.copy(), layers=layers, na=na)   # __init__ mutates Q -> copy
    cvqa.optimize(n_measurements=shots, number_of_experiments=1, maxiter=maxiter)
    hist = np.asarray(cvqa.cost_evolution[0], dtype=float).ravel() + offset  # module omits offset
    bits = cvqa.show_solution(shots=100 * 2**cvqa.nr)   # same decode as runner.py
    return hist.tolist(), [int(b) for b in bits[:Q.shape[0]]]


def _run_seed(Q, offset, na, seed, layers=3, shots=100000, maxiter=400):
    """Cost history only -- keeps scaling_study unchanged."""
    return _run_cvqa_seed(Q, offset, na, seed, layers, shots, maxiter)[0]


def _run_seed_hea(Q, offset, seed, layers=3, shots=100000, maxiter=400):
    """Full-encoding HEA seed run — uses nc qubits directly with full_expectation."""
    r = np.random.default_rng(seed); nc = Q.shape[0]; h = []
    def obj(t):
        v = full_expectation(sample(ansatz(nc, t, layers), shots), Q, offset, shots)
        h.append(v); return v
    minimize(obj, r.uniform(0, 2*np.pi, layers*nc), method="COBYLA", options={"maxiter": maxiter})
    return h + [h[-1]] * (maxiter - len(h))
#, 20, 50, 100
def scaling_study(nc_list=(50, 100), na_list=(1, 2, 5),
                  seeds=range(5), layers=3, maxiter=400):
    """One separate figure per nc; each shows mean +/- std (over `seeds` runs)
    of the normalised gap to optimal for every na in na_list. make_instance()
    guarantees a cost-0 subset exists, so min_cost = 0 for every instance and
    the gap is simply cost / cost_upper_bound -- already in [0, 1], decreasing."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for nc in tqdm(nc_list, desc="scaling_study: nc"):
        a, S,_ = make_instance(nc, seed=100 + nc)
        Q, offset = subset_sum_qubo(a, S)
        off = np.abs(Q - np.diag(np.diag(Q))).sum()
        diag = np.abs(np.diag(Q)).sum()
        print(f"QUBO : {diag / off}")
        max_cost = cost_upper_bound(a, S)

        fig, ax = plt.subplots(figsize=(6, 4.5))
        na_run = [na for na in na_list if na < nc]
        for na, col in zip(na_run, plt.cm.viridis(np.linspace(0, 0.8, len(na_run)))):
            seed_iter = tqdm(seeds, desc=f"  nc={nc} na={na} ({qubits_for(nc, na)}q)", leave=False)
            M = np.array([_run_seed(Q, offset, na, s, layers, maxiter=maxiter) for s in seed_iter])
            gap = M / max_cost
            m, sd = gap.mean(0), gap.std(0)
            ax.plot(m, color=col, label=f"na={na} ({qubits_for(nc, na)}q)")
            ax.fill_between(range(len(m)), np.clip(m - sd, 0, None), m + sd, color=col, alpha=0.2)

        if nc <= 20:
            # Full HEA is feasible — nc qubits only
            seed_iter = tqdm(seeds, desc=f"  nc={nc} HEA ({nc}q)", leave=False)
            M_ref = np.array([_run_seed_hea(Q, offset, s, layers, maxiter=maxiter) for s in seed_iter])
            gap_ref = M_ref / max_cost
            m, sd = gap_ref.mean(0), gap_ref.std(0)
            ax.plot(m, color="#d62728", lw=1.6, label=f"HEA ({nc}q)")
            ax.fill_between(range(len(m)), np.clip(m - sd, 0, None), m + sd, color="#d62728", alpha=0.2)
        else:
            # Full HEA requires nc qubits (50/100) — infeasible; use Compressed HEA na=10 as reference
            na_ref = 10
            seed_iter = tqdm(seeds, desc=f"  nc={nc} Comp.HEA na={na_ref} ({qubits_for(nc, na_ref)}q)", leave=False)
            M_ref = np.array([_run_seed(Q, offset, na_ref, s, layers, maxiter=maxiter) for s in seed_iter])
            gap_ref = M_ref / max_cost
            m, sd = gap_ref.mean(0), gap_ref.std(0)
            ax.plot(m, color="#d62728", lw=1.6, label=f"Comp. HEA na={na_ref} ({qubits_for(nc, na_ref)}q)")
            ax.fill_between(range(len(m)), np.clip(m - sd, 0, None), m + sd, color="#d62728", alpha=0.2)

        ax.axhline(0, ls="--", color="grey", label="optimal")
        ax.set_title(f"nc={nc} (S={S})"); ax.set_xlabel("iterations")
        ax.set_ylabel("normalised gap to optimal")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(OUTPUT_DIR / f"scaling_nc{nc}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
# ============================================================================
# 5. Run the benchmark
# ============================================================================
def _plot_entropy(method_results, nq, path):
    """Plot Shannon entropy of the measurement distribution vs optimiser evaluation.

    method_results: list of (name, color, last_result) where last_result has
    an 'entropy_history' key produced by solve_qaoa / solve_full.
    nq: number of qubits (= nc for full encoding) — sets H_max reference.
    """
    h_max = nq                                 # log2(2^nq) = nq bits (uniform dist.)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, col, r in method_results:
        eh = r.get("entropy_history", [])
        if not eh:
            continue
        ax.plot(eh, color=col, lw=1.6, label=name)
    ax.axhline(h_max, ls=":", color="#888888", lw=1.2, label=f"H_max = {h_max:.1f} bit (uniform)")
    ax.axhline(0,     ls="--", color="grey",    lw=1.0, label="H = 0 (fully concentrated)")
    ax.set_xlabel("optimiser evaluation")
    ax.set_ylabel("Shannon entropy  H  (bits)")
    ax.set_title(f"Measurement distribution entropy  —  QAOA vs HEA   (nc={nq})")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _repeat(solve_fn, n_runs=5, maxiter=500, desc=""):
    """Run solve_fn n_runs times (independent draws from the shared rng) and
    return (mean_history, std_history, last_result) padded to `maxiter`."""
    hists, last = [], None
    for _ in tqdm(range(n_runs), desc=desc, leave=False):
        last = solve_fn(maxiter=maxiter)
        h = last["history"]
        h = h + [h[-1]] * (maxiter - len(h))      # pad so all runs align in length
        hists.append(h)
    M = np.array(hists)
    return M.mean(0), M.std(0), last

 


def minimal_encoding_study(n_runs=5, maxiter=500):
    """Figs. 19-20: QAOA (p=10) vs full-encoding HEA vs compressed HEA (na=1)
    on a = [8, 6, 5, 4, 3], S = 11. Convergence (mean +/- std over n_runs)
    and Shannon entropy of the measurement distribution (QAOA vs HEA)."""
    Q, offset = subset_sum_qubo(A, S)
    best, best_c, sols = brute_force(A, S)
    max_cost = cost_upper_bound(A, S)
    print(f"Subset Sum   a = {A}   target S = {S}")
    print(f"Ground truth: min cost = {best_c:.0f}   ({len(sols)} optimal subset(s))")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    methods = [
        ("QAOA (p=10)",           lambda maxiter: solve_qaoa(Q, offset, p=10, maxiter=maxiter)),
        ("HEA",                   lambda maxiter: solve_full(Q, offset, layers=2, maxiter=maxiter)),
        ("Compressed HEA (na=1)", lambda maxiter: solve_compressed(Q, offset, na=1, layers=2, maxiter=maxiter)),
    ]
    colors = ["#b41f1f", "#930eff", "#2ca02c"]
    results = []
    for name, fn in tqdm(methods, desc="minimal encoding study"):
        mean, std, last = _repeat(fn, n_runs=n_runs, maxiter=maxiter, desc=f"  {name} runs")
        results.append((name, mean, std, last))

    print(f"\n{'method':<24}{'qubits':>8}{'<cost> (last run)':>20}{'decoded cost':>14}   subset")
    for name, _, _, r in results:
        picked = [A[i] for i in range(len(A)) if r["x"][i]]
        print(f"{name:<24}{r['nq']:>8}{r['exp']:>20.2f}{cost_of(r['x'], Q, offset):>14.0f}   "
              f"{picked} = {sum(picked)}")

    fig, ax = plt.subplots(figsize=(7, 5))
    for (name, mean, std, _), col in zip(results, colors):
        gap_m, gap_sd = (mean - best_c) / (max_cost - best_c), std / (max_cost - best_c)
        ax.plot(gap_m, color=col, lw=1.6, label=name)
        ax.fill_between(range(len(gap_m)), np.clip(gap_m - gap_sd, 0, None), gap_m + gap_sd,
                        color=col, alpha=0.2)
    ax.axhline(0, ls="--", color="grey", label="optimal")
    ax.set_xlabel("optimiser evaluation")
    ax.set_ylabel("normalised gap to optimal")
    ax.set_title(f"Subset Sum convergence (mean ± std, {n_runs} runs)   a={A}, S={S}")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "convergence_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    entropy_inputs = [(name, col, r) for (name, _, _, r), col in zip(results[:2], colors)
                      if "entropy_history" in r]
    if entropy_inputs:
        _plot_entropy(entropy_inputs, nq=len(A), path=OUTPUT_DIR / "entropy_qaoa_vs_hea.png")
    print(f"Saved figures -> {OUTPUT_DIR}/")


def run_subset_sum():
    minimal_encoding_study()   # Figs. 19-20 (self-contained, no CompressedVQA needed)
    scaling_study()            # Fig. 21 (uses CompressedVQA)
