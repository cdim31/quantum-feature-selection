"""
Exact fidelity quantum kernel for ZZFeatureMap(reps=1, entanglement='linear').

Replaces Qiskit's FidelityQuantumKernel + ComputeUncompute for *noiseless*
evaluation. Mathematically identical (agreement ~1e-16), but O(q) per pair
instead of O(2^q), and no circuit execution at all.

Why this works
--------------
ZZFeatureMap(reps=1) is H^{otimes q} followed by a purely diagonal unitary, so

    <z|phi(x)> = 2^{-q/2} exp(i * varphi_z(x)),
    varphi_z(x) = sum_j h_j(x) s_j + sum_j J_j(x) s_j s_{j+1},   s_j = (-1)^{z_j}

with h_j = 2 x_j and J_j = 2 (pi - x_j)(pi - x_{j+1}). The overlap is therefore
a 1D complex Ising partition function, which the transfer-matrix method
evaluates exactly as a product of q 2x2 matrices.

NOTE: this also means the kernel used here is
efficiently classically simulable. That is a property of reps=1 with linear
entanglement, not of quantum kernels in general.
"""

import numpy as np

__all__ = ["quantum_kernel", "kernel_diagnostics"]


def _params(X, bandwidth=1.0):
    """Single-qubit and nearest-neighbour phase angles for ZZFeatureMap."""
    Xs = X * bandwidth
    h = 2.0 * Xs
    J = 2.0 * (np.pi - Xs[:, :-1]) * (np.pi - Xs[:, 1:])
    return h, J


def _block(hA, JA, hB, JB):
    """|<phi(a)|phi(b)>|^2 for every (a, b) pair via transfer matrices."""
    q = hA.shape[1]
    dh = hB[None, :, :] - hA[:, None, :]
    dJ = JB[None, :, :] - JA[:, None, :]
    s = np.array([1.0, -1.0])
    ss = np.outer(s, s)

    v = np.exp(1j * dh[:, :, 0, None] * s)
    for j in range(q - 1):
        T = np.exp(1j * dJ[:, :, j, None, None] * ss) \
            * np.exp(1j * dh[:, :, j + 1, None] * s)[:, :, None, :]
        v = np.einsum("abi,abij->abj", v, T)

    return np.abs(v.sum(-1) / 2 ** q) ** 2


def quantum_kernel(X, Y=None, bandwidth=1.0, block=200, dtype=np.float64):
    """
    Exact fidelity kernel matrix.

    Parameters
    ----------
    X : (n, q) array   -- features already scaled into [0, pi]
    Y : (m, q) array   -- if None, computes the symmetric train Gram matrix
    bandwidth : float  -- multiplies the data before encoding. THE key
                          hyperparameter; tune on validation, see
                          kernel_diagnostics(). Values well below 1 are
                          usually required beyond ~12 qubits.
    block : int        -- row-block size; controls peak memory only
    """
    X = np.asarray(X, dtype=np.float64)
    sym = Y is None
    Y = X if sym else np.asarray(Y, dtype=np.float64)

    hX, JX = _params(X, bandwidth)
    hY, JY = _params(Y, bandwidth)

    K = np.empty((len(X), len(Y)), dtype=dtype)
    for i in range(0, len(X), block):
        sl = slice(i, min(i + block, len(X)))
        K[sl] = _block(hX[sl], JX[sl], hY, JY)
    if sym:
        K = 0.5 * (K + K.T)
        np.fill_diagonal(K, 1.0)
    return K


def kernel_diagnostics(K, y=None, verbose=True):
    """
    Health check for a quantum kernel matrix. Run this BEFORE training anything.

    Returns dict with:
      mean_off   -- mean off-diagonal entry. If this is near 2^-q, the kernel
                    has concentrated: K ~= I and the SVM will memorise the
                    training set and predict near chance on test.
      cv         -- std/mean of off-diagonals. Values above ~5 mean the mass
                    sits in a few near-1 entries (duplicates) with the rest
                    at zero -- also degenerate.
      class_gap  -- mean(within-class K) - mean(between-class K). This is the
                    label signal. If it is ~0, no amount of extra data helps.
      snr        -- class_gap / std(off-diagonals). Maximise this over
                    bandwidth. Healthy is O(0.1) or better.
    """
    n = K.shape[0]
    off = ~np.eye(n, dtype=bool)
    vals = K[off]
    out = {"mean_off": vals.mean(), "std_off": vals.std()}
    out["cv"] = out["std_off"] / max(out["mean_off"], 1e-300)

    if y is not None:
        y = np.asarray(y)
        same = (y[:, None] == y[None, :]) & off
        diff = (y[:, None] != y[None, :]) & off
        out["class_gap"] = K[same].mean() - K[diff].mean()
        out["snr"] = out["class_gap"] / max(out["std_off"], 1e-300)

    if verbose:
        for k, v in out.items():
            print(f"  {k:>10}: {v:>12.4e}")
    return out


if __name__ == "__main__":
    # Self-test against brute-force statevector construction.
    import itertools
    rng = np.random.default_rng(0)
    q = 10
    X = rng.uniform(0, np.pi, (4, q))

    def brute(x):
        h, J = 2 * x, 2 * (np.pi - x[:-1]) * (np.pi - x[1:])
        S = np.array(list(itertools.product([1, -1], repeat=q)))
        return np.exp(1j * (S @ h + (S[:, :-1] * S[:, 1:]) @ J)) / np.sqrt(2 ** q)

    Kb = np.array([[abs(np.vdot(brute(a), brute(b))) ** 2 for b in X] for a in X])
    print("max |transfer - brute-force| =",
          np.abs(quantum_kernel(X) - Kb).max())