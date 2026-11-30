"""
src/evaluation/shot_noise.py

Binomial (shot-noise) resampling of an exact fidelity Gram matrix. Reproduces
the sampling distribution of a compute-uncompute kernel estimate WITHOUT any
circuit simulation, since the exact transfer-matrix kernel already gives the
Binomial's true success probability p = K_exact_ij for each entry.

This is shot noise (sampling variance), not device noise -- keep it separate
from any T1/T2/depolarizing analysis.
"""

import numpy as np


def resample_gram(K_exact: np.ndarray, shots: int, rng: np.random.Generator,
                  symmetric: bool = True) -> np.ndarray:
    """
    Binomial resampling of an exact SQUARE, symmetric fidelity Gram matrix.

    K_exact : (n, n) exact kernel, entries in [0, 1], diagonal 1.
    shots   : shots per kernel entry.
    Returns a shot-noisy, symmetric, PSD-projected Gram matrix.
    """
    n = K_exact.shape[0]
    K = np.empty_like(K_exact)

    # Sample the upper triangle only, then mirror.
    # Independent draws for K_ij and K_ji would break symmetry.
    iu = np.triu_indices(n, k=1)
    p = np.clip(K_exact[iu], 0.0, 1.0)
    K[iu] = rng.binomial(shots, p) / shots
    K = np.triu(K, 1)
    K = K + K.T
    np.fill_diagonal(K, 1.0)   # self-overlap is exactly 1, no sampling

    if symmetric:
        K = _psd_project(K)
    return K


def resample_gram_rect(K_exact: np.ndarray, shots: int,
                       rng: np.random.Generator) -> np.ndarray:
    """
    Binomial resampling of a RECTANGULAR (test-vs-train) fidelity kernel.
    No symmetry constraint, no unit diagonal -- every entry is sampled
    independently, and no PSD projection applies (this matrix is not square).
    """
    p = np.clip(K_exact, 0.0, 1.0)
    return rng.binomial(shots, p) / shots


def _psd_project(K: np.ndarray) -> np.ndarray:
    """Clip negative eigenvalues to zero. Restores convexity of the SVM dual."""
    w, V = np.linalg.eigh(K)
    w = np.clip(w, 0.0, None)
    return V @ np.diag(w) @ V.T


def mean_binomial_se(K_exact: np.ndarray, shots: int) -> float:
    """Mean per-entry standard error sqrt(K(1-K)/shots) of the exact kernel."""
    p = np.clip(K_exact, 0.0, 1.0)
    return float(np.sqrt(p * (1.0 - p) / shots).mean())
