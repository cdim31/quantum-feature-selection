"""
Set-function transforms over subsets of an n-feature window, f indexed by
subset bitmask (bit i set <=> feature i selected). Used by the Walsh /
Mobius analysis of thesis Section 6.4 and Appendix C.
"""
import numpy as np

def fast_mobius(f: np.ndarray, n: int) -> np.ndarray:
    """
    In-place subset (zeta-inverse) transform. f is indexed by subset bitmask.
    O(n * 2^n).
    """
    m = f.astype(np.float64).copy()
    for i in range(n):
        bit = 1 << i
        for idx in range(1 << n):
            if idx & bit:
                m[idx] -= m[idx ^ bit]
    return m


def mass_by_degree(m: np.ndarray, n: int) -> np.ndarray:
    """L1 coefficient mass grouped by subset cardinality."""
    mass = np.zeros(n + 1)
    for idx in range(1 << n):
        mass[bin(idx).count("1")] += abs(m[idx])
    return mass

def popcount(n: int) -> np.ndarray:
    """Subset size of every bitmask 0 .. 2^n - 1."""
    return np.array([bin(i).count("1") for i in range(1 << n)])


def walsh_hadamard(a: np.ndarray, normalize: bool = False) -> np.ndarray:
    """Fast Walsh-Hadamard transform, O(n 2^n). With normalize=True it returns
    the Walsh coefficients f_hat(T) = 2^-n sum_x f(x) chi_T(x); the unnormalised
    transform is its own inverse up to the factor 2^n."""
    a = np.asarray(a, dtype=float).copy()
    h = 1
    while h < len(a):
        a = a.reshape(-1, 2 * h)
        x, y = a[:, :h].copy(), a[:, h:].copy()
        a[:, :h], a[:, h:] = x + y, x - y
        a = a.reshape(-1)
        h *= 2
    return a / len(a) if normalize else a
