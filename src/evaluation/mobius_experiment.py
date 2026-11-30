"""
src/evaluation/mobius_experiment.py

Exact-enumeration Macro-F1 evaluator for the Mobius (Walsh-Hadamard) spectrum
experiment. Fits are deliberately CHEAP and hyperparameter-fixed (no grid
search) -- the enumeration already costs 2^n * repeats * (1 or 2) fits, so
per-fit cost must stay negligible. See helpers/mobius.py for the transform
itself (fast_mobius / mass_by_degree), which is reused as-is.
"""

import os
import time
import numpy as np
from joblib import Parallel, delayed
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.utils import resample


def _fit_score(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray,
               y_te: np.ndarray, evaluator: str, seed: int) -> float:
    """One cheap, fixed-hyperparameter fit+score. f=0 by convention for an
    empty column set (handled by the caller before this is reached)."""
    if evaluator == "rbf":
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_tr)
        Xte = scaler.transform(X_te)
        clf = SVC(kernel="rbf", C=10, gamma="scale",
                  class_weight="balanced", random_state=seed)
    elif evaluator == "rf":
        Xtr, Xte = X_tr, X_te
        clf = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                     random_state=seed, n_jobs=1)
    else:
        raise ValueError(f"Unknown mobius evaluator '{evaluator}'. Choose 'rbf' or 'rf'.")

    clf.fit(Xtr, y_tr)
    return f1_score(y_te, clf.predict(Xte), average="macro")


def _subset_columns(idx_full: list, bitmask: int, n: int) -> list:
    return [idx_full[i] for i in range(n) if bitmask & (1 << i)]


def _one_subset(bitmask: int, idx_full: list, n: int,
                X_train: np.ndarray, y_train: np.ndarray,
                X_test: np.ndarray, y_test: np.ndarray,
                evaluator: str, seeds: list) -> float:
    if bitmask == 0:
        return 0.0   # empty set by convention -- no zero-column fit
    cols = _subset_columns(idx_full, bitmask, n)
    scores = [
        _fit_score(X_train[:, cols], y_train, X_test[:, cols], y_test, evaluator, seed)
        for seed in seeds
    ]
    return float(np.mean(scores))


def run_enumeration(X_train: np.ndarray, y_train: np.ndarray,
                    X_test: np.ndarray, y_test: np.ndarray,
                    idx_full: list, n: int, evaluator: str, seeds: list,
                    n_train_sub: int | None = None,
                    checkpoint_path: str | None = None,
                    checkpoint_every: int = 256,
                    n_jobs: int = -1) -> np.ndarray:
    """
    Enumerates all 2^n subsets of the n-feature window (idx_full, len n) and
    returns f[bitmask] = mean Macro-F1 over `seeds`. f[0] = 0.0.

    The split is held fixed across the WHOLE enumeration -- only model seeds
    vary (per the Mobius handoff's noise-control protocol). Checkpoints the
    f array to `checkpoint_path` every `checkpoint_every` subsets so a crash
    does not restart the run.
    """
    n_subsets = 1 << n
    f = np.zeros(n_subsets, dtype=np.float64)
    start = 0

    if checkpoint_path and os.path.exists(checkpoint_path):
        data = np.load(checkpoint_path)
        f = data["f"]
        start = int(data["done"])
        print(f"[Mobius] Resuming enumeration from checkpoint: {start}/{n_subsets}")

    if n_train_sub is not None and n_train_sub < X_train.shape[0]:
        X_train_s, y_train_s = resample(
            X_train, y_train, n_samples=n_train_sub,
            stratify=y_train, random_state=42,
        )
    else:
        X_train_s, y_train_s = X_train, y_train

    remaining = list(range(start, n_subsets))
    t0 = time.time()
    for chunk_start in range(0, len(remaining), checkpoint_every):
        chunk = remaining[chunk_start:chunk_start + checkpoint_every]
        results = Parallel(n_jobs=n_jobs)(
            delayed(_one_subset)(
                b, idx_full, n, X_train_s, y_train_s, X_test, y_test, evaluator, seeds,
            ) for b in chunk
        )
        for b, val in zip(chunk, results):
            f[b] = val
        done = chunk[-1] + 1
        if checkpoint_path:
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            np.savez(checkpoint_path, f=f, done=done)
        elapsed = time.time() - t0
        rate = (done - start) / max(elapsed, 1e-9)
        eta = (n_subsets - done) / max(rate, 1e-9)
        print(f"[Mobius] {done}/{n_subsets} subsets done "
              f"({elapsed:.1f}s elapsed, ETA {eta:.0f}s)")

    return f
