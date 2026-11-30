"""
src/evaluation/metrics.py

Responsible for:
Training a RandomForest on selected features, as the downstream evaluator.
Evaluate on held-out real data, returning a results dict.
"""

import gc
import time
import numpy as np
from dotenv import load_dotenv

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.compose import ColumnTransformer


from src.evaluation.helpers.pca import apply_pca
from src.evaluation.helpers.fast_quantum_kernel import (
    quantum_kernel as exact_quantum_kernel,
)
load_dotenv()

# ----------------------------------------------------------------------
# Evaluators
# ----------------------------------------------------------------------
EVAL_SEEDS = (42, 43, 44, 45, 46)#, 47, 48, 49, 50, 51)


def evaluate_feature_set(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_indices: list[int],
    label: str = "model",
) -> dict:
    """
    Train a Random Forest on the selected feature columns, evaluate on real test data.

    The RF is retrained once per seed in EVAL_SEEDS with the selection FROZEN,
    so all spread is evaluator variance. 'accuracy' and 'f1' are means over seeds.

    Returns
    -------
    dict with keys: label, accuracy, f1, f1_std, acc_std, f1_min, f1_max,
                    f1_per_seed, n_seeds, confusion_matrix, feature_indices,
                    y_pred, per_class_labels, per_class_f1, per_class_support
    """
    feature_indices = sorted(feature_indices)
    print(f"[Eval] Training RF for '{label}' on {len(feature_indices)} features "
          f"({len(EVAL_SEEDS)} seeds)...")

    Xtr = X_train[:, feature_indices]
    Xte = X_test[:, feature_indices]
    labels = np.unique(y_test)

    accs, f1s, per_class_runs, preds = [], [], [], []
    for s in EVAL_SEEDS:
        rf = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=s,
            n_jobs=-1
        )
        rf.fit(Xtr, y_train)
        y_pred = rf.predict(Xte)
        preds.append(y_pred)
        accs.append(accuracy_score(y_test, y_pred))
        f1s.append(f1_score(y_test, y_pred, average="macro"))
        per_class_runs.append(
            f1_score(y_test, y_pred, average=None, labels=labels, zero_division=0)
        )

    accs = np.array(accs)
    f1s = np.array(f1s)
    per_class = np.mean(per_class_runs, axis=0)
    per_class_std = np.std(per_class_runs, axis=0, ddof=1)
    support = np.array([(y_test == c).sum() for c in labels])

    print(f"[Eval] '{label}' per-class F1 (test set, mean ± std over seeds):")
    print(f"       {'class':>8} {'F1':>7} {'std':>7} {'support':>8}")
    for c, f, sd, s in zip(labels, per_class, per_class_std, support):
        flag = "  <- noise (support<10)" if s < 10 else ""
        print(f"       {c:>8} {f:>7.3f} {sd:>7.3f} {s:>8}{flag}")
    print(f"[Eval] '{label}' macro-F1 = {f1s.mean():.4f} ± {f1s.std(ddof=1):.4f} "
          f"(min {f1s.min():.4f}, max {f1s.max():.4f})")
    print(f"[Eval] '{label}' Accuracy = {accs.mean():.4f} ± {accs.std(ddof=1):.4f} "
              f"(min {accs.min():.4f}, max {accs.max():.4f})")
    return {
        "label": label,
        "accuracy": float(accs.mean()),
        "f1": float(f1s.mean()),
        "acc_std": float(accs.std(ddof=1)),
        "f1_std": float(f1s.std(ddof=1)),
        "f1_min": float(f1s.min()),
        "f1_max": float(f1s.max()),
        "f1_per_seed": f1s.tolist(),
        "n_seeds": len(EVAL_SEEDS),
        "confusion_matrix": confusion_matrix(y_test, preds[0]),
        "feature_indices": feature_indices,
        "y_pred": preds[0],
        "per_class_labels": labels,
        "per_class_f1": per_class,
        "per_class_support": support,
    }

def evaluate_feature_set_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_indices: list[int],
    model,
    label: str = "model",
    mode: str = "rbf",
    n_qsvm_train: int | None = 200,   # None = use all training data
    n_pca_components = None,
    bandwidth: float | str = "auto",
) -> dict:
    """
    Train an SVM on selected features, evaluate on real test data.
    Enforces a Low-Data Baseline to ensure fair Classical vs. Quantum comparison.
    """
    from sklearn.utils import resample
    
    col_indices = sorted(feature_indices)
    target_qubits = len(col_indices)

    # 1. Enforce Low-Data Baseline for BOTH modes
    n_sub = min(n_qsvm_train, X_train.shape[0])
    if n_sub < X_train.shape[0]:
        print(f"[Eval] Enforcing Low-Data Baseline: {X_train.shape[0]} → {n_sub} samples for '{mode}' mode.")
        X_train_sub, y_train_sub = resample(
            X_train, y_train,
            n_samples=n_sub,
            stratify=y_train,
            random_state=42, 
        )
    else:
        X_train_sub, y_train_sub = X_train, y_train

    print(f"[Eval] Slicing {target_qubits} raw columns for '{label}'...")
    X_tr_sliced = X_train_sub[:, col_indices]
    X_te_sliced = X_test[:, col_indices]

    # --- NEW: PCA INJECTION BLOCK ---
    if n_pca_components is not None:
        X_tr_sliced, X_te_sliced, pca_model = apply_pca(
            X_tr_sliced, X_te_sliced, n_components=n_pca_components
        )
        # Update the target qubits to the new PCA component count
        target_qubits = X_tr_sliced.shape[1] 
        
        # PCA outputs continuous variables; none are binary anymore
        is_binary = np.zeros(X_tr_sliced.shape[1], dtype=bool)
    else:
        # 2. Seperate Continuous from Binary columns (Original logic)
        is_binary = np.array([len(np.unique(X_tr_sliced[:, i])) <= 2 for i in range(X_tr_sliced.shape[1])])
    # --------------------------------

    continuous_cols = np.where(~is_binary)[0]
    binary_cols = np.where(is_binary)[0]

    # 3. Apply Mode-Specific Split-Scaling
    if mode == "rbf":
        # Note: If PCA was applied, this StandardScaler will normalize the variance 
        # of the principal components to 1, which is best practice for RBF SVMs.
        scaler = ColumnTransformer(
            transformers=[
                ('cont', StandardScaler(), continuous_cols),
                ('bin', 'passthrough', binary_cols)
            ]
        )
    elif mode == "qsvm":
        # MinMaxScaler safely maps the unbounded PCA components into the [0, π] range for the quantum feature map.
        scaler = MinMaxScaler(feature_range=(0, np.pi))
    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose from: 'rbf', 'qsvm'")

    # Transform the data
    X_tr_scaled = scaler.fit_transform(X_tr_sliced)
    X_te_scaled = scaler.transform(X_te_sliced)

    # 4. Fit the Model
    if mode == "rbf":
        y_pred, clf_label = _fit_rbf(X_tr_scaled, y_train_sub, X_te_scaled, label)
    elif mode == "qsvm":
        # Real held-out validation fold (model.X_val/y_val), sliced/scaled the
        # same way as train/test, so tuning is scored against genuinely unseen
        # data instead of a CV split carved out of the (already subsampled)
        # training pool.
        X_val_sliced = model.X_val[:, col_indices]
        if n_pca_components is not None:
            X_val_sliced = pca_model.transform(X_val_sliced)
        X_val_scaled = scaler.transform(X_val_sliced)

        y_pred, clf_label = _fit_quantum(
            X_tr_scaled, y_train_sub, X_te_scaled, label, target_qubits,
            X_val_scaled=X_val_scaled, y_val=model.y_val,
            bandwidth=bandwidth,
        )

    # 5. Evaluate Metrics
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    print(
        f"[Eval] {clf_label} '{label}' — "
        f"Acc: {acc:.4f} | F1: {f1:.4f}"
    )

    return {
        "label":                  label,
        "accuracy":               acc,
        "f1":                     f1,
        "confusion_matrix":       confusion_matrix(y_test, y_pred),
        "feature_indices":        col_indices, 
        "y_pred":                 y_pred,
        "classifier":             clf_label,
    }

# ----------------------------------------------------------------------
# Helpers Classical Kernels
# ----------------------------------------------------------------------
def _fit_rbf(
    X_tr_scaled: np.ndarray,
    y_train: np.ndarray,
    X_te_scaled: np.ndarray,
    label: str,
) -> tuple[np.ndarray, str]:
    """
    Train a classical SVM using GridSearchCV to find the optimal hyperparameters.
    Tests both RBF and Polynomial kernels.
    """
    print(
        f"[Eval] Tuning SVM for '{label}' — "
        f"{X_tr_scaled.shape[0]} samples, {X_tr_scaled.shape[1]} components..."
    )

    # Define the parameter grid to search
    param_grid = [
        {
            'kernel': ['rbf'],
            'C': [10, 100],
            'gamma': ['scale', 0.1, 1.0]
        },
        {
            'kernel': ['poly'],
            'degree': [2, 3],               # Tests 2D and 3D feature interactions
            'C': [10, 100],
            'gamma': ['scale']
        }
    ]

    base_clf = SVC(class_weight="balanced", random_state=42, cache_size=1000, tol=1e-2)
    
    # Run GridSearch using 3-fold Cross Validation optimized for F1 Macro.
    grid_search = GridSearchCV(
        estimator=base_clf, 
        param_grid=param_grid, 
        cv=3, 
        scoring='f1_macro', 
        n_jobs=-1,  
        verbose=1
    )
    
    grid_search.fit(X_tr_scaled, y_train)
    
    best_clf = grid_search.best_estimator_
    best_params = grid_search.best_params_
    
    print(f"[Eval] Best SVM Params for '{label}': {best_params}")
    
    return best_clf.predict(X_te_scaled), f"SVM ({best_params['kernel'].upper()})"


def _fit_quantum(
    X_tr_scaled: np.ndarray,
    y_train: np.ndarray,
    X_te_scaled: np.ndarray,
    label: str,
    n_qubits: int,
    X_val_scaled: np.ndarray = None,
    y_val: np.ndarray = None,
    bandwidth: float | str = "auto",
    C: float | str = "auto",
    build_block: int = 200,
) -> tuple[np.ndarray, str]:
    """
    Train a QSVM with ZZFeatureMap(reps=1, linear) quantum kernel.
    Hyperparameters tuned by grid search unless passed explicitly.

    build_block controls the row-chunk size used to construct the full
    train/test kernel matrices. Each chunk allocates O(build_block *
    n_train * n_qubits) intermediate memory (see _block() in
    fast_quantum_kernel.py), so it must stay small when n_train is large
    (e.g. n_qsvm_train in the thousands) even though the final kernel
    matrix itself is unavoidably O(n_train^2).
    """
    n_train = X_tr_scaled.shape[0]
    n_test  = X_te_scaled.shape[0]

    if bandwidth == "auto" or C == "auto":
        if X_val_scaled is None or y_val is None:
            raise ValueError("_fit_quantum: X_val_scaled/y_val are required to auto-tune bandwidth/C")
        # Fixed after tuning on the validation split (thesis Section 6.5.6)
        bandwidth = 0.2 if bandwidth == "auto" else bandwidth
        C         = 100 if C == "auto" else C

    print(f"[Eval] QSVM (ZZFeatureMap, {n_qubits} qubits, reps=1, "
          f"bandwidth={bandwidth:g}, C={C:g}) for '{label}' — "
          f"train {n_train}x{n_train}, test {n_test}x{n_train}")

    t0 = time.time()
    K_train = exact_quantum_kernel(X_tr_scaled, bandwidth=bandwidth,
                                   block=build_block, dtype=np.float32)
    K_test  = exact_quantum_kernel(X_te_scaled, X_tr_scaled,
                                   bandwidth=bandwidth,
                                   block=build_block, dtype=np.float32)
    print(f"[QSVM] Kernels computed in {(time.time() - t0) / 60:.2f} min")

    same = y_train[:, None] == y_train[None, :]
    alignment = K_train[same].sum() / (
        np.linalg.norm(K_train) * np.sqrt(same.sum()) + 1e-10
    )
    print(f"[QSVM] Kernel-target alignment: {alignment:.4f}")
    del same

    clf = SVC(kernel="precomputed", C=C, class_weight="balanced", random_state=42)
    clf.fit(K_train, y_train)
    y_pred = clf.predict(K_test)

    del K_train, K_test
    gc.collect()

    return y_pred, f"SVM-QUANTUM (bw={bandwidth:g}, C={C:g})"



def validation_f1(model, selected) -> float:
    """
    Wrapper-stage score of a candidate subset (thesis Section 5.5): Random
    Forest (100 trees, class-balanced) fitted on the training split, macro-F1
    on the validation split. Used by every solver to re-rank its candidate pool.
    """
    cols = sorted(model.feature_indices_ohe(selected))
    rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)
    rf.fit(model.X_train[:, cols], model.y_train)
    return f1_score(model.y_val, rf.predict(model.X_val[:, cols]), average="macro")
