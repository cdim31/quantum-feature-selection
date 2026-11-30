"""
src/features/qubo.py

Responsible for: building the QUBO matrix from data,
and decoding solutions (any QUBO solver) back to feature names.

Decoding every arm (CVQA, GA) produces raw
indices via a small adapter, then flows through the same
group -> rank -> truncate core. Downstream differences therefore measure the
solver, not the decoder rule.
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb
from sklearn.feature_selection import mutual_info_regression
from sklearn.feature_selection import mutual_info_classif
from tqdm import tqdm
from src.features.shap_selector import get_shap_importance

_redundancy_cache = joblib.Memory(location="outputs/cache/qubo_redundancy", verbose=0)


def _discrete_feature_mask(feature_names, artifacts):
    """True for OHE-expanded categorical columns, False for genuine numeric
    columns -- so mutual_info_regression uses the discrete-aware estimator
    for the (usually large majority) binary indicator columns."""
    num_cols = set(artifacts.get("num_cols", []))
    return np.array([f not in num_cols for f in feature_names], dtype=bool)


@_redundancy_cache.cache
def _compute_mi_redundancy(X_matrix, discrete_features=None, mi_sample_size=4000, random_state=42):
    """
    Pairwise mutual information redundancy matrix, normalised to [0, 1].

    Three deliberate cost cuts vs. the naive O(n^2) full-row pairwise loop
    (n ~= 1000 OHE-expanded columns made this take 40+ minutes and hang):
      - symmetry: MI(i, j) == MI(j, i), so only the upper triangle is computed
        (one mutual_info_regression call per i, scored against columns i+1: only)
      - row subsampling: k-NN estimators scale with row count; this redundancy
        term is a QUBO prior, not a final estimate, so a fixed-size random
        subsample (mi_sample_size) is used once rows exceed it
      - discrete_features: most columns are OHE 0/1 indicators, not continuous;
        telling sklearn which are discrete routes them through the cheaper,
        more appropriate estimator instead of the general continuous one

    Disk-cached via joblib.Memory (module-level _redundancy_cache), keyed on
    the array contents -- callers that rebuild the identical X_matrix (e.g.
    every point of a k-sweep or lambda-sweep, where the SHAP-prefiltered
    matrix never changes) hit the cache instead of recomputing.
    """
    n_samples, n = X_matrix.shape
    rng = np.random.RandomState(random_state)
    if n_samples > mi_sample_size:
        sample_idx = rng.choice(n_samples, size=mi_sample_size, replace=False)
        X_sample = X_matrix[sample_idx]
    else:
        X_sample = X_matrix

    redundancy = np.zeros((n, n))
    # Work per iteration shrinks as i grows (only cols > i are scored), so
    # this is front-loaded -- tqdm's ETA settles after the first few iters.
    for i in tqdm(range(n - 1), desc="[QUBO] MI redundancy", unit="feature"):
        cols = np.arange(i + 1, n)
        disc = discrete_features[cols] if discrete_features is not None else "auto"
        mi = mutual_info_regression(
            X_sample[:, cols], X_sample[:, i],
            discrete_features=disc,
            random_state=random_state, n_jobs=-1,
        )
        redundancy[i, cols] = mi
        redundancy[cols, i] = mi

    max_mi = redundancy.max()
    if max_mi > 0:
        redundancy /= max_mi
    return redundancy


# ============================================================================
# QUBO CONSTRUCTION
# ============================================================================
def build_qubo_matrix(
    X_matrix: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    target_k: int,
    lambda_val: float = 1.0,
    penalty: float | str = "auto",
    formulation: str = "xgboost",
    artifacts: dict = {},
    use_cardinality: bool | str = "linear",
    normalize_redundancy: bool = True,
    precomputed_importance: np.ndarray | None = None,
    save_path: str | None = "outputs/results/q",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build an N x N QUBO matrix for feature selection.

    Objective (minimise), SCALED-PENALTY form:
        - relevance  : Q[i,i] -= relevance[i]                    (diagonal, full weight)
        - redundancy : Q[i,j] += (lambda / k) * redundancy[i,j]  (upper triangle)
        - cardinality: one of three modes via `use_cardinality`:
            "linear"    -> Q[i,i] += mu   (chemical potential; mu taken from the
                           relevance scores: midpoint of the rank-k / rank-(k+1)
                           boundary when penalty == "auto"). No pair coupling, so
                           relevance is never swamped. Soft: pair with a top-k
                           decoder for a feasibility guarantee.
            "quadratic" -> P * (sum(x) - target_k)^2  (classic hard-ish penalty;
                           adds +2P to every pair -- can dominate the diagonal).
            "none" / False -> disabled (decoder alone must enforce k).
            True is accepted as an alias for "quadratic" (backwards compatible).

    WHY "linear" and why mu comes from the relevance scores:
        With Q[i,i] = -relevance[i] and near-zero off-diagonals, the unconstrained
        minimiser is x = all-ones -- every feature is "profitable", the trained
        marginals saturate toward 1, and a top-k decode degenerates into
        tie-breaking. A uniform rent mu on the diagonal makes feature i profitable
        iff relevance[i] > mu. Setting mu at the midpoint of the sorted-relevance
        gap between rank k and rank k+1 makes exactly the k strongest features
        profitable BY CONSTRUCTION of the diagonal, while redundancy (still at
        full relative strength) arbitrates the boundary. This is the mu that the
        relevance distribution itself dictates -- no external scale to tune.

    This is the weighted mRMR-difference criterion (relevance - lambda * redundancy),
    NOT the convex combination. Relevance is never down-weighted, so there is no
    degenerate lambda -> 1 regime; lambda in [0, inf) is a *price* on redundancy.

    Redundancy is normalised by target_k (normalize_redundancy=True) so that a
    lambda tuned at one k transfers to another: without it, the redundancy sum
    grows with the number of active pairs (~k^2) and lambda's effective strength
    drifts across a k-sweep.

    NOTE on target_k: the constraint counts RAW OHE-expanded columns, not parent
    features. With high-cardinality categoricals this is intentional -- the QUBO
    performs *level selection* (which categories carry signal), which is strictly
    more expressive than all-or-nothing parent selection and is what keeps the
    problem at ~1000 variables. Do NOT collapse to parent level. Report both the
    column count (k) and the number of distinct parent features it spans.

    save_path : if given, the finished Q matrix is saved there via np.save
        (directories created as needed) before returning.

    Returns
    -------
    Q         : np.ndarray (N, N), upper-triangular convention
    relevance : np.ndarray (N,)
    """
    print(f"[QUBO] Computing relevance for {len(feature_names)} features...")
    n = len(feature_names)

    # ---------------- Diagonal: relevance ----------------
    if formulation == "xgboost":
        sample_weights = compute_sample_weight(class_weight="balanced", y=y)
        xgb_model = xgb.XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=42, n_jobs=-1
        )
        xgb_model.fit(X_matrix, y, sample_weight=sample_weights)
        relevance = xgb_model.feature_importances_

    elif formulation == "correlation":
        df = pd.DataFrame(X_matrix)
        y_series = pd.Series(y.astype(float))
        relevance = np.array([abs(df.iloc[:, i].corr(y_series)) for i in range(n)])
        relevance = np.nan_to_num(relevance, nan=0.0)

    elif formulation == "mutual_info":
        relevance = mutual_info_classif(X_matrix, y, random_state=42)

    elif formulation == "shap":
        if precomputed_importance is not None:
            relevance = np.asarray(precomputed_importance, dtype=float)
        else:
            # Per-column SHAP scores, aligned by exact OHE column name.
            df_importance = get_shap_importance(X_matrix, y, artifacts)
            importance_map = dict(zip(df_importance["feature"], df_importance["importance"]))
            relevance = np.array([importance_map.get(f, 0.0) for f in feature_names])
            n_absent  = sum(1 for f in feature_names if f not in importance_map)   # true misalignment
            n_zero    = int((df_importance["importance"] == 0).sum())              # genuine tree zeros
            print(f"[CHECK] absent from SHAP map: {n_absent} | genuinely zero in SHAP: {n_zero}")

    else:
        raise ValueError(
            f"Unknown formulation '{formulation}'. "
            f"Choose from: 'xgboost', 'correlation', 'mutual_info', 'shap'"
        )

    relevance = MinMaxScaler().fit_transform(relevance.reshape(-1, 1)).flatten()

    # ---------------- Off-diagonal: redundancy ----------------
    if formulation in ("correlation"):
        redundancy = pd.DataFrame(X_matrix).corr().abs().fillna(0).values

    # Pearson understates redundancy on this dataset (near-zero
    # linear correlation between features that are still highly mutually informative).
    else:
        print("[QUBO] Computing redundancy (mutual information)...")
        discrete_features = _discrete_feature_mask(feature_names, artifacts)
        redundancy = _compute_mi_redundancy(X_matrix, discrete_features=discrete_features)

    # ---------------- Assemble (scaled-penalty objective) ----------------
    # Redundancy weight: lambda, optionally normalised by k so it transfers
    # across a k-sweep. Guard k>=1 to avoid divide-by-zero.
    red_weight = lambda_val / max(target_k, 1) if normalize_redundancy else lambda_val

    Q = np.zeros((n, n))
    for i in range(n):
        Q[i, i] -= relevance[i]                      # full-weight relevance
    for i in range(n):
        for j in range(i + 1, n):
            Q[i, j] += red_weight * redundancy[i, j]  # scaled redundancy price

    # ---------------- Cardinality ----------------
    # Normalise the mode flag (bool kept for backwards compatibility).
    if use_cardinality is True:
        cardinality_mode = "quadratic"
    elif use_cardinality is False or use_cardinality is None:
        cardinality_mode = "none"
    else:
        cardinality_mode = str(use_cardinality).lower()

    if cardinality_mode == "linear":
        # Chemical potential: Q[i,i] += mu. Feature i profitable iff rel_i > mu.
        # penalty == "auto": mu is read off the relevance scores themselves --
        # the midpoint of the gap between the k-th and (k+1)-th largest values,
        # so exactly target_k features sit above the rent by construction.
        rel_sorted = np.sort(relevance)[::-1]
        if penalty == "auto":
            if target_k >= n:
                mu = 0.0
                print(f"[QUBO] Linear cardinality: target_k >= n, mu=0 (select all)")
            else:
                r_in, r_out = float(rel_sorted[target_k - 1]), float(rel_sorted[target_k])
                mu = 0.5 * (r_in + r_out)
                print(f"[QUBO] μ Calculated : {mu}")
                if r_in - r_out < 1e-12:
                    print(f"[QUBO] WARNING: relevance tie at the k-boundary "
                          f"(rel_k = rel_k+1 = {r_in:.6f}); mu cannot separate them. "
                          f"Redundancy and the top-k decoder will break the tie.")
        else:
            mu = float(penalty)

        for i in range(n):
            Q[i, i] += mu

        n_profitable = int((relevance > mu).sum())
        print(f"[QUBO] Linear cardinality (chemical potential) mu={mu:.4f} | "
              f"boundary rel_k={rel_sorted[min(target_k, n) - 1]:.4f} vs "
              f"rel_k+1={rel_sorted[min(target_k, n - 1)]:.4f} | "
              f"features with rel > mu: {n_profitable} (target {target_k})")

    elif cardinality_mode == "quadratic":
        # P * (sum(x) - K)^2. Expansion (x_i^2 = x_i): P*K^2 constant (dropped)
        #   diagonal      += P * (1 - 2K)
        #   off-diagonal  += 2P            (upper triangle)
        if penalty == "auto":
            # The constraint must dominate the incentive of extra bits turning
            # on. Base P on max relevance (one-flip gain bound).
            max_raw_relevance = float(np.max(relevance))
            P = 1.0 * max_raw_relevance if max_raw_relevance > 0 else 1.0
            print(f"[QUBO] Auto penalty P={P:.4f} (1 x max relevance)")
        else:
            P = float(penalty)
            print(f"[QUBO] Fixed penalty P={P:.4f}")

        K = target_k
        for i in range(n):
            Q[i, i] += P * (1 - 2 * K)
        for i in range(n):
            for j in range(i + 1, n):
                Q[i, j] += 2 * P

    elif cardinality_mode == "none":
        print("[QUBO] Cardinality constraint DISABLED "
              "(decoder alone must enforce k -- marginals may saturate)")
    else:
        raise ValueError(
            f"Unknown cardinality mode '{use_cardinality}'. "
            f"Choose from: 'linear', 'quadratic', 'none' (or True/False)."
        )

    print(f"[QUBO] Shape: {Q.shape} | min={Q.min():.4f} | max={Q.max():.4f}")

    # ---------------- Ceiling diagnostic (console) ----------------
    top_idx = np.argsort(relevance)[::-1][:target_k]
    x_top = np.zeros(n)
    x_top[top_idx] = 1.0
    e_top = float(x_top @ Q @ x_top)

    top_rel = rel_sorted[:target_k] if cardinality_mode == "linear" \
        else np.sort(relevance)[::-1][:target_k]
    print(f"[QUBO] Relevance top-{target_k} (ceiling of the '{formulation}' diagonal):")
    for r, i in enumerate(top_idx, 1):
        print(f"        {r:2d}. {feature_names[i]:<45s} rel={relevance[i]:.4f}, "
              f"mean rel={np.mean(top_rel)}")
    print(f"[QUBO] Energy of that top-{target_k} set under this Q: {e_top:.4f}")

    Q_obj = Q.copy()
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        np.save(save_path, Q)
        # Same Q plus the objective-only matrix and the column names, so a
        # 12-feature window can be cut out by name (plot_regret.py --window names).
        np.savez(save_path + ".npz", Q=Q, Q_obj=Q_obj,
                 features=np.array(feature_names), relevance=relevance)
        print(f"[QUBO] Saved Q matrix to {save_path} (.npy) and {save_path}.npz (Q, Q_obj, features)")

    return Q, relevance


# ============================================================================
# PARENT MAP (exact, positional — no string guessing) 
# USED ONLY in : build_qubo_convex()
# ============================================================================

# ============================================================================
# DECODING (OHE)
# ============================================================================
def decode_indices(
    selected_indices: list[int],
    feature_names: list[str],
    relevance: np.ndarray,
    target_n: int,
    label: str = "",
    scores=None
) -> list[str]:
    """
    Direct OHE mapping. Takes the raw selected indices, ranks them by their 
    individual relevance score, truncates to target_n, and returns the exact 
    expanded feature names (e.g., 'COLOR_red').
    """
    nc = len(feature_names)
    
    # 1. Ensure indices are within valid range
    valid_indices = sorted({i for i in selected_indices if 0 <= i < nc})
    
    rank_by = relevance if scores is None else scores
    # 2. Rank the selected specific OHE columns by their relevance score
    ranked_indices = sorted(valid_indices, key=lambda i: float(rank_by[i]), reverse=True)
    
    # 3. Truncate to the exact target number
    final_indices = ranked_indices[:target_n]
    
    # 4. Map directly to their names in the ohe-expanded-dimensional space
    names = [str(feature_names[i]) for i in final_indices]
    
    shortfall = max(0, target_n - len(names))
    tag = f"[{label} Decoder]" if label else "[Decoder]"
    
    print(f"{tag} {len(valid_indices)} raw hits -> "
          f"{len(names)} exact OHE features returned (target={target_n}, shortfall={shortfall})")
    
    return names

# ============================================================================
# ADAPTERS + BACKWARD-COMPATIBLE WRAPPERS
# ============================================================================
def decode_solution(
    bitstring: str,
    feature_names: list[str],
    relevance: np.ndarray,
    target_n: int,
    artifacts: dict = None,
    marginals=None
) -> list[str]:
    """
    CVQA arm. show_solution() already returns the CLASSICAL solution:
    position i == variable x_i (bits beyond nc are register padding).
    """
    nc = len(feature_names)
    selected = [i for i, b in enumerate(bitstring[:nc]) if b == "1"]
    return decode_indices(selected, feature_names, relevance, target_n,
                          label="CVQA", scores=marginals)

def decode_sa_solution(
    sample: dict,
    feature_names: list[str],
    relevance: np.ndarray,
    target_n: int,
) -> list[str]:
    """SA arm. neal sample {label: 0/1} with integer labels."""
    nc = len(feature_names)
    if sample and not all(isinstance(k, (int, np.integer)) for k in sample):
        raise TypeError(
            "SA sample labels are not integers — QUBO built with string keys? "
            "Decoder would silently return an empty selection."
        )
    selected = [i for i in range(nc) if sample.get(i, 0) == 1]
    return decode_indices(selected, feature_names, relevance, target_n,
                         label="SA")

# ============================================================================
# VALIDATION HELPER
# ============================================================================
def qubo_energy(indices_or_bits, Q: np.ndarray) -> float:
    """
    x^T Q x on the SHARED Q. Accepts raw indices (list[int]) or a bitstring.
    Compare solvers HERE, before any decoding touches the comparison.
    """
    n = Q.shape[0]
    x = np.zeros(n)
    if isinstance(indices_or_bits, str):
        bits = indices_or_bits[:n]
        x[[i for i, b in enumerate(bits) if b == "1"]] = 1.0
    else:
        x[list(indices_or_bits)] = 1.0
    return float(x @ Q @ x)
