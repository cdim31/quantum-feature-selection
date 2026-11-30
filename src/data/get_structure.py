"""
src/data/structural_stats.py

Three "structural statistics" figures used in the thesis's data-description
section:

    1. plot_class_distribution   -> fig:class_dist
    2. plot_qubo_structure       -> fig:qubo_structure
    3. plot_pca_variance         -> fig:pca

Each function is standalone (takes plain arrays, not a Data object) so it can
be unit-tested or reused outside the pipeline. `generate_structural_figures`
is the convenience entry point that takes a `Data` instance and produces all
three at once, returning the summary numbers to quote in the surrounding prose.

Kept deliberately separate from models.py: Data is a plain container with no
plotting/matplotlib dependency, and this module is the only place that one
gets pulled in.

Honesty notes (why several plots differ from a naive first version):
  * The correlation histogram uses a log y-axis: ~98% of feature pairs are
    near-zero, so on a linear axis the informative tail is invisible.
  * The correlation heatmap masks the diagonal (self-correlation = 1) and
    clips the colour scale, so real off-diagonal structure is not blown out
    by the constant diagonal.
  * n_components_for_90pct returns None when 90% variance is NOT reached
    within the components actually computed, instead of silently reporting
    (n_components + 1) via searchsorted.
"""

from __future__ import annotations

import os
import warnings
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from src.data.models import Data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _anonymize_labels(y: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """
    Map real (possibly sensitive) labels to "Class 1", "Class 2", ...
    ordered by descending frequency, so the most common class is always
    "Class 1" regardless of the underlying label's real name/value.

    Returns (anonymized_codes, display_names), where anonymized_codes has
    the same shape as y and display_names[i] is the name for code i.
    """
    y = np.asarray(y).ravel()
    uniques, counts = np.unique(y, return_counts=True)
    order = np.argsort(-counts)  # descending frequency
    ranked_originals = uniques[order]

    original_to_rank = {orig: rank for rank, orig in enumerate(ranked_originals)}
    anonymized_codes = np.array([original_to_rank[v] for v in y])
    display_names = [f"Class {i + 1}" for i in range(len(uniques))]
    return anonymized_codes, display_names


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Class distribution (fig:class_dist)
# ---------------------------------------------------------------------------

def plot_class_distribution(
    y: np.ndarray,
    save_path: str = "comparison_results/fig_class_dist.png",
    log_scale: bool = False,
) -> dict:
    """
    Bar chart of class counts with anonymized labels. Returns the imbalance
    stats used in the surrounding prose (counts, per-class fractions, ratio).

    log_scale=True is useful when the rarest classes have single-digit counts
    that are invisible next to a majority class in the hundreds. It changes
    the visual meaning of bar heights, so it is off by default; the caption
    should state it explicitly if enabled.
    """
    codes, names = _anonymize_labels(y)
    n_classes = len(names)
    counts = np.bincount(codes, minlength=n_classes)
    order = np.argsort(-counts)  # descending, already ranked but explicit
    ordered_counts = counts[order]
    ordered_names = [names[i] for i in order]
    total = counts.sum()

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        ordered_names,
        ordered_counts,
        color="#4C72B0",
        edgecolor="black",
        linewidth=0.5,
    )

    ymax = ordered_counts.max()
    for bar, c in zip(bars, ordered_counts):
        ax.annotate(
            f"{c}\n({c / total:.1%})",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_ylabel("Count" + (" (log scale)" if log_scale else ""))
    ax.set_title("Class Distribution (anonymized)")
    ax.grid(axis="y", alpha=0.3)
    if log_scale:
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.8)  # keep single-sample classes visible
    else:
        ax.set_ylim(top=ymax * 1.15)  # headroom for the annotations
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    imbalance_ratio = float(ordered_counts.max() / ordered_counts.min())
    return {
        "counts": ordered_counts.tolist(),
        "names": ordered_names,
        "fractions": (ordered_counts / total).tolist(),
        "n_samples": int(total),
        "n_classes": int(n_classes),
        "majority_fraction": float(ordered_counts.max() / total),
        "imbalance_ratio": imbalance_ratio,
        "path": save_path,
    }


# ---------------------------------------------------------------------------
# 2. Correlation distribution + QUBO structure (fig:qubo_structure)
# ---------------------------------------------------------------------------

def plot_qubo_structure(
    X: np.ndarray,
    feature_names: Optional[list[str]] = None,
    cat_cols: Optional[list[str]] = None,
    save_path: str = "comparison_results/fig_qubo_structure.png",
    near_zero_threshold: float = 0.05,
    heatmap_vmax: Optional[float] = None,
) -> dict:
    """
    Two-panel figure:
      (a) histogram of pairwise |Pearson correlation| (off-diagonal only),
          on a log y-axis so the informative tail is not swamped by the
          near-zero bulk.
      (b) heatmap of |corr| with the diagonal masked out and the colour
          scale clipped, so real off-diagonal (family-block) structure is
          visible rather than dominated by the constant unit diagonal.

    If `feature_names` and `cat_cols` are given, columns are grouped by
    categorical family before plotting the heatmap, so one-hot blocks are
    visually contiguous rather than scattered.

    Note on interpretation: one-hot columns within a family are mutually
    exclusive and therefore *negatively* correlated; |corr| recovers the
    magnitude, which shrinks as the number of levels in a family grows.
    """
    print("Hello")
    X = np.asarray(X)
    keep = np.std(X, axis=0) > 0
    n_dead = int((~keep).sum())
    if n_dead:
        X = X[:, keep]
        if feature_names is not None:
            feature_names = [f for f, k in zip(feature_names, keep) if k]
    n_features = X.shape[1]
    if n_features < 2:
        raise ValueError("Need at least 2 features to compute pairwise correlations.")

    if feature_names is not None and cat_cols:
        # group columns: same-family OHE columns adjacent to each other
        family_of = []
        for name in feature_names:
            match = next((c for c in cat_cols if name.startswith(f"{c}_")), None)
            family_of.append(match if match is not None else name)
        order = np.argsort(family_of, kind="stable")
    else:
        order = np.arange(n_features)

    X_ordered = X[:, order]
    corr = np.corrcoef(X_ordered, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    abs_corr = np.abs(corr)

    iu = np.triu_indices(n_features, k=1)
    off_diag_values = abs_corr[iu]

    # Robust colour-scale ceiling: don't let the unit diagonal set the scale.
    if heatmap_vmax is None:
        p995 = float(np.percentile(off_diag_values, 99.5)) if off_diag_values.size else 0.3
        heatmap_vmax = max(0.3, round(p995 + 1e-9, 3))

    # Mask the diagonal so self-correlation (=1) doesn't blow out the image.
    heatmap = abs_corr.copy()
    np.fill_diagonal(heatmap, np.nan)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    ax1.hist(off_diag_values, bins=50, color="#55A868", edgecolor="black", linewidth=0.3)
    ax1.set_yscale("log")
    ax1.axvline(near_zero_threshold, color="gray", linestyle="--", linewidth=1,
                label=f"near-zero threshold ({near_zero_threshold})")
    ax1.set_xlabel("|Pearson correlation|")
    ax1.set_ylabel("Pairwise count (log scale)")
    ax1.set_title("Distribution of Pairwise |Correlation|")
    ax1.legend()
    ax1.grid(alpha=0.3, which="both")

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#dddddd")  # masked diagonal shown in light grey
    im = ax2.imshow(heatmap, cmap=cmap, vmin=0, vmax=heatmap_vmax, aspect="auto")
    ax2.set_title(f"QUBO Redundancy Structure (|corr|, diagonal masked, "
                  f"clipped at {heatmap_vmax:g})")
    ax2.set_xlabel("Feature index (grouped by family)")
    ax2.set_ylabel("Feature index (grouped by family)")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    near_zero_fraction = float(np.mean(off_diag_values < near_zero_threshold))
    return {
        "n_pairs": int(off_diag_values.size),
        "mean_abs_corr": float(off_diag_values.mean()),
        "median_abs_corr": float(np.median(off_diag_values)),
        "max_abs_corr": float(off_diag_values.max()),
        "p99_abs_corr": float(np.percentile(off_diag_values, 99)),
        "near_zero_threshold": near_zero_threshold,
        "near_zero_fraction": near_zero_fraction,
        "heatmap_vmax": float(heatmap_vmax),
        "path": save_path,
    }


# ---------------------------------------------------------------------------
# 3. PCA scree + scatter (fig:pca)
# ---------------------------------------------------------------------------

def plot_pca_variance(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    n_components: int = 50,
    variance_target: float = 0.90,
    save_path: str = "comparison_results/fig_pca.png",
) -> dict:
    """
    Two-panel figure:
      (a) scree plot: per-component and cumulative explained variance, with
          the variance_target line drawn for reference.
      (b) 2D scatter on PC1/PC2, colored by anonymized class if y is given.

    Returns n_components_for_target: the number of components needed to reach
    `variance_target`, or None if that target is NOT reached within the
    components actually computed. (Naively using np.searchsorted here returns
    n_components+1 when the target is never reached, which silently reports a
    number the data does not support -- avoided explicitly below.)
    """
    X = np.asarray(X)
    n_components = int(min(n_components, X.shape[1], X.shape[0]))
    if n_components < 2:
        raise ValueError("Need at least 2 components for a scree/scatter figure.")

    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)
    var_ratio = pca.explained_variance_ratio_
    cum_var = np.cumsum(var_ratio)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    ax1.bar(range(1, n_components + 1), var_ratio, color="#C44E52", alpha=0.7,
            label="Per-component")
    ax1.plot(range(1, n_components + 1), cum_var, color="#4C72B0", marker="o",
             markersize=3, label="Cumulative")
    ax1.axhline(variance_target, color="gray", linestyle="--", linewidth=1,
                label=f"{variance_target:.0%} threshold")
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Explained variance ratio")
    ax1.set_title("PCA Scree Plot")
    ax1.legend()
    ax1.grid(alpha=0.3)

    if y is not None:
        codes, names = _anonymize_labels(y)
        scatter = ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=codes, cmap="viridis",
                              alpha=0.6, s=20)
        handles, _ = scatter.legend_elements()
        ax2.legend(handles, names, bbox_to_anchor=(1.05, 1), loc="upper left",
                   title="Class")
    else:
        ax2.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.6, s=20, color="#4C72B0")

    ax2.set_xlabel(f"PC1 ({var_ratio[0]:.1%})")
    ax2.set_ylabel(f"PC2 ({var_ratio[1]:.1%})")
    ax2.set_title("PCA Projection")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Honest threshold reporting: None if never reached within computed range.
    if cum_var[-1] >= variance_target:
        n_for_target = int(np.searchsorted(cum_var, variance_target) + 1)
    else:
        n_for_target = None
        warnings.warn(
            f"{variance_target:.0%} variance not reached within "
            f"{n_components} components (max cumulative "
            f"{cum_var[-1]:.1%}); n_components_for_target=None. "
            f"Increase n_components to find the true crossover.",
            RuntimeWarning,
        )

    return {
        "explained_variance_ratio": var_ratio.tolist(),
        "cumulative_variance": cum_var.tolist(),
        "n_components_computed": int(n_components),
        "cumulative_at_last": float(cum_var[-1]),
        "variance_target": float(variance_target),
        "n_components_for_target": n_for_target,
        "path": save_path,
    }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def generate_structural_figures(
    data: Data,
    save_dir: str = "comparison_results",
    use_real_split: bool = False,
    n_pca_components: int = 50,
    class_log_scale: bool = False,
) -> dict:
    """
    Produces all three figures from a Data instance and returns the summary
    numbers to quote in the surrounding LaTeX prose.

    use_real_split=True uses the unbalanced (X_train_real/y_train_real) data,
    which is what you want for fig:class_dist -- the SMOTE split is balanced
    by construction and would make the imbalance figure misleading.
    """
    if use_real_split:
        X, y = data.X_train_real, data.y_train_real
    else:
        X, y = data.X_train, data.y_train

    print(f"Samples: {len(X)}")
    feature_names = data.feature_names
    cat_cols = data.artifacts.get("cat_cols", [])
    if hasattr(cat_cols, "tolist"):
        cat_cols = cat_cols.tolist()

    # Sanity check: the correlation matrix is built from X directly, but the
    # heatmap column ordering uses feature_names. If they disagree, grouping
    # would misalign columns silently -- catch it loudly instead.
    if len(feature_names) != X.shape[1]:
        raise ValueError(
            f"feature_names length ({len(feature_names)}) != X columns "
            f"({X.shape[1]}). Heatmap grouping would be misaligned."
        )

    class_dist = plot_class_distribution(
        y, save_path=os.path.join(save_dir, "fig_class_dist.png"),
        log_scale=class_log_scale,
    )
    qubo_structure = plot_qubo_structure(
        X, feature_names=feature_names, cat_cols=cat_cols,
        save_path=os.path.join(save_dir, "fig_qubo_structure.png"),
    )
    pca_stats = plot_pca_variance(
        X, y=y, n_components=n_pca_components,
        save_path=os.path.join(save_dir, "fig_pca.png"),
    )

    return {
        "class_distribution": class_dist,
        "qubo_structure": qubo_structure,
        "pca": pca_stats,
    }