"""
src/visualization/subset_feature_diagnostics.py

Standalone diagnostics for the three feature-selection arms (CVQA / GA / SHAP)
on the noiseless sweep. Everything here is derived from CSVs already on disk --
no re-running of selection or classifiers.

Inputs (outputs/results/):
  - sweep_results_multiseed_noiseless.csv     -- per-seed selected feature lists
  - subset_diagnostics_qsvm_noiseless.csv     -- per-seed relevance/redundancy
                                                  (mirrors _report_term_scales)

Produces (outputs/plots/):
  - subset_feature_frequency.png    -- heatmap: how often each feature is picked, per arm
  - subset_venn.png                 -- intersection sizes of each arm's consensus set (UpSet-style)
  - subset_relevance_redundancy.png -- Phi_S / rho_S / red-max, mean +/- std
  - subset_diagnostics_table.csv    -- the numbers behind the bars above

NOTE ON CONFUSION MATRICES: not produced here. The noiseless sweep only
persists scalar accuracy/F1 per arm/classifier (sweep_results_multiseed*.csv);
no y_true/y_pred or fitted classifier is cached anywhere on disk, so a
confusion matrix would require re-fitting on the selected features, which
this script deliberately avoids. Re-run evaluate_feature_set[_svm] in
src/evaluation/metrics.py on a chosen seed's feature list if you need one.
"""

import ast
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from matplotlib.colors import LinearSegmentedColormap

load_dotenv()
PLOTS_DIR = os.environ.get("PLOTS_DIR", "outputs/plots")
RESULTS_DIR = os.environ.get("RESULTS_DIR", "outputs/results")

METHODS = ["cvqa", "ga", "shap"]
METHOD_LABELS = {"cvqa": "CVQA", "ga": "GA", "shap": "SHAP"}
# dataviz reference palette, categorical slots 1/2/3 (blue/orange/aqua) --
# validated CVD-safe order, kept fixed per method everywhere in this file.
METHOD_COLORS = {"cvqa": "#2a78d6", "ga": "#eb6834", "shap": "#1baf7a"}

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"

# reference-palette sequential ramp (single hue, blue, light -> dark), used for
# the frequency heatmap; step 100 (near-surface) to step 700 (near-ink).
SEQ_BLUE_STEPS = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
    "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
]
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE_STEPS)


def _parse_features(cell):
    return [f.strip() for f in ast.literal_eval(cell.strip())]


def load_feature_sets(path):
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    per_seed = {m: [] for m in METHODS}
    for _, row in df.iterrows():
        for m in METHODS:
            per_seed[m].append(_parse_features(row[f"{m}_features"]))
    return per_seed


def feature_frequency(per_seed):
    """method -> Series indexed by feature, value = fraction of seeds selected."""
    n_seeds = len(per_seed[METHODS[0]])
    freqs = {}
    for m in METHODS:
        counts = pd.Series(
            [f for seed_feats in per_seed[m] for f in seed_feats]
        ).value_counts()
        freqs[m] = counts / n_seeds
    return freqs


def consensus_set(freq_series, k):
    """Top-k features by selection frequency (ties broken by name for determinism)."""
    ranked = freq_series.sort_values(ascending=False)
    ranked = ranked.sort_index().sort_values(ascending=False, kind="stable")
    return set(ranked.index[:k])


def _text_color_for(value):
    """White text on dark/saturated heatmap cells, ink text on light ones."""
    return "#ffffff" if value >= 0.55 else INK_PRIMARY


# ---------------------------------------------------------------------------
# Plot 1: feature selection frequency -- heatmap (feature x arm grid of a
# single magnitude), not grouped bars: with 20+ features, three abutting bars
# per row collapse into a solid block once most values sit near 1.0 and the
# useful signal -- which features are contested -- gets lost. A sequential
# heatmap with the percentage annotated in each cell keeps every value legible
# and doubles as its own table view.
# ---------------------------------------------------------------------------
def plot_feature_frequency(freqs, target_k, save_path):
    all_feats = sorted(
        set().union(*[set(f.index) for f in freqs.values()]),
        key=lambda f: -sum(freqs[m].get(f, 0.0) for m in METHODS),
    )
    all_feats = [f for f in all_feats if any(freqs[m].get(f, 0.0) > 0 for m in METHODS)]
    n = len(all_feats)

    matrix = np.array([[freqs[m].get(f, 0.0) for m in METHODS] for f in all_feats])

    fig_h = max(4.2, 0.34 * n + 1.4)
    fig, ax = plt.subplots(figsize=(5.6, fig_h))

    im = ax.imshow(matrix, aspect="auto", cmap=SEQ_BLUE, vmin=0.0, vmax=1.0)

    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS], fontsize=10.5,
                        color=INK_PRIMARY, fontweight="bold")
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")

    ax.set_yticks(range(n))
    ax.set_yticklabels(all_feats, fontsize=8.3, color=INK_PRIMARY)

    # 2px surface-color gap between cells, in lieu of a border stroke
    ax.set_xticks(np.arange(-0.5, len(METHODS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2.5)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(n):
        for j in range(len(METHODS)):
            val = matrix[i, j]
            label = f"{val * 100:.0f}" if val > 0 else "–"
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=7.6, color=_text_color_for(val))

    cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.06)
    cbar.set_label("Selection frequency across seeds (%)", color=INK_SECONDARY, fontsize=9)
    cbar.ax.tick_params(labelsize=8, colors=INK_SECONDARY)
    cbar.outline.set_visible(False)

    ax.set_title(
        f"Feature selection frequency per arm (target k={target_k})",
        color=INK_PRIMARY, fontsize=12.5, pad=14,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[diagnostics] saved {save_path}")


# ---------------------------------------------------------------------------
# Plot 2: consensus-set intersections -- a standard 3-circle Venn diagram.
# NOTE: circle sizes are fixed, not proportional to set size (with these sets
# GA and CVQA are each ~entirely nested inside SHAP's consensus set, which a
# fixed 3-circle layout can't render area-accurately) -- read the stamped
# counts, not the areas.
# ---------------------------------------------------------------------------
# Same trio used by plot_cost_cdf / energy_landscape_styled -- keeps every
# CVQA/GA/SHAP figure in the thesis on one consistent color convention.
MUTED_METHOD_COLORS = {
    "cvqa": "#1f5f9e",  # blue
    "ga": "#a8442f",    # dark red/terracotta
    "shap": "#6e6e6e",  # dark gray
}


def plot_venn(sets, save_path):
    import matplotlib as mpl

    a, b, c = sets["cvqa"], sets["ga"], sets["shap"]

    overlap = {
        "only_cvqa": sorted(a - b - c),
        "only_ga": sorted(b - a - c),
        "only_shap": sorted(c - a - b),
        "cvqa_ga": sorted((a & b) - c),
        "cvqa_shap": sorted((a & c) - b),
        "ga_shap": sorted((b & c) - a),
        "all_three": sorted(a & b & c),
    }

    # Minimal-academic styling to match plot_cost_cdf / the energy-landscape
    # figures: serif/STIX fonts, thin black-ink spines.
    mpl.rcParams["font.family"] = "serif"
    mpl.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif", "Times"]
    mpl.rcParams["mathtext.fontset"] = "stix"
    INK = "#000000"

    fig, ax = plt.subplots(figsize=(6.4, 6.0), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    radius = 1.7
    centers = {
        "cvqa": (-0.85, 0.5),
        "ga": (0.85, 0.5),
        "shap": (0.0, -0.9),
    }
    for m, (cx, cy) in centers.items():
        circle = plt.Circle(
            (cx, cy), radius, facecolor=MUTED_METHOD_COLORS[m], alpha=0.45,
            edgecolor=MUTED_METHOD_COLORS[m], linewidth=1.6, zorder=2,
        )
        ax.add_patch(circle)

    label_pos = {
        "only_cvqa": (-1.65, 1.15),
        "only_ga": (1.65, 1.15),
        "only_shap": (0.0, -2.15),
        "cvqa_ga": (0.0, 0.95),
        "cvqa_shap": (-0.95, -0.55),
        "ga_shap": (0.95, -0.55),
        "all_three": (0.0, -0.15),
    }
    for k, pos in label_pos.items():
        n = len(overlap[k])
        ax.text(*pos, str(n), ha="center", va="center",
                fontsize=13.5, fontweight="bold", color=INK, zorder=3)

    name_pos = {
        "cvqa": (-0.85, 2.35),
        "ga": (0.85, 2.35),
        "shap": (0.0, -2.85),
    }
    for m, pos in name_pos.items():
        ax.text(*pos, METHOD_LABELS[m], ha="center", va="center",
                fontsize=12.5, fontweight="bold", color=INK, zorder=3)

    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(-3.3, 3.0)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.tight_layout()
    fig.savefig(save_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[diagnostics] saved {save_path}")
    return overlap



# ---------------------------------------------------------------------------
# Plot 2b: the same three-circle Venn, but representative of ALL seeds.
#
# plot_venn above draws ONE Venn of the consensus sets (each arm's top-k by
# selection frequency). That hard threshold hides the seed-to-seed variance:
# a feature picked 3/10 times and one picked 10/10 both count as "in".
#
# Here the seven regions are recomputed per seed on that seed's actual
# selected sets, and each region is stamped with mean +/- std over seeds.
# The regions of a Venn partition the union,
# so the seven means sum to the mean union size and the figure stays readable
# as a Venn -- the spread is what carries the new information.
# ---------------------------------------------------------------------------
REGION_KEYS = ["only_cvqa", "only_ga", "only_shap",
               "cvqa_ga", "cvqa_shap", "ga_shap", "all_three"]


def per_seed_regions(per_seed):
    """DataFrame: one row per seed, one column per Venn region (sizes)."""
    rows = []
    n_seeds = len(per_seed[METHODS[0]])
    for i in range(n_seeds):
        a, b, c = (set(per_seed[m][i]) for m in METHODS)
        rows.append({
            "seed": i,
            "only_cvqa": len(a - b - c),
            "only_ga": len(b - a - c),
            "only_shap": len(c - a - b),
            "cvqa_ga": len((a & b) - c),
            "cvqa_shap": len((a & c) - b),
            "ga_shap": len((b & c) - a),
            "all_three": len(a & b & c),
            "union": len(a | b | c),
        })
    return pd.DataFrame(rows)


def plot_venn_multiseed(per_seed, save_path, freqs=None):
    """Venn whose region labels are mean ± std over seeds, not a single set."""
    import matplotlib as mpl

    regions = per_seed_regions(per_seed)
    n_seeds = len(regions)

    mpl.rcParams["font.family"] = "serif"
    mpl.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif", "Times"]
    mpl.rcParams["mathtext.fontset"] = "stix"
    INK = "#000000"

    fig, ax = plt.subplots(figsize=(6.8, 6.6), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    radius = 1.7
    centers = {"cvqa": (-0.85, 0.5), "ga": (0.85, 0.5), "shap": (0.0, -0.9)}
    for m, (cx, cy) in centers.items():
        ax.add_patch(plt.Circle(
            (cx, cy), radius, facecolor=MUTED_METHOD_COLORS[m], alpha=0.45,
            edgecolor=MUTED_METHOD_COLORS[m], linewidth=1.6, zorder=2,
        ))

    label_pos = {
        "only_cvqa": (-1.72, 1.15),
        "only_ga": (1.72, 1.15),
        "only_shap": (0.0, -2.10),
        "cvqa_ga": (0.0, 1.30),
        "cvqa_shap": (-1.05, -0.70),
        "ga_shap": (1.05, -0.70),
        "all_three": (0.0, -0.10),
    }
    for key, pos in label_pos.items():
        col = regions[key]
        ax.text(*pos, f"{col.mean():.1f} ± {col.std():.1f}",
                ha="center", va="center", fontsize=12.5, fontweight="bold",
                color=INK, zorder=3)

    for m, pos in {"cvqa": (-0.85, 2.35), "ga": (0.85, 2.35),
                   "shap": (0.0, -2.90)}.items():
        ax.text(*pos, METHOD_LABELS[m], ha="center", va="center",
                fontsize=12.5, fontweight="bold", color=INK, zorder=3)

    ax.set_title(
        f"Selected-feature overlap per arm, mean ± std over {n_seeds} seeds",
        fontsize=11.5, color=INK, pad=10,
    )
    ax.set_xlim(-3.1, 3.1)
    ax.set_ylim(-3.5, 3.1)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.tight_layout()
    fig.savefig(save_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[diagnostics] saved {save_path}")
    return regions


# ---------------------------------------------------------------------------
# Plot 3: relevance / redundancy diagnostics (mirrors _report_term_scales)
# ---------------------------------------------------------------------------
def relevance_redundancy_table(diag_path):
    df = pd.read_csv(diag_path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]

    rows = []
    for m in METHODS:
        rel = df[f"{m}_mi_relevance_mean"]
        red_mean = df[f"{m}_redundancy_mean"]
        red_max = df[f"{m}_redundancy_max"]
        k = df[f"{m}_k"]
        rows.append({
            "method": METHOD_LABELS[m],
            "k_mean": k.mean(),
            "relevance_mean": rel.mean(), "relevance_std": rel.std(),
            "redundancy_mean": red_mean.mean(), "redundancy_std": red_mean.std(),
            "redundancy_max_mean": red_max.mean(), "redundancy_max_std": red_max.std(),
            "red_over_rel": red_mean.mean() / rel.mean() if rel.mean() else float("nan"),
            "n_seeds": len(df),
        })
    return pd.DataFrame(rows)


def plot_relevance_redundancy(table, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.4), sharey=False)
    specs = [
        ("relevance_mean", "relevance_std", r"Relevance $\Phi_S$ (mean MI)"),
        ("redundancy_mean", "redundancy_std", r"Redundancy $\rho_S$ (mean pairwise)"),
        ("redundancy_max_mean", "redundancy_max_std", r"Redundancy (max pairwise)"),
    ]
    x = np.arange(len(METHODS))
    for ax, (col, errcol, title) in zip(axes, specs):
        vals = [table.loc[table["method"] == METHOD_LABELS[m], col].iloc[0] for m in METHODS]
        errs = [table.loc[table["method"] == METHOD_LABELS[m], errcol].iloc[0] for m in METHODS]
        bars = ax.bar(x, vals, yerr=errs, capsize=4,
                       color=[METHOD_COLORS[m] for m in METHODS], width=0.55,
                       error_kw={"ecolor": INK_SECONDARY, "linewidth": 1.2}, zorder=2)
        headroom = max(v + e for v, e in zip(vals, errs)) * 0.14
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + headroom * 0.35,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8.8, color=INK_PRIMARY)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS], color=INK_PRIMARY, fontsize=10)
        ax.set_ylim(0, max(v + e for v, e in zip(vals, errs)) + headroom * 1.6)
        ax.set_title(title, color=INK_PRIMARY, fontsize=10.8, pad=8)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=INK_SECONDARY)

    fig.suptitle(
        "Subset diagnostics per arm, mean ± std over seeds "
        "(cf. runner._report_term_scales)",
        color=INK_PRIMARY, fontsize=12.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[diagnostics] saved {save_path}")


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)

    sweep_path = os.path.join(RESULTS_DIR, "sweep_results_multiseed_noiseless.csv")
    diag_path = os.path.join(RESULTS_DIR, "subset_diagnostics_qsvm_noiseless.csv")

    sweep_df = pd.read_csv(sweep_path, skipinitialspace=True)
    sweep_df.columns = [c.strip() for c in sweep_df.columns]
    target_k = int(sweep_df["target_k"].iloc[0])

    per_seed = load_feature_sets(sweep_path)
    freqs = feature_frequency(per_seed)

    plot_feature_frequency(
        freqs, target_k, os.path.join(PLOTS_DIR, "subset_feature_frequency.png")
    )

    consensus = {m: consensus_set(freqs[m], target_k) for m in METHODS}
    overlap = plot_venn(consensus, os.path.join(PLOTS_DIR, "subset_venn.png"))
    print("[diagnostics] consensus set overlap:")
    for k, v in overlap.items():
        print(f"  {k:12s} ({len(v):2d}): {v}")

    regions = plot_venn_multiseed(
        per_seed, os.path.join(PLOTS_DIR, "subset_venn_multiseed.png")
    )
    regions_path = os.path.join(RESULTS_DIR, "subset_venn_regions_per_seed.csv")
    regions.to_csv(regions_path, index=False)
    print("\n[diagnostics] per-seed Venn region sizes:")
    print(regions.to_string(index=False))
    print(regions[REGION_KEYS + ["union"]].agg(["mean", "std", "min", "max"]).round(2).to_string())
    print(f"[diagnostics] saved {regions_path}")

    table = relevance_redundancy_table(diag_path)
    print("\n[diagnostics] relevance/redundancy summary:")
    print(table.to_string(index=False))
    table_path = os.path.join(RESULTS_DIR, "subset_diagnostics_table.csv")
    table.to_csv(table_path, index=False)
    print(f"[diagnostics] saved {table_path}")

    plot_relevance_redundancy(
        table, os.path.join(PLOTS_DIR, "subset_relevance_redundancy.png")
    )


if __name__ == "__main__":
    main()
