"""
src/visualization/plots.py

Responsible for: generating and saving all plots.
Receives data — never loads it. Never trains anything.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
import pandas as pd
load_dotenv()  # reads .env into os.environ

PLOTS_DIR = os.environ.get("PLOTS_DIR", "outputs/plots")

def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def plot_class_distribution(
    splits: dict[str, np.ndarray],
    filename: str = "0_Class_Distribution.png",
    class_labels: list = None,
):
    """
    Bar chart grid showing class counts for each split (e.g. train/test,
    balanced/real), so class-balance shifts introduced by SMOTE/splitting
    are visible at a glance.

    Parameters
    ----------
    splits       : {"Train (balanced)": y_train, "Test (balanced)": y_test, ...}
    filename     : output filename under PLOTS_DIR
    class_labels : optional display names for the class indices (else raw ints)
    """
    _ensure_dir(PLOTS_DIR)

    all_classes = sorted(set().union(*(np.unique(y).tolist() for y in splits.values())))
    tick_labels = (
        [class_labels[int(c)] for c in all_classes] if class_labels else [str(c) for c in all_classes]
    )
    palette = sns.color_palette("viridis", n_colors=len(all_classes))

    n = len(splits)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)
    fig.suptitle("Class Distribution per Split", fontsize=15, fontweight="bold")

    for ax, (name, y) in zip(axes[0], splits.items()):
        unique, counts = np.unique(y, return_counts=True)
        count_by_class = dict(zip(unique.tolist(), counts.tolist()))
        heights = [count_by_class.get(c, 0) for c in all_classes]

        bars = ax.bar(range(len(all_classes)), heights,
                       color=palette, edgecolor="k")
        ax.set_xticks(range(len(all_classes)))
        ax.set_xticklabels(tick_labels, rotation=0)
        ax.set_title(f"{name}\n(n={len(y)})")
        ax.set_ylabel("Count")
        ax.grid(axis="y", alpha=0.3)
        for bar, h in zip(bars, heights):
            ax.annotate(str(h), (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = f"{PLOTS_DIR}/{filename}"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved {path}")


def plot_benchmark_dashboard(results: list[dict], target_n: int, filename: str = "benchmark.png"):
    """
    Bar chart dashboard comparing accuracy and F1 across methods.

    Parameters
    ----------
    results  : list of dicts, each with keys: label, accuracy, f1
    target_n : number of features selected (used in title)
    filename : output filename under outputs/plots/
    """
    _ensure_dir(PLOTS_DIR)
    labels = [r["label"] for r in results]
    accs   = [r["accuracy"] for r in results]
    f1s    = [r["f1"] for r in results]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(8, 6))
    fig.suptitle(f"Method Comparison (N={target_n})", fontsize=16, fontweight="bold")

    ax1.bar(x - width / 2, accs, width, label="Accuracy", color="#e74c3c", edgecolor="k")
    ax1.bar(x + width / 2, f1s,  width, label="Macro F1", color="#f39c12", edgecolor="k")
    ax1.set_ylim(0, 1.15)
    ax1.set_xticks(x); ax1.set_xticklabels(labels)
    ax1.legend(loc="lower right")
    ax1.set_title("Performance")
    for p in ax1.patches:
        ax1.annotate(f"{p.get_height():.3f}",
                     (p.get_x() + p.get_width() / 2, p.get_height()),
                     ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = f"{PLOTS_DIR}/{filename}"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved {path}")


def plot_cvqa_convergence(
    cost_evolution,
    qubo: np.ndarray,
    nc: int,
    na: int,
    nq: int,
    layers: int,
    c_min: float,
    c_max: float,
    filename: str = "5_CVQA_Convergence.png"
):
    """
    Plots normalized cost evolution across COBYLA experiments.
    Normalization follows the paper: (C - Cmin) / (Cmax - Cmin)

    Parameters
    ----------
    cost_evolution : either a list/array of arrays from cvqa.cost_evolution
                      (single series, plotted in red), or a dict
                      {label: cost_evolution_array} to overlay several series
                      (e.g. {"Noiseless": ..., "Noise": ...}), each drawn with
                      its own color -- mean bolded, ±1 std as a shadow.
    nc, na, nq, layers : circuit metadata for the title
    filename       : output filename under PLOTS_DIR
    """
    import matplotlib as mpl

    _ensure_dir(PLOTS_DIR)

    if isinstance(cost_evolution, dict):
        series = cost_evolution
    else:
        series = {"CVQA": cost_evolution}

    # Minimal-academic styling to match plot_cost_cdf / the energy-landscape
    # figures: serif/STIX fonts, thin black-ink spines, inward ticks.
    mpl.rcParams["font.family"] = "serif"
    mpl.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif", "Times"]
    mpl.rcParams["mathtext.fontset"] = "stix"
    mpl.rcParams["axes.edgecolor"] = "black"
    mpl.rcParams["axes.linewidth"] = 0.8
    mpl.rcParams["xtick.direction"] = "in"
    mpl.rcParams["ytick.direction"] = "in"
    INK = "#000000"

    # Muted, print-friendly qualitative palette (seaborn "deep"-family hues)
    # rather than the saturated tab10 defaults -- reads better in a thesis.
    fixed_colors = {
        "Noiseless": "#1f4e8c",  # muted blue
        "Noise": "#b03a2e",      # muted red
    }
    palette = [
        "#1f4e8c",  # blue
        "#c07a2e",  # orange
        "#6a5a95",  # purple
        "#b03a2e",  # red
        "#3f8a97",  # teal
        "#7a5c46",  # brown
        "#a1608c",  # pink
        "#6f6f6f",  # grey
        "#a3934c",  # olive
    ]
    colors = {}
    palette_i = 0
    for label in series:
        if label in fixed_colors:
            colors[label] = fixed_colors[label]
        else:
            colors[label] = palette[palette_i % len(palette)]
            palette_i += 1

    fig, ax = plt.subplots(figsize=(9, 6), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    maxiter = 0
    band_lo, band_hi = [], []

    for label, evolution in series.items():
        cost_data  = np.array(evolution)  # (n_experiments, maxiter)
        iterations = np.arange(cost_data.shape[1])
        maxiter    = max(maxiter, cost_data.shape[1])

        # Normalize to [0,1] against the exact QUBO min/max (e.g. from Gurobi).
        normalized = (cost_data - c_min) / (c_max - c_min + 1e-12)

        mean_cost = np.mean(normalized, axis=0)
        std_cost  = np.std(normalized, axis=0)

        color = colors[label]
        ax.plot(iterations, mean_cost, color=color, linewidth=1.6, label=label, zorder=3)
        ax.fill_between(
            iterations,
            mean_cost - std_cost,
            mean_cost + std_cost,
            alpha=0.15, color=color, linewidth=0, zorder=2,
        )
        band_lo.append((mean_cost - std_cost).min())
        band_hi.append((mean_cost + std_cost).max())

    ax.set_xlabel("COBYLA Iteration", color=INK, fontsize=11)
    ax.set_ylabel("$(C - C_{min}) / (C_{max} - C_{min})$", color=INK, fontsize=11)
    ax.set_title(
        "CompressedVQA Convergence",
        color=INK, fontsize=13, fontweight="normal", pad=10,
    )
    # Zoom to where the curves actually live -- a fixed (-0.1, 1) axis
    # flattens runs that only span ~0.2-0.6 into an unreadable sliver.
    y_lo, y_hi = min(band_lo), max(band_hi)
    pad = max((y_hi - y_lo) * 0.1, 0.02)
    ax.set_ylim(y_lo - pad, y_hi + pad)
    ax.grid(True, color="0.85", linewidth=0.5, zorder=0)
    ax.tick_params(axis="both", labelsize=9, colors=INK, length=3, width=0.8,
                    top=True, right=True)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.8)
    if len(series) > 1:
        legend = ax.legend(loc="best", frameon=True, fontsize=9, edgecolor=INK,
                            fancybox=False, framealpha=1.0)
        legend.get_frame().set_linewidth(0.6)
        for text in legend.get_texts():
            text.set_color(INK)

    fig.tight_layout()
    path = f"{PLOTS_DIR}/{filename}"
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved {path}")


def plot_sweep_heatmap(
    df: "pd.DataFrame",
    filename: str = "7_Sweep_Heatmap.png"
):
    """
    Heatmap grid showing CVQA accuracy and F1 across layers × na,
    with one column per target_k value.

    Parameters
    ----------
    df       : results DataFrame from run_arch_sweep (a "method" column with
               CVQA/GA rows; only the CVQA rows carry (layers, na))
    filename : output filename under PLOTS_DIR
    """
    _ensure_dir(PLOTS_DIR)

    df = df[df["method"] == "CVQA"]
    target_k_values = sorted(df["target_k"].unique())
    metrics = [("accuracy", "Accuracy"), ("f1", "Macro F1")]

    n_cols = len(target_k_values)
    n_rows = len(metrics)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(5 * n_cols, 4 * n_rows),
        squeeze=False
    )
    fig.suptitle(
        "CompressedVQA Hyperparameter Sweep\n(layers × na per target_k)",
        fontsize=14, fontweight="bold", y=1.02
    )

    for row, (metric, metric_label) in enumerate(metrics):
        for col, k in enumerate(target_k_values):
            ax = axes[row][col]

            # Pivot to layers × na matrix
            subset = df[df["target_k"] == k]
            pivot  = subset.pivot(index="layers", columns="na", values=metric)

            sns.heatmap(
                pivot,
                ax=ax,
                annot=True,
                fmt=".3f",
                cmap="YlOrRd" if metric == "accuracy" else "YlGnBu",
                vmin=0.5, vmax=1.0,
                linewidths=0.5,
                cbar=True,
                annot_kws={"size": 11}
            )

            ax.set_title(f"k={k} | {metric_label}", fontsize=11)
            ax.set_xlabel("na (compression factor)")
            ax.set_ylabel("layers" if col == 0 else "")
            ax.tick_params(axis="both", labelsize=9)

    plt.tight_layout()
    path = f"{PLOTS_DIR}/{filename}"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved {path}")


def plot_lambda_conclusion(
    df: "pd.DataFrame",
    filename: str = "8_Lambda_Conclusion.png",
) -> "pd.DataFrame":
    """
    Collapses a run_arch_lambda_sweep() result (one row per lambda x layers x
    na, plus one GA row per lambda) into a per-lambda conclusion: the best
    CVQA architecture at each lambda (by macro F1), vs. that lambda's GA
    baseline. Prints and returns the concluded best lambda.

    Parameters
    ----------
    df       : results DataFrame from run_arch_lambda_sweep
    filename : output filename under PLOTS_DIR

    Returns
    -------
    summary  : one row per lambda with the winning CVQA (layers, na, accuracy,
               f1) and the GA (accuracy, f1) at that lambda.
    """
    _ensure_dir(PLOTS_DIR)

    lambdas = sorted(df["lambda"].dropna().unique())
    rows = []
    for lam in lambdas:
        cvqa_rows = df[(df["method"] == "CVQA") & (df["lambda"] == lam)]
        best = cvqa_rows.loc[cvqa_rows["f1"].idxmax()]
        ga_rows = df[(df["method"] == "GA") & (df["lambda"] == lam)]
        ga = ga_rows.iloc[0] if len(ga_rows) else None
        rows.append({
            "lambda": lam,
            "cvqa_best_layers": best["layers"], "cvqa_best_na": best["na"],
            "cvqa_best_accuracy": best["accuracy"], "cvqa_best_f1": best["f1"],
            "ga_accuracy": ga["accuracy"] if ga is not None else np.nan,
            "ga_f1": ga["f1"] if ga is not None else np.nan,
        })
    summary = pd.DataFrame(rows)

    best_idx = summary["cvqa_best_f1"].idxmax()
    best_row = summary.loc[best_idx]
    print(
        f"\n[Lambda-Conclusion] Best lambda = {best_row['lambda']} "
        f"(CVQA layers={int(best_row['cvqa_best_layers'])}, "
        f"na={int(best_row['cvqa_best_na'])}, "
        f"F1={best_row['cvqa_best_f1']:.4f}, "
        f"accuracy={best_row['cvqa_best_accuracy']:.4f})"
    )

    x = np.arange(len(lambdas))
    width = 0.32
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Lambda Conclusion: best CVQA architecture vs. GA, per lambda",
        fontsize=15, fontweight="bold",
    )

    cvqa_color, ga_color, best_edge = "#4C72B0", "#DD8452", "#55A868"

    for ax, col_cvqa, col_ga, title, ylabel in (
        (ax1, "cvqa_best_accuracy", "ga_accuracy", "Accuracy", "Accuracy"),
        (ax2, "cvqa_best_f1", "ga_f1", "Macro F1", "Macro F1"),
    ):
        bars_cvqa = ax.bar(x - width / 2, summary[col_cvqa], width,
                            label="CVQA (best arch)", color=cvqa_color, edgecolor="k")
        ax.bar(x + width / 2, summary[col_ga], width,
               label="GA", color=ga_color, edgecolor="k")
        bars_cvqa[best_idx].set_edgecolor(best_edge)
        bars_cvqa[best_idx].set_linewidth(3)
        ax.set_xticks(x)
        ax.set_xticklabels([f"λ={l}" for l in lambdas])
        ax.set_ylim(0, 1.1)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        for p in ax.patches:
            ax.annotate(f"{p.get_height():.3f}",
                        (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    path = f"{PLOTS_DIR}/{filename}"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved {path}")
    return summary


def plot_per_class_f1(results: list[dict], filename: str = "10_Per_Class_F1.png"):
    """
    Grouped bar chart of per-class F1 across methods, so classes that a
    macro-F1 average hides (e.g. low-support ones) are visible individually.

    Parameters
    ----------
    results  : list of dicts, each with keys: label, per_class_labels,
               per_class_f1, per_class_support
    filename : output filename under PLOTS_DIR
    """
    _ensure_dir(PLOTS_DIR)

    all_classes = sorted(set().union(*(set(r["per_class_labels"]) for r in results)))
    x = np.arange(len(all_classes))
    n = len(results)
    width = 0.8 / n

    fig, ax = plt.subplots(figsize=(max(10, len(all_classes) * 1.2), 6))
    palette = sns.color_palette("tab10", n_colors=n)

    for i, r in enumerate(results):
        f1_by_class = dict(zip(r["per_class_labels"], r["per_class_f1"]))
        heights = [f1_by_class.get(c, 0.0) for c in all_classes]
        offset = (i - (n - 1) / 2) * width
        ax.bar(x + offset, heights, width, label=r["label"],
               color=palette[i], edgecolor="k")

    support_by_class = {}
    for r in results:
        for c, s in zip(r["per_class_labels"], r["per_class_support"]):
            support_by_class[c] = max(support_by_class.get(c, 0), s)
    tick_labels = [f"{c}\n(n={support_by_class.get(c, 0)})" for c in all_classes]

    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.set_title("Per-Class F1 by Method (test set)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    path = f"{PLOTS_DIR}/{filename}"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved {path}")


def plot_seed_variance_dashboard(summary: dict, n_seeds: int, filename: str):
    """
    Bar chart of CVQA vs SHAP vs SA accuracy/F1 with ±1 std error bars and a
    95% CI whisker overlaid, so the comparison reflects the distribution
    across seeds rather than a single best-case draw.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    metrics_pairs = [("Accuracy", "cvqa_accuracy", "shap_accuracy", "sa_accuracy"),
                      ("Macro F1", "cvqa_f1", "shap_f1", "sa_f1")]
    colors = ["#d62728", "#ff7f0e", "#1f77b4"]

    for ax, (title, cvqa_key, shap_key, sa_key) in zip(axes, metrics_pairs):
        keys = [cvqa_key, shap_key, sa_key]
        labels = ["CompressedVQA", "SHAP", "SA (QUBO)"]
        means = [summary[k]["mean"] for k in keys]
        stds  = [summary[k]["std"]  for k in keys]
        ci_errs = [
            [m - summary[k]["ci_lo"] for m, k in zip(means, keys)],
            [summary[k]["ci_hi"] - m for m, k in zip(means, keys)],
        ]

        x = np.arange(len(labels))
        ax.bar(x, means, yerr=stds, capsize=6, color=colors,
               alpha=0.85, label="±1 std")
        ax.errorbar(x, means, yerr=ci_errs, fmt='none', ecolor='black',
                    elinewidth=1.5, capsize=10, label="95% CI")

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(f"{title} across {n_seeds} seeds")
        ax.set_ylim(0, 1.05)
        ax.grid(axis='y', alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/{filename}", dpi=150)
    plt.close(fig)
    print(f"[Plot] Saved seed-variance dashboard to {PLOTS_DIR}/{filename}")

# (If not already at the top of your file, add `import pandas as pd` to your top imports)

def plot_energy_performance_landscape(candidate_data: list, filename="9_Energy_Performance_Scatter.png"):
    """
    Plots the QUBO Energy (Surrogate) vs. Random Forest F1 Score (Actual) 
    to demonstrate implicit regularization and surrogate breakdown.
    
    Args:
        candidate_data (list of dicts): Expected format:
            [
                {'solver': 'CVQA', 'energy': -6.86, 'f1': 0.9130},
                {'solver': 'CVQA', 'energy': -6.59, 'f1': 0.9149},
                {'solver': 'SA', 'energy': -11.22, 'f1': 0.9153}, 
                {'solver': 'SA', 'energy': -10.09, 'f1': 0.9166},
                ...
            ]
        filename (str): Name of the output file.
    """
    import pandas as pd  # Local import to match your pattern in other functions, or move to top
    
    if not candidate_data:
        print("[Warning] No candidate data provided for the Energy-Performance plot.")
        return

    df = pd.DataFrame(candidate_data)
    
    plt.figure(figsize=(10, 6))
    
    # Set style for a clean, academic look
    sns.set_theme(style="whitegrid")
    
    df = pd.DataFrame(candidate_data)
    if "selected" not in df.columns:
        df["selected"] = False

    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    palette = {'CVQA': '#d62728', 'GA': '#ff7f0e', 'SHAP': '#1f77b4'}

    # Unselected candidates: faded, no edge
    sns.scatterplot(
        data=df[~df["selected"]], x='energy', y='f1',
        hue='solver', style='solver', s=110,
        palette=palette, alpha=0.25, edgecolor="none", legend=False,
    )

    # Selected candidates: full opacity, black edge
    sns.scatterplot(
        data=df[df["selected"]], x='energy', y='f1',
        hue='solver', style='solver', s=220,
        palette=palette, alpha=1.0, edgecolor="black", linewidth=1.5,
    )
    
    plt.title("Energy-Performance Landscape: QUBO Surrogate vs. Actual Model (F1)", fontsize=14, pad=15)
    plt.xlabel("QUBO Energy (Surrogate Target)", fontsize=12, weight='bold')
    plt.ylabel("Random Forest Macro F1 Score", fontsize=12, weight='bold')
    
    plt.legend(title="Selection Method", title_fontsize='11', fontsize='10', loc='best')
    
    plt.tight_layout()
    
    # Fix: Use the established PLOTS_DIR from the environment
    _ensure_dir(PLOTS_DIR)
    filepath = os.path.join(PLOTS_DIR, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[Plot] Saved Energy-Performance Landscape to {filepath}")


def plot_shot_sweep(df: "pd.DataFrame", filename: str = "12_Shot_Noise_Sweep.png"):
    """
    QSVM Macro-F1 vs. shot-noise kernel resampling, one line per arm, with a
    dashed horizontal reference at each arm's exact-kernel value. Log x-axis.

    Expects a long-format df with columns: seed, arm, shots ('exact' or an
    int), f1, accuracy. Companion to run_shot_sweep() in runner.py.
    """
    _ensure_dir(PLOTS_DIR)
    colors = {"CVQA": "#2ca02c", "GA": "#1f77b4", "SHAP": "#ff7f0e"}

    finite = df[df["shots"] != "exact"].copy()
    finite["shots"] = finite["shots"].astype(int)
    exact = df[df["shots"] == "exact"]

    fig, ax = plt.subplots(figsize=(9, 6))
    for arm, color in colors.items():
        sub = finite[finite["arm"] == arm]
        if sub.empty:
            continue
        agg = sub.groupby("shots")["f1"].agg(["mean", "std"]).reset_index()
        ax.errorbar(agg["shots"], agg["mean"], yerr=agg["std"].fillna(0.0),
                    marker="o", markersize=7, linewidth=2, capsize=4,
                    color=color, label=arm)

        exact_vals = exact[exact["arm"] == arm]["f1"]
        if not exact_vals.empty:
            ax.axhline(exact_vals.mean(), color=color, linestyle="--",
                       alpha=0.6, linewidth=1.5,
                       label=f"{arm} (exact kernel)")

    ax.set_xscale("log")
    ax.set_xlabel("Shots per kernel entry", fontsize=12)
    ax.set_ylabel("Macro-F1 (test)", fontsize=12)
    ax.set_title("QSVM Macro-F1 vs. Shot-Noise Kernel Resampling",
                fontsize=14, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, ncol=2, loc="best")
    fig.tight_layout()

    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved {path}")


def plot_cost_cdf(
    qubo: np.ndarray,
    arm_costs: dict[str, np.ndarray],
    n_random: int = 10_000,
    seed: int | None = None,
    k: int | None = None,
    gurobi_cost: float | None = None,
    filename: str = "11_Cost_CDF.png",
):
    """
    Empirical CDF of QUBO cost C_x = x^T Q x for each arm's sampled/selected
    bitstrings, against a random baseline. Left/low-cost = better (QUBO cost
    is minimized).

    Publication-style rendering (serif/STIX fonts, thin inward ticks, one
    marker shape per arm) to match energy_landscape_rbf.plot().

    Parameters
    ----------
    qubo        : the (nc, nc) QUBO matrix.
    arm_costs   : dict {arm_name: 1D array of costs already evaluated for
                  that arm}, e.g. {"CVQA": ..., "GA": ..., "SHAP": ...}.
    n_random    : number of random bitstrings to sample for the baseline.
    seed        : optional RNG seed for the random baseline.
    k           : if given, the random baseline samples bitstrings with
                  exactly k of nc bits set, matching the cardinality
                  constraint the arms/Gurobi operate under. Omitting this
                  falls back to an unconstrained Bernoulli(0.5) baseline,
                  which averages ~nc/2 selected features and is NOT a fair
                  comparison against a cardinality-constrained solver --
                  pass k whenever the arms select a fixed number of
                  features (as CVQA/GA/SHAP/Gurobi do here).
    gurobi_cost : optional exact (cardinality-constrained) QUBO minimum,
                  drawn as a single black star reference point.
    filename    : output filename under PLOTS_DIR.
    """
    import matplotlib as mpl

    _ensure_dir(PLOTS_DIR)
    nc = qubo.shape[0]

    STYLE = {
        "CVQA": {"color": "#1f5f9e", "marker": "o"},
        "GA":   {"color": "#a8442f", "marker": "X"},
        "SHAP": {"color": "#8c8c8c", "marker": "^"},
    }
    INK = "#000000"

    mpl.rcParams["font.family"] = "serif"
    mpl.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif", "Times"]
    mpl.rcParams["mathtext.fontset"] = "stix"
    mpl.rcParams["axes.linewidth"] = 0.8
    mpl.rcParams["xtick.direction"] = "in"
    mpl.rcParams["ytick.direction"] = "in"

    rng = np.random.default_rng(seed)
    if k is None:
        random_bits = rng.integers(0, 2, size=(n_random, nc))
    else:
        random_bits = np.zeros((n_random, nc), dtype=np.int8)
        for i in range(n_random):
            idx = rng.choice(nc, size=k, replace=False)
            random_bits[i, idx] = 1
    random_costs = np.sum((random_bits @ qubo) * random_bits, axis=1)

    fig, ax = plt.subplots(figsize=(6.5, 4.6), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(True, color="0.85", linewidth=0.5, zorder=0)

    sorted_random = np.sort(random_costs)
    frac_random = np.arange(1, len(sorted_random) + 1) / len(sorted_random)
    random_label = f"{n_random} Random Solutions" + (f" (k={k})" if k else "")
    ax.step(sorted_random, frac_random, where="post", color=INK,
            linestyle=(0, (1, 1)), linewidth=1.3, zorder=1,
            label=random_label)

    # Draw order controls what sits on top when arms land on nearly-identical
    # costs (e.g. SHAP and GA here) -- put SHAP last/highest so its marker
    # isn't hidden behind an overlapping GA marker.
    draw_priority = {"CVQA": 0, "GA": 1, "SHAP": 2}
    for arm in sorted(arm_costs, key=lambda a: draw_priority.get(a, 0)):
        costs = np.asarray(arm_costs[arm])
        if costs.size == 0:
            continue
        style = STYLE.get(arm, {"color": "gray", "marker": "s"})
        top_zorder = 3 + draw_priority.get(arm, 0)
        # One point per unique cost value, not per sample -- tied samples
        # (e.g. SHAP repeating the same deterministic subset every seed)
        # must collapse to a single CDF jump, not stack several markers
        # at the same x.
        unique_costs, counts = np.unique(costs, return_counts=True)
        frac = np.cumsum(counts) / len(costs)
        if len(unique_costs) > 1:
            ax.step(unique_costs, frac, where="post", color=style["color"],
                    linewidth=1.2, alpha=0.8, zorder=top_zorder - 1)
        ax.scatter(unique_costs, frac, s=55, c=style["color"],
                   marker=style["marker"], edgecolor=INK, linewidth=0.7,
                   zorder=top_zorder, label=arm)

    if gurobi_cost is not None:
        # A single (the best-possible) solution -- same convention as every
        # other arm's own CDF: 100% of its one sample is <= itself, so y=1.
        ax.scatter([gurobi_cost], [1.0], s=180, c="black", marker="*",
                   edgecolor=INK, linewidth=0.7, zorder=4, label="Gurobi (exact)")

    ax.set_xlabel("QUBO Cost $C_x = x^T Q x$", color=INK, fontsize=10)
    ax.set_ylabel(r"Fraction of Samples with Cost $\leq C_x$",
                  color=INK, fontsize=10)
    ax.set_title(f"Cumulative Cost Distribution ($n_c = {nc}$)",
                 color=INK, fontsize=11, fontweight="normal", pad=8)
    ax.tick_params(axis="both", labelsize=8.5, colors=INK, length=3, width=0.8,
                   top=True, right=True)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.8)

    legend = ax.legend(loc="best", frameon=True, fontsize=8.5, edgecolor=INK,
                       fancybox=False, framealpha=1.0)
    legend.get_frame().set_linewidth(0.6)
    for text in legend.get_texts():
        text.set_color(INK)

    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {path}")


def plot_mobius_spectrum(mass_signal: np.ndarray, mass_null: np.ndarray | None,
                         n: int, filename: str = "13_Mobius_Spectrum.png"):
    """
    Two-panel figure for the Mobius (Walsh-Hadamard) spectrum experiment:
      left  -- L1 coefficient mass by subset degree, signal vs. null overlaid
      right -- cumulative truncation residual (mass[d+1:].sum()/total) vs. d,
               with degree-2/3 truncation points marked.

    Companion to run_mobius() in runner.py; mass arrays come from
    helpers/mobius.py's mass_by_degree().
    """
    _ensure_dir(PLOTS_DIR)
    degrees = np.arange(n + 1)
    has_null = mass_null is not None and len(mass_null) == len(mass_signal)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    width = 0.38 if has_null else 0.6
    off = width / 2 if has_null else 0.0
    ax.bar(degrees - off, mass_signal, width, label="Signal", color="#2ca02c")
    if has_null:
        ax.bar(degrees + off, mass_null, width, label="Null (noise floor)",
              color="#7f7f7f")
    ax.set_xlabel("Subset degree |S|", fontsize=12)
    ax.set_ylabel("L1 coefficient mass", fontsize=12)
    ax.set_title("Mobius Coefficient Mass by Degree", fontsize=13, fontweight="bold")
    ax.set_xticks(degrees)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    ax2 = axes[1]
    total = mass_signal.sum()
    cum_residual = np.array([mass_signal[d + 1:].sum() / total for d in degrees])
    ax2.plot(degrees, cum_residual, marker="o", color="#1f77b4",
             linewidth=2, label="Signal residual")
    if has_null:
        total_n = mass_null.sum()
        if total_n > 0:
            cum_residual_null = np.array(
                [mass_null[d + 1:].sum() / total_n for d in degrees])
            ax2.plot(degrees, cum_residual_null, marker="s", linestyle="--",
                     color="#7f7f7f", linewidth=1.5, label="Null residual")
    for d, ls in ((2, ":"), (3, "-.")):
        if d <= n:
            ax2.axvline(d, color="k", linestyle=ls, alpha=0.4)
    ax2.set_xlabel("Truncation degree d", fontsize=12)
    ax2.set_ylabel("Residual mass fraction (degree > d)", fontsize=12)
    ax2.set_title("Cumulative Truncation Residual", fontsize=13, fontweight="bold")
    ax2.set_xticks(degrees)
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.suptitle("Mobius (Walsh-Hadamard) Spectrum of Macro-F1", fontsize=15, fontweight="bold")
    fig.tight_layout()

    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved {path}")
