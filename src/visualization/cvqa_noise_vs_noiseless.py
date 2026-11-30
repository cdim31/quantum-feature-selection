"""
src/visualization/cvqa_noise_vs_noiseless.py

Standalone comparison plot: CVQA-selected features re-scored by RF, RBF-SVM,
and QSVM, noise vs. noiseless, accuracy and macro-F1 side by side with 95% CI
whiskers.

Only the CVQA arm is plotted (GA/SHAP are not noise-dependent, see
outputs/results/noise_analysis.txt section 7).

HOW TO UPDATE WITH NEW SEEDS:
Re-run src/evaluation/summarize.py (or equivalent bootstrap-CI summary) on the
refreshed CSVs and copy the printed mean/CI/n straight into the DATA block
below -- nothing else in this file needs to change.
"""

import os
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import numpy as np

load_dotenv()
PLOTS_DIR = os.environ.get("PLOTS_DIR", "outputs/plots")


# ============================================================================
# DATA -- EDIT THIS BLOCK when you have new sweep results.
# Each entry: mean, ci_lo, ci_hi, n (95% bootstrap CI, matches summarize.py).
# Source (as of writing): outputs/results/noise_analysis.txt +
# outputs/results/noiseless_analysis_v2.txt, section 1 "cvqa" rows.
# ============================================================================

CLASSIFIERS = ["RF", "RBF-SVM", "QSVM"]

ACCURACY = {
    "RF":      {"noiseless": (0.9510, 0.9501, 0.9518, 10), "noise": (0.9507, 0.9501, 0.9514, 5)},
    "RBF-SVM": {"noiseless": (0.9279, 0.9231, 0.9325, 10), "noise": (0.9285, 0.9238, 0.9334, 5)},
    "QSVM":    {"noiseless": (0.8224, 0.7458, 0.8989, 15),  "noise": (0.7751, 0.6803, 0.8698, 15)},
}

F1 = {
    "RF":      {"noiseless": (0.9480, 0.9471, 0.9487, 10), "noise": (0.9478, 0.9471, 0.9488, 5)},
    "RBF-SVM": {"noiseless": (0.9294, 0.9250, 0.9334, 10), "noise": (0.9309, 0.9268, 0.9350, 5)},
    "QSVM":    {"noiseless": (0.8194, 0.7403, 0.8985, 15),  "noise": (0.7697, 0.6711, 0.8683, 15)},
}

COLORS = {"noiseless": "royalblue", "noise": "crimson"}
LABELS = {"noiseless": "Noiseless", "noise": "Noise"}

# ============================================================================


def _plot_panel(ax, data: dict, title: str):
    x = np.arange(len(CLASSIFIERS))
    width = 0.35

    for i, setting in enumerate(["noiseless", "noise"]):
        means = [data[c][setting][0] for c in CLASSIFIERS]
        ci_lo = [data[c][setting][1] for c in CLASSIFIERS]
        ci_hi = [data[c][setting][2] for c in CLASSIFIERS]
        ns    = [data[c][setting][3] for c in CLASSIFIERS]
        yerr = [
            [m - lo for m, lo in zip(means, ci_lo)],
            [hi - m for m, hi in zip(means, ci_hi)],
        ]
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, means, width, yerr=yerr, capsize=5,
                      color=COLORS[setting], edgecolor="k", alpha=0.9,
                      label=LABELS[setting])
        for bar, m, n in zip(bars, means, ns):
            ax.annotate(f"{m:.4f}", #\n(n={n})",
                        (bar.get_x() + bar.get_width() / 2 + 0.1, bar.get_height()+0.005),
                        ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASSIFIERS)
    ax.set_ylim(0.5, 1.0)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)


def plot_cvqa_noise_comparison(filename: str = "11_CVQA_Noise_vs_Noiseless.png"):
    """CVQA-only accuracy/F1 comparison across RF, RBF-SVM, QSVM, noise vs noiseless."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle("CVQA Feature Selection: Noise vs. Noiseless (95% CI)",
                 fontsize=15, fontweight="bold")

    _plot_panel(axes[0], ACCURACY, "Accuracy")
    _plot_panel(axes[1], F1, "Macro F1")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved {path}")


if __name__ == "__main__":
    plot_cvqa_noise_comparison()
