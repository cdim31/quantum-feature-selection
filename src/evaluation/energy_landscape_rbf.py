"""
src/evaluation/energy_landscape_rbf.py

Responsible for:
Re-running CVQA and GA optimization once (single seed) to get the QUBO
energy of the subset each solver actually chose, computing SHAP's and
Gurobi's (exact global minimum, cardinality-constrained) energy on the
same QUBO, then evaluating all four subsets with an RBF-SVM to place them
on an energy-vs-F1 scatter -- the RBF analogue of
9_Energy_Performance_Scatter.png (which uses the lightweight RF validator
instead).

Usage:
    python -m src.evaluation.energy_landscape_rbf [--seed 2] [--gurobi-secs 90]
"""

import argparse
import json
import time

import numpy as np
import yaml

from src.data.loader import load_data
from src.features.qubo import qubo_energy
from src.models.gurobi_runner import run_gurobi
from src.evaluation.metrics import evaluate_feature_set_svm
from src.pipeline.runner import _shap_stage, _qubo_stage, _solver_stage, _resolve_indices

RESULTS_JSON = "outputs/results/energy_landscape_rbf_seed{seed}.json"
PLOT_PATH = "outputs/plots/12_Energy_Performance_Scatter_RBF_seed{seed}.png"


def run(seed: int, gurobi_secs: int, config_path: str = "config/params.yaml") -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg["seed"] = seed
    np.random.seed(seed)

    target_k = cfg["sweep"]["target_k"]
    target_k = target_k[0] if isinstance(target_k, list) else target_k

    timings = {}
    t0 = time.time()
    print("[EnergyLandscape] Loading data...")
    model = load_data()
    timings["load_data"] = time.time() - t0

    t0 = time.time()
    print("[EnergyLandscape] SHAP stage...")
    shap_out = _shap_stage(model, target_k)
    timings["shap_stage"] = time.time() - t0

    t0 = time.time()
    print("[EnergyLandscape] Building QUBO...")
    qubo = _qubo_stage(model, cfg, shap_out, target_k)
    timings["qubo_build"] = time.time() - t0

    t0 = time.time()
    print("[EnergyLandscape] Running CVQA + GA optimization...")
    solvers = _solver_stage(model, cfg, qubo, shap_out, target_k, arms=("CVQA", "GA", "SHAP"))
    timings["solver_stage"] = time.time() - t0

    name_to_i = {n: i for i, n in enumerate(qubo["names"])}

    def energy_of(names: list[str]) -> float:
        idx = [name_to_i[n] for n in names if n in name_to_i]
        return qubo_energy(idx, qubo["Q"])

    energies = {arm: energy_of(feats) for arm, feats in solvers["features"].items()}

    t0 = time.time()
    print(f"[EnergyLandscape] Running Gurobi (cardinality k={target_k}, {gurobi_secs}s/bound)...")
    c_min, c_max, best_bits = run_gurobi(qubo["Q"], cost_evolution=[], secs=gurobi_secs, k=target_k)
    timings["gurobi"] = time.time() - t0
    gurobi_names = [qubo["names"][i] for i, b in enumerate(best_bits) if b == 1]
    energies["Gurobi"] = float(c_min)

    feature_sets = dict(solvers["features"])
    feature_sets["Gurobi"] = gurobi_names
    idx_by_arm = _resolve_indices(model, feature_sets)

    n_qsvm = cfg["svm"]["n_qsvm_train"]
    f1_scores, acc_scores = {}, {}
    for arm, idx in idx_by_arm.items():
        t0 = time.time()
        print(f"[EnergyLandscape] RBF-SVM eval for '{arm}' ({len(idx)} features)...")
        m = evaluate_feature_set_svm(
            model.X_train, model.y_train, model.X_test_real, model.y_test_real,
            idx, model, label=arm, mode="rbf", n_qsvm_train=n_qsvm,
        )
        timings[f"rbf_eval_{arm}"] = time.time() - t0
        f1_scores[arm] = m["f1"]
        acc_scores[arm] = m["accuracy"]

    result = {
        "seed": seed,
        "target_k": target_k,
        "energy": energies,
        "rbf_f1": f1_scores,
        "rbf_accuracy": acc_scores,
        "features": feature_sets,
        "timings": timings,
    }

    out_path = RESULTS_JSON.format(seed=seed)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=list)
    print(f"[EnergyLandscape] Saved results: {out_path}")
    print(f"[EnergyLandscape] Total wall time: {sum(timings.values()):.1f}s")
    return result


def plot(result: dict, out_path: str | None = None) -> str:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    seed = result["seed"]
    out_path = out_path or PLOT_PATH.format(seed=seed)

    STYLE = {
        "CVQA":   {"color": "#1f5f9e", "marker": "o"},
        "GA":     {"color": "#a8442f", "marker": "X"},
        "SHAP":   {"color": "#8c8c8c", "marker": "^"},
        "Gurobi": {"color": "#000000", "marker": "*"},
    }
    INK = "#000000"

    mpl.rcParams["font.family"] = "serif"
    mpl.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif", "Times"]
    mpl.rcParams["mathtext.fontset"] = "stix"
    mpl.rcParams["axes.linewidth"] = 0.8
    mpl.rcParams["xtick.direction"] = "in"
    mpl.rcParams["ytick.direction"] = "in"

    fig, ax = plt.subplots(figsize=(6.5, 4.6), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(True, color="0.85", linewidth=0.5, zorder=0)

    for arm, style in STYLE.items():
        x = result["energy"][arm]
        y = result["rbf_f1"][arm]
        size = 260 if arm == "Gurobi" else 180
        ax.scatter(
            x, y, s=size, c=style["color"], marker=style["marker"],
            edgecolor=INK, linewidth=0.8, zorder=3, label=arm,
        )

    ax.set_xlabel("QUBO energy", color=INK, fontsize=10)
    ax.set_ylabel("F1-score (RBF-SVM)", color=INK, fontsize=10)
    ax.set_title(
        "Energy-performance landscape (RBF-SVM)",
        color=INK, fontsize=11, fontweight="normal", pad=8,
    )
    ax.tick_params(axis="both", labelsize=8.5, colors=INK, length=3, width=0.8,
                    top=True, right=True)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.8)

    legend = ax.legend(
        loc="best", frameon=True, fontsize=8.5, edgecolor=INK,
        fancybox=False, framealpha=1.0,
    )
    legend.get_frame().set_linewidth(0.6)
    for text in legend.get_texts():
        text.set_color(INK)

    fig.tight_layout()
    fig.savefig(out_path, facecolor="white", bbox_inches="tight")
    print(f"[EnergyLandscape] Saved plot: {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--gurobi-secs", type=int, default=90)
    args = parser.parse_args()

    result = run(args.seed, args.gurobi_secs)
    plot(result)
