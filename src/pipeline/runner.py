"""
src/pipeline/runner.py

Industrial-scale pipeline (thesis Chapter 6). Modes (python main.py --mode <mode>):

    compare               CVQA vs GA vs SHAP (+ Gurobi reference), one seed, all plots
    baseline              Random Forest on all features (performance ceiling, Sec. 6.5.1)
    shap                  SHAP top-k only (reference method)
    seed                  multi-seed comparison, RF + RBF-SVM judges (Sec. 6.5.4-6.5.5)
    seed-qsvm             multi-seed comparison under the QSVM judge (Sec. 6.5.6)
    sweep-lambda          sweep of the redundancy weight lambda
    sweep-k               ancilla / layer architecture sweep (Sec. 6.5.2)
    get-structure         structural figures of the dataset
    noise                 CVQA noiseless vs Willow-model noisy optimisation (Sec. 6.7.1)
    noise-noiseless-only  noiseless CVQA only
    shot-sweep            QSVM kernel shot-noise sweep
    mobius                exhaustive 2^n subset enumeration for the Walsh analysis (Sec. 6.4)
"""

import os
import time
import numpy as np
import pandas as pd
from collections import Counter
from itertools import product
from dotenv import load_dotenv
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
from scipy import stats
from src.data.loader import load_data
from src.data.models import Data
from src.features.qubo import build_qubo_matrix
from src.features.shap_selector import get_shap_importance
from src.models.cvqa_runner import run_cvqa_wrapper, _pad_to_multiple
from src.models.gurobi_runner import run_gurobi
from src.models import CompressedVQA, CVQA_AVAILABLE
from src.models.noise_models import build_noise_model, verify_noise_applies
from src.models.ga_runner import run_ga_wrapper
from src.evaluation.metrics import evaluate_feature_set, evaluate_feature_set_svm
from src.evaluation.shot_noise import resample_gram, resample_gram_rect, mean_binomial_se
from src.evaluation.mobius_experiment import run_enumeration
from src.evaluation.helpers.mobius import fast_mobius, mass_by_degree
from src.data.get_structure import generate_structural_figures
from src.visualization.plots import (
    plot_benchmark_dashboard,
    plot_cvqa_convergence,
    plot_lambda_conclusion,
    plot_sweep_heatmap,
    plot_seed_variance_dashboard,
    plot_energy_performance_landscape,
    plot_per_class_f1,
    plot_shot_sweep,
    plot_mobius_spectrum,
)

load_dotenv()

RESULTS_PATH = os.environ.get("RESULTS_PATH", "outputs/results/sweep_results.csv")
PLOTS_DIR    = os.environ.get("PLOTS_DIR", "outputs/plots")

MODES = ["compare", "baseline", "shap", "seed", "seed-qsvm", "sweep-lambda",
        "sweep-k", "get-structure", "noise", "noise-noiseless-only", "shot-sweep", "mobius"]
BASE_ARMS = ("CVQA", "GA", "SHAP")
SVM_MODES = ("rbf",)   # QSVM is slow; it runs in --mode seed-qsvm
USE_CARDINALITY = "none"

# ============================================================================
# HELPERS
# ============================================================================
def _to_list(val):
    """Helps on config parsing multi-value objects to lists."""
    return val if isinstance(val, list) else [val]

# ============================================================================
# DATA & BASELINE
# ============================================================================
def get_structure():
    print("[DATA] Visualization loading...")
    data = load_data()
    generate_structural_figures(data, save_dir="comparison_results", use_real_split=True)

    print("[DATA] Done")

def run_baseline(cfg: dict):
    """
    Runs a baseline Random Forest training using the full feature space.
    """
    print("\n[Baseline] Training RF on all features...")
    model: Data = load_data()
    all_indices = list(range(model.X_train.shape[1]))
    result = evaluate_feature_set(
        model.X_train, model.y_train,
        model.X_test_real, model.y_test_real,
        all_indices, label="Baseline"
    )
    print(f"\n[Baseline] Accuracy: {result['accuracy']:.4f} | F1: {result['f1']:.4f}")
    return result

def run_shap(cfg: dict):
    """
    Runs only SHAP feature selection, evaluation on RF
    """
    print("\n[SHAP] Running SHAP feature selection...")
    
    model: Data = load_data()
    
    target_k = _to_list(cfg["sweep"]["target_k"])[0]
    start    = time.time()
    df_shap  = get_shap_importance(model.X_train, model.y_train, model.artifacts)
    elapsed  = time.time() - start
    selected = df_shap["feature"].tolist()[:target_k]
    idx      = model.feature_indices_ohe(selected)
    result   = evaluate_feature_set(
        model.X_train, model.y_train,
        model.X_test_real, model.y_test_real,
        idx, label="SHAP"
    )
    print(f"\n[SHAP] Accuracy: {result['accuracy']:.4f} | F1: {result['f1']:.4f} | Time: {elapsed:.2f}s")
    return result

# ============================================================================
# PIPELINE STAGES
# ============================================================================
def _shap_stage(model, target_k: int) -> dict:
    """SHAP model."""
    print("\n[Classical] Running XGBoost & SHAP...")
    t0 = time.time()
    df_shap = get_shap_importance(model.X_train, model.y_train, model.artifacts)
    selected = df_shap["feature"].tolist()[:target_k]
    elapsed = time.time() - t0
    print(f"[SHAP] Selected ({len(selected)}): {selected}")
    return {"df": df_shap, "features": selected, "time": elapsed}

def _qubo_stage(model, cfg: dict, shap_out: dict, target_k: int) -> dict:
    """SHAP prefilter & QUBO construction."""
    df_shap = shap_out["df"]
    imp_map = dict(zip(df_shap["feature"], df_shap["importance"]))
    rel_full = np.array([imp_map[f] for f in model.feature_names])

    keep = np.where(rel_full>0)[0]
    X_red = model.X_train[:, keep]
    names_red = [model.feature_names[i] for i in keep]
    print(f"[PREFILTER] {len(keep)}/{len(model.feature_names)} features have SHAP support.")

    print("\nBuilding QUBO matrix...")
    Q, relevance = build_qubo_matrix(
        X_red, model.y_train, names_red,
        target_k=target_k,
        lambda_val=cfg["qubo"]["lambda"],
        penalty=cfg["qubo"]["penalty"],
        formulation=cfg["qubo"]["formulation"],
        artifacts=model.artifacts,
        use_cardinality=USE_CARDINALITY,
        precomputed_importance=rel_full[keep],
    )
    return {"Q": Q, "relevance": relevance, "names": names_red,
            "X_red": X_red, "keep": keep}

def _solver_stage(model, cfg: dict, qubo: dict, shap_out: dict,
                  target_k: int, arms: tuple = BASE_ARMS) -> dict:
    """
    Runs the requested selection arms (default: all of BASE_ARMS). Returns
    dicts keyed by arm name; the arm order is derived from these keys, so
    adding an arm here propagates to plots, CSV cols, the final table and
    the returned metrics automatically.

    CVQA is by far the most expensive arm (~10x GA's runtime) -- pass
    arms=("GA", "SHAP") to skip it entirely for fast GA-only re-validation
    or extra-seed runs.
    """
    features, times, pools = {}, {}, {}
    cost_evolution = None

    if "CVQA" in arms and not CVQA_AVAILABLE:
        print("\n[Quantum] CompressedVQA implementation not installed "
              "(see src/models/__init__.py); skipping the CVQA arm.")
        arms = tuple(a for a in arms if a != "CVQA")

    if "CVQA" in arms:
        na = cfg["cvqa"]["na"]
        layers = cfg["cvqa"]["layers"]
        print(f"\n[Quantum] Running CompressedVQA (layers={layers}, na={na})...")
        f_cvqa, t_cvqa, cost_evolution, cvqa_pool = run_cvqa_wrapper(
            model, qubo["names"], model.artifacts, cfg, layers,
            na, target_k, qubo["Q"], qubo["relevance"],
        )
        print(f"[CVQA] Selected ({len(f_cvqa)}): {f_cvqa}")
        print(f"[CVQA] Time: {t_cvqa:.2f}s")
        features["CVQA"], times["CVQA"], pools["CVQA"] = f_cvqa, t_cvqa, cvqa_pool

    if "GA" in arms:
        print(f"\n[GA] Running GA on the same QUBO matrix...")
        f_ga, t_ga, ga_pool = run_ga_wrapper(
            model, qubo["Q"], qubo["relevance"], cfg, qubo["names"],
            model.artifacts, target_k,
        )
        print(f"[GA] Selected ({len(f_ga)}): {f_ga}")
        print(f"[GA] Time: {t_ga:.2f}s")
        features["GA"], times["GA"], pools["GA"] = f_ga, t_ga, ga_pool

    if "SHAP" in arms:
        features["SHAP"] = shap_out["features"]
        times["SHAP"]    = shap_out["time"]

    return {"features": features, "times": times, "pools": pools,
            "cost_evolution": cost_evolution,
            "arms": [a for a in ("CVQA", "GA", "SHAP") if a in features]}

# ============================================================================
# CVQA NOISE VS NOISELESS CONVERGENCE
# ============================================================================
def _run_cvqa_cost_evolution(Q_padded: np.ndarray, na: int, layers: int,
                             cfg: dict, noise_enabled: bool) -> tuple[np.ndarray, int]:
    """One CVQA COBYLA run (all `optimizer.number_of_experiments` restarts),
    noisy or noiseless, returning its raw (unnormalized) cost_evolution."""
    label = "Noise" if noise_enabled else "Noiseless"
    n_exp = cfg["optimizer"]["number_of_experiments"]
    print(f"\n[CVQA/{label}] Running {n_exp} COBYLA experiment(s) "
          f"(layers={layers}, na={na})...")

    cvqa = CompressedVQA(qubo_matrix=Q_padded.copy(), layers=layers, na=na)
    noise_cfg = {**cfg["cvqa"]["noise"], "enabled": noise_enabled}
    cvqa.noise_model = build_noise_model(**noise_cfg)
    if noise_enabled:
        theta0 = np.full(cvqa.nq * cvqa.layers, 0.1)   # not zeros: ry(0) is identity
        print(verify_noise_applies(cvqa.noise_model, cvqa.circuit(theta0)))

    cvqa.optimize(
        n_measurements        = cfg["optimizer"]["n_measurements"],
        number_of_experiments = n_exp,
        maxiter                = cfg["optimizer"]["maxiter"],
    )
    return np.array(cvqa.cost_evolution), cvqa.nq

def run_cvqa_convergence(cfg: dict, with_noise: bool = True, gurobi_secs: int = 600) -> dict:
    """
    CVQA's COBYLA cost trajectory on the current SHAP+QUBO configuration,
    noiseless and (with_noise=True) under the cfg['cvqa']['noise'] model, on
    the same na-padded QUBO (thesis Section 6.7.1, Fig. 48). Costs are
    normalised against Gurobi's exact min/max of that QUBO. Raw trajectories
    are cached to an .npz next to RESULTS_PATH before plotting.

    with_noise=False is a cheap screen for hyperparameters (na, layers): the
    noisy simulation is the expensive branch and the harder case for COBYLA.
    """
    np.random.seed(cfg.get("seed", 0))
    model: Data = load_data()
    target_k = _to_list(cfg["sweep"]["target_k"])[0]
    na, layers = cfg["cvqa"]["na"], cfg["cvqa"]["layers"]

    shap_out = _shap_stage(model, target_k)
    qubo = _qubo_stage(model, cfg, shap_out, target_k)
    Q_padded, names_padded, _ = _pad_to_multiple(qubo["Q"], qubo["names"], qubo["relevance"], na)
    nc = len(names_padded)

    print(f"\n[Gurobi] Computing exact QUBO bounds ({gurobi_secs}s/bound, nc={nc})...")
    c_min, c_max, _ = run_gurobi(Q_padded, cost_evolution=[], secs=gurobi_secs)

    costs, nq = {}, None
    for label, noisy in (("Noiseless", False), ("Noise", True)):
        if noisy and not with_noise:
            continue
        costs[label], nq = _run_cvqa_cost_evolution(Q_padded, na, layers, cfg, noise_enabled=noisy)

    tag = "noise_vs_noiseless" if with_noise else "noiseless_only"
    cache_path = os.path.join(os.path.dirname(RESULTS_PATH), f"cvqa_{tag}_cache.npz")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez(cache_path, **{f"cost_{k.lower()}": v for k, v in costs.items()},
             Q_padded=Q_padded, nc=nc, na=na, nq=nq, layers=layers, c_min=c_min, c_max=c_max)
    print(f"[Cache] Saved CVQA convergence run to {cache_path}")

    plot_cvqa_convergence(costs, qubo=Q_padded, nc=nc, na=na, nq=nq, layers=layers,
                          c_min=c_min, c_max=c_max,
                          filename=f"5_CVQA_Convergence_{tag}.png")
    for label, c in costs.items():
        print(f"[CVQA/{label}] Final mean normalized cost: "
              f"{(c[:, -1].mean() - c_min) / (c_max - c_min + 1e-12):.4f}")

    return {"c_min": c_min, "c_max": c_max, "nc": nc, "na": na, "nq": nq, "layers": layers,
            **{f"cost_evolution_{k.lower()}": v for k, v in costs.items()}}

# ============================================================================
# DIAGNOSTICS
# ============================================================================

def _report_term_scales(Q, names_red, feature_sets, k, lam):
    name_to_i = {n: i for i, n in enumerate(names_red)}
    print(f"\n{'method':<8} {'Phi_S':>10} {'rho_S':>12} {'|rel|':>10} {'|red|':>10} {'red/rel':>9}")
    for label, feats in feature_sets.items():
        idx = [name_to_i[f] for f in feats if f in name_to_i]
        sub = Q[np.ix_(idx, idx)]
        phi = -np.diag(sub)                                   # diagonal is -Phi_i
        off = sub[np.triu_indices(len(idx), 1)]               # already carries lambda
        off = off + sub[np.tril_indices(len(idx), -1)]        # in case Q is not upper-tri
        rel, red = phi.sum(), off.sum()
        print(f"{label:<8} {phi.mean():>10.5f} {off.mean():>12.6f} "
              f"{rel:>10.4f} {red:>10.4f} {red/rel:>9.4f}")
    print(f"(k={k}, lambda={lam}, pairs={k*(k-1)//2})")

def _lambda_star_report(qubo: dict, target_k: int, n_candidates: int = 50) -> None:
    """
    Smallest lambda that would flip a kept feature for an excluded one, i.e.
    how far the redundancy term is from mattering at all.
 
    Fixes vs. the previous inline block:
      - target_k replaces the hardcoded 30 in BOTH roles (top-set size and the
        scaling multiplier), which were only coincidentally equal
      - no IndexError when fewer than 10 positive swap candidates exist
    """
    C = pd.DataFrame(qubo["X_red"]).corr().abs().values
    rel = qubo["relevance"]
    order = np.argsort(rel)[::-1]
 
    top = order[:target_k]
    out = order[target_k:target_k + n_candidates]
    R = C[:, top].sum(axis=1)     # total abs-correlation against the kept set
 
    lam = sorted(
        v
        for j in top for m in out
        if R[j] > R[m]
        for v in [target_k * (rel[j] - rel[m]) / (R[j] - R[m])]
        if v > 0
    )
    if not lam:
        print("[Diag] lambda*: no positive swap candidates found")
        return
    for q in (1, 3, 5, 10):
        if len(lam) >= q:
            print(f"[Diag] lambda* to flip {q:>2} swap(s): {lam[q - 1]:.6g}")
    print(f"[Diag] lambda* candidates evaluated: {len(lam)}")
 
def _run_diagnostics(qubo: dict, solvers: dict, cfg: dict, target_k: int) -> None:
    _report_term_scales(
        qubo["Q"], qubo["names"], solvers["features"],
        target_k, cfg["qubo"]["lambda"],
    )

    _lambda_star_report(qubo, target_k)

# ============================================================================
# EVALUATORS
# ============================================================================

def _resolve_indices(model, features_by_arm: dict) -> dict:
    """feature names -> column indices"""
    return {arm: model.feature_indices_ohe(names)
                for arm, names in features_by_arm.items()}

def _eval_rf(model, idx_by_arm: dict, arms) -> dict:
    print(f"\n[Training] Training {len(arms)} Random Forests...")
    return {
        arm: evaluate_feature_set(
            model.X_train, model.y_train,
            model.X_test_real, model.y_test_real,
            idx_by_arm[arm], label=arm,
        ) for arm in arms
    }

def _eval_svm(model, idx_by_arm: dict, cfg: dict, arms, svm_modes) -> dict:
    """
    Returns {mode: {arm: metrics}} with a per-call timing
    """
    if not svm_modes:
        return {}
    n_qsvm = cfg["svm"]["n_qsvm_train"]
    out = {}
    for mode in svm_modes:
        print(f"\n[SVM] Evaluating with SVM-{mode.upper()}...")
        out[mode] = {}
        for arm in arms:
            t0 = time.time()
            m = evaluate_feature_set_svm(
                model.X_train, model.y_train,
                model.X_test_real, model.y_test_real,
                idx_by_arm[arm], model,
                label=arm, mode=mode, n_qsvm_train=n_qsvm,
            )
            m["time"] = time.time() - t0
            out[mode][arm] = m
            print(f"[SVM-{mode.upper()}] {arm:<10} "
                  f"Acc={m['accuracy']:.4f} F1={m['f1']:.4f} ({m['time']:.1f}s)")
            print(f"[SVM-{mode.upper()}] {arm:<10} confusion matrix:\n{m['confusion_matrix']}")
    return out

# ============================================================================
# ARTIFACTS, used in sweeps
# ============================================================================
def _emit_stage(rf, svm, solvers, qubo, cfg, target_k, seed) -> None:
    arms = solvers["arms"]
    os.makedirs(PLOTS_DIR, exist_ok=True)
 
    plot_per_class_f1(
        results=[rf[arm] for arm in arms],
        filename="10_Per_Class_F1.png",
    )
 
    candidate_data = []
    for arm in arms:
        candidate_data.extend(solvers["pools"].get(arm, []))
    if candidate_data:
        plot_energy_performance_landscape(
            candidate_data=candidate_data,
            filename="9_Energy_Performance_Scatter.png",
        )
 
    plot_benchmark_dashboard(
        results=[{"label": arm,
                  "accuracy": rf[arm]["accuracy"],
                  "f1": rf[arm]["f1"],
                  "time": solvers["times"][arm]} for arm in arms],
        target_n=target_k,
        filename="1_Performance_Metrics_RF.png",
    )
 
    for mode, per_arm in svm.items():
        plot_benchmark_dashboard(
            results=[{"label": f"{arm}+{mode.upper()}",
                      "accuracy": per_arm[arm]["accuracy"],
                      "f1": per_arm[arm]["f1"],
                      "time": per_arm[arm]["time"]} for arm in arms],
            target_n=target_k,
            filename=f"6_Performance_Metrics_SVM_{mode.upper()}.png",
        )
 
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    row = {"mode": "compare", "seed": seed, "target_k": target_k}
    for arm in arms:
        low = arm.lower()
        row[f"{low}_rf_accuracy"] = rf[arm]["accuracy"]
        row[f"{low}_rf_f1"]       = rf[arm]["f1"]
        row[f"{low}_time"]        = solvers["times"][arm]
        row[f"{low}_features"]    = str(solvers["features"][arm])
        for mode, per_arm in svm.items():
            row[f"{low}_svm_{mode}_accuracy"] = per_arm[arm]["accuracy"]
            row[f"{low}_svm_{mode}_f1"]       = per_arm[arm]["f1"]
    pd.DataFrame([row]).to_csv(RESULTS_PATH, index=False)
 
    _print_final_table(rf, svm, solvers, qubo, target_k)
    print(f"[Results] Saved to {RESULTS_PATH}")
    print(f"[Plots]   Saved to {PLOTS_DIR}/")

def _print_final_table(rf, svm, solvers, qubo, target_k) -> None:
    arms = solvers["arms"]
    modes = list(svm.keys())
 
    header = f"{'Method':<14} {'RF Acc':>8} {'RF F1':>8}"
    for mode in modes:
        header += f" {mode.upper() + ' Acc':>10} {mode.upper() + ' F1':>9}"
 
    print("\n" + "=" * len(header))
    print("FINAL RESULTS")
 
    top_set = {qubo["names"][i]
               for i in np.argsort(qubo["relevance"])[::-1][:target_k]}
    for arm in arms:
        hit = len(set(solvers["features"][arm]) & top_set)
        print(f"[Diag] {arm:<10} n relevance-top-{target_k}: {hit}/{target_k}")
 
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for arm in arms:
        line = f"{arm:<14} {rf[arm]['accuracy']:>8.4f} {rf[arm]['f1']:>8.4f}"
        for mode in modes:
            line += (f" {svm[mode][arm]['accuracy']:>10.4f}"
                     f" {svm[mode][arm]['f1']:>9.4f}")
        print(line)
    print("=" * len(header))

# ============================================================================
# CORE
# ============================================================================
def _run_compare_core(cfg: dict,
                     model_override = None,
                     *,
                     emit_artifacts: bool = False,
                     run_diagnostics: bool = False,
                     svm_modes = SVM_MODES,
                     eval_rf: bool = True,
                     arms: tuple = BASE_ARMS) -> dict:

    print("\n" + "=" * 60)
    print(" COMPRESSED VQA VS GA VS CLASSICAL (SHAP)")
    print("=" * 60)
    print(f"[CONFIG] Config: {cfg}")

    seed = cfg.get("seed", 0)
    np.random.seed(seed)

    model: Data = model_override if model_override is not None else load_data()

    target_k = _to_list(cfg["sweep"]["target_k"])[0]

    shap_out = _shap_stage(model, target_k)
    qubo     = _qubo_stage(model, cfg, shap_out, target_k)
    solvers  = _solver_stage(model, cfg, qubo, shap_out, target_k, arms=arms)
    run_arms = solvers["arms"]

    if run_diagnostics:
        _run_diagnostics(qubo, solvers, cfg, target_k)

    idx = _resolve_indices(model, solvers["features"])
    rf = _eval_rf(model, idx, run_arms) if eval_rf else {}

    svm = _eval_svm(model, idx, cfg, run_arms, svm_modes)

    if emit_artifacts:
        if not eval_rf:
            raise ValueError("emit_artifacts=True requires eval_rf=True (artifacts read RF metrics).")
        _emit_stage(rf, svm, solvers, qubo, cfg, target_k, seed)

    result = {"seed": seed, "target_k": target_k, "arms": list(run_arms)}
    for arm in run_arms:
        low = arm.lower()
        if eval_rf:
            result[f"{low}_accuracy"] = rf[arm]["accuracy"]
            result[f"{low}_f1"]       = rf[arm]["f1"]
        result[f"{low}_time"]     = solvers["times"][arm]
        result[f"{low}_features"] = list(solvers["features"][arm])
        result[f"{low}_pool"]     = solvers["pools"].get(arm, [])
        for mode, per_arm in svm.items():
            result[f"{low}_svm_{mode}_accuracy"] = per_arm[arm]["accuracy"]
            result[f"{low}_svm_{mode}_f1"]       = per_arm[arm]["f1"]
    return result

# ============================================================================
# PIPELINE
# ============================================================================
def run_compare_static(cfg: dict, model_override = None):
    """
    Single-seed run: every plot, diagnostic, both SVM judges.
    """
    return _run_compare_core(
        {**cfg, "seed": 0}, model_override,
        emit_artifacts=True,
        run_diagnostics=True,
        svm_modes=SVM_MODES,
    )

def run_compare(cfg: dict, model_override=None, save_artifacts: bool = True,
                *, eval_rf: bool = True, svm_modes=SVM_MODES,
                arms: tuple = BASE_ARMS):
    """
    Multi-seed, silent by default.
    """
    return _run_compare_core(
        cfg, model_override,
        emit_artifacts=save_artifacts,
        run_diagnostics=False,
        svm_modes=svm_modes,
        eval_rf=eval_rf,
        arms=arms,
    )


# ============================================================================
# MULTI SEED, variance study
# ============================================================================
def _summarize(values, confidence=0.95) -> dict:
    # dropna: mixing full runs (all arms) with GA-only runs (no cvqa_* cols)
    # in one CSV means a column can hold NaN for the rows where that arm
    # wasn't run -- summarize only over the seeds that actually have it.
    vals = pd.Series(values, dtype=float).dropna().to_numpy()
    mean = float(np.mean(vals)) if len(vals) else float("nan")
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    if len(vals) > 1 and std > 0:
        ci_lo, ci_hi = stats.t.interval(
            confidence, len(vals) - 1, loc=mean, scale=stats.sem(vals))
    else:
        ci_lo, ci_hi = mean, mean
    return {"mean": mean, "std": std, "n": len(vals),
            "ci_lo": float(ci_lo), "ci_hi": float(ci_hi)}

def _paired_report(df, col_a, col_b, label_a, label_b, metric_label) -> None:
    """Paired per-seed comparison with a Wilcoxon signed-rank test."""
    if col_a not in df.columns or col_b not in df.columns:
        print(f"  {metric_label:<22} (columns missing -- skipped)")
        return
    # Only rows where BOTH arms were run (e.g. excludes GA-only seed rows,
    # which have no cvqa_* values) can form a valid pair.
    both = df[[col_a, col_b]].dropna()
    if len(both) < len(df):
        print(f"  {metric_label:<22} ({len(df) - len(both)} seed(s) missing one arm -- excluded from pairing)")
    if both.empty:
        print(f"  {metric_label:<22} (no seeds with both arms -- skipped)")
        return
    diff = both[col_a].values - both[col_b].values
    nz = diff[diff != 0]
    line = (f"  {metric_label:<22} {label_a}-{label_b} mean={diff.mean():+.4f}  "
            f"(+{(diff > 0).sum()} / -{(diff < 0).sum()} / ties {(diff == 0).sum()})")
    if len(nz) >= 5:
        _, p = stats.wilcoxon(nz)
        line += f"  Wilcoxon p={p:.3f}"
    else:
        line += "  Wilcoxon skipped (too few non-tied seeds)"
    print(line)

def run_compare_multi_seed(cfg: dict, seeds=range(7), model_override=None,
                           confidence=0.95, existing_csv: str = None,
                           *, eval_rf: bool = True,
                           svm_modes=SVM_MODES,
                           arms: tuple = BASE_ARMS,
                           csv_suffix: str = "_multiseed.csv"):
    """
    Runs run_compare() across multiple seeds and reports:
      - mean +/- std + CI per arm, for RF and for every SVM mode
      - paired Wilcoxon tests, including CVQA vs GA under RF and under RBF-SVM
        (this pair IS the rank-reversal claim)
      - a per-seed swap ledger against the SHAP top-k set
 
    ------------------------------------------------------------------------
    SCOPE OF THE VARIANCE BEING MEASURED
    ------------------------------------------------------------------------
    SHAP/XGBoost/SMOTE are seeded internally, so unless that is changed the
    train/test split and the QUBO matrix are IDENTICAL on every iteration and
    only the CVQA optimiser's initial angles (plus shot noise) vary. That means
    these error bars quantify SOLVER variance, not the rare-class resampling
    variance that dominates macro-F1 on this dataset -- and the GA and SHAP arms
    will show near-zero std by construction, not because they are stable.
 
    If the thesis needs sampling variance, the split seed must be threaded into
    load_data() and the model reloaded per seed (drop model_override below).
    """
    seeds = list(seeds)

    def _f1_col(arm: str) -> str:
        return f"{arm.lower()}_f1" if eval_rf else f"{arm.lower()}_svm_{svm_modes[0]}_f1"

    print("\n" + "#" * 60)
    print(f" MULTI-SEED VARIANCE STUDY ({len(seeds)} seeds)")
    print("#" * 60)

    # Loaded once and reused: consistent with the solver-variance scope above.
    model = model_override if model_override is not None else load_data()
 
    records = []
    drop_counter, add_counter = Counter(), Counter()
    candidate_data = []
 
    for seed in seeds:
        cfg_seed = dict(cfg)
        cfg_seed["seed"] = seed
        metrics = run_compare(cfg_seed, model_override=model, save_artifacts=False,
                              eval_rf=eval_rf, svm_modes=svm_modes, arms=arms)

        # ---- Energy/F1 pools (scatter landscape) ----
        for arm in metrics.get("arms", []):
            candidate_data.extend(metrics.get(f"{arm.lower()}_pool", []))

        # ---- Swap ledger: CVQA vs the SHAP top-k (needs CVQA to have run) ----
        cvqa_set = set(metrics.get("cvqa_features", []))
        shap_set = set(metrics.get("shap_features", []))
        run_arms = metrics.get("arms", [])
        f1_summary = "  ".join(
            f"{arm} F1={metrics[_f1_col(arm)]:.4f}" for arm in run_arms
            if _f1_col(arm) in metrics
        )
        if cvqa_set and shap_set:
            dropped = sorted(shap_set - cvqa_set)   # in SHAP top-k, not in CVQA
            added   = sorted(cvqa_set - shap_set)   # in CVQA, outside SHAP top-k
            metrics["n_intersect"]      = len(cvqa_set & shap_set)
            metrics["n_swaps"]          = len(dropped)
            metrics["features_dropped"] = "|".join(dropped)
            metrics["features_added"]   = "|".join(added)
            drop_counter.update(dropped)
            add_counter.update(added)
            print(f"[Seed {seed}] {f1_summary}  "
                  f"intersect={metrics['n_intersect']}/{len(shap_set)}  "
                  f"swaps={metrics['n_swaps']}")
            for d, a in zip(dropped, added):
                print(f"           OUT: {d:<45s} IN: {a}")
        else:
            print(f"[Seed {seed}] {f1_summary}  "
                  f"(CVQA not run this seed -- swap ledger skipped)")
 
        # Pools are large; keep them out of the per-seed DataFrame.
        records.append({k: v for k, v in metrics.items()
                        if not k.endswith("_pool") and k != "arms"})
 
    df_new = pd.DataFrame(records)

    existing_csv = existing_csv or RESULTS_PATH.replace(".csv", csv_suffix)
    if os.path.exists(existing_csv):
        df_old = pd.read_csv(existing_csv)
        if set(df_old["seed"]) & set(df_new["seed"]):
            raise ValueError("Seed overlap with existing CSV -- refusing to duplicate rows.")
        df = pd.concat([df_old, df_new], ignore_index=True, sort=False).sort_values("seed").reset_index(drop=True)
    else:
        df = df_new

    arms = [a for a in ("CVQA", "CVQA_SHUF", "GA", "SHAP")
            if _f1_col(a) in df.columns]

    # ---- Summaries: RF + every SVM mode present ----
    metric_cols = []
    for arm in arms:
        low = arm.lower()
        if eval_rf:
            metric_cols += [f"{low}_accuracy", f"{low}_f1"]
        for mode in svm_modes:
            for suffix in ("accuracy", "f1"):
                col = f"{low}_svm_{mode}_{suffix}"
                if col in df.columns:
                    metric_cols.append(col)
    summary = {col: _summarize(df[col].values, confidence) for col in metric_cols}

    print("\n" + "=" * 92)
    print(f"SUMMARY OVER {len(df)} SEED ROWS ({int(confidence * 100)}% CI, "
          f"n shown per arm -- arms don't all have to share the same seed count)")
    blocks = ([("RANDOM FOREST", "")] if eval_rf else [])
    blocks += [(f"SVM-{m.upper()}", f"svm_{m}_") for m in svm_modes]
    for block, prefix in blocks:
        acc_cols = {a: f"{a.lower()}_{prefix}accuracy" for a in arms}
        if not any(c in summary for c in acc_cols.values()):
            continue
        print("-" * 92)
        print(block)
        for arm in arms:
            a_col, f_col = f"{arm.lower()}_{prefix}accuracy", f"{arm.lower()}_{prefix}f1"
            if a_col not in summary:
                continue
            a, f = summary[a_col], summary[f_col]
            print(f"{arm:<12} (n={a['n']:<3}) Acc: {a['mean']:.4f} +/- {a['std']:.4f} "
                  f"[{a['ci_lo']:.4f}, {a['ci_hi']:.4f}]   "
                  f"F1: {f['mean']:.4f} +/- {f['std']:.4f} "
                  f"[{f['ci_lo']:.4f}, {f['ci_hi']:.4f}]")
 
    # ---- Paired tests. CVQA vs GA is the rank-reversal claim. ----
    print("-" * 92)
    print("PAIRED PER-SEED COMPARISONS")
    if eval_rf:
        _paired_report(df, "cvqa_f1", "ga_f1", "CVQA", "GA", "RF macro-F1")
        _paired_report(df, "cvqa_f1", "shap_f1", "CVQA", "SHAP", "RF macro-F1 (vs SHAP)")
        _paired_report(df, "ga_f1", "shap_f1", "GA", "SHAP", "RF macro-F1 (vs SHAP)")
    for mode in svm_modes:
        _paired_report(df, f"cvqa_svm_{mode}_f1", f"ga_svm_{mode}_f1",
                       "CVQA", "GA", f"{mode.upper()}-SVM macro-F1")
 
    # ---- Recurring swaps ----
    if drop_counter:
        print("-" * 92)
        print("RECURRING SWAPS (feature: #seeds it appears in)")
        print("  Dropped from SHAP top-k:", dict(drop_counter.most_common(10)))
        print("  Added from outside top-k:", dict(add_counter.most_common(10)))
        print("  -> A swap recurring in most seeds = findable pattern (claimable).")
        print("  -> Every seed swapping differently = dropout lottery (not claimable).")
    print("=" * 92)
 
    os.makedirs(os.path.dirname(existing_csv), exist_ok=True)
    df.to_csv(existing_csv, index=False)
    print(f"[Results] {len(df)} total seeds saved to {existing_csv}")
 
    os.makedirs(PLOTS_DIR, exist_ok=True)
 
    # Legacy alias block: plot_seed_variance_dashboard() predates the SA->GA
    # rename and may index "sa_accuracy"/"sa_f1" by name. Feed it exactly the
    # six keys it used to receive, with GA values under the old names, so the
    # figure is unchanged. Delete this once plots.py uses ga_*.
    if eval_rf:
        summary_for_plot = {
            "cvqa_accuracy": summary["cvqa_accuracy"], "cvqa_f1": summary["cvqa_f1"],
            "shap_accuracy": summary["shap_accuracy"], "shap_f1": summary["shap_f1"],
            "sa_accuracy":   summary["ga_accuracy"],   "sa_f1":   summary["ga_f1"],
        }
        plot_seed_variance_dashboard(summary_for_plot, n_seeds=len(df),
                                     filename="9_Seed_Variance_F1_Accuracy.png")
    else:
        print("[Plots] Skipped seed-variance dashboard (RF metrics not evaluated).")
    if candidate_data:
        plot_energy_performance_landscape(
            candidate_data=candidate_data,
            filename="11_Energy_Performance_Scatter_MultiSeed.png",
        )
 
    return df, summary

def run_compare_multi_seed_qsvm(cfg: dict, seeds=range(7), model_override=None,
                                confidence=0.95, existing_csv: str = None):
    """
    QSVM-only variant of the multiseed variance study: skips Random Forest and
    SVM-RBF evaluation entirely (only the quantum kernel SVM is evaluated,
    across CVQA/GA/SHAP), for fast re-validation of QSVM numbers after a
    kernel-cache-key fix, without re-paying for RF+RBF each time.

    Delegates entirely to run_compare_multi_seed with eval_rf=False and
    svm_modes=("qsvm",); writes to a SEPARATE CSV (sweep_results_multiseed_qsvm.csv
    by default) so its schema (missing rf_*/svm_rbf_* columns) never collides
    with the full multiseed CSV or trips its seed-overlap guard.
    """
    return run_compare_multi_seed(
        cfg, seeds=seeds, model_override=model_override, confidence=confidence,
        existing_csv=existing_csv,
        eval_rf=False, svm_modes=("qsvm",),
        csv_suffix="_multiseed_qsvm.csv",
    )


# ============================================================================
# SHOT-NOISE SWEEP (Change 1 -- QSVM kernel resampling)
# ============================================================================
SHOT_BUDGETS = (256, 1024, 8192, None)

def _shot_sweep_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 92)
    print("SHOT-NOISE SWEEP SUMMARY (mean Macro-F1 +/- t-CI over seeds)")
    print("=" * 92)
    for shots in sorted(df["shots"].unique(), key=lambda s: (s == "exact", s)):
        sub = df[df["shots"] == shots]
        print(f"\nshots={shots}")
        for arm in BASE_ARMS:
            vals = sub[sub["arm"] == arm]["f1"].values
            if len(vals) == 0:
                continue
            s = _summarize(vals)
            se = sub[sub["arm"] == arm]["mean_se"].mean()
            print(f"  {arm:<6} F1={s['mean']:.4f} +/- {s['std']:.4f} "
                  f"[{s['ci_lo']:.4f}, {s['ci_hi']:.4f}] (n={s['n']})  mean_SE={se:.4f}")

        wide = sub.pivot(index="seed", columns="arm", values="f1")
        if "CVQA" in wide.columns and "GA" in wide.columns:
            paired = wide[["CVQA", "GA"]].dropna()
            diff = paired["CVQA"].values - paired["GA"].values
            nz = diff[diff != 0]
            line = f"  CVQA-GA mean diff={diff.mean():+.4f}"
            if len(nz) >= 5:
                _, p = stats.wilcoxon(nz)
                line += f"  Wilcoxon p={p:.3f}"
            else:
                line += "  Wilcoxon skipped (too few non-tied seeds)"
            print(line)
    print("=" * 92)

def run_shot_sweep(cfg: dict, seeds=range(1), shot_budgets=SHOT_BUDGETS):
    """
    For each of CVQA/GA/SHAP and each seed, computes the EXACT fidelity Gram
    once (cached under kernel_cache/), then resamples it at each shot budget
    in `shot_budgets` (None = exact) and refits the SVC, recording Macro-F1.

    This is pure sampling variance (see shot_noise.py) -- no circuit
    simulation, no device-noise model.
    """
    print("\n" + "#" * 60)
    print(" SHOT-NOISE SWEEP (QSVM)")
    print("#" * 60)

    model = load_data()
    target_k = _to_list(cfg["sweep"]["target_k"])[0]
    n_qsvm = cfg["svm"]["n_qsvm_train"]
    os.makedirs("kernel_cache", exist_ok=True)

    rows = []
    for seed in seeds:
        cfg_seed = {**cfg, "seed": seed}
        np.random.seed(seed)

        shap_out = _shap_stage(model, target_k)
        qubo = _qubo_stage(model, cfg_seed, shap_out, target_k)
        solvers = _solver_stage(model, cfg_seed, qubo, shap_out, target_k, arms=BASE_ARMS)
        idx = _resolve_indices(model, solvers["features"])

        for arm in solvers["arms"]:
            cache_path = os.path.join("kernel_cache", f"gram_exact_{arm}_seed{seed}.npz")
            if os.path.exists(cache_path):
                print(f"[ShotSweep] Loading cached exact Gram: {cache_path}")
                d = np.load(cache_path)
                K_train, K_test = d["K_train"], d["K_test"]
                y_tr, bandwidth, C = d["y_train"], float(d["bandwidth"]), float(d["C"])
            else:
                res = evaluate_feature_set_svm(
                    model.X_train, model.y_train,
                    model.X_test_real, model.y_test_real,
                    idx[arm], model, label=arm, mode="qsvm",
                    n_qsvm_train=n_qsvm, return_gram=True,
                )
                gram = res["gram"]
                K_train, K_test = gram["K_train"], gram["K_test"]
                y_tr, bandwidth, C = gram["y_train"], gram["bandwidth"], gram["C"]
                np.savez(cache_path, K_train=K_train, K_test=K_test, y_train=y_tr,
                         bandwidth=bandwidth, C=C)

            rng = np.random.default_rng(1000 * seed + BASE_ARMS.index(arm))
            for shots in shot_budgets:
                if shots is None:
                    Kt, Kte = K_train, K_test
                    mean_se = 0.0
                else:
                    Kt = resample_gram(K_train.astype(np.float64), shots, rng)
                    Kte = resample_gram_rect(K_test.astype(np.float64), shots, rng)
                    mean_se = mean_binomial_se(K_train, shots)

                clf = SVC(kernel="precomputed", C=C, class_weight="balanced", random_state=42)
                clf.fit(Kt, y_tr)
                y_pred = clf.predict(Kte)
                f1 = f1_score(model.y_test_real, y_pred, average="macro")
                acc = accuracy_score(model.y_test_real, y_pred)

                label = shots if shots is not None else "exact"
                print(f"[ShotSweep] seed={seed} arm={arm:<6} shots={str(label):<6} "
                      f"F1={f1:.4f} Acc={acc:.4f}")
                rows.append({"seed": seed, "arm": arm, "shots": label,
                            "f1": f1, "accuracy": acc, "mean_se": mean_se})

    df = pd.DataFrame(rows)
    out_csv = os.path.join(os.path.dirname(RESULTS_PATH), "shot_sweep_results.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[Results] Saved to {out_csv}")

    _shot_sweep_summary(df)
    plot_shot_sweep(df, filename="12_Shot_Noise_Sweep.png")
    return df

# ============================================================================
# MOBIUS SPECTRUM OF MACRO-F1 (Change 2)
# ============================================================================
def run_mobius(cfg: dict):
    """
    Exact Mobius (Walsh-Hadamard) spectrum of Macro-F1 over a fixed n-feature
    window (top-n aggregate SHAP importance). Enumerates all 2^n subsets of
    the window, holding the train/test split fixed, and transforms the
    resulting Macro-F1 set function to recover exact Mobius coefficients for
    every subset of the window.

    A null-control spectrum (difference of two independent model-seed runs)
    separates real high-degree signal from evaluator noise, which otherwise
    piles up at high degree (more high-degree subsets, same per-subset noise).
    """
    print("\n" + "#" * 60)
    print(" MOBIUS SPECTRUM OF MACRO-F1")
    print("#" * 60)

    mcfg = cfg.get("mobius", {})
    n = mcfg.get("n_features", 12)
    evaluator = mcfg.get("evaluator", "rf")
    repeats = mcfg.get("repeats", 3)
    n_train_sub = mcfg.get("n_train_sub", None)
    null_control = mcfg.get("null_control", True)

    model = load_data()
    shap_out = _shap_stage(model, n)
    window = shap_out["features"][:n]
    df_shap = shap_out["df"]
    print(f"\n[Mobius] Window ({len(window)} features, top aggregate SHAP): {window}")

    idx_full = model.feature_indices_ohe(window)
    imp_map = dict(zip(df_shap["feature"], df_shap["importance"]))
    window_table = pd.DataFrame({
        "feature": window,
        "shap_importance": [imp_map.get(feat, np.nan) for feat in window],
    })

    results_dir = os.path.dirname(RESULTS_PATH)
    os.makedirs(results_dir, exist_ok=True)
    ckpt_signal = os.path.join(results_dir, f"mobius_checkpoint_signal_{evaluator}.npz")
    ckpt_null_b = os.path.join(results_dir, f"mobius_checkpoint_nullB_{evaluator}.npz")

    seeds_a = list(range(repeats))
    seeds_b = list(range(repeats, 2 * repeats))

    print(f"\n[Mobius] Enumerating 2^{n}={1 << n} subsets, evaluator={evaluator}, "
          f"{repeats} seed(s)/subset (signal run)...")
    f_signal = run_enumeration(
        model.X_train, model.y_train, model.X_test_real, model.y_test_real,
        idx_full, n, evaluator, seeds_a, n_train_sub, checkpoint_path=ckpt_signal,
    )

    mass_null = None
    if null_control:
        print(f"\n[Mobius] Enumerating null-control run (independent seed set)...")
        f_null_b = run_enumeration(
            model.X_train, model.y_train, model.X_test_real, model.y_test_real,
            idx_full, n, evaluator, seeds_b, n_train_sub, checkpoint_path=ckpt_null_b,
        )
        f_diff = f_signal - f_null_b
        m_null = fast_mobius(f_diff, n)
        mass_null = mass_by_degree(m_null, n)

    m_signal = fast_mobius(f_signal, n)
    mass_signal = mass_by_degree(m_signal, n)

    total = mass_signal.sum()
    residual_deg2 = float(mass_signal[3:].sum() / total)
    residual_deg3 = float(mass_signal[4:].sum() / total)
    gain = residual_deg2 - residual_deg3

    print(f"\n[Mobius] residual_deg2 (what degree-2 truncation misses) = {residual_deg2:.4f}")
    print(f"[Mobius] residual_deg3 (what degree-3 truncation misses) = {residual_deg3:.4f}")
    print(f"[Mobius] gain (what HUBO/degree-3 actually buys)         = {gain:.4f}")
    if mass_null is not None:
        null_total = mass_null.sum()
        if null_total > 0:
            null_residual_deg2 = float(mass_null[3:].sum() / null_total)
            print(f"[Mobius] null residual_deg2 (noise floor)                = {null_residual_deg2:.4f}")
            verdict = "ABOVE" if residual_deg2 > null_residual_deg2 else "NOT clearly above"
            print(f"[Mobius] Signal mass[3:] is {verdict} the null floor.")

    out_npz = os.path.join(results_dir, f"mobius_spectrum_{evaluator}.npz")
    np.savez(out_npz, f_signal=f_signal, m_signal=m_signal, mass_signal=mass_signal,
             mass_null=mass_null if mass_null is not None else np.array([]),
             window=np.array(window), idx_full=np.array(idx_full), n=n)
    print(f"[Mobius] Raw f/Mobius arrays saved to {out_npz}")

    window_csv = os.path.join(results_dir, f"mobius_window_{evaluator}.csv")
    window_table.to_csv(window_csv, index=False)
    print(f"[Mobius] Window composition saved to {window_csv}")

    plot_mobius_spectrum(mass_signal, mass_null, n,
                         filename=f"13_Mobius_Spectrum_{evaluator.upper()}.png")

    return {
        "window": window, "window_table": window_table,
        "mass_signal": mass_signal, "mass_null": mass_null,
        "residual_deg2": residual_deg2, "residual_deg3": residual_deg3, "gain": gain,
    }

# ============================================================================
# GRID SEARCHING FUNCTIONS, for hyperparameters (λ)
#   &
# FEATURE NUMBER SWEEP
# ============================================================================
def _sweep_prepare(model, cfg, df_shap, k):
    """SHAP prefilter + QUBO build, shared by every sweep. Mirrors _qubo_stage
    so sweeps and the compare path cannot drift apart."""
    imp_map = dict(zip(df_shap["feature"], df_shap["importance"]))
    rel_full = np.array([imp_map[f] for f in model.feature_names])
    keep = np.where(rel_full > 0)[0]
    X_red = model.X_train[:, keep]
    names_red = [model.feature_names[i] for i in keep]
    print(f"[PREFILTER] {len(keep)}/{len(model.feature_names)} features have SHAP support")
 
    Q, relevance = build_qubo_matrix(
        X_red, model.y_train, names_red,
        target_k=k,
        lambda_val=cfg["qubo"]["lambda"],
        penalty=cfg["qubo"]["penalty"],
        formulation=cfg["qubo"]["formulation"],
        artifacts=model.artifacts,
        use_cardinality=USE_CARDINALITY,
        precomputed_importance=rel_full[keep],
    )
    return Q, relevance, names_red
 
 

def run_arch_sweep(cfg: dict, gurobi_secs: int = 600):
    """
    Sweeps CVQA layers and ancillas jointly at fixed K and lambda.
    """
    print("\n[Arch-Sweep] Starting layers x na sweep...")

    model = load_data()
    k = _to_list(cfg["sweep"]["target_k"])[0]
    layer_range = _to_list(cfg["sweep"]["layers"])
    na_range = _to_list(cfg["sweep"]["na"])
    rows = []
    cost_evolutions = {}

    print("\n[Arch-Sweep] Pre-calculating full SHAP ranking...")
    df_shap = get_shap_importance(model.X_train, model.y_train, model.artifacts)

    Q, relevance, names_red = _sweep_prepare(model, cfg, df_shap, k)
    nc = len(names_red)

    print(f"\n[Arch-Sweep] Computing exact QUBO bounds ({gurobi_secs}s/bound, nc={nc})...")
    c_min, c_max, _ = run_gurobi(Q, cost_evolution=[], secs=gurobi_secs)

    print(f"\n[Arch-Sweep] Grid: layers={layer_range} x na={na_range} (K={k})")
    for layers, na in product(layer_range, na_range):
        print(f"\n{'=' * 60}\n[Arch-Sweep] layers = {layers}, na = {na}\n{'=' * 60}")

        selected_cvqa, time_cvqa, cost_evolution, pool = run_cvqa_wrapper(
            model, names_red, model.artifacts,
            cfg, layers, na, k, Q, relevance,
            return_all_evolutions=True,
        )
        label = f"na={na}" if len(layer_range) == 1 else f"L={layers},na={na}"
        cost_evolutions[label] = cost_evolution

        res_cvqa = evaluate_feature_set(
            model.X_train, model.y_train, model.X_test_real, model.y_test_real,
            model.feature_indices_ohe(selected_cvqa),
            label=f"CVQA(L={layers},na={na})",
        )

        energies = [c["decoded_energy"] for c in pool]
        rows.append({
            "method": "CVQA",
            "layers": layers,
            "na": na,
            "nq": int(na + np.ceil(np.log2(nc / na))),
            "target_k": k,
            "actual_k": len(selected_cvqa),
            "decoded_E_mean": float(np.mean(energies)),
            "decoded_E_best": float(np.min(energies)),
            "decoded_E_spread": float(np.ptp(energies)),
            "jaccard": pool[0]["jaccard"],
            "corr": float(np.mean([c["corr"] for c in pool])),
            "pol": float(np.mean([c["pol"] for c in pool])),
            "accuracy": res_cvqa["accuracy"],
            "f1": res_cvqa["f1"],
            "time": time_cvqa,
        })
        print("[CVQA] Finished evaluating")

    plot_cvqa_convergence(
        cost_evolutions,
        qubo=Q, nc=nc, na=0, nq=0, layers=layer_range[0],
        c_min=c_min, c_max=c_max,
        filename="5c_CVQA_Convergence_Arch_Sweep.png",
    )

    selected_ga, time_ga, _ = run_ga_wrapper(
        model, Q, relevance, cfg, names_red, model.artifacts, k,
    )
    res_ga = evaluate_feature_set(
        model.X_train, model.y_train, model.X_test_real, model.y_test_real,
        model.feature_indices_ohe(selected_ga), label=f"GA(K={k})",
    )
    rows.append({
        "method": "GA",
        "layers": np.nan,
        "na": np.nan,
        "nq": np.nan,
        "target_k": k,
        "actual_k": len(selected_ga),
        "accuracy": res_ga["accuracy"],
        "f1": res_ga["f1"],
        "time": time_ga,
    })
    print("[GA] Finished evaluating")

        # ---- write results BEFORE any plotting ----
    out_csv = os.path.join(os.path.dirname(RESULTS_PATH), "sweep_arch_results.csv")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"[Results] Saved to {out_csv}")

    print("\n[Arch-Sweep] Summary")
    print(df[df["method"] == "CVQA"][
        ["layers", "na", "nq", "decoded_E_mean", "decoded_E_best",
         "decoded_E_spread", "jaccard", "corr", "pol", "f1", "time"]
    ].to_string(index=False))

    try:
        plot_cvqa_convergence(
            cost_evolutions,
            qubo=Q, nc=nc, na=0, nq=0, layers=layer_range[0],
            c_min=c_min, c_max=c_max,
            filename="5c_CVQA_Convergence_Arch_Sweep.png",
        )
    except Exception as e:
        print(f"[Plot] convergence plot failed: {e}")

    try:
        plot_sweep_heatmap(df)
    except Exception as e:
        print(f"[Plot] heatmap failed: {e}")

    return df


def run_arch_lambda_sweep(cfg: dict):
    """
    Sweeps CVQA layers, ancillas and QUBO lambda jointly at fixed K.
    """
    print("\n[Arch-Lambda-Sweep] Starting lambda x layers x na sweep...")

    model = load_data()
    k = _to_list(cfg["sweep"]["target_k"])[0]
    l_range = _to_list(cfg["sweep"]["lambda"])
    layer_range = _to_list(cfg["sweep"]["layers"])
    na_range = _to_list(cfg["sweep"]["na"])
    rows = []

    print("\n[Arch-Lambda-Sweep] Pre-calculating full SHAP ranking...")
    df_shap = get_shap_importance(model.X_train, model.y_train, model.artifacts)

    print(f"\n[Arch-Lambda-Sweep] Grid: lambda={l_range} x layers={layer_range} "
          f"x na={na_range} (K={k})")
    for lam in l_range:
        cfg_lam = {**cfg, "qubo": {**cfg["qubo"], "lambda": lam}}
        Q, relevance, names_red = _sweep_prepare(model, cfg_lam, df_shap, k)

        for layers, na in product(layer_range, na_range):
            print(f"\n{'=' * 60}\n[Arch-Lambda-Sweep] lambda = {lam}, "
                  f"layers = {layers}, na = {na}\n{'=' * 60}")

            selected_cvqa, time_cvqa, _, _ = run_cvqa_wrapper(
                model, names_red, model.artifacts,
                cfg_lam, layers, na, k, Q, relevance,
            )
            res_cvqa = evaluate_feature_set(
                model.X_train, model.y_train, model.X_test_real, model.y_test_real,
                model.feature_indices_ohe(selected_cvqa),
                label=f"CVQA(lam={lam},L={layers},na={na})",
            )
            rows.append({"method": "CVQA", "lambda": lam, "layers": layers, "na": na,
                         "target_k": k, "actual_k": len(selected_cvqa),
                         "accuracy": res_cvqa["accuracy"], "f1": res_cvqa["f1"],
                         "time": time_cvqa})
            print("[CVQA] Finished evaluating")

        selected_ga, time_ga, _ = run_ga_wrapper(
            model, Q, relevance, cfg_lam, names_red, model.artifacts, k,
        )
        res_ga = evaluate_feature_set(
            model.X_train, model.y_train, model.X_test_real, model.y_test_real,
            model.feature_indices_ohe(selected_ga), label=f"GA(lam={lam})",
        )
        rows.append({"method": "GA", "lambda": lam, "layers": np.nan, "na": np.nan,
                     "target_k": k, "actual_k": len(selected_ga),
                     "accuracy": res_ga["accuracy"], "f1": res_ga["f1"],
                     "time": time_ga})
        print("[GA] Finished evaluating")

    out_csv = os.path.join(os.path.dirname(RESULTS_PATH), "sweep_arch_lambda_results.csv")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"[Results] Saved to {out_csv}")

    summary = plot_lambda_conclusion(df)
    summary_csv = os.path.join(os.path.dirname(RESULTS_PATH), "sweep_arch_lambda_conclusion.csv")
    summary.to_csv(summary_csv, index=False)
    print(f"[Results] Saved lambda conclusion to {summary_csv}")

    return df


# ============================================================================
# ROUTER
# ============================================================================
def run(cfg: dict, mode: str):
    if mode not in MODES:
        raise ValueError(f"Unknown mode '{mode}'. Choose from: {MODES}")
    if mode == "compare":       return run_compare_static(cfg)
    if mode == "baseline":      return run_baseline(cfg)
    if mode == "shap":          return run_shap(cfg)
    if mode == "seed":          return run_compare_multi_seed(cfg, seeds=range(cfg.get("n_seeds", 10)))
    if mode == "seed-qsvm":     return run_compare_multi_seed_qsvm(cfg, seeds=range(cfg.get("n_seeds_qsvm", 15)))
    if mode == "sweep-lambda":  return run_arch_lambda_sweep(cfg)
    if mode == "sweep-k":       return run_arch_sweep(cfg)
    if mode == "get-structure": return get_structure()
    if mode == "noise":         return run_cvqa_convergence(cfg, with_noise=True)
    if mode == "noise-noiseless-only": return run_cvqa_convergence(cfg, with_noise=False)
    if mode == "shot-sweep":    return run_shot_sweep(cfg)
    if mode == "mobius":        return run_mobius(cfg)
    raise RuntimeError(f"mode '{mode}' passed validation but has no branch")
