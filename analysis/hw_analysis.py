"""
hw_analysis.py -- thesis Section 6.7.2: the trained CVQA circuit on ibm_kingston.

WHAT IT DOES
    Samples the ONE simulation-optimised circuit (theta_best, na=3, 4 layers,
    856-variable QUBO) under five conditions, decodes each sample with the pipeline's
    decoder, and scores the decoded subsets with the pipeline's evaluators:

      Exact        statevector, infinite shots (the reference)
      Noiseless    sampled with the hardware shot count, N seeds  -> shot-noise floor
      Willow model Table 12 noise model, same shots, N seeds      -> Section 6.7 device
      Kingston model  AerSimulator.from_backend counts (counts_pred_*.json)
      ibm_kingston hardware counts (counts_ibm_kingston_*.json)

    No optimisation is run anywhere: every condition uses the same theta_best,
    so the comparison isolates the effect of noise on the SAME circuit. Only
    the hardware files of ONE shot budget (--shots) are used, so runs with
    different shot counts / qubit layouts are never pooled. The Willow model is
    the Section 6.7 one (build_noise_model with cfg['cvqa']['noise']).
    Downstream evaluation is RF only, cached per distinct subset.

WHY EACH METRIC (decoder-aligned)
    The decoder takes, for every register, the most likely 3-bit ancilla
    outcome (argmax), switches those bits on, and keeps the top-k of them by
    relevance. So noise can only change the result by flipping register argmaxes.
      reg_agree   fraction of the 286 registers whose argmax equals the exact one
      jaccard     overlap of the decoded subset with the exact decoded subset
      energy      x^T Q x of the decoded subset (exact, no shot noise in it)
      reg_tvd     mean total-variation distance of per-register distributions
                  from exact (how far noise moves the distributions themselves)
      cost_mf     the mean-field cost C(theta) the optimiser saw, from these counts
      wasted      fraction of shots on register addresses >= 286 (unused)
      f1_rf       downstream RF macro-F1, same evaluator as Chapter 6
      maxp_mean   mean register confidence max_j p_r(j); uniform over 8 = 1/8
      on_bits     variables the argmaxes switch on (the decoder's candidate pool)
      shap_in_pool  how many of the SHAP top-k are in that pool. The decoder keeps
                  the k most relevant pool members and the SHAP top-k are the k
                  most relevant overall, so output == SHAP top-k  <=>  shap_in_pool == k

    A hardware value is only meaningful relative to the Noiseless spread:
    inside it = indistinguishable from shot noise at this shot count.

NOISE MECHANISM (marginals figure)
    Any channel that mixes a register's distribution with a fixed distribution q
    gives p -> (1-eps) p + eps q, so every marginal moves on a line of slope
    1-eps toward a fixed point. The fit measured = a + b * exact gives
    eps = 1 - b and the fixed point a/(1-b). Two candidates:
      depolarizing on the ancillas   q = uniform        -> fixed point 0.5
      errors on the 9 register qubits relabel samples into other registers,
                                     q = mean over registers -> fixed point = mean
                                     exact marginal P_bar (printed and marked)
    A fixed point at P_bar rather than 0.5 identifies register-address errors.

RUN (from the repo root, where the counts files from src/pipeline/run_hw.py live)
    python analysis/hw_analysis.py [--config config/params.yaml] [--shots 205000] [--seeds 20]

OUTPUT (--out directory, prefix hw_analysis_<shots>)
    _per_run.csv, _summary.csv, _table.tex, _noise.pdf/.png,
    _marginals.pdf/.png, .json   (+ _stability.pdf/.png with --stability)
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import yaml
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from src.data.loader import load_data
from src.features.qubo import decode_solution
from src.models import CompressedVQA
from src.models.noise_models import build_noise_model
from src.models.cvqa_runner import _pad_to_multiple
from src.evaluation.metrics import evaluate_feature_set
from src.pipeline.runner import _shap_stage, _qubo_stage


CONDITIONS = ["Exact", "Noiseless", "Willow model", "Kingston model", "ibm_kingston"]
# Same palette as the Chapter 6 figures (plot_cvqa_convergence / hw_report.py)
INK = "#000000"
COLORS = {"Noiseless": "#1f4e8c", "Willow model": "#b03a2e",
          "Kingston model": "#3f8a97", "ibm_kingston": "#eda100"}


def willow_noise_model(cfg):
    """The Section 6.7 model itself -- not a re-implementation."""
    return build_noise_model(**{**cfg["cvqa"]["noise"], "enabled": True})


# =============================================================================
# LOADING
# =============================================================================
def load_count_files(prefix, backend, shots):
    """Counts files of ONE shot budget: {prefix}_{backend}_{shots}{,_2,_3,...}.json,
    sorted by try number (no suffix = try 1). Other budgets are never mixed in."""
    pat = re.compile(rf"{prefix}_{backend}_{shots}(?:_(\d+))?\.json")
    out = []
    for f in glob.glob(f"{prefix}_{backend}_{shots}*.json"):
        m = pat.fullmatch(os.path.basename(f))
        if m:
            out.append((int(m.group(1) or 1), f, json.load(open(f))))
    return sorted(out, key=lambda t: t[0])


def build_problem(cfg):
    """Rebuild Q exactly as the pipeline does (same stage functions)."""
    model = load_data()
    k = cfg["sweep"]["target_k"]
    k = k[0] if isinstance(k, list) else k
    shap_out = _shap_stage(model, k)
    qubo = _qubo_stage(model, cfg, shap_out, k)
    saved = next((p for p in ("q.npy", "Q.npy") if os.path.exists(p)), None)
    if saved is None:
        raise SystemExit("No q.npy / Q.npy here -- cannot check theta_best's QUBO.")
    Q_saved = np.load(saved)
    same = Q_saved.shape == qubo["Q"].shape and np.allclose(Q_saved, qubo["Q"])
    print(f"[Check] rebuilt Q matches {saved}: {same}")
    if not same:
        raise SystemExit(f"Rebuilt Q differs from {saved} -- theta_best was "
                         "trained on a different matrix. Stop here.")
    return model, qubo, k


# =============================================================================
# PER-RUN ANALYSIS
# =============================================================================
def exact_counts(cvqa, theta, scale=10**9):
    """Exact distribution as integer pseudo-counts (compute_expectation needs ints)."""
    sv = Statevector(cvqa.circuit(theta, measure=False))
    return {b: int(round(p * scale)) for b, p in sv.probabilities_dict().items()
            if p * scale >= 0.5}


def wasted_fraction(counts, n_reg, na):
    total = sum(counts.values())
    bad = sum(c for b, c in counts.items() if int(b[na:] or "0", 2) >= n_reg)
    return bad / total


def marginals_from_probs(probs, na):
    """P(x_i = 1) per variable; bit i of the ancilla string = variable r*na+i."""
    R, M = probs.shape
    bits = np.array([[(j >> (na - 1 - i)) & 1 for i in range(na)] for j in range(M)])
    return (probs @ bits).reshape(R * na)


def analyse(cvqa, counts, ref, ctx):
    probs = cvqa.calculate_probabilities(counts)
    arg = np.argmax(probs, axis=1)
    raw = "".join(f"{a:0{cvqa.na}b}" for a in arg)
    sel = decode_solution(raw, ctx["names_pad"], ctx["rel_pad"],
                          target_n=ctx["k"], artifacts=ctx["artifacts"])
    sel = [f for f in sel if not str(f).startswith("__pad_")]
    x = np.isin(np.array(ctx["names_pad"], dtype=object), sel).astype(int)
    pool = {i for i, b in enumerate(raw) if b == "1" and i in ctx["real_idx"]}
    out = {
        "shots": int(sum(counts.values())),
        "selected": sorted(sel),
        "energy": float(x @ ctx["Q_pad"] @ x),
        "cost_mf": float(cvqa.compute_expectation(counts)),
        "wasted": wasted_fraction(counts, probs.shape[0], cvqa.na),
        "maxp_mean": float(probs.max(axis=1).mean()),
        "on_bits": len(pool),
        "shap_in_pool": len(pool & ctx["shap_top"]),
        "marginals": marginals_from_probs(probs, cvqa.na),
        "maxp": probs.max(axis=1),
        "argmax": arg,
        "probs": probs,
    }
    if ref is not None:
        out["reg_agree"] = float(np.mean(arg == ref["argmax"]))
        out["reg_tvd"] = float(0.5 * np.abs(probs - ref["probs"]).sum(1).mean())
        a, b = set(sel), set(ref["selected"])
        out["jaccard"] = len(a & b) / len(a | b)
    return out


class Evaluator:
    """Chapter-6 RF evaluator, cached per distinct subset."""
    def __init__(self, model):
        self.model, self.cache = model, {}

    def __call__(self, selected):
        key = tuple(selected)
        if key in self.cache:
            return self.cache[key]
        m = self.model
        idx = m.feature_indices_ohe(list(selected))
        r = evaluate_feature_set(m.X_train, m.y_train, m.X_test_real, m.y_test_real,
                                 idx, label="hw")
        res = {"f1_rf": r["f1"], "acc_rf": r["accuracy"]}
        print(f"  [Eval] new subset -> RF F1={res['f1_rf']:.4f}, acc={res['acc_rf']:.4f}")
        self.cache[key] = res
        return res


# =============================================================================
# FIGURES (minimal-academic style of plot_cvqa_convergence / hw_report.py)
# =============================================================================
def _style():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
        "mathtext.fontset": "stix", "axes.edgecolor": INK, "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in"})


def _frame(ax):
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(True, color="0.85", linewidth=0.5, zorder=0)
    ax.tick_params(axis="both", labelsize=9, colors=INK, length=3, width=0.8,
                   top=True, right=True)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.8)


def _save(fig, base):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{base}.{ext}", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {base}.pdf/.png")


def fig_stability(df, ref, base, f1_col):
    """Each condition's runs against the Noiseless (shot-noise) spread."""
    rows = ["Noiseless", "Willow model", "Kingston model", "ibm_kingston"]
    panels = [("jaccard", "(a) Jaccard vs. exact"),
              ("energy", r"(b) Decoded $x^\top Q x$"),
              (f1_col, "(c) RF macro-F1")]
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True, dpi=200)
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(0)
    for ax, (col, title) in zip(axes, panels):
        _frame(ax)
        noiseless = df.loc[df.condition == "Noiseless", col]
        if len(noiseless):
            ax.axvspan(noiseless.min(), noiseless.max(), color="0.85", alpha=0.6,
                       lw=0, zorder=1)
        ax.axvline(ref[col], color="0.45", ls="--", lw=0.9, zorder=2)
        for y, cond in enumerate(rows):
            v = df.loc[df.condition == cond, col].values
            if len(v) == 0:
                continue
            ax.scatter(v, y + rng.uniform(-0.15, 0.15, len(v)), s=24, color=COLORS[cond],
                       edgecolor=INK, linewidth=0.6, zorder=3)
        ax.set_title(title, fontsize=11, color=INK, loc="left", fontweight="normal")
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(rows, fontsize=9.5, color=INK)
    axes[0].invert_yaxis()
    _save(fig, base)


def fig_marginals(runs, ref, sel_idx, base):
    """Measured vs exact P(x_i=1), with the fitted depolarizing line per condition.
    Slope 1-eps = strength of the pull toward uniform; the lines cross y=x at the
    fixed point a/(1-b), which is 0.5 for pure depolarizing noise (marked +)."""
    _style()
    fig, ax = plt.subplots(figsize=(4.8, 4.5), dpi=200)
    fig.patch.set_facecolor("white")
    _frame(ax)
    x = ref["marginals"]
    fits = {}
    t = np.array([0.0, 1.0])
    for cond, marker in [("Kingston model", "o"), ("ibm_kingston", "s")]:
        sub = [r for r in runs if r["condition"] == cond]
        if not sub:
            continue
        y = np.mean([r["marginals"] for r in sub], axis=0)
        b, a = np.polyfit(x, y, 1)
        eps = 1 - b
        fp = a / eps if eps > 0.05 else float("nan")
        fits[cond] = {"intercept": float(a), "slope": float(b),
                      "eps": float(eps), "fixed_point": float(fp)}
        ax.scatter(x, y, s=8, color=COLORS[cond], marker=marker, alpha=0.45, lw=0, zorder=3,
                   label=fr"{cond}: $\varepsilon$ = {eps:.2f}, fixed pt {fp:.2f} "
                         f"({len(sub)} run{'s' if len(sub) > 1 else ''})")
        ax.plot(t, a + b * t, color=COLORS[cond], lw=1.4, zorder=5)
        ax.scatter(x[sel_idx], y[sel_idx], s=30, facecolor="none",
                   edgecolor=INK, lw=0.8, zorder=4)
    ax.plot([0, 1], [0, 1], color="0.45", ls="--", lw=0.8, zorder=2, label="$y = x$")
    pbar = float(np.mean(x))
    fits["P_bar"] = pbar
    ax.plot(0.5, 0.5, marker="x", color="0.45", ms=7, mew=1.1, zorder=6, ls="none",
            label="uniform fixed point (0.5)")
    ax.plot(pbar, pbar, marker="+", color=INK, ms=10, mew=1.4, zorder=6, ls="none",
            label=fr"mean exact marginal $\bar P$ = {pbar:.2f}")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"Exact $P(x_i=1)$", fontsize=11, color=INK)
    ax.set_ylabel(r"Measured $P(x_i=1)$ (mean over runs)", fontsize=11, color=INK)
    leg = ax.legend(frameon=True, fontsize=7.5, loc="upper left", edgecolor=INK,
                    fancybox=False, framealpha=1.0)
    leg.get_frame().set_linewidth(0.6)
    _save(fig, base)
    return fits


def fig_noise(runs, ref, k, base):
    """(a) Register confidence max_j p_r(j): curves left of Exact = distributions
    flattened toward uniform (1/8). (b) SHAP top-k inside the decoder's candidate
    pool per run: at k the decoded subset IS the SHAP top-k."""
    from matplotlib.ticker import MaxNLocator
    rows = ["Noiseless", "Willow model", "Kingston model", "ibm_kingston"]
    _style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.4), dpi=200,
                                 gridspec_kw={"width_ratios": [1, 1.15]})
    fig.patch.set_facecolor("white")
    for ax in (a1, a2):
        _frame(ax)

    def ecdf(ax, v, **kw):
        v = np.sort(v)
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", **kw)
    ecdf(a1, ref["maxp"], color="0.45", lw=1.6, ls="--", label="Exact", zorder=3)
    for cond in ("Willow model", "Kingston model", "ibm_kingston"):
        sub = [r["maxp"] for r in runs if r["condition"] == cond]
        if sub:
            ecdf(a1, np.concatenate(sub), color=COLORS[cond], lw=1.4,
                 label=cond, zorder=4)
    a1.axvline(1 / 8, color="0.45", ls=":", lw=0.9)
    a1.text(1 / 8 + 0.015, 0.55, "uniform\n(1/8)", fontsize=8, color="0.35")
    a1.set_xlim(0, 1.0); a1.set_ylim(0, 1.02)
    a1.set_xlabel(r"Register confidence $\max_j\, p_r(j)$", fontsize=10, color=INK)
    a1.set_ylabel("Fraction of registers", fontsize=10, color=INK)
    a1.set_title("(a) Loss of register confidence", fontsize=11, color=INK, loc="left")
    leg = a1.legend(frameon=True, fontsize=8, loc="best", edgecolor=INK,
                    fancybox=False, framealpha=1.0)
    leg.get_frame().set_linewidth(0.6)

    rng = np.random.default_rng(0)
    vals = [ref["shap_in_pool"]]
    for yi, cond in enumerate(rows):
        v = np.array([r["shap_in_pool"] for r in runs if r["condition"] == cond], float)
        if len(v) == 0:
            continue
        vals += list(v)
        a2.scatter(v, yi + rng.uniform(-0.13, 0.13, len(v)), s=26, color=COLORS[cond],
                   edgecolor=INK, linewidth=0.6, zorder=3)
        a2.plot([v.mean()] * 2, [yi - 0.3, yi + 0.3], color=COLORS[cond], lw=2, zorder=2)
    a2.axvline(ref["shap_in_pool"], color="0.45", ls="--", lw=0.9, zorder=1)
    a2.axvline(k, color=INK, lw=1.0, zorder=1)
    a2.set_xlim(min(vals) - 0.6, k + 0.6)
    a2.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    a2.set_yticks(range(len(rows)))
    a2.set_yticklabels(rows, fontsize=9.5, color=INK)
    a2.set_ylim(len(rows) - 0.5, -0.5)
    a2.set_xlabel(f"SHAP top-{k} features switched on\n"
                  f"(dashed: exact; solid at {k}: output = SHAP top-{k})",
                  fontsize=10, color=INK)
    a2.set_title("(b) Drift toward the SHAP ranking", fontsize=11, color=INK, loc="left")
    _save(fig, base)


# =============================================================================
# TABLE
# =============================================================================
def summarise(df, metric_cols):
    rows = []
    for cond in CONDITIONS:
        sub = df[df.condition == cond]
        if sub.empty:
            continue
        row = {"condition": cond, "runs": len(sub),
               "shots": int(sub.shots.median()),
               "same_subset_as_exact": float(sub.same_as_exact.mean()),
               "output_eq_shap": int(sub.output_eq_shap.sum())}
        for c in metric_cols:
            v = sub[c].dropna().values
            row[c] = float(v.mean()) if len(v) else np.nan
            row[c + "_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def latex_table(summary, metric_cols, path):
    names = {"reg_agree": "Reg.\\ agree", "jaccard": "Jaccard",
             "energy": "$x^\\top Q x$", "cost_mf": "$C(\\theta)$",
             "shap_in_pool": "SHAP on", "f1_rf": "RF macro-F1"}
    cols = [c for c in names if c in metric_cols]
    def cell(r, c):
        if np.isnan(r[c]):
            return "--"
        d = 2 if c in ("energy", "cost_mf") else 1 if c == "shap_in_pool" else 3
        if r["runs"] > 1:
            return f"${r[c]:.{d}f} \\pm {r[c + '_std']:.{d}f}$"
        return f"${r[c]:.{d}f}$"
    lines = ["\\begin{table}[t]", "\\centering", "\\small",
             "\\begin{tabular}{l c " + "c " * len(cols) + "}", "\\toprule",
             "Condition & Runs & " + " & ".join(names[c] for c in cols) + " \\\\",
             "\\midrule"]
    for _, r in summary.iterrows():
        lines.append(f"{r['condition']} & {r['runs']} & " +
                     " & ".join(cell(r, c) for c in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              "\\caption{The simulation-optimised CVQA circuit ($n_a=3$, four "
              "layers) sampled under each condition with the same shot count. "
              "Values are mean $\\pm$ standard deviation over runs; Exact is the "
              "infinite-shot reference. SHAP on counts the SHAP top-$k$ features "
              "among the variables the decoder can select; at $k$ the decoded "
              "subset equals the SHAP ranking. Macro-F1 uses the RF evaluator of "
              "Section~\\ref{sec:benchmark}.}",
              "\\label{tab:hw}", "\\end{table}"]
    open(path, "w").write("\n".join(lines) + "\n")


# =============================================================================
# MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--config", default="config/params.yaml", help="pipeline YAML")
    ap.add_argument("--theta", default="theta_best_na3_L4.npy")
    ap.add_argument("--backend", default="ibm_kingston")
    ap.add_argument("--shots", type=int, default=205000,
                    help="hardware shot budget to analyse (selects the counts files)")
    ap.add_argument("--seeds", type=int, default=20,
                    help="sampled runs for Noiseless and for Willow model")
    ap.add_argument("--out", default=".", help="output directory (default: repo root)")
    ap.add_argument("--stability", action="store_true",
                    help="also draw the old three-panel stability figure")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, f"hw_analysis_{args.shots}")
    t_start = time.time()

    cfg = yaml.safe_load(open(args.config))
    na, layers = cfg["cvqa"]["na"], cfg["cvqa"]["layers"]
    model, qubo, k = build_problem(cfg)
    Q_pad, names_pad, rel_pad = _pad_to_multiple(
        qubo["Q"], qubo["names"], qubo["relevance"], na)
    Q_pad = np.asarray(Q_pad, dtype=float)
    cvqa = CompressedVQA(qubo_matrix=Q_pad.copy(), layers=layers, na=na)
    theta = np.load(args.theta)
    assert theta.size == cvqa.nq * cvqa.layers, (theta.size, cvqa.nq, cvqa.layers)
    real_idx = {i for i, n in enumerate(names_pad) if not str(n).startswith("__pad_")}
    rel = np.asarray(rel_pad, dtype=float)
    # SHAP top-k = the k most relevant real variables, by the decoder's own relevance
    order = [i for i in np.argsort(-rel, kind="stable") if i in real_idx]
    ctx = dict(names_pad=list(names_pad), rel_pad=rel_pad,
               Q_pad=Q_pad, k=k, artifacts=model.artifacts,
               real_idx=real_idx, shap_top=set(order[:k]))
    print(f"[Setup] nc={cvqa.nc} (padded), nq={cvqa.nq}, layers={cvqa.layers}, "
          f"k={k}, registers={int(np.ceil(cvqa.nc / na))}")

    # ---- counts files --------------------------------------------------------
    hw = load_count_files("counts", args.backend, args.shots)
    pred = load_count_files("counts_pred", args.backend, args.shots)
    if not hw:
        raise SystemExit(f"No hardware files counts_{args.backend}_{args.shots}*.json here.")
    for _, f, c in hw + pred:
        if sum(c.values()) != args.shots:
            raise SystemExit(f"{f} has {sum(c.values())} shots, expected {args.shots}.")
    shots = args.shots
    print(f"[Files] hardware: {[os.path.basename(f) for _, f, _ in hw]}")
    print(f"[Files] device model: {[os.path.basename(f) for _, f, _ in pred]}")
    print(f"[Shots] {shots} per run (sampled runs use the same)")

    # ---- reference -----------------------------------------------------------
    ref = analyse(cvqa, exact_counts(cvqa, theta), None, ctx)
    ref.update(reg_agree=1.0, reg_tvd=0.0, jaccard=1.0)
    print(f"[Exact] energy={ref['energy']:.4f}  selected={ref['selected']}")

    # ---- sampled conditions --------------------------------------------------
    qc = cvqa.circuit(theta)
    runs = []
    sim = AerSimulator()
    tqc = transpile(qc, sim)
    for s in range(args.seeds):
        c = AerSimulator(seed_simulator=s).run(tqc, shots=shots).result().get_counts()
        runs.append({"condition": "Noiseless", "run": s, **analyse(cvqa, c, ref, ctx)})
    print(f"[Noiseless] {args.seeds} runs done")

    print(f"[Willow] Section 6.7 model: {({**cfg['cvqa']['noise'], 'enabled': True})}")
    nm = willow_noise_model(cfg)
    for s in range(args.seeds):
        wsim = AerSimulator(noise_model=nm, seed_simulator=s)
        c = wsim.run(transpile(qc, wsim), shots=shots).result().get_counts()
        runs.append({"condition": "Willow model", "run": s, **analyse(cvqa, c, ref, ctx)})
    print(f"[Willow] {args.seeds} runs done")

    for t, _, c in pred:
        runs.append({"condition": "Kingston model", "run": t, **analyse(cvqa, c, ref, ctx)})
    for t, _, c in hw:
        runs.append({"condition": "ibm_kingston", "run": t, **analyse(cvqa, c, ref, ctx)})

    # ---- downstream evaluation (cached per subset) ---------------------------
    ev = Evaluator(model)
    for r in [ref] + runs:
        r.update(ev(r["selected"]))
    n_distinct = len(ev.cache)
    print(f"[Eval] {n_distinct} distinct subsets evaluated")

    # ---- tables --------------------------------------------------------------
    metric_cols = ["reg_agree", "reg_tvd", "jaccard", "energy", "cost_mf",
                   "wasted", "maxp_mean", "on_bits", "shap_in_pool", "f1_rf", "acc_rf"]
    flat = [{"condition": "Exact", "run": 0, **ref}] + runs
    df = pd.DataFrame([{k_: v for k_, v in r.items()
                        if k_ not in ("marginals", "argmax", "probs", "maxp")}
                       for r in flat])
    df["same_as_exact"] = df.selected.apply(lambda s: s == ref["selected"])
    df["output_eq_shap"] = df.shap_in_pool == k
    df["selected"] = df.selected.apply(lambda s: "|".join(s))
    df.to_csv(f"{base}_per_run.csv", index=False)
    summary = summarise(df, metric_cols)
    summary.to_csv(f"{base}_summary.csv", index=False)
    latex_table(summary, metric_cols, f"{base}_table.tex")

    # ---- figures -------------------------------------------------------------
    f1_col = "f1_rf"
    if args.stability:
        fig_stability(df, {c: ref[c] for c in ("jaccard", "energy", f1_col)},
                      f"{base}_stability", f1_col)
    sel_idx = np.where(np.isin(np.array(ctx["names_pad"], dtype=object),
                               ref["selected"]))[0]
    fits = fig_marginals(runs, ref, sel_idx, f"{base}_marginals")
    fig_noise(runs, ref, k, f"{base}_noise")

    # ---- report --------------------------------------------------------------
    R = int(np.ceil(cvqa.nc / na))
    hw_waste = np.mean([r["wasted"] for r in runs if r["condition"] == "ibm_kingston"])
    meta = {"shots": shots, "registers": R,
            "shots_per_register_hw": shots * (1 - hw_waste) / R,
            "exact_selected": ref["selected"], "exact_energy": ref["energy"],
            "marginal_fits": fits,
            "exact_shap_in_pool": ref["shap_in_pool"], "k": k,
            "hardware_files": [os.path.basename(f) for _, f, _ in hw],
            "kingston_model_files": [os.path.basename(f) for _, f, _ in pred],
            "willow_model": cfg["cvqa"]["noise"],
            "distinct_subsets": n_distinct,
            "runtime_s": time.time() - t_start}
    json.dump(meta, open(f"{base}.json", "w"), indent=2)

    pd.set_option("display.width", 200)
    show = ["condition", "runs", "same_subset_as_exact", "output_eq_shap"] + metric_cols
    print("\n" + summary[show].round(4).to_string(index=False))
    print(f"\n[Shots] ~{meta['shots_per_register_hw']:.0f} useful shots per register "
          f"on hardware ({hw_waste:.1%} of shots on unused addresses)")
    for cond, f in fits.items():
        if cond == "P_bar":
            continue
        print(f"[Fit] {cond}: measured = {f['intercept']:.3f} + {f['slope']:.3f} * exact"
              f"  -> eps = {f['eps']:.3f}, fixed point = {f['fixed_point']:.3f}")
    print(f"[Fit] mean exact marginal P_bar = {fits['P_bar']:.3f} "
          f"(fixed point near P_bar => register-address errors; near 0.5 => depolarizing)")
    print(f"[SHAP] exact pool holds {ref['shap_in_pool']}/{k} SHAP top-{k}; "
          f"runs with output == SHAP: " +
          ", ".join(f"{r['condition']} {r['output_eq_shap']}/{r['runs']}"
                    for _, r in summary.iterrows()))
    print(f"[Done] {time.time() - t_start:.0f} s -> {base}_*")


if __name__ == "__main__":
    main()