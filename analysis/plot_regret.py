#!/usr/bin/env python3
"""
Decision cost of degree-m truncation on the 12-feature window (thesis Section 6.4, Table 6).

  python analysis/plot_regret.py outputs/results/mobius_spectrum_rf.npz [--out truncation_regret]

(a) regret R_m(c) = max_{|S|=c} f(S) - f(argmax_{|S|=c} f_{<=m}(S))  per subset size c
(b) per degree m: RMSE of f_{<=m}, mean regret over c, and the worst-case guarantee 2*||f - f_{<=m}||_inf
All in macro-F1 points.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.helpers.mobius import popcount, walsh_hadamard as hadamard  # noqa: E402




def compute(f, degrees):
    N = len(f)
    n = int(np.log2(N))
    pc = popcount(N.bit_length() - 1)
    fh = hadamard(f) / N
    sizes = np.arange(1, n)
    res = {}
    for m in degrees:
        g = hadamard(np.where(pc <= m, fh, 0.0))
        e = (f - g)#[pc > 0]
        reg = []
        for c in sizes:
            ids = np.where(pc == c)[0]
            reg.append(f[ids].max() - f[ids[np.argmax(g[ids])]])
        res[m] = dict(regret=100 * np.array(reg), rmse=100 * np.sqrt(np.mean(e ** 2)),
                      sup=100 * np.abs(e).max())
    return sizes, res


def compute_estimation(f, Q):
    """Split the error of the estimated QUBO into truncation + estimation.

    f : macro-F1 over all 2^n subsets (index bit j set <=> window feature j selected)
    Q : n x n QUBO restricted to the window, energy E(x) = x^T Q x (lower = better)

    The QUBO score -E has arbitrary units, so it is calibrated to macro-F1 by the
    least-squares affine map g = a(-E) + b. Regret does not depend on (a, b).
    Because g and f_{<=2} are both of Walsh degree <= 2 and f - f_{<=2} is
    orthogonal to every such function,
        MSE(f - g) = MSE(f - f_{<=2})  +  MSE(f_{<=2} - g)
                      truncation          estimation
    exactly. The estimation part is further split by Walsh degree: its degree-2
    component comes only from the off-diagonal of Q (redundancy), its degree-1
    component from both diagonal and off-diagonal.
    """
    N = len(f)
    n = int(np.log2(N))
    idx = np.arange(N)
    pc = popcount(N.bit_length() - 1)
    X = ((idx[:, None] >> np.arange(n)) & 1).astype(float)      # 2^n x n
    E = np.einsum("si,ij,sj->s", X, Q, X)                        # x^T Q x
    s = -E                                                       # higher = better

    A = np.column_stack([s, np.ones(N)])
    (a, b), *_ = np.linalg.lstsq(A, f, rcond=None)
    if a <= 0:
        print(f"WARNING: calibration slope a={a:.3g} <= 0 -- QUBO score anti-correlated with f")
    g = a * s + b

    fh = hadamard(f) / N
    f2 = hadamard(np.where(pc <= 2, fh, 0.0))                    # least-squares quadratic
    gh = hadamard(g) / N
    dh = fh - gh                                                 # Walsh coeffs of f_{<=2} - g at deg<=2

    var = np.mean((f - f.mean()) ** 2)
    mse_tot = np.mean((f - g) ** 2)
    mse_tr = np.mean((f - f2) ** 2)
    mse_es = np.mean((f2 - g) ** 2)
    es_by_deg = {m: float(np.sum(dh[pc == m] ** 2)) for m in (0, 1, 2)}

    reg = []
    for c in range(1, n):
        ids = np.where(pc == c)[0]
        reg.append(f[ids].max() - f[ids[np.argmax(s[ids])]])    # argmin energy at size c
    reg = 100 * np.array(reg)

    return dict(a=a, b=b,
                r2_qubo=1 - mse_tot / var, r2_ls=1 - mse_tr / var,
                rmse_total=100 * np.sqrt(mse_tot), rmse_trunc=100 * np.sqrt(mse_tr),
                rmse_est=100 * np.sqrt(mse_es),
                share_trunc=mse_tr / mse_tot, share_est=mse_es / mse_tot,
                est_by_deg={m: v / mse_es for m, v in es_by_deg.items()},
                pythagoras_gap=abs(mse_tot - mse_tr - mse_es) / mse_tot,
                regret=reg)


def load_window_qubo(path, key, window, f_npz, names_key=None):
    """Return the n x n block of Q for the window, bits in f_signal order.

    window = "names": map the window feature names stored in f_npz['window'] onto
                      Q's feature-name list (names_key in the Q .npz)  -- safest
    window = "auto" : use f_npz['idx_full'] as positions in Q (valid only if Q's
                      columns follow the same full feature order)
    otherwise       : comma list of positions, or a .npy of positions
    """
    d = np.load(path, allow_pickle=True)
    is_npz = isinstance(d, np.lib.npyio.NpzFile)
    Q = np.asarray(d[key] if is_npz else d, dtype=float)
    if window is None:
        return Q
    fz = np.load(f_npz, allow_pickle=True)
    if window == "names":
        assert is_npz and names_key in d.files, \
            f"--window names needs a feature-name array '{names_key}' in {path}; keys: {d.files if is_npz else '(npy)'}"
        qnames = [str(s) for s in d[names_key]]
        pos = {s: i for i, s in enumerate(qnames)}
        missing = [str(s) for s in fz["window"] if str(s) not in pos]
        assert not missing, f"window features not in Q: {missing}"
        w = np.array([pos[str(s)] for s in fz["window"]])
    elif window == "auto":
        w = np.asarray(fz["idx_full"], dtype=int)
        print(f"NOTE: using idx_full {list(w)} as positions in Q (Q is {Q.shape}); "
              "valid only if Q uses the same full feature order")
        assert w.max() < Q.shape[0], "idx_full exceeds Q size -- Q uses a different feature order; use --window names"
    else:
        w = (np.load(window) if window.endswith(".npy")
             else np.array([int(v) for v in window.split(",")]))
    return Q[np.ix_(w, w)]


def plot(sizes, res, out):
    # Same paper convention as plot_cost_cdf / plot_walsh_truncation: serif
    # Times + STIX math, thin black-ink spines, inward ticks on all sides,
    # framed legends. Colors reuse the fixed CVQA-blue / GA-terracotta pair
    # used everywhere else in the thesis, instead of an unrelated blue/orange.
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
        "mathtext.fontset": "stix", "font.size": 10,
        "axes.linewidth": 0.8, "axes.axisbelow": True,
        "axes.grid": True, "grid.color": "0.85", "grid.linewidth": 0.5,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False,
        "legend.framealpha": 1.0,
    })
    INK, MUTED = "#000000", "#6e6e6e"
    QUBO_BLUE, HUBO_RUST = "#1f5f9e", "#a8442f"
    GRAY_LO, GRAY_HI = "#b8b8b8", "#595959"

    degs = sorted(res)
    col = {1: GRAY_LO, 2: QUBO_BLUE, 3: HUBO_RUST, 4: GRAY_HI}
    lab = {1: r"$m\leq1$", 2: r"$m\leq2$ (QUBO)", 3: r"$m\leq3$ (HUBO)", 4: r"$m\leq4$"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.0), dpi=200,
                                 constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1.35, 1]})
    fig.patch.set_facecolor("white")

    def _style_axes(*axes):
        for ax in axes:
            ax.set_facecolor("white")
            ax.tick_params(axis="both", labelsize=8.5, colors=INK, length=3, width=0.8)
            for spine in ax.spines.values():
                spine.set_color(INK)
                spine.set_linewidth(0.8)

    def _frame(legend):
        legend.get_frame().set_linewidth(0.6)
        for text in legend.get_texts():
            text.set_color(INK)
        return legend

    _style_axes(a1, a2)

    # (a) regret curves -- QUBO/HUBO carry the color identity, the m<=1 and
    # m<=4 references stay neutral grays so the eye lands on the two degrees
    # that matter (matching the QUBO/HUBO callouts in the Walsh figure).
    for m in degrees_order(degs):
        emphasize = m in (2, 3)
        lw = 1.6 if emphasize else 1.0
        ms = 5.5 if emphasize else 4.0
        a1.plot(sizes, res[m]["regret"], "-", color=col.get(m, MUTED), lw=lw,
                alpha=1.0 if emphasize else 0.85, zorder=3 if emphasize else 2)
        a1.scatter(sizes, res[m]["regret"], s=ms ** 2, c=col.get(m, MUTED),
                   marker="o", edgecolor=INK, linewidth=0.6,
                   zorder=4 if emphasize else 3, label=lab.get(m, f"$m\\leq{m}$"))
    a1.set_xticks(sizes)
    a1.set_xlabel("Subset size $c$", color=INK, fontsize=10)
    a1.set_ylabel(r"Regret $\mathcal{R}_m(c)$ [macro-$F_1$ points]", color=INK, fontsize=10)
    a1.set_title("(a) Regret of the least-squares surrogate", loc="left",
                 color=INK, fontsize=10.5, pad=6)
    a1.set_ylim(bottom=-0.1)
    h, l = a1.get_legend_handles_labels()
    order = np.argsort([int(t.split("leq")[1][0]) for t in l])
    _frame(a1.legend([h[i] for i in order], [l[i] for i in order], fontsize=8.5,
                     loc="upper right"))
    # (b) fit error vs decision cost -- same blue family as (a)'s QUBO line,
    # tinted light -> solid -> hatched so the three bars read as one story
    # (average error, realized cost, worst-case bound) rather than three
    # unrelated categories.
    x = np.arange(len(degs))
    w = 0.26
    rm = [res[m]["rmse"] for m in degs]
    mr = [res[m]["regret"].mean() for m in degs]
    gs = [2 * res[m]["sup"] for m in degs]
    a2.bar(x - w, rm, w, color="#a9c4e3", edgecolor=INK, linewidth=0.6,
           zorder=2, label="RMSE (average fit error)")
    a2.bar(x, mr, w, color=QUBO_BLUE, edgecolor=INK, linewidth=0.6,
           zorder=2, label=r"Mean regret $\bar{\mathcal{R}}_m$")
    a2.bar(x + w, gs, w, color="#d9d9d9", edgecolor=INK, linewidth=0.6,
           zorder=2, label=r"Guarantee $2\|f-f_{\leq m}\|_\infty$")
    for xi, v_rm, v_mr, v_gs in zip(x, rm, mr, gs):
        a2.text(xi - w, v_rm * 1.15, f"{v_rm:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        a2.text(xi, v_mr * 1.15, f"{v_mr:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        a2.text(xi + w, v_gs * 1.15, f"{v_gs:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    a2.set_yscale("log")
    a2.set_xticks(x)
    a2.set_xticklabels([f"$m\\leq{m}$" + ("\nQUBO" if m == 2 else "\nHUBO" if m == 3 else "")
                        for m in degs], color=INK)
    a2.set_ylabel("macro-$F_1$ points (log)", color=INK, fontsize=10)
    a2.set_title("(b) Fit error vs decision cost", loc="left", color=INK,
                 fontsize=10.5, pad=6)
    _frame(a2.legend(fontsize=8, loc="upper right"))
    a2.set_ylim(0.05, max(gs) * 3.0)

    fig.savefig(out + ".pdf", facecolor="white", bbox_inches="tight")
    fig.savefig(out + ".png", dpi=300, facecolor="white", bbox_inches="tight")
    print(f"saved {out}.pdf / .png")

def degrees_order(degs):
    return [m for m in degs if m not in (2, 3)] + [m for m in (2, 3) if m in degs]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--degrees", default="1,2,3,4")
    ap.add_argument("--empty", type=float, help="override f(empty set)")
    ap.add_argument("--out", default="truncation_regret")
    ap.add_argument("--qubo", help="QUBO matrix (.npy, or .npz with --qubo-key); enables the estimation-error split")
    ap.add_argument("--qubo-key", default="Q")
    ap.add_argument("--window", help="'names' (map window names onto Q's names, safest), 'auto' (use idx_full), "
                                     "or comma list / .npy of positions in Q; omit if Q is already n x n")
    ap.add_argument("--qubo-names", default="features", help="key of the feature-name array in the Q .npz")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    f = np.load(a.npz)["f_signal"].astype(float)
    if a.empty is not None:
        f[0] = a.empty
    sizes, res = compute(f, [int(v) for v in a.degrees.split(",")])
    for c, r2, r3 in zip(sizes, res[2]["regret"], res[3]["regret"]):
        print(f"c={c:2d}  R2={r2:.2f}  R3={r3:.2f}")
    print("sizes where QUBO misses:", int((res[2]["regret"] > 0).sum()), "/", len(sizes))
    print("sizes where cubic is worse:", [int(c) for c, a, b in zip(sizes, res[2]["regret"], res[3]["regret"]) if b > a])
    for m in sorted(res):
        print(f"m<={m}: RMSE {res[m]['rmse']:.2f}  sup {res[m]['sup']:.2f}  mean regret {res[m]['regret'].mean():.2f}"
              f"  max regret {res[m]['regret'].max():.2f}")

    if a.qubo:
        Q = load_window_qubo(a.qubo, a.qubo_key, a.window, a.npz, a.qubo_names)
        n = int(np.log2(len(f)))
        assert Q.shape == (n, n), f"Q is {Q.shape}, expected {(n, n)} -- check --window"
        est = compute_estimation(f, Q)
        print("\n--- Estimated QUBO vs least-squares quadratic (window) ---")
        print(f"calibration g = a(-E)+b : a={est['a']:.4g}  b={est['b']:.4g}")
        print(f"R^2   least-squares f<=2 : {est['r2_ls']:.3f}")
        print(f"R^2   estimated QUBO     : {est['r2_qubo']:.3f}")
        print(f"RMSE  total              : {est['rmse_total']:.2f} pts")
        print(f"  truncation  f - f<=2   : {est['rmse_trunc']:.2f} pts  ({100*est['share_trunc']:.1f}% of MSE)")
        print(f"  estimation  f<=2 - g   : {est['rmse_est']:.2f} pts  ({100*est['share_est']:.1f}% of MSE)")
        print("  estimation MSE by Walsh degree: " +
              "  ".join(f"deg{m} {100*v:.1f}%" for m, v in est["est_by_deg"].items()))
        print(f"  (Pythagoras check, relative gap: {est['pythagoras_gap']:.1e})")
        r = est["regret"]
        print(f"regret of estimated QUBO : mean {r.mean():.2f}  max {r.max():.2f}  "
              f"(least-squares quadratic: mean {res[2]['regret'].mean():.2f}  max {res[2]['regret'].max():.2f})")
        print("per size c: " + "  ".join(f"{c}:{v:.2f}" for c, v in zip(sizes, r)))

    if not a.no_plot:
        plot(sizes, res, a.out)