#!/usr/bin/env python3
"""
Walsh-basis truncation fidelity of macro-F1 (thesis Section 6.4, Figure 38).

Input A (preferred, fully reproducible from the saved evaluations):
  --f results.npz        with key  f      : (2^n,) macro-F1 of every subset of the window,
                                           index = bitmask (bit i set <=> feature i selected)
                         optional  f_rep  : (2^n,) a second, independently seeded evaluation
                                           -> noise sigma estimated as std(f - f_rep)/sqrt(2)
  --sigma S              noise std if f_rep is not available
  --empty VALUE          override f(empty set) (e.g. majority-class macro-F1); default: as stored

Input B (only the already-computed shares):
  --shares 0.697,0.198,0.076,...   W_1..W_n     --sigma S --var V   (V = Var(f), for the floor)

Output: walsh_truncation.pdf / .png + printed table.

Method
  s_i = (-1)^{x_i},  chi_T = prod_{i in T} s_i  (orthonormal under the uniform measure)
  f_hat(T) = 2^-n sum_x f(x) chi_T(x)            (fast Walsh-Hadamard transform)
  W_m  = sum_{|T|=m} f_hat(T)^2 / Var(f)         (Parseval: sum_m W_m = 1)
  R2_m = sum_{j<=m} W_j                           (best degree-<=m least-squares fit)
  noise floor per degree = sigma^2 C(n,m) / 2^n / Var(f)
  uncertainty: parametric bootstrap, f + N(0, sigma^2), 95% percentile band.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from math import comb

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.helpers.mobius import popcount, walsh_hadamard  # noqa: E402


def degree_shares(f, n, pc):
    fh = walsh_hadamard(f, normalize=True)
    power = fh ** 2
    var = power[1:].sum()
    W = np.array([power[pc == m].sum() for m in range(1, n + 1)]) / var
    return W, var


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f")
    ap.add_argument("--shares")
    ap.add_argument("--sigma", type=float)
    ap.add_argument("--var", type=float, help="Var(f), needed with --shares for the noise floor")
    ap.add_argument("--empty", type=float)
    ap.add_argument("--key", help="array in the npz holding f over all 2^n subsets (bitmask index)")
    ap.add_argument("--rep-key", help="second independent evaluation of the same subsets")
    ap.add_argument("--mobius", action="store_true",
                    help="the --key array holds Moebius coefficients c_T, not f; convert with f(S)=sum_{T<=S} c_T")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--evaluator", default="Random Forest")
    ap.add_argument("--out", default="walsh_truncation")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    lo = hi = None
    if args.f:
        D = np.load(args.f, allow_pickle=True)
        print("arrays in file:")
        for k in D.files:
            a = D[k]
            print(f"  {k:24s} shape={a.shape} dtype={a.dtype}")
        pow2 = [k for k in D.files if D[k].ndim == 1 and len(D[k]) >= 8 and (len(D[k]) & (len(D[k]) - 1)) == 0]
        key = args.key
        if key is None:
            pref = [k for k in ("f", "f_signal", "f_mean", "scores", "f_A", "fA", "f_hat") if k in pow2]
            if not pref:
                raise SystemExit("No obvious f array. Re-run with --key <name> (one of the length-2^n arrays above)"
                                 " and --mobius if it holds Moebius coefficients.")
            key = pref[0]
        print(f"using f = '{key}'" + (" (Moebius -> f)" if args.mobius else ""))
        f = D[key].astype(float)
        if args.mobius:
            N = int(np.log2(len(f)))
            for i in range(N):                     # zeta transform over the subset lattice
                bit = 1 << i
                idx = np.arange(len(f))
                sel = (idx & bit) != 0
                f[sel] += f[idx[sel] ^ bit]
        n = int(np.log2(len(f)))
        assert 2 ** n == len(f), "f must have length 2^n"
        if args.empty is not None:
            f[0] = args.empty
        sigma = args.sigma
        rep = args.rep_key or next((k for k in ("f_rep", "f_B", "fB") if k in D.files), None)
        if rep is not None:
            sigma = np.std(f - D[rep].astype(float)) / np.sqrt(2)
            print(f"sigma from '{rep}': {sigma:.3e}")
        pc = popcount(n)
        W, var = degree_shares(f, n, pc)
        if sigma:
            B = np.array([degree_shares(f + rng.normal(0, sigma, f.shape), n, pc)[0]
                          for _ in range(args.boot)])
            R = np.cumsum(B, 1)
            lo, hi = np.percentile(R, 2.5, 0), np.percentile(R, 97.5, 0)
    else:
        W = np.array([float(v) for v in args.shares.split(",")])
        W = W / W.sum()
        n, sigma, var = len(W), args.sigma, args.var

    m = np.arange(1, n + 1)
    R2 = np.cumsum(W)
    floor = None
    if sigma and var:
        floor = sigma ** 2 * np.array([comb(n, k) for k in m]) / 2 ** n / var

    # ---------------------------------------------------------- table
    print(f"n = {n}, sigma = {sigma}, Var(f) = {var}")
    print(" m      W_m      R2<=m    floor_m    W_m/floor   boot95 half-width")
    for k in range(n):
        fl = floor[k] if floor is not None else np.nan
        hw = (hi[k] - lo[k]) / 2 if lo is not None else np.nan
        print(f"{m[k]:2d}  {W[k]:9.4%}  {R2[k]:8.4f}  {fl:9.2e}  "
              f"{W[k]/fl if floor is not None else np.nan:9.1f}   {hw:12.5f}")
    if lo is not None:
        print(f"bootstrap 95% interval: half-width <= {np.max((hi - lo) / 2):.4f} at every m "
              f"-- too narrow to draw, quote it in the caption instead")

    # ---------------------------------------------------------- figure
    # Paper style, matching plot_cost_cdf / energy_landscape_rbf: serif/STIX
    # fonts, thin black spines, inward ticks on all four sides, framed legend.
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.axisbelow": True,
    })
    # Same blue as the CVQA series elsewhere in the thesis; the floor/annotation
    # grays are ink tints, so nothing but the data carries a hue.
    SIG, INK, MUTED = "#1f5f9e", "#000000", "#6e6e6e"

    mpl.rcParams["hatch.linewidth"] = 1.1
    mpl.rcParams["hatch.color"] = "white"

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.2), dpi=200)
    fig.patch.set_facecolor("white")
    for ax in (a1, a2):
        ax.set_facecolor("white")
        ax.grid(True, color="0.85", linewidth=0.5, zorder=0)
        ax.tick_params(axis="both", labelsize=8.5, colors=INK, length=3,
                        width=0.8, top=True, right=True)
        for spine in ax.spines.values():
            spine.set_color(INK)
            spine.set_linewidth(0.8)

    def _frame(legend):
        legend.get_frame().set_linewidth(0.6)
        for text in legend.get_texts():
            text.set_color(INK)
        return legend

    # (a) variance share per degree.
    # Each bar is split at its own noise floor: the hatched base is the part of
    # the bar that evaluator noise alone would produce, the solid blue above it
    # is signal. Reading "how far the bar rises out of the hatching" is more
    # direct than comparing every bar against a dashed line drawn across them.
    y_bottom = min(W[W > 0].min(), floor.min() if floor is not None else np.inf) / 4
    a1.set_yscale("log")
    a1.set_ylim(y_bottom, 6.0)
    a1.bar(m, W - y_bottom, bottom=y_bottom, width=0.66, color=SIG,
           edgecolor=INK, linewidth=0.6, zorder=2, label="Signal")
    if floor is not None:
        noise_top = np.minimum(floor, W)
        a1.bar(m, noise_top - y_bottom, bottom=y_bottom, width=0.66,
               facecolor=SIG, edgecolor=INK, linewidth=0.6,
               hatch="/////", zorder=3, label="Noise")
        h, l = a1.get_legend_handles_labels()
        _frame(a1.legend(h, l, loc="upper right", fontsize=8.5, frameon=True,
                          edgecolor=INK, fancybox=False, framealpha=1.0))
    for k in range(min(3, n)):
        a1.text(m[k], W[k] * 1.5, f"{W[k]:.1%}", ha="center", va="bottom",
                fontsize=8.5, color=INK)
    a1.set_xticks(m)
    a1.set_xlim(0.5, n + 0.5)
    a1.set_xlabel("Interaction degree", color=INK, fontsize=10)
    a1.set_ylabel("Share of macro-F1 variance", color=INK, fontsize=10)
    a1.set_title("(a) Variance by interaction degree", loc="left",
                 color=INK, fontsize=10, pad=6)

    # (b) cumulative fidelity
    # a2.axvspan(0.5, 2.5, color=BAND, zorder=0, lw=0)
    # The bootstrap 95% interval is not drawn: its half-width is < 0.002 at
    # every m, i.e. thinner than the marker. It is printed in the table above
    # and belongs in the caption as a number, not as an invisible ribbon.
    a2.step(m, R2, "-", color=SIG, lw=1.4, alpha=0.9, zorder=2)
    a2.scatter(m, R2, s=34, c=SIG, marker="o", edgecolor=INK, linewidth=0.7,
               zorder=3)
    ylo = max(0.0, np.floor((R2[0] - 0.08) * 10) / 10)
    span = 1.01 - ylo
    for k, lab, dx, dy in ((2, "QUBO (degree \u2264 2)", 0.35, -0.30),
                       (3, "HUBO (degree \u2264 3)", 1.10, -0.14)):
        if k <= n:
            a2.annotate(f"{lab}: {R2[k-1]:.3f}", (k, R2[k-1]),
                        xytext=(k + dx, R2[k-1] + dy * span),
                        fontsize=8.5, color=INK,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    a2.set_xticks(m)
    a2.set_xlim(0.5, n + 0.5)
    a2.set_ylim(ylo, 1.01)
    a2.set_xlabel("Truncation degree", color=INK, fontsize=10)
    a2.set_ylabel("Cumulative variance explained", color=INK, fontsize=10)
    a2.set_title("(b) Fidelity of low-degree truncation", loc="left",
                 color=INK, fontsize=10, pad=6)


    fig.suptitle(
        f"Walsh decomposition of {args.evaluator} macro-F1 "
        f"over a {n}-feature window ({2**n} subsets)",
        color=INK, fontsize=11, y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    print(f"f_mean{f[1:].mean()}")
    fig.savefig(args.out + ".pdf", facecolor="white", bbox_inches="tight")
    fig.savefig(args.out + ".png", dpi=300, facecolor="white", bbox_inches="tight")
    print(f"saved {args.out}.pdf / .png")


if __name__ == "__main__":
    main()