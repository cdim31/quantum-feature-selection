"""CLI: summarize a multi-seed results CSV (see src/pipeline/runner.py).

Default CI is a bootstrap percentile interval: it resamples only from the
observed values, so the reported bound can never exceed what the data
actually produced (unlike a normal-theory t-interval, which can happily
report a CI above 1.0 for bounded accuracy/F1 data when n is small and
variance is high). Pass --method t for the old t-interval behavior.

Usage:
    python -m src.evaluation.summarize outputs/results/sweep_results_multiseed_qsvm.csv
    python -m src.evaluation.summarize <csv> --confidence 0.90
    python -m src.evaluation.summarize <csv> --method t --no-clip
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

# metric columns look like:
#   <arm>_accuracy / <arm>_f1                      (e.g. plain RF eval)
#   <arm>_svm_<mode>_accuracy / <arm>_svm_<mode>_f1 (e.g. cvqa_svm_qsvm_accuracy)
_COL_RE = re.compile(r"^(?P<arm>[a-z0-9]+)(?:_svm_(?P<mode>[a-z0-9]+))?_(?P<metric>accuracy|f1)$")

_N_BOOT = 10_000
_RNG_SEED = 0


def _bootstrap_ci(vals: np.ndarray, confidence: float) -> tuple[float, float]:
    rng = np.random.default_rng(_RNG_SEED)
    n = len(vals)
    boot_means = rng.choice(vals, size=(_N_BOOT, n), replace=True).mean(axis=1)
    alpha = 1 - confidence
    lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _summarize(values: np.ndarray, confidence: float, method: str,
               clip: tuple[float, float] | None) -> dict:
    vals = np.asarray(values, dtype=float)
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    vmin, vmax = float(np.min(vals)), float(np.max(vals))

    if len(vals) > 1 and std > 0:
        if method == "bootstrap":
            ci_lo, ci_hi = _bootstrap_ci(vals, confidence)
        else:
            ci_lo, ci_hi = stats.t.interval(confidence, len(vals) - 1, loc=mean, scale=stats.sem(vals))
            ci_lo, ci_hi = float(ci_lo), float(ci_hi)
    else:
        ci_lo, ci_hi = mean, mean

    if clip is not None:
        lo, hi = clip
        ci_lo, ci_hi = max(ci_lo, lo), min(ci_hi, hi)

    return {"mean": mean, "std": std, "ci_lo": ci_lo, "ci_hi": ci_hi,
            "min": vmin, "max": vmax, "n": len(vals)}


def _discover_blocks(columns: list[str]) -> dict[str, dict[str, list[str]]]:
    """block name -> {arm: [accuracy_col, f1_col]}"""
    blocks: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(dict))
    for col in columns:
        m = _COL_RE.match(col)
        if not m:
            continue
        arm, mode, metric = m.group("arm"), m.group("mode"), m.group("metric")
        block = f"SVM-{mode.upper()}" if mode else "PLAIN"
        blocks[block][arm.upper()][metric] = col
    return blocks


def summarize_csv(path: str, confidence: float = 0.95, method: str = "bootstrap",
                   no_clip: bool = False) -> None:
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]

    blocks = _discover_blocks(list(df.columns))
    if not blocks:
        print("No recognizable <arm>[_svm_<mode>]_accuracy/_f1 columns found.")
        return

    # t-intervals are normal-theory and can land outside [0, 1]; clip unless asked not to.
    # Bootstrap intervals are already bounded by the observed data, so clipping is a no-op.
    clip = None if no_clip else (0.0, 1.0)

    print("=" * 92)
    print(f"SUMMARY OVER {len(df)} SEEDS ({int(confidence * 100)}% CI, method={method})")
    for block, arms in blocks.items():
        print("-" * 92)
        print(block)
        for arm, cols in arms.items():
            if "accuracy" not in cols or "f1" not in cols:
                continue
            a = _summarize(df[cols["accuracy"]].values, confidence, method, clip)
            f = _summarize(df[cols["f1"]].values, confidence, method, clip)
            flag = ""
            if a["n"] < 5:
                flag = f"  (!) only {a['n']} seeds -- CI is not reliable; observed acc range [{a['min']:.4f}, {a['max']:.4f}]"
            print(f"{arm:<12} Acc: {a['mean']:.4f} +/- {a['std']:.4f} "
                  f"[{a['ci_lo']:.4f}, {a['ci_hi']:.4f}]   "
                  f"F1: {f['mean']:.4f} +/- {f['std']:.4f} "
                  f"[{f['ci_lo']:.4f}, {f['ci_hi']:.4f}]{flag}")
    print("=" * 92)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", help="Path to a multi-seed results CSV")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--method", choices=["bootstrap", "t"], default="bootstrap",
                         help="CI method: 'bootstrap' (default, bounded by observed data) or 't' (normal-theory)")
    parser.add_argument("--no-clip", action="store_true",
                         help="Do not clip CI bounds to [0, 1] (only affects --method t)")
    args = parser.parse_args()
    summarize_csv(args.csv, confidence=args.confidence, method=args.method, no_clip=args.no_clip)


if __name__ == "__main__":
    main()
