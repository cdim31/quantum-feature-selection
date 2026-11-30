"""
benchmark.py - Max-Cut and Subset Sum benchmarks of the variational solvers
(thesis Sections 3.7 and 3.8.4).

Usage:
    python benchmark.py --mode subset-sum
    python benchmark.py --mode max-cut
    python benchmark.py (run both)
"""

import argparse

from src.pipeline.benchmarks.max_cut import run_max_cut
from src.pipeline.benchmarks.subset_sum import run_subset_sum

def main():
    parser = argparse.ArgumentParser(description="Max-Cut / Subset Sum benchmarks")
    parser.add_argument(
        "--mode",
        choices=["subset-sum", "max-cut", "all"],
        default="all",
        help="Problem to run (default: both)"
    )
    args = parser.parse_args()


    # ── Route to correct pipeline ───────────────────────────────────────
    if "subset-sum" in args.mode and "max-cut" not in args.mode:
        print("="*60)
        print("Subset Sum")
        print("="*60)
        run_subset_sum()
    elif "subset-sum" not in args.mode and "max-cut" in args.mode:
        print("="*60)
        print("Max Cut")
        print("="*60)
        run_max_cut()
    else:
        print("="*60)
        print("[1/2] Subset Sum")
        print("="*60)
        run_subset_sum()

        print("\n")

        print("="*60)
        print("[2/2] Max Cut")
        print("="*60)
        run_max_cut()


if __name__ == "__main__":
    main()