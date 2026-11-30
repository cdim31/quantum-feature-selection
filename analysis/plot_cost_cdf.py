"""
Cumulative distribution of QUBO cost of each solver's candidates against
uniformly sampled feasible subsets (thesis Section 6.6, Figure 45).

Usage (from the repo root):
    python analysis/plot_cost_cdf.py --qubo outputs/results/q.npy \
        --costs outputs/results/costs_cvqa.npy outputs/results/costs_ga.npy \
                outputs/results/costs_shap.npy \
        --labels CVQA GA SHAP [--gurobi-cost -3.8646]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from src.visualization.plots import plot_cost_cdf  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--qubo", required=True, help="QUBO matrix (.npy)")
    ap.add_argument("--costs", nargs="+", required=True, help="one .npy of candidate costs per arm")
    ap.add_argument("--labels", nargs="+", required=True, help="arm names, same order as --costs")
    ap.add_argument("--gurobi-cost", type=float, default=None, help="certified QUBO minimum, if known")
    ap.add_argument("--n-random", type=int, default=10_000)
    a = ap.parse_args()
    if len(a.costs) != len(a.labels):
        ap.error("--costs and --labels must have the same length")

    qubo = np.load(a.qubo)
    arm_costs = {lab: np.load(path) for lab, path in zip(a.labels, a.costs)}
    plot_cost_cdf(qubo, arm_costs, n_random=a.n_random, seed=0, gurobi_cost=a.gurobi_cost)


if __name__ == "__main__":
    main()
