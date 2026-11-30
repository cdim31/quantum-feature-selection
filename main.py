"""
main.py - entry point of the feature-selection pipeline.

Usage:
    # OpenML datasets: the seven of Turati et al. (thesis Section 5.6) by default,
    # or any OpenML classification dataset by name or ID
    python main.py --mode compare_openml
    python main.py --mode compare_openml --dataset wine vehicle
    python main.py --mode compare_openml --dataset 1464 --target Class --k 5
    python main.py --mode compare_openml --dataset adult --missing impute --subsample 20000

    # Industrial-scale pipeline on your own tabular data (set DATA_PATH / TARGET_COLUMN)
    python main.py --config config/params.yaml --mode baseline
    python main.py --config config/params.yaml --mode compare

See src/pipeline/runner.py for the full list of modes.
"""

import argparse

import yaml

from src.pipeline.openml_runner import run_compare_openml_all
from src.pipeline.runner import MODES, run

OPENML_MODES = ["compare_openml", "compare_turati"]  # compare_turati: legacy alias


def main():
    parser = argparse.ArgumentParser(description="Hybrid quantum feature selection")
    parser.add_argument("--config", default="config/params.yaml", help="YAML config file")
    parser.add_argument("--mode", default="compare", choices=MODES + OPENML_MODES,
                        help="pipeline to run")

    g = parser.add_argument_group("OpenML options (--mode compare_openml)")
    g.add_argument("--dataset", nargs="+", default=None,
                   help="OpenML dataset name(s) or ID(s); default: the seven Turati datasets")
    g.add_argument("--target", default=None,
                   help="target column (default: the dataset's default target)")
    g.add_argument("--k", type=int, default=None, help="subset size (default: ceil(n/2))")
    g.add_argument("--missing", choices=["drop", "impute"], default="drop",
                   help="rows with missing features: drop (Turati setup) or impute")
    g.add_argument("--subsample", type=int, default=None, help="random subsample size")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print(f"[Main] Config : {args.config}\n[Main] Mode   : {args.mode}")

    if args.mode in OPENML_MODES:
        run_compare_openml_all(cfg, datasets=args.dataset, k=args.k, target=args.target,
                               missing=args.missing, subsample=args.subsample)
    else:
        run(cfg, mode=args.mode)


if __name__ == "__main__":
    main()
