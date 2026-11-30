"""
src/pipeline/openml_runner.py

Runs the CVQA / GA / SHAP comparison on OpenML classification datasets:
the seven datasets of Turati et al. (thesis Section 5.6) by default, or any
OpenML dataset given by name or ID.
"""

import copy
import json
import math
import os
import time
import traceback
from datetime import datetime

import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.data.models import Data
from src.data.openml_loader import ALL_TURATI_DATASETS, load_openml_dataset
from src.pipeline.runner import run_compare_static

OUT_DIR = "outputs/openml"


def _build_model(dataset, **load_kwargs):
    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = \
        load_openml_dataset(dataset, **load_kwargs)

    le = LabelEncoder().fit(y_train)
    artifacts = {
        "label_encoder": le,
        "ohe":           None,
        "cat_cols":      [],
        "num_cols":      list(feature_names),
        "scaler":        None,
        "input_dim":     X_train.shape[1],
        "output_dim":    len(le.classes_),
    }
    model = Data(
        X_train      = X_train,  y_train      = y_train,
        X_test       = X_val,    y_test       = y_val,    # legacy alias -> val
        X_val        = X_val,    y_val        = y_val,    # wrapper selects here
        X_train_real = X_train,  y_train_real = y_train,
        X_test_real  = X_test,   y_test_real  = y_test,   # touched once
        artifacts    = artifacts,
    )
    return model, feature_names


def run_compare_openml(cfg: dict, dataset, k: int | None = None, **load_kwargs) -> dict:
    """Run one dataset. k defaults to ceil(n/2), as in Turati et al."""
    print(f"\n[OpenML] Loading dataset: '{dataset}'")
    model, feature_names = _build_model(dataset, **load_kwargs)
    n = len(feature_names)
    print(f"[OpenML] train={model.X_train.shape[0]} val={model.X_val.shape[0]} "
          f"test={model.X_test_real.shape[0]}  features={n}")

    cfg = copy.deepcopy(cfg)
    cfg["sweep"]["target_k"] = k if k is not None else math.ceil(0.5 * n)
    if not 0 < cfg["sweep"]["target_k"] <= n:
        raise ValueError(f"k={cfg['sweep']['target_k']} outside 1..{n}")
    print(f"[OpenML] target_k = {cfg['sweep']['target_k']} of {n} features")

    return run_compare_static(cfg, model_override=model)


def run_compare_openml_all(cfg: dict, datasets=None, k: int | None = None,
                           **load_kwargs) -> pd.DataFrame:
    """
    Loop over datasets (default: the Turati seven), write CSV + config + summary.
    A failure on one dataset is recorded and the loop continues.
    """
    datasets = list(datasets or ALL_TURATI_DATASETS)
    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    qcfg, ocfg, vcfg = cfg.get("qubo", {}), cfg.get("optimizer", {}), cfg.get("cvqa", {})
    run_meta = {
        "qubo_lambda":      qcfg.get("lambda"),
        "qubo_formulation": qcfg.get("formulation"),
        "cvqa_layers":      vcfg.get("layers"),
        "cvqa_na":          vcfg.get("na"),
        "n_experiments":    ocfg.get("number_of_experiments"),
        "maxiter":          ocfg.get("maxiter"),
        "n_measurements":   ocfg.get("n_measurements"),
    }

    rows = []
    for name in datasets:
        print("\n" + "=" * 60 + f"\n OPENML BENCHMARK: {name}\n" + "=" * 60)
        t0 = time.time()
        try:
            res = run_compare_openml(cfg, name, k=k, **load_kwargs)
            row = {"dataset": name, "status": "ok", **run_meta}
            for key, v in res.items():
                row[key] = json.dumps(v) if isinstance(v, (list, dict)) else v
        except Exception as e:
            print(f"[OpenML] {name} FAILED: {e}")
            traceback.print_exc()
            row = {"dataset": name, "status": f"failed: {e}", **run_meta}
        row["wall_time"] = round(time.time() - t0, 2)
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df[[c for c in df.columns if not c.endswith("_pool")]]  # pools bloat the file

    csv_path = os.path.join(OUT_DIR, f"results_{stamp}.csv")
    df.to_csv(csv_path, index=False)
    cfg_path = os.path.join(OUT_DIR, f"config_{stamp}.json")
    with open(cfg_path, "w") as f:
        json.dump({**cfg, "load_kwargs": load_kwargs, "k": k}, f, indent=2, default=str)
    txt_path = os.path.join(OUT_DIR, f"summary_{stamp}.txt")
    _write_summary(df, run_meta, txt_path)

    print(f"\n[OpenML] CSV     -> {csv_path}\n[OpenML] config  -> {cfg_path}"
          f"\n[OpenML] summary -> {txt_path}")
    return df


def _write_summary(df: pd.DataFrame, run_meta: dict, path: str) -> None:
    """Human-readable table, one block per evaluator."""
    arms = ["cvqa", "ga", "shap"]
    blocks = [("RF", "{a}_f1"), ("SVM-RBF", "{a}_svm_rbf_f1"), ("SVM-QSVM", "{a}_svm_qsvm_f1")]
    with open(path, "w") as f:
        f.write(f"OPENML BENCHMARK RESULTS\ngenerated: {datetime.now().isoformat(timespec='seconds')}\n\n")
        f.write("QUBO / solver configuration\n")
        for key, v in run_meta.items():
            f.write(f"  {key:<20} {v}\n")
        f.write("\n")
        for label, tmpl in blocks:
            cols = [tmpl.format(a=a) for a in arms]
            if not any(c in df.columns for c in cols):
                continue
            f.write(f"--- macro-F1, {label} evaluator ---\n")
            f.write(f"{'dataset':<28} {'k':>4} " + "".join(f"{a.upper():>10}" for a in arms) + "\n")
            for _, r in df.iterrows():
                k = r.get("target_k")
                k = str(int(k)) if isinstance(k, (int, float)) and k == k else "--"
                line = f"{str(r['dataset']):<28} {k:>4} "
                for c in cols:
                    v = r.get(c)
                    line += f"{v:>10.4f}" if isinstance(v, float) and v == v else f"{'--':>10}"
                f.write(line + "\n")
            f.write("\n")
