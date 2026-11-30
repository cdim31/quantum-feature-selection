"""
openml_loader.py
================
Loads any classification dataset from OpenML (https://www.openml.org) into
the train / validation / test splits the pipeline expects:

    (X_train, X_val, X_test, y_train, y_val, y_test, feature_names)

A dataset is addressed by its OpenML name ("wine") or numeric ID (187).
Defaults reproduce the setup of Turati et al. (2022) used for the thesis
validation (Section 5.6); the options make it usable on larger, messier tables.

Preprocessing
    * +/-inf -> NaN; rows with a missing target dropped
    * missing features: rows dropped (`missing="drop"`, Turati setup) or
      median / most-frequent imputation (`missing="impute"`)
    * optional random subsampling to `subsample` rows
    * classes with fewer than `min_support` samples dropped (stratified
      splitting needs them)
    * numeric columns standardised, categorical columns ordinal-encoded
      (one column per original feature, so n matches the dataset's feature count)
    * stratified split: test = `test_size`, validation = `val_size` of the rest

Usage:
    from src.data.openml_loader import load_openml_dataset
    X_tr, X_val, X_te, y_tr, y_val, y_te, names = load_openml_dataset("wine")
    ... = load_openml_dataset(1464, target="Class", subsample=20000)

    python -m src.data.openml_loader wine 187 vehicle      # quick summary table
"""
from __future__ import annotations

import os
import pickle
import sys
from typing import List, Tuple, Union

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler

load_dotenv()

CACHE_DIR = os.environ.get("PROCESSED_FOLDER", ".openml_cache")

# The seven datasets of Turati et al. (2022), OpenML names.
ALL_TURATI_DATASETS = [
    "iris",
    "car",                        # 'cars1' in Turati's paper
    "led-display-domain-7digit",
    "breast-w",                   # 9-feature Wisconsin breast-cancer set
    "wine",
    "vehicle",
    "thyroid-ann",
]

DatasetRef = Union[str, int]
Split = Tuple[np.ndarray, np.ndarray, np.ndarray,
              np.ndarray, np.ndarray, np.ndarray, List[str]]


def _as_ref(dataset: DatasetRef) -> DatasetRef:
    """'187' -> 187 (OpenML data_id); anything else stays a name."""
    if isinstance(dataset, str) and dataset.strip().isdigit():
        return int(dataset)
    return dataset


def _fetch_openml_raw(dataset: DatasetRef, target: str | None = None,
                      version: Union[int, str] = "active") -> Tuple[pd.DataFrame, pd.Series]:
    """Fetch raw (X, y) from OpenML, cached on disk after the first download."""
    dataset = _as_ref(dataset)
    key = f"{'id' if isinstance(dataset, int) else 'name'}_{dataset}_{version}_{target or 'default'}"
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, key.replace("/", "_") + ".pkl")
    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            return pickle.load(f)

    from sklearn.datasets import fetch_openml

    print(f"[openml_loader] Fetching '{dataset}' from OpenML (first run only)...")
    ref = {"data_id": dataset} if isinstance(dataset, int) else {"name": dataset, "version": version}
    # Fetch the whole frame and split the target ourselves: tolerates missing
    # labels and lets the caller pick any column as the target.
    bunch = fetch_openml(**ref, as_frame=True, parser="auto", target_column=None)
    df = bunch.frame if bunch.frame is not None else bunch.data
    target = target or (bunch.details or {}).get("default_target_attribute")
    if not target or target not in df.columns:
        raise ValueError(
            f"No usable target for OpenML dataset '{dataset}'. Pass target=<column>; "
            f"columns: {list(df.columns)[:20]}{' ...' if df.shape[1] > 20 else ''}")
    y = df[target]
    X = df.drop(columns=[target])

    with open(cache_file, "wb") as f:
        pickle.dump((X, y), f)
    return X, y


def _clean(X: pd.DataFrame, y: pd.Series, missing: str, subsample: int | None,
           min_support: int, random_state: int) -> Tuple[pd.DataFrame, pd.Series]:
    X = X.replace([np.inf, -np.inf], np.nan)

    keep = y.notna() & (y.astype(str).str.strip() != "")
    X, y = X.loc[keep], y.loc[keep]

    if missing == "drop":
        keep = X.notna().all(axis=1)
        X, y = X.loc[keep], y.loc[keep]
    elif missing != "impute":
        raise ValueError("missing must be 'drop' or 'impute'")

    if subsample and len(X) > subsample:
        idx = X.sample(n=subsample, random_state=random_state).index
        X, y = X.loc[idx], y.loc[idx]
        print(f"[openml_loader] Subsampled to {subsample} rows.")

    counts = y.astype(str).value_counts()
    rare = counts[counts < min_support].index
    if len(rare):
        print(f"[openml_loader] Dropping {len(rare)} class(es) with < {min_support} samples.")
        keep = ~y.astype(str).isin(rare)
        X, y = X.loc[keep], y.loc[keep]

    if len(X) == 0 or y.nunique() < 2:
        raise ValueError("Fewer than two classes left after cleaning; "
                         "try missing='impute' or a larger subsample.")
    return X, y


def _encode(X: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """Standardise numeric columns, ordinal-encode categorical ones."""
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    parts, names = [], []
    if num_cols:
        Xn = SimpleImputer(strategy="median").fit_transform(X[num_cols])  # no-op after 'drop'
        parts.append(StandardScaler().fit_transform(Xn))
        names.extend(num_cols)
    if cat_cols:
        Xc = SimpleImputer(strategy="most_frequent").fit_transform(X[cat_cols].astype(object))
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        parts.append(enc.fit_transform(Xc.astype(str)))
        names.extend(cat_cols)
    return (np.hstack(parts) if parts else np.zeros((len(X), 0))), [str(n) for n in names]


def load_openml_dataset(
    dataset: DatasetRef,
    target: str | None = None,
    version: Union[int, str] = "active",
    test_size: float = 0.30,
    val_size: float = 0.20,
    missing: str = "drop",
    subsample: int | None = None,
    min_support: int = 10,
    random_state: int = 42,
) -> Split:
    """
    Load and preprocess one OpenML classification dataset.

    `val_size` is a fraction of what remains after the test split; the
    validation split is used only by the wrapper that re-ranks candidate
    subsets, so the test split is touched once.
    """
    X_raw, y_raw = _fetch_openml_raw(dataset, target=target, version=version)
    X_raw, y_raw = _clean(X_raw, y_raw, missing, subsample, min_support, random_state)

    X, feature_names = _encode(X_raw)
    y = LabelEncoder().fit_transform(y_raw.astype(str))

    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_size, random_state=random_state, stratify=y_rest)
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_names


def dataset_summary(dataset: DatasetRef, **kwargs) -> dict:
    X_tr, X_val, X_te, y_tr, _, _, names = load_openml_dataset(dataset, **kwargs)
    return {"name": str(dataset), "n_samples": len(X_tr) + len(X_val) + len(X_te),
            "n_features": len(names), "n_classes": len(np.unique(y_tr))}


if __name__ == "__main__":
    datasets = sys.argv[1:] or ALL_TURATI_DATASETS
    print(f"{'Dataset':<30} {'n_samples':>10} {'n_feat':>8} {'n_class':>8}")
    print("-" * 60)
    for ds in datasets:
        try:
            i = dataset_summary(ds)
            print(f"{i['name']:<30} {i['n_samples']:>10} {i['n_features']:>8} {i['n_classes']:>8}")
        except Exception as e:
            print(f"{ds:<30} ERROR: {e}")
