"""
src/data/loader.py

Generic tabular loader for the industrial-scale pipeline (thesis Chapter 6).

The industrial dataset used in the thesis is under a non-disclosure agreement
and is not distributed, nor is its column-specific cleaning code. This loader
reproduces the *generic* part of that preprocessing (thesis Table 5) for any
tabular classification dataset you provide:

    * rows with a missing target, and classes with < `min_support` samples, dropped
    * 60/20/20 stratified train/validation/test split, fixed seed
    * numeric columns: median imputation + standardisation (mu=0, sigma=1)
    * categorical columns: most-frequent imputation + one-hot encoding
      (unknown categories ignored)
    * SMOTE on the training split only, every class raised to the majority count
    * all transforms fitted on the training split only

Configure it through environment variables (or a `.env` file, see `.env.example`):

    DATA_PATH      path to a .csv / .parquet / .xlsx / .pkl table
    TARGET_COLUMN  name of the label column
"""

import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from src.data.models import Data
from src.visualization.plots import plot_class_distribution

load_dotenv()


def _read_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if ext in (".pkl", ".pickle"):
        return pd.read_pickle(path)
    raise ValueError(f"Unsupported data file type: {path}")


def _balance(X, y, k_neighbors: int = 15):
    """SMOTE up to the majority class. Applied to the TRAIN split only."""
    unique, counts = np.unique(y, return_counts=True)
    if counts.min() <= k_neighbors:
        # SMOTE needs k_neighbors+1 samples per class; top up tiny classes first
        target = k_neighbors + 1
        strategy = {int(u): target for u, c in zip(unique, counts) if c < target}
        X, y = RandomOverSampler(sampling_strategy=strategy,
                                 random_state=42).fit_resample(X, y)
    try:
        unique, counts = np.unique(y, return_counts=True)
        target = int(counts.max())
        strategy = {int(u): target for u, c in zip(unique, counts) if c < target}
        return SMOTE(sampling_strategy=strategy, random_state=42,
                     k_neighbors=k_neighbors).fit_resample(X, y)
    except Exception as e:
        print(f"[Loader] SMOTE failed ({e}). Falling back to RandomOverSampler.")
        return RandomOverSampler(random_state=42).fit_resample(X, y)


def _split_3way(X, y, train_ratio=0.6, val_ratio=0.2, random_state=42):
    """Stratified train/val/test split; ratios are fractions of the full data."""
    test_ratio = 1.0 - train_ratio - val_ratio
    if test_ratio <= 0:
        raise ValueError("train_ratio + val_ratio must be < 1")
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=random_state, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_ratio / (train_ratio + val_ratio),
        random_state=random_state, stratify=y_rest)
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_data(k_neighbors: int = 15, train_ratio: float = 0.6, val_ratio: float = 0.2,
              min_support: int = 10, data_path: str | None = None,
              target_column: str | None = None) -> Data:
    """Load, split, preprocess and balance a tabular dataset into a `Data` bundle."""
    data_path = data_path or os.environ.get("DATA_PATH")
    target_column = target_column or os.environ.get("TARGET_COLUMN")
    if not data_path or not target_column:
        raise RuntimeError(
            "Set DATA_PATH and TARGET_COLUMN (environment or .env) to run the "
            "industrial pipeline on your own dataset. The thesis dataset is "
            "not distributed. For the public benchmarks use "
            "`python main.py --mode compare_turati`.")

    print(f"[Loader] Loading {data_path} (target='{target_column}')...")
    df = _read_table(data_path)
    df = df.dropna(subset=[target_column])
    counts = df[target_column].value_counts()
    df = df[df[target_column].isin(counts[counts >= min_support].index)]

    y_raw = df[target_column].astype(str)
    X_raw = df.drop(columns=[target_column])

    label_encoder = LabelEncoder().fit(y_raw)
    y = label_encoder.transform(y_raw)

    X_tr, X_val, X_te, y_tr, y_val, y_te = _split_3way(
        X_raw, y, train_ratio=train_ratio, val_ratio=val_ratio)

    cat_cols = X_tr.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X_tr.columns if c not in cat_cols]

    num_imp = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    cat_imp = SimpleImputer(strategy="most_frequent")
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False) if cat_cols else None

    def transform(X, fit=False):
        parts = []
        if num_cols:
            Xn = X[num_cols]
            parts.append(scaler.fit_transform(num_imp.fit_transform(Xn)) if fit
                         else scaler.transform(num_imp.transform(Xn)))
        if cat_cols:
            Xc = X[cat_cols].astype(str)
            parts.append(ohe.fit_transform(cat_imp.fit_transform(Xc)) if fit
                         else ohe.transform(cat_imp.transform(Xc)))
        return np.hstack(parts).astype(np.float64)

    X_train_real = transform(X_tr, fit=True)
    X_val_p, X_test_p = transform(X_val), transform(X_te)
    X_train, y_train = _balance(X_train_real, y_tr, k_neighbors)

    artifacts = {
        "label_encoder": label_encoder,
        "ohe": ohe,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "scaler": scaler,
        "input_dim": X_train.shape[1],
        "output_dim": len(label_encoder.classes_),
    }

    plot_class_distribution({
        "Train (balanced)": y_train,
        "Val (real)": y_val,
        "Test (external)": y_te,
    })
    print(f"[Loader] train={X_train.shape} val={X_val_p.shape} test={X_test_p.shape}")

    return Data(
        X_train=X_train, y_train=y_train,
        X_test=X_val_p, y_test=y_val,            # legacy alias -> validation
        X_val=X_val_p, y_val=y_val,              # wrapper (candidate re-ranking) split
        X_train_real=X_train_real, y_train_real=y_tr,
        X_test_real=X_test_p, y_test_real=y_te,  # held-out test, touched once
        artifacts=artifacts,
    )
