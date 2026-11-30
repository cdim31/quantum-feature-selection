# # """
# # src/features/shap_selector.py

# # Responsible for:
# # XGBoost _ SHAP-based feature ranking
# # """
# # import numpy as np
# # import pandas as pd
# # import xgboost as xgb
# # import shap
# # from sklearn.preprocessing import LabelEncoder

# # def get_shap_importance(
# #     X_train: np.ndarray,
# #     y_train: np.ndarray,
# #     feature_names: list[str],
# # ) -> pd.DataFrame:
# #     """
# #     Train XGBoost and compute SHAP feature importances.

# #     Returns
# #     -------
# #     pd.DataFrame with columns ['feature', 'importance'] sorted descending.
# #     """
# #     print(f"[SHAP] Analyzing {len(feature_names)} features...")

# #     internal_le = LabelEncoder()
# #     y_encoded = internal_le.fit_transform(y_train)
# #     num_classes = len(internal_le.classes_)

# #     model = xgb.XGBClassifier(
# #         n_estimators=100,
# #         max_depth=6,
# #         learning_rate=0.1,
# #         objective="multi:softprob" if num_classes > 2 else "binary:logistic",
# #         eval_metric="mlogloss" if num_classes > 2 else "logloss"
# #     )
# #     model.fit(X_train, y_encoded)

# #     # SHAP values - try TreeExplainer first, fallback to PermutationExplainer
# #     try:
# #         print(f"[SHAP] Using TreeExplainer...")
# #         explainer = shap.TreeExplainer(model.get_booster())
# #         shap_values = explainer.shap_values(X_train)
# #     except Exception as e:
# #         print(f"[SHAP] TreeExplainer failed ({e}). Using PermutationExplainer...")
# #         X_sample = X_train[:50]
# #         masker = shap.maskers.Independent(data=X_sample)
# #         explainer = shap.Explainer(model.predict_proba, masker=masker)
# #         shap_values = explainer(X_train[:200]).values
# #         if len(shap_values.shape):
# #             shap_values = [shap_values[:,:,i] for i in range(shap_values.shape[2])]

# #         # Aggregate across classes
# #         if isinstance(shap_values, list):
# #             mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
# #         else:
# #             mean_abs = np.abs(shap_values).mean(axis=0)
        
# #         df = pd.DataFrame({"feature": feature_names, "importance": mean_abs})

# #         return df.sort_values("importance", ascending=False).reset_index(drop=True)
    


"""
src/features/shap_selector.py

Direct SHAP extraction on the fully expanded OHE feature space.
No grouping. Provides exact relevance scores for the QUBO diagonal.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import LabelEncoder
from dotenv import load_dotenv

load_dotenv()
PLOTS_DIR = os.environ.get("PLOTS_DIR", "outputs/plots")


def get_shap_importance(X_train, y_train, artifacts):
    """
    Trains XGBoost and computes SHAP values directly on the expanded OHE space.

    Parameters
    ----------
    X_train   : np.ndarray
    y_train   : np.ndarray
    artifacts : dict — must contain 'num_cols', 'ohe', 'cat_cols'

    Returns
    -------
    pd.DataFrame with columns ['feature', 'importance'], sorted descending.
    """
    num_cols = list(artifacts['num_cols'])
    ohe      = artifacts.get('ohe')

    raw_cat_cols = artifacts.get('cat_cols', [])
    if hasattr(raw_cat_cols, 'tolist'):
        cat_cols = raw_cat_cols.tolist()
    else:
        cat_cols = list(raw_cat_cols)

    # 1. Generate exact expanded feature names
    if ohe and len(cat_cols) > 0:
        try:
            cat_feature_names = ohe.get_feature_names_out(cat_cols)
        except AttributeError:
            cat_feature_names = ohe.get_feature_names(cat_cols)
        feature_names = num_cols + list(cat_feature_names)
    else:
        feature_names = num_cols

    print(f"\n[SHAP] Analyzing {len(feature_names)} features in pure OHE space...")
    print("[SHAP] Training XGBoost...")

    internal_le   = LabelEncoder()
    y_encoded     = internal_le.fit_transform(y_train)
    num_classes   = len(internal_le.classes_)

    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        objective='multi:softprob' if num_classes > 2 else 'binary:logistic',
        eval_metric='mlogloss' if num_classes > 2 else 'logloss',
    )
    model.fit(X_train, y_encoded)

    print("[SHAP] Calculating SHAP values...")
    try:
        print("[SHAP] Explaining model with SHAP TreeExplainer...")
        booster      = model.get_booster()
        explainer    = shap.TreeExplainer(booster)
        shap_values  = explainer.shap_values(X_train)
    except Exception as e:
        print(f"[SHAP] TreeExplainer failed ({e}). Switching to PermutationExplainer...")
        X_sample  = X_train[:50]
        masker    = shap.maskers.Independent(data=X_sample)
        explainer = shap.Explainer(model.predict_proba, masker=masker)
        X_eval    = X_train[:200]
        shap_values_obj = explainer(X_eval)
        shap_values = shap_values_obj.values
        if len(shap_values.shape) == 3:
            shap_values = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
        X_train = X_eval

    # 2. Extract Mean Absolute SHAP values per OHE feature
    if isinstance(shap_values, list):
        # Multiclass output handling (List of matrices)
        importance_vals = np.sum([np.abs(c).mean(axis=0) for c in shap_values], axis=0)
    else:
        if len(shap_values.shape) == 3:
            # Multiclass Permutation output handling
            importance_vals = np.sum([np.abs(shap_values[:, :, i]).mean(axis=0) for i in range(shap_values.shape[2])], axis=0)
        else:
            # Binary output handling
            importance_vals = np.abs(shap_values).mean(axis=0)

    importance_vals = np.array(importance_vals).flatten()

    # 3. Create DataFrame mapping exact OHE strings to their specific scores
    df_importance = pd.DataFrame({
        'feature':    feature_names,
        'importance': importance_vals,
    }).sort_values('importance', ascending=False).reset_index(drop=True)

    # Save SHAP plots (Capped at top 30 to prevent matplotlib from crashing on 1034 bars)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    plt.figure(figsize=(12, 10))
    # SHAP summary plot requires the original matrices, we pass max_display to limit clutter
    if isinstance(shap_values, list):
        shap.summary_plot(shap_values, X_train, feature_names=feature_names, 
                          plot_type="bar", show=False, max_display=30)
    else:
        shap.summary_plot(shap_values, X_train, feature_names=feature_names, 
                          plot_type="bar", show=False, max_display=30)
                          
    plt.title("Pure OHE SHAP Feature Importance (Top K)")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/shap_importance_pure_ohe.png", dpi=150, bbox_inches='tight')
    plt.close()

    return df_importance