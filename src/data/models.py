"""
src/data/models.py

This is a single container carrying every thing produced by the data loading 
and preprocessing pipeline.

Instead of passing X_train, X_test, y_train, y_test, artifacts as seperate args,
functions receive and return on Data
"""

from dataclasses import dataclass, field
import numpy as np

@dataclass
class Data:
    # Balanced training fold (80% of blended_train, SMOTE-applied)
    X_train: np.ndarray = field(default=None)
    # Alias of X_val, kept so existing wrapper code keeps working
    X_test: np.ndarray = field(default=None)
    y_train: np.ndarray = field(default=None)
    y_test: np.ndarray = field(default=None)

    # 20% validation fold of blended_train, unbalanced. RF wrapper objective.
    X_val: np.ndarray = field(default=None)
    y_val: np.ndarray = field(default=None)

    # X_train_real / y_train_real: 80% fold pre-SMOTE
    # X_test_real / y_test_real:   EXTERNAL holdout file. Touched once, by
    #                              _eval_rf and _eval_svm only.
    X_train_real: np.ndarray = field(default=None)
    X_test_real: np.ndarray = field(default=None)
    y_train_real: np.ndarray = field(default=None)
    y_test_real: np.ndarray = field(default=None)

    # Artifacts from preprocessing
    # Contains: input_dim, output_dim, label_encoder, ohe, num_cols, cat_cols
    artifacts: dict = field(default_factory=dict)

    # Helpers
    @property
    def feature_names(self) -> list[str]:
        """
        Full list of feature names after OHE expansion
        Numeric columns first, then OHE-expanded categorical columns.
        """
        num_cols = list(self.artifacts["num_cols"])
        ohe = self.artifacts.get("ohe")
        cat_cols = self.artifacts.get("cat_cols", [])

        if hasattr(cat_cols, "tolist"):
            cat_cols = cat_cols.tolist()
        else:
            cat_cols = list(cat_cols)

        if ohe and len(cat_cols) > 0:
            cat_names = ohe.get_feature_names_out(cat_cols)
            return num_cols + list(cat_names)
        
        return num_cols
    
    def feature_indices(self, selected: list[str]) -> list[int]:
        """
        Map a list of (possibly grouped) feature names to column indices.
        Handles both exact matches and OHE group matches:
            "COLOR" -> all columns starting with "COLOR_"
        """
        all_names = self.feature_names
        indices = []
        for feat in selected:
            if feat in all_names:
                indices.append(all_names.index(feat))
            else:
                for i, name in enumerate(all_names):
                    if name.startswith(f"{feat}_"):
                        indices.append(i)
        return sorted(set(indices))
    
    def feature_indices_ohe(self, selected: list[str]) -> list[int]:
        """
        Map a list of feature names to column indices strictly.
        Enforces that the algorithm operates exactly on the OHE space.
        """
        all_names = self.feature_names
        indices = []
        missing_features = []
        
        for feat in selected:
            if feat in all_names:
                indices.append(all_names.index(feat))
            else:
                missing_features.append(feat)
                
        if missing_features:
            print(f"WARNING: Found {len(missing_features)} features not in the OHE space.")
            print(f"First few missing: {missing_features[:5]}")
            # Depending on how strict you want to be, you could raise a ValueError here
            
        return sorted(set(indices))
