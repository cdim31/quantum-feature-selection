import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def apply_pca(X_train: np.ndarray, X_test: np.ndarray, n_components=None):
    """
    Standardizes the data, logs explained variance for diagnostics,
    and applies PCA reduction.
    
    Args:
        X_train: Training data array.
        X_test: Testing data array.
        n_components: Int (exact number of PCs) or Float (variance threshold e.g. 0.95).
                      If None, keeps all components to just print diagnostics.
                      
    Returns:
        X_train_pca: PCA-reduced training data.
        X_test_pca: PCA-reduced testing data.
        pca_model: The fitted PCA object.
    """
    # 1. PCA strictly requires standardized data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 2. Diagnostics: Fit on all components to report cumulative variance
    max_components = min(X_train_scaled.shape)
    diag_pca = PCA(n_components=max_components, random_state=42)
    diag_pca.fit(X_train_scaled)

    explained_var = diag_pca.explained_variance_ratio_
    cum_var = np.cumsum(explained_var)

    print(f"\n[PCA Diagnostics] Explained Variance (Total Features: {max_components}):")
    for i in range(max_components):
        print(f"  PC{i+1:>2}: {explained_var[i]*100:>5.2f}% | Cumulative: {cum_var[i]*100:>5.2f}%")

    # 3. Apply the actual reduction
    pca = PCA(n_components=n_components, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    final_components = pca.n_components_
    captured_variance = np.sum(pca.explained_variance_ratio_)
    
    print(f"[PCA] Reduced dimensions from {X_train.shape[1]} to {final_components}.")
    print(f"[PCA] Total variance retained: {captured_variance*100:.2f}%\n")

    return X_train_pca, X_test_pca, pca