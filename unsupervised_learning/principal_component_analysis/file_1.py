import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Dataset
X = np.array([[1, 2, 3], [2, 3, 5], [3, 5, 7], [4, 6, 8], [5, 8, 10]])

# Standardize
scaler = StandardScaler()
Z = scaler.fit_transform(X)

# PCA
pca = PCA(n_components=2)
T = pca.fit_transform(Z)

print("Transformed Data:\n", T)
print("Explained Variance Ratio:", pca.explained_variance_ratio_)
print("Principal Components:\n", pca.components_)