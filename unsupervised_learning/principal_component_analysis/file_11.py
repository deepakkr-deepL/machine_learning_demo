import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Sample dataset: 3 samples, 2 features
X = np.array([[4, 4], [4, 4]])
# # Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Manual projection onto u1 = [0.707, 0.707]
u1 = np.array([0.707, 0.707])  # Unit vector
X_projected_manual = np.dot(X_scaled, u1)[:, np.newaxis]  # Scalar projection

# PCA projection
pca = PCA(n_components=1)
X_pca = pca.fit_transform(X_scaled)

# Plot
plt.figure(figsize=(8, 6))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c='blue', label='Original Data (Standardized)')
plt.scatter(X_projected_manual, np.zeros_like(X_projected_manual), c='red', label='Manual Projection (u1)')
plt.scatter(X_pca, np.zeros_like(X_pca), c='green', marker='x', label='PCA Projection')
plt.xlabel('Feature 1 (Standardized)')
plt.ylabel('Feature 2 (Standardized)')
plt.title('Projection onto u1 and PCA Component')
plt.legend()
plt.grid(True)
plt.savefig('projection_comparison.png')
plt.show()

# Print PCA component and explained variance
print(f"PCA Principal Component: {pca.components_[0]}")
print(f"Manual u1: {u1}")
print(f"Explained variance ratio (PCA): {pca.explained_variance_ratio_[0]:.4f}")