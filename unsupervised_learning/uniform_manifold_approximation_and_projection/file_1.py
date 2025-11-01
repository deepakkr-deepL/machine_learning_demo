import numpy as np
import umap
from sklearn.datasets import load_digits
import matplotlib.pyplot as plt

# Load MNIST digits dataset
digits = load_digits()
X = digits.data  # 1797 samples, 64 features (8x8 pixels)
y = digits.target

# Apply UMAP
umap_model = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2)
X_umap = umap_model.fit_transform(X)

# Plot the 2D embedding
plt.scatter(X_umap[:, 0], X_umap[:, 1], c=y, cmap='Spectral', s=5)
plt.colorbar(label='Digit')
plt.title('UMAP Projection of MNIST Digits')
plt.xlabel('UMAP Component 1')
plt.ylabel('UMAP Component 2')
plt.show()
