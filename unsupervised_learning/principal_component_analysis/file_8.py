import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.datasets import fetch_openml

# 1. MNIST dataset load
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
X, y = mnist.data, mnist.target.astype(int)

# Sirf first 1000 images lete hain (speed ke liye)
X = X[:1000]
y = y[:1000]

print("Original shape:", X.shape)  # (1000, 784)

# 2. PCA apply (50 components)
pca = PCA(n_components=50)
X_pca = pca.fit_transform(X)

print("After PCA shape:", X_pca.shape)  # (1000, 50)

# 3. Reconstruction from PCA
X_reconstructed = pca.inverse_transform(X_pca)

# 4. Compare original vs reconstructed image
fig, axes = plt.subplots(2, 10, figsize=(10, 2))

for i in range(10):
    # Original
    axes[0, i].imshow(X[i].reshape(28, 28), cmap="gray")
    axes[0, i].axis("off")

    # Reconstructed
    axes[1, i].imshow(X_reconstructed[i].reshape(28, 28), cmap="gray")
    axes[1, i].axis("off")

axes[0, 0].set_ylabel("Original", size=12)
axes[1, 0].set_ylabel("Reconstructed", size=12)
plt.show()
