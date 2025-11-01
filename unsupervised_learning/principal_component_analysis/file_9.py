from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt

digits = load_digits()
X = digits.data
print(X)
# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
n_components = 25
pca = PCA(n_components=n_components)
X_pca = pca.fit_transform(X_scaled)  #

# Reconstruct
X_reconstructed = pca.inverse_transform(X_pca)  # Shape: (1797, 64)
X_reconstructed = scaler.inverse_transform(X_reconstructed)  # Shape: (1797, 64)

# Reshape back to 8x8 for visualization (for one image, e.g., index 2)
for i in range(0, 10):
    degraded_image = X_reconstructed[i].reshape(8, 8)
    original_image = digits.images[i]

    # Visualize
    plt.subplot(1, 2, 1)
    plt.imshow(original_image,)
    plt.title('Original Image')
    plt.subplot(1, 2, 2)
    plt.imshow(degraded_image,)
    plt.title('Degraded Image (PCA)')
    plt.show()

# Check explained variance
print("Explained variance ratio:", pca.explained_variance_ratio_)
print("Total explained variance:", sum(pca.explained_variance_ratio_))
