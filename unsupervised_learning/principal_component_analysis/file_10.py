from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt

# Load digits dataset
digits = load_digits()
X = digits.data  # Shape: (1797, 64) - All images, already flattened

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # Shape: (1797, 64)

# Train PCA on all images
n_components = 10  # Adjust for more/less degradation
pca = PCA(n_components=n_components)
pca.fit(X_scaled)  # Train PCA on all images

# Take single image (index 2)
image = digits.images[2]  # Shape: (8, 8)
X_single = image.reshape(1, -1)  # Shape: (1, 64)

# Standardize single image using the same scaler
X_single_scaled = scaler.transform(X_single)  # Shape: (1, 64)

# Apply PCA to single image
X_pca = pca.transform(X_single_scaled)  # Shape: (1, 1)

# Reconstruct
X_reconstructed = pca.inverse_transform(X_pca)  # Shape: (1, 64)
X_reconstructed = scaler.inverse_transform(X_reconstructed)  # Shape: (1, 64)

# Reshape back to 8x8
degraded_image = X_reconstructed.reshape(8, 8)  # Shape: (8, 8)

# Visualize
plt.subplot(1, 2, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.subplot(1, 2, 2)
plt.imshow(degraded_image, cmap='gray')
plt.title('Degraded Image (PCA)')
plt.show()

print("Explained variance ratio:", pca.explained_variance_ratio_)
print("Total explained variance:", sum(pca.explained_variance_ratio_))