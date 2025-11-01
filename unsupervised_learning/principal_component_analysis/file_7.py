import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from skimage import io, color, transform

from sklearn.datasets import load_digits

digits = load_digits()
image = digits.images[2]  # Sample 8x8 digit image

image = transform.resize(image, (8, 8), anti_aliasing=True)

X = image.reshape(1, -1)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(X_scaled.shape)
n_components = 1
pca = PCA(n_components=n_components)
X_pca = pca.fit_transform(X_scaled)

# Reconstruct the degraded image
X_reconstructed = pca.inverse_transform(X_pca)
X_reconstructed = scaler.inverse_transform(X_reconstructed)

# Reshape back to image dimensions
degraded_image = X_reconstructed.reshape(image.shape)

# Save and display original and degraded images
plt.figure(figsize=(8, 4))

# Original image
plt.subplot(1, 2, 1)
plt.imshow(image, )
plt.title('Original Image')
plt.axis('off')

# Degraded image
plt.subplot(1, 2, 2)
plt.imshow(degraded_image, )
plt.title(f'Degraded Image (PCA {n_components} components)')
plt.axis('off')

plt.savefig('degraded_image.png')
plt.show()

# Print explained variance ratio
print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total explained variance: {sum(pca.explained_variance_ratio_):.4f}")

