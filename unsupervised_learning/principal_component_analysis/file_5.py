import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from skimage import io, color, transform

# Specify the path to your local image

image_path = '/Users/deepakkumaryadav/Downloads/hobbit.jpg'
# Load the local image
image = io.imread(image_path)
# if len(image.shape) == 3:  # Convert RGB to grayscale if needed
#     image = color.rgb2gray(image)
print(image.shape)
# Resize image to a manageable size for PCA (e.g., 64x64)
image = transform.resize(image, (64, 64), anti_aliasing=True)

# Convert image to matrix (flatten to 1D vector for PCA)
X = image.reshape(1, -1)  # Shape: (1, 4096) for 64x64 image

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print('oooooo', X_scaled)

# Apply PCA to degrade quality (reduce to 10 components)
n_components = 1  # Adjust for more/less degradation (e.g., 5 for more, 50 for less)
pca = PCA(n_components=n_components)
X_pca = pca.fit_transform(X_scaled)

# Reconstruct the degraded image
X_reconstructed = pca.inverse_transform(X_pca)
X_reconstructed = scaler.inverse_transform(X_reconstructed)

# Reshape back to image dimensions
degraded_image = X_reconstructed.reshape(image.shape)  # Shape: (64, 64)

# Save and display original and degraded images
# plt.figure(figsize=(8, 4))
#
# # Original image
# plt.subplot(1, 2, 1)
# plt.imshow(image, cmap='gray')
# plt.title('Original Image')
# plt.axis('off')
#
# # Degraded image
# plt.subplot(1, 2, 2)
# plt.imshow(degraded_image, cmap='gray')
# plt.title(f'Degraded Image (PCA {n_components} components)')
# plt.axis('off')
#
# plt.savefig('degraded_image.png')
# plt.show()

# Print explained variance ratio
print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total explained variance: {sum(pca.explained_variance_ratio_):.4f}")
