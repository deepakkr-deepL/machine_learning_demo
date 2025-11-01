import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# Step 1: Data Load aur Preprocess
digits = load_digits()
X = digits.data  # MNIST dataset ke features (8x8 images flattened to 64 dimensions)
y = digits.target  # Labels (0-9 digits)

# Data ko scale karo
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 2: Custom t-SNE Model
tsne = TSNE(
    n_components=2,          # 2D output
    perplexity=30,           # Neighbors ke liye
    learning_rate=200,       # Gradient descent ke liye
    random_state=42,         # Reproducibility ke liye
    metric="euclidean"       # Distance metric
)

# Step 3: t-SNE Fit aur Transform
X_tsne = tsne.fit_transform(X_scaled)

# Step 4: Visualize
plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='viridis', s=50)
plt.colorbar(scatter, label='Digit')
plt.title("t-SNE Visualization of MNIST Dataset")
plt.xlabel("t-SNE Component 1")
plt.ylabel("t-SNE Component 2")
plt.show()