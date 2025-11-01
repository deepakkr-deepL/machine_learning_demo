import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

# Dataset
X = np.array([
    [1, 1],     # P1
    [1.2, 1.2], # P2
    [1.1, 1.3], # P3
    [5, 5],     # P4
    [5.2, 5.2], # P5
    [5.1, 5.3]  # P6
])

# GMM
gmm = GaussianMixture(n_components=2, random_state=0)
gmm.fit(X)
labels = gmm.predict(X)
probs = gmm.predict_proba(X)

# Print results
print("Cluster labels:", labels)
print("Probabilities:\n", probs)

# Plotting
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=labels, s=100, cmap='viridis', marker='o')
plt.scatter(gmm.means_[:, 0], gmm.means_[:, 1], c='red', s=200, marker='x', label='Means')
plt.title('GMM Clustering (2 components)')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.legend()
plt.grid(True)
plt.show()