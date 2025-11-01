import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

# Dataset with potential outlier
X = np.array([[1, 1], [2, 1], [4, 3], [5, 4], [10, 10]])

# Linkage methods
linkages = ['single', 'complete', 'average', 'ward']

# Plot clusters for each linkage method
plt.figure(figsize=(15, 10))
for i, link in enumerate(linkages):
    # Perform clustering
    model = AgglomerativeClustering(n_clusters=2, linkage=link)
    labels = model.fit_predict(X)

    # Plot
    plt.subplot(2, 2, i + 1)
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', label='Data Points')
    plt.title(f'Clusters ({link.capitalize()} Linkage)')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.scatter(X[4, 0], X[4, 1], c='red', marker='x', s=200, label='Outlier (P5)')
    plt.legend()

plt.tight_layout()
plt.show()

# Plot dendrograms
plt.figure(figsize=(15, 10))
for i, link in enumerate(linkages):
    Z = linkage(X, method=link)
    plt.subplot(2, 2, i + 1)
    dendrogram(Z, labels=['P1', 'P2', 'P3', 'P4', 'P5'])
    plt.title(f'Dendrogram ({link.capitalize()} Linkage)')
    plt.xlabel('Data Points')
    plt.ylabel('Distance')

plt.tight_layout()
plt.show()