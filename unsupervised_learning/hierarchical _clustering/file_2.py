import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

# Dataset
X = np.array([[1, 1], [2, 1], [4, 3], [5, 4]])

# Linkage methods
linkages = ['single', 'complete', 'average', 'ward']

# Plot dendrograms for each linkage method
plt.figure(figsize=(15, 10))
for i, link in enumerate(linkages, 1):
    # Perform hierarchical clustering
    Z = linkage(X, method=link)

    # Plot dendrogram
    plt.subplot(2, 2, i)
    dendrogram(Z, labels=['P1', 'P2', 'P3', 'P4'])
    plt.title(f'Dendrogram ({link.capitalize()} Linkage)')
    plt.xlabel('Data Points')
    plt.ylabel('Distance')

plt.tight_layout()
plt.show()

# Get clusters for K=2
for link in linkages:
    model = AgglomerativeClustering(n_clusters=2, linkage=link)
    labels = model.fit_predict(X)
    print(f"Cluster Labels ({link.capitalize()} Linkage):", labels)