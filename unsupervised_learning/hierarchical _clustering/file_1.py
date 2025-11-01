import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

# Dataset
X = np.array([[1, 1], [2, 1], [4, 3], [5, 4]])

# Perform hierarchical clustering (Single Linkage)
Z = linkage(X, method='single')

# Plot dendrogram
plt.figure(figsize=(8, 4))
dendrogram(Z, labels=['P1', 'P2', 'P3', 'P4'])
plt.title('Dendrogram for Hierarchical Clustering')
plt.xlabel('Data Points')
plt.ylabel('Distance')
plt.show()

# Get clusters (K=2)
model = AgglomerativeClustering(n_clusters=2, linkage='single')
labels = model.fit_predict(X)

# Output
print("Cluster Labels:", labels)