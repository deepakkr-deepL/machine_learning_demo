import numpy as np
from sklearn.cluster import KMeans

# Data points
X = np.array([[1, 1], [2, 2], [5, 4], [6, 5]])

# K-Means with 2 clusters
kmeans = KMeans(n_clusters=2, init=np.array([[1, 1], [5, 4]]), n_init=1, random_state=42)
kmeans.fit(X)

# Final centroids and WCSS
print("Final Centroids:", kmeans.cluster_centers_)
print("WCSS:", kmeans.inertia_)
print("Cluster Labels:", kmeans.labels_)