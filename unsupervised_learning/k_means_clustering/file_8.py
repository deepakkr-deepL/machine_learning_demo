import numpy as np
from sklearn.cluster import KMeans

# Data points
X = np.array([[1, 1], [2, 2], [5, 4], [6, 5]])

# K-Means with K=2, single initialization
kmeans = KMeans(n_clusters=2, init=np.array([[1, 1], [5, 4]]), n_init=1, random_state=42)
kmeans.fit(X)

# Output
print("Final Centroids:", kmeans.cluster_centers_)
print("WCSS:", kmeans.inertia_)
print("Cluster Labels:", kmeans.labels_)

# Try with multiple initializations
kmeans_multi = KMeans(n_clusters=2, init='random', n_init=10, random_state=42)
kmeans_multi.fit(X)
print("\nWith Multiple Initializations:")
print("Final Centroids:", kmeans_multi.cluster_centers_)
print("WCSS:", kmeans_multi.inertia_)
print("Cluster Labels:", kmeans_multi.labels_)