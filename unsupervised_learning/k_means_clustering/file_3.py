from sklearn.cluster import KMeans
import numpy as np

# Sample data
X = np.array([[1, 1], [2, 1], [4, 3], [5, 4]])

# K-Means with K=2
kmeans = KMeans(n_clusters=2, init='k-means++', random_state=42)
kmeans.fit(X)

# Cluster labels and centroids
print("Cluster Labels:", kmeans.labels_)
print("Centroids:", kmeans.cluster_centers_)