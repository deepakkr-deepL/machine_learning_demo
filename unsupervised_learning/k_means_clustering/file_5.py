import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Data points
X = np.array([[1, 1], [2, 1], [1.5, 1.2], [5, 4], [6, 5]])

# K-Means with P1 and P3 as initial centroids
kmeans = KMeans(n_clusters=2, init=np.array([[1, 1], [1.5, 1.2]]), n_init=1, random_state=42)
kmeans.fit(X)

# Plotting
plt.scatter(X[:, 0], X[:, 1], c=kmeans.labels_, cmap='viridis', label='Data Points')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c='red', marker='x', s=200, label='Centroids')
plt.title('K-Means Clustering (P1 and P3 as Initial Centroids)')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.show()