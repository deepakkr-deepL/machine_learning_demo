import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Sample data: 2D points
X = np.array([
    [1, 2],
    [1, 4],
    [1, 0],
    [10, 2],
    [10, 4],
    [10, 0]
])

# Create KMeans object with 2 clusters
kmeans = KMeans(n_clusters=2, random_state=42)

# Fit the model to data
kmeans.fit(X)

# Get cluster centers (centroids)
centroids = kmeans.cluster_centers_

# Get cluster labels for each point
labels = kmeans.labels_

print("Centroids:\n", centroids)
print("Labels:", labels)

# Plotting points and centroids
colors = ['r', 'b']
for i in range(len(X)):
    plt.scatter(X[i][0], X[i][1], color=colors[labels[i]])

plt.scatter(centroids[:, 0], centroids[:, 1], marker='x', s=200, linewidths=3, color='k')
plt.title('K-means Clustering Example')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.show()
