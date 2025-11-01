import numpy as np
import matplotlib.pyplot as plt
from sklearn_extra.cluster import KMedoids

# Sample 2D data points
X = np.array([
    [1, 2],
    [1, 4],
    [1, 0],
    [10, 2],
    [10, 4],
    [10, 0]
])

# Create KMedoids object for 2 clusters
kmedoids = KMedoids(n_clusters=2, random_state=42)

# Fit model to data
kmedoids.fit(X)

# Get medoids (actual data points chosen as centers)
medoids = kmedoids.cluster_centers_

# Get cluster labels
labels = kmedoids.labels_

print("Medoids:\n", medoids)
print("Labels:", labels)

# Plot clusters and medoids
colors = ['r', 'b']
for i in range(len(X)):
    plt.scatter(X[i][0], X[i][1], color=colors[labels[i]])

plt.scatter(medoids[:, 0], medoids[:, 1], marker='x', s=200, linewidths=3, color='k')
plt.title('K-medoids Clustering Example')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.show()
