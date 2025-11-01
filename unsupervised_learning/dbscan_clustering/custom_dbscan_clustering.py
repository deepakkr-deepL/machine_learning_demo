import numpy as np
import matplotlib.pyplot as plt


class CustomDBSCAN:
    def __init__(self, eps=0.5, min_samples=3):
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = None

    def _get_neighbors(self, X, point_idx):
        """Calculate points within eps distance of point_idx."""
        neighbors = []
        for i in range(X.shape[0]):
            dist = np.sqrt(np.sum((X[point_idx] - X[i]) ** 2))
            if dist <= self.eps:
                neighbors.append(i)
        return neighbors

    def _expand_cluster(self, X, point_idx, neighbors, cluster_id, visited):
        """Expand cluster from core point."""
        self.labels_[point_idx] = cluster_id
        queue = neighbors.copy()

        while queue:
            curr_idx = queue.pop(0)
            if not visited[curr_idx]:
                visited[curr_idx] = True
                curr_neighbors = self._get_neighbors(X, curr_idx)
                if len(curr_neighbors) >= self.min_samples:  # Core point
                    self.labels_[curr_idx] = cluster_id
                    # Add new neighbors to queue, avoiding duplicates
                    for neighbor in curr_neighbors:
                        if not visited[neighbor] and neighbor not in queue:
                            queue.append(neighbor)

    def fit(self, X):
        """Fit DBSCAN on dataset X."""
        n = X.shape[0]
        self.labels_ = np.full(n, -1)  # Initialize all as noise (-1)
        visited = np.zeros(n, dtype=bool)
        cluster_id = 0

        for point_idx in range(n):
            if not visited[point_idx]:
                visited[point_idx] = True
                neighbors = self._get_neighbors(X, point_idx)
                if len(neighbors) >= self.min_samples:  # Core point
                    cluster_id += 1
                    self._expand_cluster(X, point_idx, neighbors, cluster_id, visited)

        return self

    def predict(self, X):
        """Return cluster labels."""
        return self.labels_


# Dataset
X = np.array([
    [1, 1],  # P1
    [1.2, 1.2],  # P2
    [1.1, 1.3],  # P3
    [5, 5],  # P4
    [5.2, 5.2],  # P5
    [5.1, 5.3],  # P6
    [10, 10]  # P7 (noise)
])

# Initialize and run DBSCAN
dbscan = CustomDBSCAN(eps=0.5, min_samples=3)
dbscan.fit(X)
labels = dbscan.predict(X)

# Print results
print("Cluster labels:", labels)

# Plotting
plt.figure(figsize=(8, 6))
unique_labels = set(labels)
colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k']
for k, col in zip(unique_labels, colors):
    if k == -1:
        col = 'k'
        marker = 'x'
    else:
        marker = 'o'

    class_member_mask = (labels == k)
    xy = X[class_member_mask]
    plt.scatter(xy[:, 0], xy[:, 1], c=col, marker=marker, s=100, label=f'Cluster {k}' if k != -1 else 'Noise')

plt.title('Custom DBSCAN Clustering (eps=0.5, min_samples=3)')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.legend()
plt.grid(True)
plt.show()