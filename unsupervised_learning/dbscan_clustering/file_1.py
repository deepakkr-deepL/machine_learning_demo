import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

# Dataset
X = np.array([
    [1, 1],  # P1
    [1.5, 1.5],  # P2
    [2, 1],  # P3
    [2.8, 0.5],  # P4 (border point)
    [5, 5],  # P5
    [5.5, 5.5],  # P6
    [6, 5],  # P7
    [10, 10]  # P8 (noise)
])

# Parameters
eps = 1.0
min_samples = 4

# Apply DBSCAN
db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
labels = db.labels_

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

plt.title('DBSCAN Clustering (eps=1, min_samples=4)')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.legend()
plt.grid(True)
plt.show()