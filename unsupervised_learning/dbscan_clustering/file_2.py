import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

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

# Parameters
eps = 0.5
min_samples = 3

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

plt.title('DBSCAN Clustering (eps=0.5, min_samples=3)')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.legend()
plt.grid(True)
plt.show()