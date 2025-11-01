import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Data points
X = np.array([[1, 1], [2, 2], [5, 4], [6, 5]])

# Calculate WCSS for different K
wcss = []
for k in range(1, 5):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Plot Elbow Curve
plt.plot(range(1, 5), wcss, marker='o')
plt.title('Elbow Method for Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')
plt.show()