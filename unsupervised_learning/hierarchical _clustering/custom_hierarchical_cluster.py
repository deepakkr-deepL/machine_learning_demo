import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram


class CustomHierarchicalClustering:
    def __init__(self, n_clusters=2, linkage='single'):
        self.n_clusters = n_clusters
        self.linkage = linkage  # 'single', 'complete', 'average', 'ward'
        self.clusters = None
        self.labels = None
        self.dendrogram_history = []  # For dendrogram plotting

    def _euclidean_distance(self, point1, point2):
        """Calculate Euclidean distance between two points."""
        return np.sqrt(np.sum((point1 - point2) ** 2))

    def _initialize_distance_matrix(self, X):
        """Create initial distance matrix."""
        n = X.shape[0]
        dist_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                dist_matrix[i, j] = self._euclidean_distance(X[i], X[j])
                dist_matrix[j, i] = dist_matrix[i, j]
        return dist_matrix

    def _cluster_distance(self, cluster1, cluster2, X, dist_matrix):
        """Calculate distance between two clusters based on linkage method."""
        if self.linkage == 'single':
            min_dist = float('inf')
            for i in cluster1:
                for j in cluster2:
                    min_dist = min(min_dist, dist_matrix[i, j])
            return min_dist
        elif self.linkage == 'complete':
            max_dist = 0
            for i in cluster1:
                for j in cluster2:
                    max_dist = max(max_dist, dist_matrix[i, j])
            return max_dist
        elif self.linkage == 'average':
            total_dist = 0
            count = 0
            for i in cluster1:
                for j in cluster2:
                    total_dist += dist_matrix[i, j]
                    count += 1
            return total_dist / count if count > 0 else float('inf')
        elif self.linkage == 'ward':
            # Calculate centroids
            centroid1 = np.mean(X[cluster1], axis=0)
            centroid2 = np.mean(X[cluster2], axis=0)
            combined = cluster1 + cluster2
            centroid_combined = np.mean(X[combined], axis=0)
            # WCSS increase
            wcss1 = np.sum([self._euclidean_distance(X[i], centroid1) ** 2 for i in cluster1])
            wcss2 = np.sum([self._euclidean_distance(X[i], centroid2) ** 2 for i in cluster2])
            wcss_combined = np.sum([self._euclidean_distance(X[i], centroid_combined) ** 2 for i in combined])
            return wcss_combined - (wcss1 + wcss2)
        else:
            raise ValueError("Unsupported linkage method")

    def _find_closest_clusters(self, clusters, X, dist_matrix):
        """Find the pair of clusters with minimum distance."""
        min_dist = float('inf')
        merge_i, merge_j = -1, -1
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                dist = self._cluster_distance(clusters[i], clusters[j], X, dist_matrix)
                if dist < min_dist:
                    min_dist = dist
                    merge_i, merge_j = i, j
        return merge_i, merge_j, min_dist

    def fit(self, X):
        """Perform hierarchical clustering."""
        n_samples = X.shape[0]
        # Initialize each point as a cluster
        self.clusters = [[i] for i in range(n_samples)]
        self.labels = np.arange(n_samples)
        dist_matrix = self._initialize_distance_matrix(X)

        # Merge clusters until desired number is reached
        current_clusters = n_samples
        merge_count = 0
        while current_clusters > self.n_clusters:
            # Find closest clusters
            i, j, dist = self._find_closest_clusters(self.clusters, X, dist_matrix)
            if i == -1 or j == -1:
                break

            # Store merge history for dendrogram
            self.dendrogram_history.append([i, j, dist, len(self.clusters[i]) + len(self.clusters[j])])

            # Merge clusters
            self.clusters[i].extend(self.clusters[j])
            self.clusters.pop(j)
            current_clusters -= 1
            merge_count += 1

            # Update distance matrix
            new_dist_matrix = np.zeros((len(self.clusters), len(self.clusters)))
            for p in range(len(self.clusters)):
                for q in range(p + 1, len(self.clusters)):
                    new_dist_matrix[p, q] = self._cluster_distance(self.clusters[p], self.clusters[q], X, dist_matrix)
                    new_dist_matrix[q, p] = new_dist_matrix[p, q]
            dist_matrix = new_dist_matrix

        # Assign final labels
        self.labels = np.zeros(n_samples, dtype=int)
        for idx, cluster in enumerate(self.clusters):
            for i in cluster:
                self.labels[i] = idx

        return self

    def plot_dendrogram(self):
        """Plot dendrogram using matplotlib."""
        plt.figure(figsize=(8, 4))
        # Create linkage matrix for dendrogram
        Z = np.array(self.dendrogram_history)
        dendrogram(Z, labels=[f'P{i + 1}' for i in range(len(self.labels))])
        plt.title(f'Dendrogram ({self.linkage.capitalize()} Linkage)')
        plt.xlabel('Data Points')
        plt.ylabel('Distance')
        plt.show()


# Example usage
if __name__ == "__main__":
    # Dataset
    X = np.array([[1, 1], [2, 1], [4, 3], [5, 4]])

    # Test with different linkage methods
    linkages = ['single', 'complete', 'average', 'ward']
    for linkage in linkages:
        print(f"\nTesting {linkage.capitalize()} Linkage:")
        model = CustomHierarchicalClustering(n_clusters=2, linkage=linkage)
        model.fit(X)
        print("Cluster Labels:", model.labels)
        model.plot_dendrogram()
