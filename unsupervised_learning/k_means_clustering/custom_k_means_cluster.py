import numpy as np


class CustomKMeans:
    def __init__(self, n_clusters=2, n_init=4, max_iter=100, random_state=None):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state
        self.best_centroids = None
        self.best_labels = None
        self.best_wcss = float('inf')

    def _euclidean_distance(self, point1, point2):
        """Calculate Euclidean distance between two points."""
        return np.sqrt(np.sum((point1 - point2) ** 2))

    def _initialize_centroids(self, X):
        """Randomly initialize centroids."""
        np.random.seed(self.random_state)
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, self.n_clusters, replace=False)
        return X[indices]

    def _assign_clusters(self, X, centroids):
        """Assign points to the nearest centroid."""
        labels = np.zeros(X.shape[0], dtype=int)
        for i, point in enumerate(X):
            distances = [self._euclidean_distance(point, centroid) for centroid in centroids]
            labels[i] = np.argmin(distances)
        return labels

    def _update_centroids(self, X, labels):
        """Update centroids as the mean of assigned points."""
        centroids = np.zeros((self.n_clusters, X.shape[1]))
        for k in range(self.n_clusters):
            cluster_points = X[labels == k]
            if len(cluster_points) > 0:
                centroids[k] = np.mean(cluster_points, axis=0)
            else:
                # If cluster is empty, reinitialize randomly
                centroids[k] = X[np.random.randint(0, X.shape[0])]
        return centroids

    def _compute_wcss(self, X, labels, centroids):
        """Calculate Within-Cluster Sum of Squares (WCSS)."""
        wcss = 0
        for k in range(self.n_clusters):
            cluster_points = X[labels == k]
            if len(cluster_points) > 0:
                wcss += np.sum((cluster_points - centroids[k]) ** 2)
        return wcss

    def fit(self, X):
        """Run K-Means clustering with multiple initializations."""
        if self.random_state is not None:
            np.random.seed(self.random_state)

        for _ in range(self.n_init):
            # Initialize centroids
            centroids = self._initialize_centroids(X)
            labels = np.zeros(X.shape[0], dtype=int)

            # Iterate until convergence or max_iter
            for _ in range(self.max_iter):
                # Assign points to clusters
                new_labels = self._assign_clusters(X, centroids)

                # Check for convergence
                if np.array_equal(labels, new_labels):
                    break
                labels = new_labels

                # Update centroids
                centroids = self._update_centroids(X, labels)

            # Compute WCSS for this run
            wcss = self._compute_wcss(X, labels, centroids)

            # Update best model if WCSS is lower
            if wcss < self.best_wcss:
                self.best_wcss = wcss
                self.best_centroids = centroids
                self.best_labels = labels

        return self

    def predict(self, X):
        """Predict cluster labels for new data points."""
        return self._assign_clusters(X, self.best_centroids)


# Example usage
if __name__ == "__main__":
    # Dataset
    X = np.array([[1, 1], [2, 2], [5, 4], [6, 5]])

    # Initialize and fit model
    kmeans = CustomKMeans(n_clusters=2, n_init=4, random_state=42)
    kmeans.fit(X)

    # Output results
    print("Final Centroids:\n", kmeans.best_centroids)
    print("Cluster Labels:", kmeans.best_labels)
    print("Best WCSS:", kmeans.best_wcss)