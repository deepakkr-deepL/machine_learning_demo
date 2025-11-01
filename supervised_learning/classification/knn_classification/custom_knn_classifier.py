import numpy as np


class CustomKNNClassifier:
    def __init__(self, k=4, weighted_voting=False):
        self.k = k
        self.weighted_voting = weighted_voting
        self.X_train = None
        self.y_train = None
        self.mean = None
        self.std = None

    def fit(self, X, y):
        """Store training data and compute scaling parameters."""
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        # Compute mean and std for scaling
        self.mean = np.mean(self.X_train, axis=0)
        self.std = np.std(self.X_train, axis=0) + 1e-8  # Avoid division by zero
        # Standardize training data
        self.X_train = (self.X_train - self.mean) / self.std

    def euclidean_distance(self, x1, x2):
        """Calculate Euclidean distance between two points."""
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def predict(self, X):
        """Predict class for new data points."""
        X = np.array(X)
        # Standardize test data using training mean and std
        X_scaled = (X - self.mean) / self.std
        predictions = []

        for x in X_scaled:
            # Calculate distances to all training points
            distances = [self.euclidean_distance(x, x_train) for x_train in self.X_train]
            # Get indices of k nearest neighbors
            k_indices = np.argsort(distances)[:self.k]
            k_distances = np.array(distances)[k_indices]
            k_labels = self.y_train[k_indices]

            if self.weighted_voting:
                # Weighted voting: weight = 1/distance
                weights = 1 / (k_distances + 1e-8)  # Avoid division by zero
                class_scores = {}
                for label in np.unique(self.y_train):
                    class_scores[label] = np.sum(weights[k_labels == label])
                predicted_class = max(class_scores, key=class_scores.get)
            else:
                # Majority voting
                unique, counts = np.unique(k_labels, return_counts=True)
                predicted_class = unique[np.argmax(counts)]

            predictions.append(predicted_class)
        return np.array(predictions)


# Dataset
X_train = [
    [500, 700, 20, 200, 30], [800, 650, 30, 300, 45], [600, 720, 15, 150, 28],
    [450, 680, 25, 250, 35], [1200, 800, 10, 100, 50], [700, 600, 35, 400, 40],
    [550, 690, 22, 180, 32], [2000, 500, 50, 500, 60]
]
y_train = [0, 1, 0, 0, 0, 1, 0, 1]  # 0: Low Risk, 1: High Risk

# New customer
X_test = [[650, 670, 28, 220, 38]]

# Initialize and train model
knn = CustomKNNClassifier(k=4, weighted_voting=True)  # Try weighted voting
knn.fit(X_train, y_train)

# Predict
prediction = knn.predict(X_test)
print("Predicted Class:", "Low Risk" if prediction[0] == 0 else "High Risk")
