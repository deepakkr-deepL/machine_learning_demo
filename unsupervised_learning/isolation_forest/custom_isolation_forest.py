import numpy as np
import random
import math


# Node class for tree structure
class Node:
    def __init__(self, feature=None, split_value=None, left=None, right=None, is_leaf=False, point=None):
        self.feature = feature
        self.split_value = split_value
        self.left = left
        self.right = right
        self.is_leaf = is_leaf
        self.point = point


# Isolation Tree class
class IsolationTree:
    def __init__(self, max_depth=None):
        self.max_depth = max_depth if max_depth is not None else np.inf
        self.root = None

    def fit(self, data, depth=0):
        if len(data) <= 1 or depth >= self.max_depth:
            return Node(is_leaf=True, point=data[0] if len(data) == 1 else None)

        n_features = data.shape[1]
        feature = random.randint(0, n_features - 1)
        feature_values = data[:, feature]
        min_val, max_val = np.min(feature_values), np.max(feature_values)
        if min_val == max_val:
            return Node(is_leaf=True, point=None)
        split_value = random.uniform(min_val, max_val)

        left_data = data[data[:, feature] < split_value]
        right_data = data[data[:, feature] >= split_value]

        node = Node(feature=feature, split_value=split_value)
        node.left = self.fit(left_data, depth + 1)
        node.right = self.fit(right_data, depth + 1)
        return node

    def path_length(self, point, node=None, depth=0):
        if node is None:
            node = self.root
        if node.is_leaf:
            return depth
        if point[node.feature] < node.split_value:
            return self.path_length(point, node.left, depth + 1)
        else:
            return self.path_length(point, node.right, depth + 1)


# Custom Isolation Forest class
class CustomIsolationForest:
    def __init__(self, n_estimators=10, max_depth=None, contamination=0.1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.contamination = contamination
        self.trees = []

    def fit(self, data):
        self.trees = []
        for _ in range(self.n_estimators):
            tree = IsolationTree(self.max_depth)
            tree.root = tree.fit(data)
            self.trees.append(tree)
        self.n_samples = len(data)  # Store number of training samples for c(n)
        return self

    def path_lengths(self, data):
        path_lengths = []
        for point in data:
            lengths = [tree.path_length(point) for tree in self.trees]
            path_lengths.append(np.mean(lengths))
        return np.array(path_lengths)

    def anomaly_scores(self, data):
        # Use training sample size for c(n)
        n = self.n_samples
        if n > 1:
            c_n = 2 * (np.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n
        else:
            c_n = 1.0

        path_lengths = self.path_lengths(data)
        scores = 2 ** (-path_lengths / c_n)
        return scores

    def predict(self, data):
        scores = self.anomaly_scores(data)
        threshold = np.percentile(scores, 100 * (1 - self.contamination))
        return np.where(scores > threshold, -1, 1)


# Example usage with new data points
if __name__ == "__main__":
    # Training dataset
    train_data = np.array([
        [1, 2],  # Point A
        [2, 3],  # Point B
        [2, 2],  # Point C
        [3, 3],  # Point D
        [10, 10]  # Point E
    ])

    # New data points for prediction
    new_data = np.array([
        [1.5, 2.5],  # New Point 1 (normal ke kareeb)
        [15, 15]  # New Point 2 (outlier ke kareeb)
    ])

    # Initialize and fit model
    model = CustomIsolationForest(n_estimators=10, max_depth=10, contamination=0.1)
    model.fit(train_data)

    # Calculate anomaly scores and predictions for training data
    train_scores = model.anomaly_scores(train_data)
    train_predictions = model.predict(train_data)

    # Calculate anomaly scores and predictions for new data
    new_scores = model.anomaly_scores(new_data)
    new_predictions = model.predict(new_data)

    # Print results
    print("Training Data Anomaly Scores:", train_scores)
    print("Training Data Predictions (-1 = anomaly, 1 = normal):", train_predictions)
    print("\nNew Data Anomaly Scores:", new_scores)
    print("New Data Predictions (-1 = anomaly, 1 = normal):", new_predictions)