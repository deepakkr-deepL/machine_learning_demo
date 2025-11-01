import numpy as np
import matplotlib.pyplot as plt

# Node class for Decision Tree
class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature  # Feature index to split on
        self.threshold = threshold  # Threshold value for split
        self.left = left  # Left child node
        self.right = right  # Right child node
        self.value = value  # Predicted value (for leaf nodes)

# Custom Decision Tree Regressor
class CustomDecisionTreeRegressor:
    def __init__(self, max_depth=3, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def fit(self, X, y):
        self.root = self._grow_tree(X, y, depth=0)
        return self

    def _grow_tree(self, X, y, depth):
        n_samples, n_features = X.shape

        # Stopping criteria
        if depth >= self.max_depth or n_samples < self.min_samples_split:
            return Node(value=np.mean(y))

        # Find best split
        best_feature, best_threshold, best_mse = self._best_split(X, y)

        # If no valid split found, return leaf node
        if best_feature is None:
            return Node(value=np.mean(y))

        # Split data
        left_indices = X[:, best_feature] < best_threshold
        right_indices = ~left_indices

        if np.sum(left_indices) < self.min_samples_split or np.sum(right_indices) < self.min_samples_split:
            return Node(value=np.mean(y))

        # Recursively build left and right subtrees
        left = self._grow_tree(X[left_indices], y[left_indices], depth + 1)
        right = self._grow_tree(X[right_indices], y[right_indices], depth + 1)

        return Node(feature=best_feature, threshold=best_threshold, left=left, right=right)

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        best_mse = float('inf')
        best_feature = None
        best_threshold = None

        # Try each feature and possible thresholds
        for feature in range(n_features):
            thresholds = np.unique(X[:, feature])
            for threshold in thresholds:
                left_indices = X[:, feature] < threshold
                right_indices = ~left_indices

                if np.sum(left_indices) < self.min_samples_split or np.sum(right_indices) < self.min_samples_split:
                    continue

                # Calculate MSE for left and right splits
                left_y = y[left_indices]
                right_y = y[right_indices]
                left_mean = np.mean(left_y) if len(left_y) > 0 else 0
                right_mean = np.mean(right_y) if len(right_y) > 0 else 0

                left_mse = np.mean((left_y - left_mean) ** 2) if len(left_y) > 0 else 0
                right_mse = np.mean((right_y - right_mean) ** 2) if len(right_y) > 0 else 0
                weighted_mse = (len(left_y) * left_mse + len(right_y) * right_mse) / n_samples

                if weighted_mse < best_mse:
                    best_mse = weighted_mse
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold, best_mse

    def predict(self, X):
        return np.array([self._predict_one(x, self.root) for x in X])

    def _predict_one(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature] < node.threshold:
            return self._predict_one(x, node.left)
        else:
            return self._predict_one(x, node.right)

# Sample data: Size (sq.ft), Bedrooms, aur Price (lakhs)
X = np.array([[500, 1], [1000, 2], [1500, 3], [2000, 4], [2500, 3], [3000, 5]])
y = np.array([2, 4, 6, 8, 10, 12])

# Train custom Decision Tree Regressor
tree = CustomDecisionTreeRegressor(max_depth=3, min_samples_split=2)
tree.fit(X, y)

# Predict
X_test = np.array([[750, 1.5], [1750, 3.5], [2750, 4.5]])
y_pred = tree.predict(X_test)

# Print predictions
for i, x in enumerate(X_test):
    print(f"Size {x[0]} sq.ft, Bedrooms {x[1]}: Predicted Price {y_pred[i]:.2f} lakhs")

# Visualize data and predictions (for first feature: Size)
plt.figure(figsize=(10, 6))
plt.scatter(X[:, 0], y, color='blue', label='Actual Data', s=100)
plt.scatter(X_test[:, 0], y_pred, color='red', label='Predicted Data', s=100, marker='x')
plt.xlabel('Size (sq.ft)')
plt.ylabel('Price (lakhs)')
plt.title('Custom Decision Tree Regressor')
plt.legend()
plt.grid(True)
plt.show()

# Calculate MSE
y_train_pred = tree.predict(X)
mse = np.mean((y - y_train_pred) ** 2)
print(f"Training MSE: {mse:.2f}")