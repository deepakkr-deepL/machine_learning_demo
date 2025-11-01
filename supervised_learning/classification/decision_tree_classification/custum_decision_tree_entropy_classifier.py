import numpy as np


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature  # Feature to split on
        self.threshold = threshold  # Threshold for split (0 or 1 for categorical)
        self.left = left  # Left child node
        self.right = right  # Right child node
        self.value = value  # Predicted class if leaf node


class CustomDecisionTree:
    def __init__(self, max_depth=3):
        self.max_depth = max_depth
        self.root = None

    def entropy(self, y):
        classes, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return -np.sum(probs * np.log2(probs + 1e-10))  # Add small value to avoid log(0)

    def information_gain(self, X, y, feature_idx, threshold):
        parent_entropy = self.entropy(y)
        left_mask = X[:, feature_idx] == threshold
        right_mask = ~left_mask

        left_y, right_y = y[left_mask], y[right_mask]
        if len(left_y) == 0 or len(right_y) == 0:
            return 0

        n = len(y)
        n_left, n_right = len(left_y), len(right_y)
        child_entropy = (n_left / n) * self.entropy(left_y) + (n_right / n) * self.entropy(right_y)
        return parent_entropy - child_entropy

    def best_split(self, X, y):
        best_gain = -1
        best_feature = None
        best_threshold = None

        for feature_idx in range(X.shape[1]):
            thresholds = np.unique(X[:, feature_idx])
            for threshold in thresholds:
                gain = self.information_gain(X, y, feature_idx, threshold)
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    def build_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))

        # Stopping criteria
        if depth >= self.max_depth or n_samples < 2 or n_classes == 1:
            return Node(value=np.bincount(y).argmax())

        # Find best split
        feature, threshold, gain = self.best_split(X, y)
        if feature is None:
            return Node(value=np.bincount(y).argmax())

        # Split data
        left_mask = X[:, feature] == threshold
        right_mask = ~left_mask
        left_X, left_y = X[left_mask], y[left_mask]
        right_X, right_y = X[right_mask], y[right_mask]

        # Create child nodes
        left_node = self.build_tree(left_X, left_y, depth + 1)
        right_node = self.build_tree(right_X, right_y, depth + 1)

        return Node(feature=feature, threshold=threshold, left=left_node, right=right_node)

    def fit(self, X, y):
        self.root = self.build_tree(X, y)

    def predict_single(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature] == node.threshold:
            return self.predict_single(x, node.left)
        return self.predict_single(x, node.right)

    def predict(self, X):
        return np.array([self.predict_single(x, self.root) for x in X])


# Example usage
if __name__ == "__main__":
    from sklearn.metrics import accuracy_score

    # Dataset
    X = np.array([[1, 0], [1, 1], [0, 1], [0, 0]])  # Baarish, Budget (Yes=1, No=0)
    y = np.array([0, 0, 1, 0])  # Party? (Yes=1, No=0)

    # Train model
    tree = CustomDecisionTree(max_depth=3)
    tree.fit(X, y)

    # Predict
    y_pred = tree.predict(X)
    print("Predictions:", y_pred)
    print("Accuracy:", accuracy_score(y, y_pred))
