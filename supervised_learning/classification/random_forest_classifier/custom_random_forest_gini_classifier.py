import numpy as np


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class DecisionTreeGini:
    def __init__(self, max_depth=3, n_features=None):
        self.max_depth = max_depth
        self.n_features = n_features

    def gini_index(self, y):
        classes, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return 1 - np.sum(probs ** 2)

    def weighted_gini(self, X, y, feature_idx, threshold):
        left_mask = X[:, feature_idx] == threshold
        right_mask = ~left_mask
        left_y, right_y = y[left_mask], y[right_mask]
        if len(left_y) == 0 or len(right_y) == 0:
            return 1
        n = len(y)
        n_left, n_right = len(left_y), len(right_y)
        return (n_left / n) * self.gini_index(left_y) + (n_right / n) * self.gini_index(right_y)

    def best_split(self, X, y):
        best_gini = 1
        best_feature = None
        best_threshold = None
        features = np.random.choice(X.shape[1], self.n_features, replace=False) if self.n_features else range(
            X.shape[1])

        for feature_idx in features:
            thresholds = np.unique(X[:, feature_idx])
            for threshold in thresholds:
                gini = self.weighted_gini(X, y, feature_idx, threshold)
                if gini < best_gini:
                    best_gini = gini
                    best_feature = feature_idx
                    best_threshold = threshold
        return best_feature, best_threshold, best_gini

    def build_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))
        if depth >= self.max_depth or n_samples < 2 or n_classes == 1:
            return Node(value=np.bincount(y).argmax())
        feature, threshold, gini = self.best_split(X, y)
        if feature is None:
            return Node(value=np.bincount(y).argmax())
        left_mask = X[:, feature] == threshold
        right_mask = ~left_mask
        left_X, left_y = X[left_mask], y[left_mask]
        right_X, right_y = X[right_mask], y[right_mask]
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


class CustomRandomForest:
    def __init__(self, n_trees=3, max_depth=3, n_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.n_features = n_features
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        n_samples = X.shape[0]
        for _ in range(self.n_trees):
            # Bootstrap sample
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_sample, y_sample = X[indices], y[indices]
            # Train tree
            tree = DecisionTreeGini(max_depth=self.max_depth, n_features=self.n_features)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):
        # Get predictions from all trees
        predictions = np.array([tree.predict(X) for tree in self.trees])
        # Majority voting
        return np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=predictions)


# Example usage
if __name__ == "__main__":
    from sklearn.metrics import accuracy_score

    # Dataset
    X = np.array([[1, 0], [1, 1], [0, 1], [0, 0]])  # Baarish, Budget
    y = np.array([0, 0, 1, 0])  # Party? (Yes=1, No=0)

    # Train Random Forest
    rf = CustomRandomForest(n_trees=3, max_depth=3, n_features=1)
    rf.fit(X, y)

    # Predict
    y_pred = rf.predict(X)
    print("Predictions:", y_pred)
    print("Accuracy:", accuracy_score(y, y_pred))