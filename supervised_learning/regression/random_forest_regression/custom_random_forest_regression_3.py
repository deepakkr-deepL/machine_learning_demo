import numpy as np

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

class DecisionTreeRegressorCustom:
    def __init__(self, max_depth=2, max_features=2):
        self.max_depth = max_depth
        self.max_features = max_features
        self.tree_ = None

    def fit(self, X, y, feature_indices):
        self.tree_ = self._grow_tree(X, y, feature_indices, depth=0)
        return self

    def _grow_tree(self, X, y, feature_indices, depth):
        n_samples = len(y)
        if depth >= self.max_depth or n_samples <= 1:
            return Node(value=np.mean(y))

        # Random feature selection (2 out of 5 features)
        selected_features = np.random.choice(feature_indices, self.max_features, replace=False)
        best_feature, best_threshold, best_mse = None, None, float('inf')
        best_left_idx, best_right_idx = None, None

        for feature in selected_features:
            thresholds = np.unique(X[:, feature])
            for threshold in thresholds:
                left_idx = X[:, feature] <= threshold
                right_idx = X[:, feature] > threshold
                if sum(left_idx) == 0 or sum(right_idx) == 0:
                    continue
                y_left, y_right = y[left_idx], y[right_idx]
                mse_left = np.var(y_left) * len(y_left) if len(y_left) > 0 else 0
                mse_right = np.var(y_right) * len(y_right) if len(y_right) > 0 else 0
                mse = (mse_left + mse_right) / n_samples
                if mse < best_mse:
                    best_mse = mse
                    best_feature = feature
                    best_threshold = threshold
                    best_left_idx, best_right_idx = left_idx, right_idx

        if best_feature is None:
            return Node(value=np.mean(y))

        left_node = self._grow_tree(X[best_left_idx], y[best_left_idx], feature_indices, depth + 1)
        right_node = self._grow_tree(X[best_right_idx], y[best_right_idx], feature_indices, depth + 1)
        return Node(feature=best_feature, threshold=best_threshold, left=left_node, right=right_node)

    def predict(self, X):
        return np.array([self._predict_one(x, self.tree_) for x in X])

    def _predict_one(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)

class RandomForestRegressorCustom:
    def __init__(self, n_estimators=3, max_depth=2, max_features=2, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        np.random.seed(self.random_state)
        self.trees = []
        n_samples = X.shape[0]
        feature_indices = np.arange(X.shape[1])

        for _ in range(self.n_estimators):
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_sample, y_sample = X[indices], y[indices]
            tree = DecisionTreeRegressorCustom(max_depth=self.max_depth, max_features=self.max_features)
            tree.fit(X_sample, y_sample, feature_indices)
            self.trees.append(tree)
        return self

    def predict(self, X):
        predictions = np.array([tree.predict(X) for tree in self.trees])
        return np.mean(predictions, axis=0)

# Dataset with 5 features
X = np.array([[1, 2, 5, 0.5, 2020], [2, 3, 10, 0.7, 2018], [3, 3, 8, 0.6, 2019],
              [4, 4, 3, 0.8, 2021], [5, 5, 6, 0.9, 2017], [6, 6, 4, 1.0, 2020]])
y = np.array([8, 9, 10, 11, 12, 13])

# Train and Predict
model = RandomForestRegressorCustom(n_estimators=3, max_depth=2, max_features=2, random_state=42)
model.fit(X, y)
predictions = model.predict(X)
print("Predictions:", predictions)