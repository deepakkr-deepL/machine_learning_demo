import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# Node class for decision tree
class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


# Decision Tree Regressor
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

        # Select random features
        selected_features = np.random.choice(feature_indices, self.max_features, replace=False)
        best_feature, best_threshold, best_mse = None, None, float('inf')
        best_left_idx, best_right_idx = None, None

        # Try all thresholds for selected features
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


# Random Forest Regressor
class RandomForestRegressorCustom:
    def __init__(self, n_estimators=3, max_depth=2, max_features=2, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []
        self.feature_importances_ = None

    def fit(self, X, y):
        np.random.seed(self.random_state)
        self.trees = []
        self.feature_importances_ = np.zeros(X.shape[1])
        n_samples = X.shape[0]
        feature_indices = np.arange(X.shape[1])

        for _ in range(self.n_estimators):
            # Bootstrap sampling
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_sample, y_sample = X[indices], y[indices]
            tree = DecisionTreeRegressorCustom(max_depth=self.max_depth, max_features=self.max_features)
            tree.fit(X_sample, y_sample, feature_indices)
            self.trees.append(tree)
            # Feature importance (simplified: count splits per feature)
            self._update_feature_importance(tree, X_sample, y_sample)

        self.feature_importances_ /= self.n_estimators
        return self

    def _update_feature_importance(self, tree, X, y):
        def traverse(node, X, y):
            if node.value is not None:
                return
            left_idx = X[:, node.feature] <= node.threshold
            right_idx = X[:, node.feature] > node.threshold
            mse_before = np.var(y) * len(y)
            mse_left = np.var(y[left_idx]) * len(y[left_idx]) if len(y[left_idx]) > 0 else 0
            mse_right = np.var(y[right_idx]) * len(y[right_idx]) if len(y[right_idx]) > 0 else 0
            mse_reduction = mse_before - (mse_left + mse_right)
            self.feature_importances_[node.feature] += mse_reduction
            traverse(node.left, X[left_idx], y[left_idx])
            traverse(node.right, X[right_idx], y[right_idx])

        traverse(tree.tree_, X, y)

    def predict(self, X):
        predictions = np.array([tree.predict(X) for tree in self.trees])
        return np.mean(predictions, axis=0)


# Dataset
data = {
    'X1': [1, 2, 3, 4, 5, 6],
    'X2': [2, 3, 3, 4, 5, 6],
    'X3': [5, 10, 8, 3, 6, 4],
    'y': [8, 9, 10, 11, 12, 13]
}
df = pd.DataFrame(data)
X = df[['X1', 'X2', 'X3']].values
y = df['y'].values

# Train Custom Random Forest
model = RandomForestRegressorCustom(n_estimators=3, max_depth=2, max_features=2, random_state=42)
model.fit(X, y)

# Predictions
predictions = model.predict(X)
print("Predictions:", predictions)

# Feature Importance
feature_names = ['X1', 'X2', 'X3']
print("Feature Importances:", dict(zip(feature_names, model.feature_importances_)))

# Visualize Feature Importance
plt.figure(figsize=(8, 6))
plt.bar(feature_names, model.feature_importances_, color=['#4CAF50', '#2196F3', '#FF9800'])
plt.xlabel('Features')
plt.ylabel('Importance')
plt.title('Feature Importance in Custom Random Forest')
plt.show()
