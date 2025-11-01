import numpy as np


class CustomDecisionTreeRegression:
    def __init__(self, max_depth=1):
        self.max_depth = max_depth

    def fit(self, X, y):
        best_mse = float('inf')
        best_split = None
        self.pred_left = None
        self.pred_right = None

        for feature_index in range(X.shape[1]):
            thresholds = np.unique(X[:, feature_index])
            for threshold in thresholds:
                left_mask = X[:, feature_index] <= threshold
                right_mask = X[:, feature_index] > threshold

                if len(y[left_mask]) == 0 or len(y[right_mask]) == 0:
                    continue

                mse = (
                        np.var(y[left_mask]) * len(y[left_mask]) +
                        np.var(y[right_mask]) * len(y[right_mask])
                )

                if mse < best_mse:
                    best_mse = mse
                    best_split = (feature_index, threshold)
                    self.pred_left = np.mean(y[left_mask])
                    self.pred_right = np.mean(y[right_mask])

        self.feature_index, self.threshold = best_split

    def predict(self, X):
        y_pred = []
        for x in X:
            if x[self.feature_index] <= self.threshold:
                y_pred.append(self.pred_left)
            else:
                y_pred.append(self.pred_right)
        return np.array(y_pred)


class CustomRandomForestRegression:
    def __init__(self, n_estimators=5, max_depth=1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        n_samples = X.shape[0]

        for _ in range(self.n_estimators):
            # Bootstrapped sample
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_sample = X[indices]
            y_sample = y[indices]

            tree = CustomDecisionTreeRegression(max_depth=self.max_depth)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        return np.mean(tree_preds, axis=0)


# Sample Data
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 6, 8, 10])  # y = 2 * x

# Train
model = CustomRandomForestRegression(n_estimators=3)
model.fit(X, y)

# Predict
X_test = np.array([[1.5], [3], [4.5]])
predictions = model.predict(X_test)

print("Predictions:", predictions)
