import numpy as np
import math

# Dataset
X = np.array([[25, 30], [30, 50], [35, 40], [40, 60], [45, 55], [50, 35]])
y = np.array(['No', 'Yes', 'No', 'Yes', 'Yes', 'No'])
test_sample = np.array([32, 42])


# Node class for decision tree
class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature  # Feature index for split
        self.threshold = threshold  # Split threshold
        self.left = left  # Left child
        self.right = right  # Right child
        self.value = value  # Prediction for leaf node


# Calculate entropy
def entropy(y):
    classes, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return -np.sum([p * math.log2(p) for p in probs if p > 0])


# Calculate Information Gain for a split
def information_gain(X, y, feature, threshold):
    parent_entropy = entropy(y)
    left_mask = X[:, feature] <= threshold
    right_mask = ~left_mask

    if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
        return 0

    left_entropy = entropy(y[left_mask])
    right_entropy = entropy(y[right_mask])
    weighted_entropy = (np.sum(left_mask) * left_entropy + np.sum(right_mask) * right_entropy) / len(y)
    return parent_entropy - weighted_entropy


# Build a single decision tree
def build_tree(X, y, max_features=1, depth=0, max_depth=10, min_samples_split=2):
    if len(np.unique(y)) == 1 or len(y) < min_samples_split or depth >= max_depth:
        return Node(value=np.bincount(y == 'Yes').argmax())  # Majority class

    n_features = X.shape[1]
    features = np.random.choice(n_features, max_features, replace=False)
    best_gain = -1
    best_feature = None
    best_threshold = None

    # Try all midpoints for selected features
    for feature in features:
        values = np.sort(np.unique(X[:, feature]))
        thresholds = (values[:-1] + values[1:]) / 2
        for threshold in thresholds:
            gain = information_gain(X, y, feature, threshold)
            if gain > best_gain:
                best_gain = gain
                best_feature = feature
                best_threshold = threshold

    if best_gain <= 0:
        return Node(value=np.bincount(y == 'Yes').argmax())

    # Split data
    left_mask = X[:, best_feature] <= best_threshold
    right_mask = ~left_mask
    left_node = build_tree(X[left_mask], y[left_mask], max_features, depth + 1, max_depth, min_samples_split)
    right_node = build_tree(X[right_mask], y[right_mask], max_features, depth + 1, max_depth, min_samples_split)

    return Node(best_feature, best_threshold, left_node, right_node)


# Custom Random Forest Classifier
class CustomRandomForest:
    def __init__(self, n_estimators=3, max_features='sqrt', max_depth=10, min_samples_split=2, random_state=None):
        self.n_estimators = n_estimators
        self.max_features = int(np.sqrt(X.shape[1])) if max_features == 'sqrt' else max_features
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        if self.random_state is not None:
            np.random.seed(self.random_state)

        for _ in range(self.n_estimators):
            # Bootstrap sampling
            indices = np.random.choice(len(X), len(X), replace=True)

            # Dataset
            X = np.array([[25, 30], [30, 50], [35, 40], [40, 60], [45, 55], [50, 35]])
            y = np.array(['No', 'Yes', 'No', 'Yes', 'Yes', 'No'])

            # Node class for decision tree


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature  # Feature index for split
        self.threshold = threshold  # Split threshold
        self.left = left  # Left child
        self.right = right  # Right child
        self.value = value  # Prediction for leaf node


# Calculate entropy
def entropy(y):
    classes, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return -np.sum([p * math.log2(p) for p in probs if p > 0])


# Calculate Information Gain for a split
def information_gain(X, y, feature, threshold):
    parent_entropy = entropy(y)
    left_mask = X[:, feature] <= threshold
    right_mask = ~left_mask

    if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
        return 0

    left_entropy = entropy(y[left_mask])
    right_entropy = entropy(y[right_mask])
    weighted_entropy = (np.sum(left_mask) * left_entropy + np.sum(right_mask) * right_entropy) / len(y)
    return parent_entropy - weighted_entropy


# Build a single decision tree
def build_tree(X, y, max_features=1, depth=0, max_depth=10, min_samples_split=2):
    if len(np.unique(y)) == 1 or len(y) < min_samples_split or depth >= max_depth:
        return Node(value=np.bincount(y == 'Yes').argmax())  # Majority class

    n_features = X.shape[1]
    features = np.random.choice(n_features, max_features, replace=False)
    best_gain = -1
    best_feature = None
    best_threshold = None

    # Try all midpoints for selected features
    for feature in features:
        values = np.sort(np.unique(X[:, feature]))
        thresholds = (values[:-1] + values[1:]) / 2
        for threshold in thresholds:
            gain = information_gain(X, y, feature, threshold)
            if gain > best_gain:
                best_gain = gain
                best_feature = feature
                best_threshold = threshold

    if best_gain <= 0:
        return Node(value=np.bincount(y == 'Yes').argmax())

    # Split data
    left_mask = X[:, best_feature] <= best_threshold
    right_mask = ~left_mask
    left_node = build_tree(X[left_mask], y[left_mask], max_features, depth + 1, max_depth, min_samples_split)
    right_node = build_tree(X[right_mask], y[right_mask], max_features, depth + 1, max_depth, min_samples_split)

    return Node(best_feature, best_threshold, left_node, right_node)


# Custom Random Forest Classifier
class CustomRandomForest:
    def __init__(self, n_estimators=3, max_features='sqrt', max_depth=10, min_samples_split=2, random_state=None):
        self.n_estimators = n_estimators
        self.max_features = int(np.sqrt(X.shape[1])) if max_features == 'sqrt' else max_features
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        if self.random_state is not None:
            np.random.seed(self.random_state)

        for _ in range(self.n_estimators):
            # Bootstrap sampling
            indices = np.random.choice(len(X), len(X), replace=True)
            X_boot = X[indices]
            y_boot = y[indices]
            tree = build_tree(X_boot, y_boot, self.max_features, max_depth=self.max_depth,
                              min_samples_split=self.min_samples_split)
            self.trees.append(tree)

    def predict(self, X):
        predictions = []
        for tree in self.trees:
            pred = self._predict_tree(X, tree)
            predictions.append(pred)
        predictions = np.array(predictions)
        return np.where(np.sum(predictions == 'Yes', axis=0) > self.n_estimators / 2, 'Yes', 'No')

    def _predict_tree(self, X, node):
        if node.value is not None:
            return node.value
        if X[node.feature] <= node.threshold:
            return self._predict_tree(X, node.left)
        return self._predict_tree(X, node.right)

    def predict_proba(self, X):
        predictions = []
        for tree in self.trees:
            pred = self._predict_tree(X, tree)
            predictions.append(pred)
        predictions = np.array(predictions)
        return np.bincount(predictions == 'Yes') / self.n_estimators


# Train and predict
rf = CustomRandomForest(n_estimators=3, max_features='sqrt', random_state=42)
rf.fit(X, y)
prediction = rf.predict(test_sample)
probabilities = rf.predict_proba(test_sample)

print(f"Prediction for Age=32, Income=42: {prediction}")
print(f"Probabilities (No, Yes): {probabilities}")
