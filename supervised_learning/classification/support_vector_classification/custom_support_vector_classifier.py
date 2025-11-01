import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class CustomSVC:
    def __init__(self, C=1.0, learning_rate=0.001, n_iters=1000):
        self.C = C  # Penalty parameter
        self.lr = learning_rate  # Learning rate for gradient descent
        self.n_iters = n_iters  # Number of iterations
        self.w = None  # Weights
        self.b = None  # Bias

    def fit(self, X, y):
        n_samples, n_features = X.shape
        # Initialize weights and bias
        self.w = np.zeros(n_features)
        self.b = 0

        # Ensure labels are +1 or -1
        y_ = np.where(y <= 0, -1, 1)

        # Gradient descent
        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                # Check if point is correctly classified and outside margin
                condition = y_[idx] * (np.dot(x_i, self.w) + self.b) >= 1
                if condition:
                    # Update weights to minimize ||w||^2
                    self.w -= self.lr * (2 * self.w)
                else:
                    # Update weights and bias for misclassified or margin-violating points
                    self.w -= self.lr * (2 * self.w - self.C * np.dot(y_[idx], x_i))
                    self.b -= self.lr * (-self.C * y_[idx])

    def predict(self, X):
        # Predict class: +1 or -1 based on w * x + b
        return np.sign(np.dot(X, self.w) + self.b)


# Example usage
if __name__ == "__main__":

    # Generate sample data
    X, y = make_classification(n_samples=100, n_features=2, n_classes=2, n_clusters_per_class=1, random_state=42)
    y = np.where(y == 0, -1, 1)  # Convert labels to +1, -1
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train custom SVC
    svc = CustomSVC(C=1.0, learning_rate=0.001, n_iters=1000)
    svc.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = svc.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
