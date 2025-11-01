import numpy as np


class CustomElasticNet:
    def __init__(self, alpha=0.1, l1_ratio=0.5, lr=0.01, n_iters=1000):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.lr = lr
        self.n_iters = n_iters

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):
            y_pred = np.dot(X, self.weights) + self.bias
            error = y_pred - y

            # Gradients
            dw = (2 / n_samples) * np.dot(X.T, error)
            db = (2 / n_samples) * np.sum(error)

            # Add regularization
            dw += self.alpha * (
                    self.l1_ratio * np.sign(self.weights) +  # L1 part
                    2 * (1 - self.l1_ratio) * self.weights  # L2 part
            )

            # Gradient descent step
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias
