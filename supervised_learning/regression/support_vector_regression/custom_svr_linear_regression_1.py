import numpy as np


class CustomSVR:
    def __init__(self, epsilon=0.1, C=1.0, learning_rate=0.01, max_iterations=1000):
        """
        Initialize the Support Vector Regression model.

        Parameters:
        epsilon : float, width of the epsilon-insensitive tube
        C : float, regularization parameter
        learning_rate : float, step size for gradient descent
        max_iterations : int, maximum number of iterations for optimization
        """
        self.epsilon = epsilon
        self.C = C
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        """
        Train the SVR model using gradient descent.

        Parameters:
        X : numpy array, shape (n_samples, n_features), training data
        y : numpy array, shape (n_samples,), target values
        """
        n_samples, n_features = X.shape

        # Initialize weights and bias
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        # Gradient descent
        for _ in range(self.max_iterations):
            # Compute predictions
            y_pred = np.dot(X, self.weights) + self.bias

            # Compute gradients for weights and bias
            grad_w = np.zeros(n_features)
            grad_b = 0.0

            for i in range(n_samples):
                error = y_pred[i] - y[i]

                # Check if the point is outside the epsilon tube
                if abs(error) > self.epsilon:
                    # Gradient for points violating the epsilon tube
                    if error > 0:
                        grad_w += self.C * X[i]
                        grad_b += self.C
                    else:
                        grad_w -= self.C * X[i]
                        grad_b -= self.C

            # Update weights and bias
            self.weights -= self.learning_rate * grad_w / n_samples
            self.bias -= self.learning_rate * grad_b / n_samples

    def predict(self, X):
        """
        Predict using the trained SVR model.

        Parameters:
        X : numpy array, shape (n_samples, n_features), input data

        Returns:
        y_pred : numpy array, shape (n_samples,), predicted values
        """
        return np.dot(X, self.weights) + self.bias


# Example usage
if __name__ == "__main__":
    # Generate sample data
    np.random.seed(42)
    X = np.random.rand(100, 1) * 10
    y = 2 * X.squeeze() + np.random.randn(100) * 0.5

    # Initialize and train the model
    svr = CustomSVR(epsilon=0.5, C=1.0, learning_rate=0.01, max_iterations=1000)
    svr.fit(X, y)

    # Make predictions
    y_pred = svr.predict(X)

    # Print sample predictions
    print("Sample predictions:", y_pred[:5])
    print("Actual values:", y[:5])