import numpy as np


class CustomLogisticRegression:
    def __init__(self, learning_rate=0.01, num_iterations=1000):
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.weights = None
        self.bias = None
        self.costs = []

    def sigmoid(self, z):
        # Sigmoid function to map values to (0, 1)
        return 1 / (1 + np.exp(-z))

    def compute_loss(self, y, y_pred):
        # Log loss (binary cross-entropy)
        m = len(y)
        y_pred = np.clip(y_pred, 1e-10, 1 - 1e-10)  # Avoid log(0)
        loss = - (1 / m) * np.sum(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))
        return loss

    def fit(self, X, y):
        # Initialize weights and bias
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        # Gradient Descent
        for _ in range(self.num_iterations):
            # Forward pass
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self.sigmoid(linear_model)

            # Compute loss
            loss = self.compute_loss(y, y_pred)
            self.costs.append(loss)

            # Compute gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)

            # Update weights and bias
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict_proba(self, X):
        # Predict probabilities
        linear_model = np.dot(X, self.weights) + self.bias
        return self.sigmoid(linear_model)

    def predict(self, X, threshold=0.5):
        # Predict class labels (0 or 1)
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)


# Example usage
if __name__ == "__main__":
    # Dummy dataset: Study hours and Pass(1)/Fail(0)
    X = np.array([[2], [4], [6], [8], [10]])
    y = np.array([0, 0, 1, 1, 1])

    # Initialize and train model
    model = CustomLogisticRegression(learning_rate=0.1, num_iterations=1000)
    model.fit(X, y)

    # Predictions
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    print("Predictions:", predictions)
    print("Probabilities:", probabilities)

    # Plot loss over iterations
    import matplotlib.pyplot as plt

    plt.plot(model.costs)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Loss over Iterations")
    plt.show()
