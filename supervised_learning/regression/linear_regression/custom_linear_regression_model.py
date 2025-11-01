import numpy as np
from sklearn.linear_model import LinearRegression

# Seed for reproducibility
np.random.seed(3)

# Synthetic dataset
X = np.array([
    [2, 50],  # 2 hours, 50 prev score
    [4, 60],  # 4 hours, 60 prev score
    [6, 80],  # 6 hours, 80 prev score
    [1, 30],  # 1 hour, 30 prev score
    [3, 45],  # 3 hours, 45 prev score
    [5, 70]  # 5 hours, 70 prev score
])
y = np.array([55, 65, 85, 40, 50, 75])  # Final exam marks


# Custom Linear Regression Model
class CustomLinearRegression:
    def __init__(self, learning_rate=0.01, iterations=1000):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None
        self.losses = []

    def fit(self, X, y):
        # Initialize weights and bias

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)  # Initialize weights to zero
        self.bias = 0  # Initialize bias to zero

        # Gradient Descent
        for _ in range(self.iterations):
            # Forward pass: y_pred = X * weights + bias
            y_pred = np.dot(X, self.weights) + self.bias

            # Compute gradients
            dw = (2 / n_samples) * np.dot(X.T, (y_pred - y))  # Gradient for weights
            db = (2 / n_samples) * np.sum(y_pred - y)  # Gradient for bias

            # Update weights and bias
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # Compute Mean Squared Error (loss)
            loss = np.mean((y_pred - y) ** 2)
            self.losses.append(loss)

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias


# Train-test split (manual for simplicity)
X_train = X[:4]  # First 4 samples for training
y_train = y[:4]
X_test = X[4:]  # Last 2 samples for testing
y_test = y[4:]

# Feature scaling (Standardization)
mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)
X_train_scaled = (X_train - mean) / std
X_test_scaled = (X_test - mean) / std

# Train custom model
model = CustomLinearRegression(learning_rate=0.01, iterations=1000)
model.fit(X_train_scaled, y_train)

# Predict
y_pred = model.predict(X_test_scaled)

# Evaluate
mse = np.mean((y_test - y_pred) ** 2)
print("Model Weights:", model.weights)
print("Model Bias:", model.bias)
print("Mean Squared Error:", mse)
print("Actual Marks (y_test):", y_test)
print("Predicted Marks (y_pred):", y_pred)
print("Predicted Marks (y_pred)pppppp:", model.weights)

# New prediction
new_student = np.array([[5, 70]])  # 5 hours, 70 prev score
new_student_scaled = (new_student - mean) / std
prediction = model.predict(new_student_scaled)
print("New Student Marks Prediction:", prediction[0])
