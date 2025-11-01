import numpy as np
import matplotlib.pyplot as plt

X = np.array([[1], [2], [3], [4], [5]])  # Weight
y = np.array([100, 210, 290, 410, 500])  # Price

C = 1.0  # Penalty parameter
epsilon = 50  # Epsilon tube ki width
learning_rate = 0.01  # Gradient descent learning rate
n_iterations = 1000  # Number of iterations

# Initialize parameters
n_samples, n_features = X.shape
w = np.zeros(n_features)  # Weights
b = 0  # Bias


# Custom SVR Loss Function aur Gradient Descent
def epsilon_insensitive_loss(y_true, y_pred, epsilon):
    errors = np.abs(y_true - y_pred) - epsilon
    return np.maximum(0, errors)


def compute_gradients(X, y, w, b, C, epsilon):
    y_pred = X.dot(w) + b
    errors = y - y_pred
    abs_errors = np.abs(errors)

    # Gradient w.r.t. w
    dw = w.copy()  # L2 regularization term
    for i in range(n_samples):
        if abs_errors[i] > epsilon:
            # Gradient for points outside epsilon tube
            dw += -C * np.sign(errors[i]) * X[i]

    # Gradient w.r.t. b
    db = 0
    for i in range(n_samples):
        if abs_errors[i] > epsilon:
            db += -C * np.sign(errors[i])

    return dw, db


# Training
for _ in range(n_iterations):
    dw, db = compute_gradients(X, y, w, b, C, epsilon)
    w -= learning_rate * dw
    b -= learning_rate * db


# Predictions
def predict(X, w, b):
    return X.dot(w) + b


# Test predictions
X_test = np.linspace(min(X), max(X), 100).reshape(-1, 1)
y_pred = predict(X_test, w, b)

# Epsilon tube boundaries
upper_bound = y_pred + epsilon
lower_bound = y_pred - epsilon

# Plot
plt.figure(figsize=(10, 6))
plt.scatter(X, y, color='blue', label='Actual Data', s=100)
plt.plot(X_test, y_pred, color='red', label='SVR Linear Fit', linewidth=2)
plt.fill_between(X_test.flatten(), lower_bound, upper_bound, color='gray', alpha=0.3, label='Epsilon Tube')
plt.xlabel('Weight (kg)')
plt.ylabel('Price (rupaye)')
plt.title(f'Custom SVR with Linear Kernel (Epsilon = {epsilon})')
plt.legend()
plt.grid(True)
plt.show()

# Print predictions for some points
sample_weights = np.array([[1.5], [3.5], [5.5]])
sample_pred = predict(sample_weights, w, b)

for i, x in enumerate(sample_weights):
    print(f"Weight {x[0]} kg: Predicted Price {sample_pred[i]:.2f} rupaye")

# Compute loss
y_train_pred = predict(X, w, b)
loss = np.mean(epsilon_insensitive_loss(y, y_train_pred, epsilon))
print(f"Training Loss: {loss:.2f}")