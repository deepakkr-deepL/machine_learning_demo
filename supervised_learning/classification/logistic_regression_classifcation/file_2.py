import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Dummy dataset: [Study Hours, Attendance %] -> Pass(1)/Fail(0)
X = np.array([
    [2, 60],  # Fail
    [4, 70],  # Fail
    [6, 85],  # Pass
    [8, 90],  # Pass
    [10, 95]  # Pass
])
y = np.array([0, 0, 1, 1, 1])

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Initialize and train model
model = LogisticRegression()
model.fit(X_scaled, y)

# Predictions and probabilities
predictions = model.predict(X_scaled)
probabilities = model.predict_proba(X_scaled)[:, 1]

# Print results
print("Scaled Features:")
print(X_scaled)
print("Actual Labels:", y)
print("Predictions:", predictions)
print("Probabilities:", probabilities)
print("Learned Weights:", model.coef_)
print("Learned Bias:", model.intercept_)


# Plot decision boundary
def plot_decision_boundary(X, y, model, scaler):
    h = 0.02  # Step size for mesh
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

    # Scale mesh points
    mesh_points = scaler.transform(np.c_[xx.ravel(), yy.ravel()])
    Z = model.predict(mesh_points)
    Z = Z.reshape(xx.shape)

    # Plot
    plt.contourf(xx, yy, Z, cmap=plt.cm.RdBu, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.RdBu, edgecolors='k')
    plt.xlabel("Study Hours")
    plt.ylabel("Attendance %")
    plt.title("Logistic Regression Decision Boundary")
    plt.show()


# Plot
plot_decision_boundary(X, y, model, scaler)
