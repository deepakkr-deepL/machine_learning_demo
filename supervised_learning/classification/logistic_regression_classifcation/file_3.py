import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Dummy dataset: [Study Hours, Attendance %] -> Grade (A=0, B=1, C=2)
X = np.array([
    [2, 60],  # Grade C
    [3, 65],  # Grade C
    [4, 70],  # Grade B
    [5, 75],  # Grade B
    [6, 80],  # Grade B
    [7, 85],  # Grade A
    [8, 90],  # Grade A
    [9, 95],  # Grade A
    [10, 98]  # Grade A
])
y = np.array([2, 2, 1, 1, 1, 0, 0, 0, 0])  # A=0, B=1, C=2

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Initialize and train model
model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000)
model.fit(X_scaled, y)

# Predictions and probabilities
predictions = model.predict(X_scaled)
probabilities = model.predict_proba(X_scaled)

# Print results
print("Scaled Features:")
print(X_scaled)
print("Actual Labels:", y)
print("Predictions:", predictions)
print("Probabilities (A, B, C):")
print(probabilities)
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
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])
    plt.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_bold, edgecolors='k')
    plt.xlabel("Study Hours")
    plt.ylabel("Attendance %")
    plt.title("Multinomial Logistic Regression Decision Boundary")
    plt.show()

# Plot
plot_decision_boundary(X, y, model, scaler)