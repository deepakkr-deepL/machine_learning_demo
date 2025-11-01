import numpy as np
import pandas as pd
from statsmodels.miscmodels.ordinal_model import OrderedModel
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# Dummy dataset: [Study Hours, Attendance %] -> Grade (A=0, B=1, C=2, ordered)
data = {
    'Study_Hours': [2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Attendance': [60, 65, 70, 75, 80, 85, 90, 95, 98],
    'Grade': [2, 2, 1, 1, 1, 0, 0, 0, 0]  # A=0, B=1, C=2 (ordered: A > B > C)
}
df = pd.DataFrame(data)

# Feature scaling
scaler = StandardScaler()
X = df[['Study_Hours', 'Attendance']].values
X_scaled = scaler.fit_transform(X)
y = df['Grade'].values

# Fit Ordinal Logistic Regression model
model = OrderedModel(y, X_scaled, distr='logit')
result = model.fit(method='bfgs')

# Predictions
predictions = result.predict(X_scaled).argmax(axis=1)

# Probabilities
probabilities = result.predict(X_scaled)

# Print results
print("Scaled Features:")
print(X_scaled)
print("Actual Labels:", y)
print("Predictions:", predictions)
print("Probabilities (A, B, C):")
print(probabilities)
print("Learned Parameters:", result.params)

# Plot decision boundaries (approximate visualization)
def plot_decision_boundary(X, y, model, scaler):
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

    # Scale mesh points
    mesh_points = scaler.transform(np.c_[xx.ravel(), yy.ravel()])
    Z = model.predict(mesh_points).argmax(axis=1)
    Z = Z.reshape(xx.shape)

    # Plot
    cmap_light = plt.cm.get_cmap('RdBu', 3)
    cmap_bold = plt.cm.get_cmap('RdBu', 3)
    plt.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_bold, edgecolors='k')
    plt.xlabel("Study Hours")
    plt.ylabel("Attendance %")
    plt.title("Ordinal Logistic Regression Decision Boundary")
    plt.show()

# Plot
plot_decision_boundary(X, y, result, scaler)