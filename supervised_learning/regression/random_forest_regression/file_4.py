import numpy as np
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# Dataset
X = np.array([[1], [2], [3], [4], [5], [6]])
y = np.array([8, 9, 10, 11, 12, 13])

# Train Random Forest
model = RandomForestRegressor(n_estimators=3, max_depth=2, random_state=42)
model.fit(X, y)

# Print predictions
print("Predictions:", model.predict(X))

# Visualize one tree (e.g., first tree)
plt.figure(figsize=(12, 8))
plot_tree(model.estimators_[0], feature_names=['X1'], filled=True, rounded=True, fontsize=10)
plt.title("First Tree in Random Forest")
plt.show()