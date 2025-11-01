import numpy as np
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# Dataset
X = np.array([[1.0, 2, 5], [1.5, 3, 10], [2.0, 3, 8], [2.5, 4, 3]])
y = np.array([10, 15, 20, 25])

# Train model
model = DecisionTreeRegressor(max_depth=4, random_state=42)
model.fit(X, y)

# Plot the tree
plt.figure(figsize=(12, 8))
plot_tree(model, feature_names=['Size', 'Bedrooms', 'Age'], filled=True, rounded=True, fontsize=10)
plt.title("Decision Tree Regression (max_depth=2)")
plt.show()