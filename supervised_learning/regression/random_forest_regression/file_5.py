import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# Dataset
data = {
    'X1': [1, 2, 3, 4, 5, 6],
    'X2': [2, 3, 3, 4, 5, 6],
    'X3': [5, 10, 8, 3, 6, 4],
    'y': [8, 9, 10, 11, 12, 13]
}
df = pd.DataFrame(data)

# Features and target
X = df[['X1', 'X2', 'X3']].values
y = df['y'].values

# Train Random Forest
model = RandomForestRegressor(n_estimators=3, max_depth=2, random_state=42, max_features=2)
model.fit(X, y)

# Print predictions
print("Predictions:", model.predict(X))

# Feature importance
feature_names = ['X1', 'X2', 'X3']
print("Feature Importances:", dict(zip(feature_names, model.feature_importances_)))

# Visualize first tree
plt.figure(figsize=(12, 8))
plot_tree(model.estimators_[0], feature_names=feature_names, filled=True, rounded=True, fontsize=10)
plt.title("First Tree in Random Forest (3 Features)")
plt.show()

# Feature Importance Plot
plt.figure(figsize=(8, 6))
plt.bar(feature_names, model.feature_importances_, color=['#4CAF50', '#2196F3', '#FF9800'])
plt.xlabel('Features')
plt.ylabel('Importance')
plt.title('Feature Importance in Random Forest')
plt.show()