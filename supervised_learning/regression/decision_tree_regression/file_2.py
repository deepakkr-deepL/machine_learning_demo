import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Sample data: Size (sq.ft), Bedrooms, aur Price (lakhs)
X = np.array([[500, 1], [1000, 2], [1500, 3], [2000, 4], [2500, 3], [3000, 5]])
y = np.array([2, 4, 6, 8, 10, 12])

# Scale X
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Decision Tree Regressor
dt_reg = DecisionTreeRegressor(random_state=42)

# Parameter grid
param_grid = {
    'max_depth': [2, 3, 4, 5, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

# GridSearchCV
grid_search = GridSearchCV(dt_reg, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
grid_search.fit(X_scaled, y)

# Best parameters
print("Best Parameters:", grid_search.best_params_)

# Best model se predict
best_model = grid_search.best_estimator_
X_test = np.array([[750, 1.5], [1750, 3.5], [2750, 4.5]])
X_test_scaled = scaler.transform(X_test)
y_pred = best_model.predict(X_test_scaled)

# Print predictions
for i, x in enumerate(X_test):
    print(f"Size {x[0]} sq.ft, Bedrooms {x[1]}: Predicted Price {y_pred[i]:.2f} lakhs")

# Visualize tree
from sklearn.tree import export_graphviz
import graphviz

dot_data = export_graphviz(best_model, feature_names=['Size', 'Bedrooms'], filled=True)
graph = graphviz.Source(dot_data)
graph.render("decision_tree_tuned", format="png", view=True)