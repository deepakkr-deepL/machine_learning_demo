import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import export_graphviz
import graphviz

# Sample data: Size (sq.ft), Bedrooms, aur Price (lakhs)
X = np.array([[500, 1], [1000, 2], [1500, 3], [2000, 4], [2500, 3], [3000, 5]])
y = np.array([2, 4, 6, 8, 10, 12])

# Scale X
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

dt_reg = DecisionTreeRegressor(max_depth=3, random_state=42)
dt_reg.fit(X_scaled, y)

# Predict
X_test = np.array([[750, 1.5], [1750, 3.5], [2750, 4.5]])
X_test_scaled = scaler.transform(X_test)
y_pred = dt_reg.predict(X_test_scaled)
print("Feature Importances:", dt_reg.feature_importances_)
# Print predictions
for i, x in enumerate(X_test):
    print(f"Size {x[0]} sq.ft, Bedrooms {x[1]}: Predicted Price {y_pred[i]:.2f} lakhs")



# dot_data = export_graphviz(dt_reg, feature_names=['Size', 'Bedrooms'], filled=True)
# graph = graphviz.Source(dot_data)
# graph.render("decision_tree", format="png", view=True)
