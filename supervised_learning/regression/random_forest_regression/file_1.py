import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

# Sample data
X = np.array([[500, 1], [1000, 2], [1500, 3], [2000, 4], [2500, 3], [3000, 5]])
y = np.array([2, 4, 6, 8, 10, 12])

# Scale X
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Random Forest Regressor
rf_reg = RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)
rf_reg.fit(X_scaled, y)

# Test point
X_test = np.array([[500, 1]])
X_test_scaled = scaler.transform(X_test)

# Get predictions from individual trees
individual_predictions = [tree.predict(X_test_scaled) for tree in rf_reg.estimators_]
individual_predictions = np.array(individual_predictions).flatten()

# Final prediction (average)
final_prediction = rf_reg.predict(X_test_scaled)[0]

# Print individual tree predictions (first 10 trees for brevity)
print("Predictions from first 10 trees:")
for i, pred in enumerate(individual_predictions[:10]):
    print(f"Tree {i+1}: {pred:.2f} lakhs")

print(f"\nFinal Prediction (Average of 100 trees): {final_prediction:.2f} lakhs")

# Calculate variance of tree predictions
print(f"Variance of Tree Predictions: {np.var(individual_predictions):.2f}")