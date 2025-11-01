from sklearn.ensemble import RandomForestRegressor
import numpy as np

X = np.array([[1.0, 2, 5], [1.5, 3, 10], [2.0, 3, 8], [2.5, 4, 3]])
y = np.array([10, 15, 20, 25])

model = RandomForestRegressor(n_estimators=10, max_depth=2, random_state=42)
model.fit(X, y)
print(model.predict(X))