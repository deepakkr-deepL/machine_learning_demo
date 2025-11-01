import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Seed for reproducibility
np.random.seed(3)

# Synthetic dataset banao (20 samples for complexity)
X = np.array([
    [1.6, 120, 15, 5, 4], [2.0, 150, 12, 3, 4], [1.8, 130, 18, 2, 2], [1.4, 100, 20, 7, 4],
    [2.5, 200, 10, 1, 4], [1.5, 110, 16, 6, 2], [2.2, 180, 13, 4, 4], [1.8, 140, 14, 3, 2],
    [1.6, 125, 17, 5, 4], [2.0, 160, 11, 2, 4], [1.4, 90, 22, 8, 2], [1.7, 135, 15, 4, 4],
    [2.3, 190, 12, 2, 4], [1.9, 145, 13, 3, 2], [1.5, 105, 19, 6, 4], [2.1, 170, 10, 2, 4],
    [1.8, 130, 16, 5, 2], [1.6, 115, 18, 4, 4], [2.0, 155, 14, 3, 4], [1.7, 120, 17, 5, 2]
])
y = np.array([15, 25, 20, 12, 35, 14, 30, 22, 16, 27, 10, 18, 32, 23, 13, 28, 19, 15, 26, 17])

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Polynomial features (degree=2 for non-linear relationships)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X_scaled)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.3, random_state=3)

# Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Performance metrics
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Coefficients:", model.coef_)
print("Model Intercept:", model.intercept_)
print("Mean Squared Error:", mse)
print("R-squared Score:", r2)
print("Actual Prices (y_test):", y_test)
print("Predicted Prices (y_pred):", y_pred)

# New car prediction
new_car = np.array([[1.8, 140, 15, 3, 4]])  # Engine 1.8L, 140 HP, 15 km/l, 3 years, 4 doors
new_car_scaled = scaler.transform(new_car)
new_car_poly = poly.transform(new_car_scaled)
prediction = model.predict(new_car_poly)
print("New Car Price Prediction (in lakhs):", prediction[0])

# Optional: Plot actual vs predicted prices
