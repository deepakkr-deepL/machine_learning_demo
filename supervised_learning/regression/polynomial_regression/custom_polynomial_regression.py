import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score

# Seed for reproducibility
np.random.seed(3)

# Synthetic dataset
X = np.array([[1000], [1200], [1500], [1800], [2000], [2200], [2500], [3000]])  # House size (sqft)
y = np.array([20, 25, 35, 50, 65, 85, 110, 150])  # House price (lakhs)

# Reshape X for sklearn (2D array)
X = X.reshape(-1, 1)

# Train-test split (manual for simplicity)
X_train = X[:6]
y_train = y[:6]
X_test = X[6:]
y_test = y[6:]

# Polynomial Regression (degree=2)
degree = 2
polyreg = make_pipeline(PolynomialFeatures(degree), LinearRegression())
polyreg.fit(X_train, y_train)

# Predictions
y_pred = polyreg.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Coefficients:", polyreg.named_steps['linearregression'].coef_)
print("Model Intercept:", polyreg.named_steps['linearregression'].intercept_)
print("Mean Squared Error:", mse)
print("R-squared Score:", r2)
print("Actual Prices (y_test):", y_test)
print("Predicted Prices (y_pred):", y_pred)

# New prediction
new_house = np.array([[2700]])  # 2700 sqft house
prediction = polyreg.predict(new_house)
print("New House Price Prediction (lakhs):", prediction[0])

# Plotting
X_plot = np.linspace(1000, 3000, 100).reshape(-1, 1)
y_plot = polyreg.predict(X_plot)
plt.scatter(X, y, color='blue', label='Data Points')
plt.plot(X_plot, y_plot, color='red', label='Polynomial Fit (degree=2)')
plt.xlabel('House Size (sqft)')
plt.ylabel('House Price (lakhs)')
plt.title('Polynomial Regression: House Size vs Price')
plt.legend()
plt.show()