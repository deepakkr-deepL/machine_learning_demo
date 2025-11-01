import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

np.random.seed(3)


def calculate_adjusted_r2(test_data: [int], r2_squared: float):
    n = X.shape[0]  # samples
    p = X.shape[1]  # features
    if n <= p + 1:
        raise ValueError("Adjusted R² not defined: need more samples than features+1")
    return 1 - ((1 - r2_squared) * (n - 1)) / (n - p - 1)


X = np.array([
    [1200, 2, 10], [1500, 3, 5], [1800, 4, 2], [900, 1, 15], [1300, 2, 8],
    [2000, 4, 3], [1600, 3, 6], [1100, 2, 12], [1700, 3, 4], [1400, 2, 7]
])

y = np.array([30, 45, 60, 25, 35, 70, 50, 28, 55, 40])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=3)
model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Performance metrics
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("Model Coefficients:", model.coef_)
print("Model Intercept:", model.intercept_)
print("Mean Squared Error:", mse)
print("Mean absolute Error:", mae)
print("Root Mean-squared Error:", rmse)
print("R-squared Score:", r2)
print("Adjusted R-squared Score:", calculate_adjusted_r2(test_data=X_test, r2_squared=r2))

print("Predictions for Test Set:", y_pred)
print("Actual Prices (y_test):", y_test)

new_house = np.array([[1550, 3, 5]])
prediction = model.predict(new_house)
print("New House Price Prediction (in lakhs):", prediction[0])
