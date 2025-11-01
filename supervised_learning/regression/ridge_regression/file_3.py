import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# Custom dataset
np.random.seed(42)
n_samples = 100
x1 = np.random.normal(0, 1, n_samples)
x2 = x1 + 2  # x2 is directly dependent on x1
x3 = np.random.normal(0, 1, n_samples)
X = np.column_stack((x1, x2, x3))
y = 2 * x1 + 1.5 * x2 + 0.5 * x3 + np.random.normal(0, 0.3, n_samples)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Linear Regression
lr = LinearRegression()
lr.fit(X_scaled, y)
print("Linear Regression Coefficients:", lr.coef_)

# Ridge Regression (alpha=1)
ridge = Ridge(alpha=1.0)
ridge.fit(X_scaled, y)
print("Ridge Regression Coefficients:", ridge.coef_)