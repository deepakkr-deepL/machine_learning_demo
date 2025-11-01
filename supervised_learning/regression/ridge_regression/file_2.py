import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Seed for reproducibility
np.random.seed(42)

# Custom dataset with multicollinearity
n_samples = 100
x1 = np.random.normal(0, 1, n_samples)  # Feature 1

x2 = x1 + np.random.normal(0, 0.1, n_samples)  # Feature 2 (highly correlated with x1)
x3 = np.random.normal(0, 1, n_samples)  # Feature 3 (independent)
X = np.column_stack((x1, x2, x3))
y = 2 * x1 + 1.5 * x2 + 0.5 * x3 + np.random.normal(0, 0.3, n_samples)  # Target

# Check correlation matrix for multicollinearity
corr_matrix = pd.DataFrame(X, columns=['x1', 'x2', 'x3']).corr()
print("Correlation Matrix:\n", corr_matrix)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
lr_mse = mean_squared_error(y_test, lr.predict(X_test_scaled))
lr_coefs = lr.coef_

# Ridge Regression with different alpha values
alphas = [0.01, 0.1, 1, 10, 100]
ridge_mse = []
ridge_coefs = []

for alpha in alphas:
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_train_scaled, y_train)
    ridge_mse.append(mean_squared_error(y_test, ridge.predict(X_test_scaled)))
    ridge_coefs.append(ridge.coef_)

# Print results
print("\nLinear Regression MSE:", lr_mse)
print("Linear Regression Coefficients:", lr_coefs)
for i, alpha in enumerate(alphas):
    print(f"\nRidge Regression (alpha={alpha}) MSE:", ridge_mse[i])
    print(f"Ridge Regression (alpha={alpha}) Coefficients:", ridge_coefs[i])

# Plotting MSE vs Alpha
plt.figure(figsize=(10, 6))
plt.plot(alphas, ridge_mse, marker='o', label='Ridge MSE')
plt.axhline(y=lr_mse, color='r', linestyle='--', label='Linear Regression MSE')
plt.xscale('log')
plt.xlabel('Alpha (λ)')
plt.ylabel('Mean Squared Error')
plt.title('MSE vs Alpha for Ridge Regression')
plt.legend()
plt.grid(True)
plt.show()

# Plotting Coefficients vs Alpha
plt.figure(figsize=(10, 6))
ridge_coefs = np.array(ridge_coefs)
for i in range(ridge_coefs.shape[1]):
    plt.plot(alphas, ridge_coefs[:, i], marker='o', label=['x1', 'x2', 'x3'][i])
plt.xscale('log')
plt.xlabel('Alpha (λ)')
plt.ylabel('Coefficient Value')
plt.title('Ridge Regression Coefficients vs Alpha')
plt.legend()
plt.grid(True)
plt.show()