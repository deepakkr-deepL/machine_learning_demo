import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# Generate synthetic dataset
np.random.seed(42)
X = np.random.rand(100, 4) * 10  # 100 samples, 4 features
y = np.sum(X, axis=1) + np.random.randn(100) * 0.5  # Target with some noise

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features and target
scaler_X = StandardScaler()
scaler_y = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

# Define alphas to try
alphas = np.logspace(-3, 2, 50)  # 50 values from 0.001 to 100

# Use RidgeCV to find best alpha
ridge_cv = RidgeCV(alphas=alphas, cv=5, scoring='neg_mean_squared_error')
ridge_cv.fit(X_train_scaled, y_train_scaled)

# Best alpha
best_alpha = ridge_cv.alpha_
print("Best alpha from RidgeCV:", best_alpha)

# Train final Ridge model with best alpha
ridge = Ridge(alpha=best_alpha)
ridge.fit(X_train_scaled, y_train_scaled)

# Make predictions
y_pred_scaled = ridge.predict(X_test_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()  # Inverse transform to original scale
mse = mean_squared_error(y_test, y_pred)

# Print results
print("Ridge Coefficients:", ridge.coef_)
print("Intercept (scaled):", ridge.intercept_)
print("Mean Squared Error on Test Set:", mse)

# Plot MSE vs alpha
mse_scores = -ridge_cv.score(X_train_scaled, y_train_scaled)  # Negated because scoring is neg_mean_squared_error
plt.plot(np.log10(alphas), mse_scores, marker='o')
plt.xlabel('log10(alpha)')
plt.ylabel('Mean Squared Error (Cross-Validation)')
plt.title('MSE vs Alpha (RidgeCV)')
plt.axvline(np.log10(best_alpha), color='r', linestyle='--', label=f'Best alpha: {best_alpha:.4f}')
plt.legend()
plt.show()