import numpy as np
from sklearn.linear_model import Lasso, LassoCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Sample data
X = np.array([[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8]])
y = np.array([10, 14, 18, 22, 26])

# Step 1: Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 2: Use LassoCV to find the best alpha
lasso_cv = LassoCV(alphas=None, cv=5, max_iter=1000, random_state=42)
lasso_cv.fit(X_train, y_train)

# Get the best alpha
best_alpha = lasso_cv.alpha_
print("Best alpha from LassoCV:", best_alpha)

# Step 3: Use the best alpha in a Lasso model
lasso = Lasso(alpha=best_alpha)
lasso.fit(X_train, y_train)

# Step 4: Make predictions and evaluate
y_pred = lasso.predict(X_test)
mse = mean_squared_error(y_test, y_pred)

# Print results
print("Lasso Coefficients:", lasso.coef_)
print("Intercept:", lasso.intercept_)
print("Mean Squared Error on Test Set:", mse)