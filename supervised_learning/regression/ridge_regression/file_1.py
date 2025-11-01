from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

# Sample data
X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])  # Features
y = np.array([3, 7, 11, 15])  # Target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling features (important for ridge regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Ridge regression model
ridge = Ridge(alpha=1.0)  # alpha = λ (penalty parameter)
ridge.fit(X_train_scaled, y_train)

# Predictions
y_pred = ridge.predict(X_test_scaled)

test = ridge.predict(np.array([[9,10]]))

print("Tested data", test)
print("Coefficients:", ridge.coef_)
print("Intercept:", ridge.intercept_)