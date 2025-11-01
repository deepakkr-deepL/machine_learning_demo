import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Dummy dataset
X = np.array([[1200, 2, 5], [1500, 3, 3], [1800, 4, 2], [1000, 1, 7]])
y = np.array([50, 70, 90, 40])  # Prices in lakhs

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# MLP Regressor
mlp = MLPRegressor(hidden_layer_sizes=(4, 4), activation='relu', solver='adam', max_iter=1000, random_state=42)

# Train
mlp.fit(X_train, y_train)

# Predict
y_pred = mlp.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
print(f"Predicted Prices: {y_pred}")