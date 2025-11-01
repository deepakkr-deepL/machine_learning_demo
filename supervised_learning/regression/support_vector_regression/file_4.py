from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt

# Sample data: Weight (kg) aur Price (rupaye)
X = np.array([[1], [2], [3], [4], [5], [6]])  # Weight
y = np.array([100, 210, 290, 410, 500, 650])  # Price

# Scale X (y ko scale nahi kar rahe kyunki values reasonable range mein hain)
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X)

# SVR model with Linear Kernel
epsilon = 50  # Epsilon tube ki width (50 rupaye)
svr_linear = SVR(kernel='linear', C=1, epsilon=epsilon)
svr_linear.fit(X_scaled, y)

# Predictions for smooth line
X_test = np.linspace(min(X), max(X), 100).reshape(-1, 1)
X_test_scaled = scaler_X.transform(X_test)
y_pred = svr_linear.predict(X_test_scaled)

# Epsilon tube ke boundaries
upper_bound = y_pred + epsilon
lower_bound = y_pred - epsilon

# Plot
plt.figure(figsize=(10, 6))
plt.scatter(X, y, color='blue', label='Actual Data', s=100)
plt.plot(X_test, y_pred, color='red', label='SVR Linear Fit', linewidth=2)
plt.fill_between(X_test.flatten(), lower_bound, upper_bound, color='gray', alpha=0.3, label='Epsilon Tube')
plt.xlabel('Weight (kg)')
plt.ylabel('Price (rupaye)')
plt.title(f'SVR with Linear Kernel (Epsilon = {epsilon})')
plt.legend()
plt.grid(True)
plt.show()

# Print predictions for some points
sample_weights = [[1.5], [3.5], [5.5]]
sample_weights_scaled = scaler_X.transform(sample_weights)
sample_pred = svr_linear.predict(sample_weights_scaled)

for i, x in enumerate(sample_weights):
    print(f"Weight {x[0]} kg: Predicted Price {sample_pred[i]:.2f} rupaye")