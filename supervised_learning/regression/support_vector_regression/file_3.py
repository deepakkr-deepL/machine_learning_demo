from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt

# Sample data: Speed (km/h) aur Mileage (km/l)
X = np.array([[20], [40], [60], [80], [100]])  # Speed
y = np.array([25, 30, 28, 22, 15])  # Mileage

# Scale X aur y (kyunki y ka scale bhi affect karta hai polynomial kernel mein)
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X)

scaler_y = StandardScaler()
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

# SVR model with Polynomial Kernel
svr_poly = SVR(kernel='poly', degree=3, C=1, epsilon=0.1)
svr_poly.fit(X_scaled, y_scaled)

# Predict
X_test = np.linspace(20, 100, 100).reshape(-1, 1)  # Smooth curve ke liye
X_test_scaled = scaler_X.transform(X_test)
y_pred_scaled = svr_poly.predict(X_test_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

# Print predictions for some points
sample_speeds = [[30], [50], [70]]
sample_speeds_scaled = scaler_X.transform(sample_speeds)
sample_pred_scaled = svr_poly.predict(sample_speeds_scaled)
sample_pred = scaler_y.inverse_transform(sample_pred_scaled.reshape(-1, 1)).ravel()

for i, x in enumerate(sample_speeds):
    print(f"Speed {x[0]} km/h: Predicted Mileage {sample_pred[i]:.2f} km/l")

# Plot
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X_test, y_pred, color='red', label='Polynomial SVR Prediction')
plt.xlabel('Speed (km/h)')
plt.ylabel('Mileage (km/l)')
plt.title('SVR with Polynomial Kernel (Degree=3)')
plt.legend()
plt.show()