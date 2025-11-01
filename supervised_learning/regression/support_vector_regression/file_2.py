from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt

# Sample data: Experience (years) aur Salary (lakhs)
X = np.array([[1], [2], [3], [4], [5]])  # Experience
y = np.array([3, 5, 7, 9, 11])  # Salary in lakhs

# Scale X (y ko scale nahi kar rahe kyunki values reasonable range mein hain)
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X)

# SVR model with Linear Kernel
svr_linear = SVR(kernel='linear', C=1, epsilon=0.5)
svr_linear.fit(X_scaled, y)

# Predict
X_test = np.array([[1.5], [2.5], [3.5]]).reshape(-1, 1)
X_test_scaled = scaler_X.transform(X_test)
y_pred = svr_linear.predict(X_test_scaled)

# Print predictions
for i, x in enumerate(X_test):
    print(f"Experience {x[0]} years: Predicted Salary {y_pred[i]:.2f} lakhs")

# Plot
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X_test, y_pred, color='red', label='Linear SVR Prediction')
plt.xlabel('Experience (years)')
plt.ylabel('Salary (lakhs)')
plt.title('SVR with Linear Kernel')
plt.legend()
plt.show()