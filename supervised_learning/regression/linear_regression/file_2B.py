import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Given data
x = np.array([1, 2, 3, 4, 5])
y = np.array([35000, 40000, 45000, 50000, 55000])

model = LinearRegression()
model.fit(x.reshape(-1, 1), y, )

# Get the slope (coefficient) and intercept
m_sklearn = model.coef_[0]
b_sklearn = model.intercept_
line_eq_sklearn = f"y = {m_sklearn:.0f}x + {b_sklearn:.0f}"

# Predict for 6 years
x_pred_arr = np.array([[6]])

y_pred_sklearn = model.predict(x_pred_arr)[0]
x_line = np.linspace(0, 6.5, 100)
# Line for plotting
y_line_sklearn = model.predict(x_line.reshape(-1, 1))

# Plot
plt.figure(figsize=(8, 5))
plt.scatter(x, y, color='blue', label='Data Points')
plt.plot(x_line, y_line_sklearn, color='orange', label=f'Sklearn Line: {line_eq_sklearn}')
plt.scatter(x_pred_arr, y_pred_sklearn, color='purple', s=100, zorder=5, label=f'Predicted (6 yrs): ₹{y_pred_sklearn:.0f}')
plt.title("Linear Regression with sklearn")
plt.xlabel("Years of Experience")
plt.ylabel("Salary (₹)")
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.show()
