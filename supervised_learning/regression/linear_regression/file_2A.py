import numpy as np
import matplotlib.pyplot as plt

# Given data
x = np.array([1, 2, 3, 4, 5])
y = np.array([35000, 40000, 45000, 50000, 55000])

# Calculate means
x_mean = np.mean(x)
y_mean = np.mean(y)

# Calculate slope (m)
numerator = np.sum((x - x_mean) * (y - y_mean))
denominator = np.sum((x - x_mean) ** 2)
m = numerator / denominator

# Calculate intercept (b)
b = y_mean - m * x_mean

# Print the equation
line_eq = f"y = {m:.0f}x + {b:.0f}"

# Predict salary for 6 years of experience
x_pred = 6
y_pred = m * x_pred + b

# Create regression line
x_line = np.linspace(0, 6.5, 100)
y_line = m * x_line + b

# Plot
plt.figure(figsize=(8, 5))
plt.scatter(x, y, color='blue', label='Data Points')
plt.plot(x_line, y_line, color='red', label=f'Regression Line: {line_eq}')
plt.scatter(x_pred, y_pred, color='green', s=100, zorder=5, label=f'Predicted (6 yrs): ₹{y_pred:.0f}')
plt.title("Linear Regression: Salary vs Years of Experience")
plt.xlabel("Years of Experience")
plt.ylabel("Salary (₹)")
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.show()
