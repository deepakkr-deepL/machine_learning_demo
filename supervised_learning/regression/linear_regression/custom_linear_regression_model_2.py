import numpy as np
import matplotlib.pyplot as plt

# Dataset
x = np.array([1, 2, 3, 4])
y = np.array([3, 5, 7, 9])


# Step 1: Loss Function Define Karo
def loss_function(m, c, x, y):
    y_pred = m * x + c
    errors = y - y_pred
    return np.sum(errors ** 2)  # Sum of squared errors


# Step 2: Gradient Descent se Coefficients Nikalo
def gradient_descent(x, y, learning_rate=0.01, iterations=1000):
    m = 0  # Initial guess for slope
    c = 0  # Initial guess for intercept
    n = len(x)  # Number of data points

    for _ in range(iterations):
        # Predictions
        y_pred = m * x + c

        # Gradients w.r.t. m and c
        # dm = -(2 / n) * np.sum(x * (y - y_pred))  # Partial derivative w.r.t. m
        # dc = -(2 / n) * np.sum(y - y_pred)  # Partial derivative w.r.t. c

        dm = (2 / n) * np.sum(x * (y_pred-y))  # Partial derivative w.r.t. m
        dc = (2 / n) * np.sum(y_pred-y)  # Partial derivative w.r.t. c

        # Update m and c
        m -= learning_rate * dm
        c -= learning_rate * dc

        # Optional: Print loss every 100 iterations
        if _ % 100 == 0:
            current_loss = loss_function(m, c, x, y)
            print(f"Iteration {_}: Loss = {current_loss:.4f}, m = {m:.4f}, c = {c:.4f}")

    return m, c


# Run Gradient Descent
m, c = gradient_descent(x, y, learning_rate=0.01, iterations=1000)
print(f"\nFinal Model: y = {m:.4f}x + {c:.4f}")

# Step 3: Predictions aur Loss Calculate Karo
y_pred = m * x + c
final_loss = loss_function(m, c, x, y)
print(f"Final Predictions: {y_pred}")
print(f"Final Loss: {final_loss:.4f}")

# Step 4: Scikit-learn se Cross-Check
from sklearn.linear_model import LinearRegression

X = x.reshape(-1, 1)  # Reshape for sklearn
model = LinearRegression()
model.fit(X, y)
sklearn_m = model.coef_[0]
sklearn_c = model.intercept_
print(f"Scikit-learn Model: y = {sklearn_m:.4f}x + {sklearn_c:.4f}")

# Step 5: Loss Function ka Surface Visualize Karo
# m_values = np.linspace(0, 4, 100)  # Range of m values
# c_values = np.linspace(-2, 4, 100)  # Range of c values
# M, C = np.meshgrid(m_values, c_values)
# Loss = np.zeros(M.shape)
#
# for i in range(M.shape[0]):
#     for j in range(M.shape[1]):
#         Loss[i, j] = loss_function(M[i, j], C[i, j], x, y)
#
# # Plot Loss Surface
# fig = plt.figure(figsize=(10, 7))
# ax = fig.add_subplot(111, projection='3d')
# ax.plot_surface(M, C, Loss, cmap='viridis')
# ax.set_xlabel('Slope (m)')
# ax.set_ylabel('Intercept (c)')
# ax.set_zlabel('Loss')
# ax.set_title('Loss Function Surface')
# plt.show()

# Step 6: Data aur Model Fit Visualize Karo
# plt.scatter(x, y, color='blue', label='Data Points')
# plt.plot(x, y_pred, color='red', label=f'Fit: y = {m:.2f}x + {c:.2f}')
# plt.xlabel('x')
# plt.ylabel('y')
# plt.title('Linear Regression Fit')
# plt.legend()
# plt.show()
