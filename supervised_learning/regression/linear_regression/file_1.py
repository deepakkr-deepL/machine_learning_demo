import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Height (X) and Weight (y) data
X = np.array([[150], [160], [170], [180], [190]])
y = np.array([50, 55, 65, 70, 80])

# Create and train the model
model = LinearRegression()
model.fit(X, y, )

# Predict weight for a person 175 cm tall
height = 175
predicted_weight = model.predict([[height]])
print(f"Predicted weight for height {height} cm: {predicted_weight[0]:.2f} kg")




# Plotting
plt.scatter(X, y, color='blue', label='Actual data')
plt.plot(X, model.predict(X), color='red', label='Regression line')
plt.xlabel("Height (cm)")
plt.ylabel("Weight (kg)")
plt.title("Linear Regression Example")
plt.legend()
plt.grid(True)
plt.show()
