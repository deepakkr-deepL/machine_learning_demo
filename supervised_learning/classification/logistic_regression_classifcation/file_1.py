import numpy as np
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

# Dummy data
X = np.array([[1], [2], [3], [4], [5], [6]])  # Study hours
y = np.array([0, 0, 0, 1, 1, 1])  # Pass (1) or Fail (0)

# Model training
model = LogisticRegression()
model.fit(X, y)

# Predictions
y_pred = model.predict(X)
probabilities = model.predict_proba(X)[:, 1]  # Probability of class 1

# Plot
plt.scatter(X, y, color='blue', label='Actual')
plt.plot(X, probabilities, color='red', label='Predicted Probability')
plt.xlabel('Study Hours')
plt.ylabel('Pass Probability')
plt.legend()
plt.show()