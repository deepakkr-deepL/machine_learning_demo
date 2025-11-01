import pandas as pd
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Sample data
data = {
    'Size': [1500, 1600, 1700, 1800, 2000],
    'Bedrooms': [3, 3, 3, 4, 4],
    'Age': [10, 15, 20, 10, 5],
    'Price': [300000, 320000, 340000, 360000, 400000]
}
df = pd.DataFrame(data)

X = df[['Size', 'Bedrooms', 'Age']].to_numpy()
y = df['Price']

# Scale X
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ElasticNet model
model = ElasticNet(alpha=0.1, l1_ratio=0.5)  # α = regularization strength
model.fit(X_scaled, y)

print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)

# Predict on scaled input
new_house = scaler.transform([[1900, 4, 8]])
prediction = model.predict(new_house)
print("Predicted Price:", prediction[0])

# Evaluate model
y_pred = model.predict(X_scaled)
print("R² Score:", r2_score(y, y_pred))
print("MSE:", mean_squared_error(y, y_pred))
