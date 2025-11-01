import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor

# Training data
X = np.array([[1200, 2, 5], [1500, 3, 3], [1800, 4, 2], [1000, 1, 7]])
y = np.array([50, 70, 90, 40])

# Scale features
scaler_X = StandardScaler()
X_scaled = scaler_X.fit_transform(X)

# Scale target
scaler_y = StandardScaler()
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

# Train MLP
mlp = MLPRegressor(hidden_layer_sizes=(4,), activation='relu', solver='adam',
                   max_iter=1000, random_state=42, learning_rate_init=0.01)
mlp.fit(X_scaled, y_scaled)

# Extract trained weights
w_hidden = mlp.coefs_[0]  # 3x4 matrix (input to hidden)
b_hidden = mlp.intercepts_[0]  # 4 biases (hidden)
w_out = mlp.coefs_[1]  # 4x1 matrix (hidden to output)
b_out = mlp.intercepts_[1]  # 1 bias (output)

print("Trained Weights (Input to Hidden):")
print(w_hidden)
print("Hidden Biases:", b_hidden)
print("Trained Weights (Hidden to Output):")
print(w_out)
print("Output Bias:", b_out)