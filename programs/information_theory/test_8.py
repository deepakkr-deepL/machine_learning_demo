import numpy as np

# Covariance matrix
Sigma = np.array([[0.1, 0], [0, 0.1]])

# Calculate inverse
Sigma_inv = np.linalg.inv(Sigma)

print("Inverse of covariance matrix:\n", Sigma_inv)

# Verify: Sigma * Sigma_inv should be identity
identity = np.dot(Sigma, Sigma_inv)
print("Sigma * Sigma_inv (should be identity):\n", identity)