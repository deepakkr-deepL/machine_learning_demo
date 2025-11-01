import numpy as np

# Within-Class Scatter Matrix
S_W = np.array([[2.5, 1.5, 4.5], [1.5, 1.1667, 4.1667], [4.5, 4.1667, 17.1667]])

# Between-Class Scatter Matrix
S_B = np.array([[15, 12, -15.5], [12, 9.6667, -12.1666], [-15.5, -12.1666, 16.8333]])

# Compute S_W inverse
S_W_inv = np.linalg.inv(S_W)

# Compute S_W_inv * S_B
A = np.dot(S_W_inv, S_B)

# Eigenvalues and Eigenvectors
eigenvalues, eigenvectors = np.linalg.eig(A)
print("Eigenvalues:", eigenvalues)
print("Vector :",eigenvectors)
print("Eigenvectors (for top 2 eigenvalues):\n", eigenvectors[:, np.argsort(eigenvalues)[::-1][:2]])