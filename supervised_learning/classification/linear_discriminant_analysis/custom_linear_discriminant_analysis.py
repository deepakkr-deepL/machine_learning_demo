import numpy as np
import matplotlib.pyplot as plt


def custom_lda(X, y, n_components=1):
    """
    Custom LDA implementation for 2 classes.
    X: Input data (n_samples, n_features)
    y: Target labels (0 or 1 for two classes)
    n_components: Number of discriminant axes (1 for 2 classes)
    Returns: Transformed data and projection vector
    """
    # Step 1: Separate data by class using y
    class_0 = X[y == 0]
    class_1 = X[y == 1]

    # Step 2: Compute mean vectors for each class
    mean_0 = np.mean(class_0, axis=0)
    mean_1 = np.mean(class_1, axis=0)

    # Step 3: Compute within-class scatter matrix (Sw)
    Sw = np.zeros((X.shape[1], X.shape[1]))
    for x in class_0:
        diff = (x - mean_0).reshape(-1, 1)
        Sw += diff @ diff.T
    for x in class_1:
        diff = (x - mean_1).reshape(-1, 1)
        Sw += diff @ diff.T

    # Step 4: Compute between-class scatter matrix (Sb)
    mean_diff = (mean_0 - mean_1).reshape(-1, 1)
    Sb = mean_diff @ mean_diff.T

    # Step 5: Solve eigenvalue problem for Sw^-1 * Sb
    eigenvalues, eigenvectors = np.linalg.eig(np.linalg.inv(Sw) @ Sb)

    # Step 6: Sort eigenvectors by eigenvalues (descending)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]

    # Step 7: Select top n_components eigenvectors
    W = eigenvectors[:, :n_components]

    # Step 8: Project data onto W
    X_lda = X @ W

    return X_lda, W


# Example dataset
X = np.array([[1, 1], [2, 2], [3, 1], [5, 5], [6, 4], [4, 5]])  # 2D data
y = np.array([0, 0, 0, 1, 1, 1])  # Class labels (0 and 1)

# Apply custom LDA
X_lda, W = custom_lda(X, y, n_components=1)

# Plot results
plt.scatter(X_lda[y == 0], np.zeros_like(X_lda[y == 0]), label='Class 0', c='blue')
plt.scatter(X_lda[y == 1], np.zeros_like(X_lda[y == 1]), label='Class 1', c='red')
plt.xlabel('LD1')
plt.title('Custom LDA Projection')
plt.legend()
plt.show()

# Print projected data
print("Projected Data (X_lda):")
print(X_lda)