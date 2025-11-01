import numpy as np


class CustomPCA:
    def __init__(self, n_components):
        """
        Initialize CustomPCA with number of components to keep.

        Parameters:
        n_components (int): Number of principal components to retain.
        """
        self.n_components = n_components
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        """
        Fit the PCA model to the data.

        Parameters:
        X (numpy array): Input data of shape (n_samples, n_features).

        Returns:
        self: Fitted CustomPCA object.
        """
        # Step 1: Standardize the data (mean = 0, std = 1)
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0, ddof=1)
        # Avoid division by zero
        self.std_[self.std_ == 0] = 1
        X_std = (X - self.mean_) / self.std_

        # Step 2: Compute covariance matrix
        cov_matrix = np.cov(X_std.T, bias=False)

        # Step 3: Compute eigenvalues and eigenvectors
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        # Sort eigenvalues and eigenvectors in descending order
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        # Step 4: Select top n_components
        self.components_ = eigenvectors[:, :self.n_components]
        self.explained_variance_ = eigenvalues[:self.n_components]
        self.explained_variance_ratio_ = self.explained_variance_ / np.sum(eigenvalues)

        return self

    def transform(self, X):
        """
        Transform the data to the principal component space.

        Parameters:
        X (numpy array): Input data of shape (n_samples, n_features).

        Returns:
        X_transformed (numpy array): Transformed data of shape (n_samples, n_components).
        """
        if self.components_ is None:
            raise ValueError("Model not fitted. Call fit() first.")

        # Standardize the input data using the same mean and std from fit
        X_std = (X - self.mean_) / self.std_

        # Project data onto principal components
        X_transformed = np.dot(X_std, self.components_)

        return X_transformed

    def fit_transform(self, X):
        """
        Fit the model and transform the data in one step.

        Parameters:
        X (numpy array): Input data of shape (n_samples, n_features).

        Returns:
        X_transformed (numpy array): Transformed data of shape (n_samples, n_components).
        """
        return self.fit(X).transform(X)


# Example usage
if __name__ == "__main__":
    # Sample dataset
    X = np.array([
        [1, 2, 3],
        [2, 3, 5],
        [3, 5, 7],
        [4, 6, 8],
        [5, 8, 10]
    ])

    # Initialize CustomPCA with 2 components
    pca = CustomPCA(n_components=2)

    # Fit and transform the data
    X_transformed = pca.fit_transform(X)

    print("Transformed Data:\n", X_transformed)
    print("Principal Components:\n", pca.components_)
    print("Explained Variance Ratio:", pca.explained_variance_ratio_)