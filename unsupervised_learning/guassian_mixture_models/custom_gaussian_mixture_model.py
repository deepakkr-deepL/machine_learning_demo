import numpy as np
import matplotlib.pyplot as plt


class CustomGMM:
    def __init__(self, n_components, max_iter=100, tol=1e-4, random_state=None):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.means_ = None
        self.covariances_ = None
        self.weights_ = None
        self.log_likelihoods_ = []

    def _initialize_parameters(self, X):
        """Initialize means, covariances, and weights."""
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape
        # Randomly select means from data points
        idx = np.random.choice(n_samples, self.n_components, replace=False)
        self.means_ = X[idx].copy()
        # Initialize covariances as identity matrices
        self.covariances_ = np.array([np.cov(X.T) for _ in range(self.n_components)])
        # Uniform weights
        self.weights_ = np.ones(self.n_components) / self.n_components

    def _gaussian_pdf(self, X, mean, cov):
        """Calculate Gaussian probability density."""
        n_features = X.shape[1]
        det_cov = np.linalg.det(cov)
        inv_cov = np.linalg.inv(cov)
        diff = X - mean
        exponent = -0.5 * np.sum(diff @ inv_cov * diff, axis=1)
        coef = 1 / np.sqrt((2 * np.pi) ** n_features * det_cov)
        return coef * np.exp(exponent)

    def _e_step(self, X):
        """Expectation: Compute responsibilities."""
        n_samples = X.shape[0]
        responsibilities = np.zeros((n_samples, self.n_components))

        for k in range(self.n_components):
            responsibilities[:, k] = self.weights_[k] * self._gaussian_pdf(X, self.means_[k], self.covariances_[k])

        responsibilities /= responsibilities.sum(axis=1, keepdims=True)
        return responsibilities

    def _m_step(self, X, responsibilities):
        """Maximization: Update means, covariances, weights."""
        n_samples = X.shape[0]
        Nk = responsibilities.sum(axis=0)

        # Update means
        self.means_ = np.dot(responsibilities.T, X) / Nk[:, np.newaxis]

        # Update covariances
        for k in range(self.n_components):
            diff = X - self.means_[k]
            self.covariances_[k] = np.dot(responsibilities[:, k] * diff.T, diff) / Nk[k]
            # Add small value to diagonal for numerical stability
            self.covariances_[k] += np.eye(X.shape[1]) * 1e-6

        # Update weights
        self.weights_ = Nk / n_samples

    def _log_likelihood(self, X):
        """Compute log-likelihood."""
        n_samples = X.shape[0]
        likelihood = np.zeros(n_samples)
        for k in range(self.n_components):
            likelihood += self.weights_[k] * self._gaussian_pdf(X, self.means_[k], self.covariances_[k])
        return np.sum(np.log(likelihood))

    def fit(self, X):
        """Fit GMM using EM algorithm."""
        self._initialize_parameters(X)

        for iteration in range(self.max_iter):
            # E-Step
            responsibilities = self._e_step(X)

            # M-Step
            self._m_step(X, responsibilities)

            # Check convergence
            log_likelihood = self._log_likelihood(X)
            self.log_likelihoods_.append(log_likelihood)
            if len(self.log_likelihoods_) > 1 and abs(self.log_likelihoods_[-1] - self.log_likelihoods_[-2]) < self.tol:
                break

        return self

    def predict(self, X):
        """Predict cluster labels (hard clustering)."""
        responsibilities = self._e_step(X)
        return np.argmax(responsibilities, axis=1)

    def predict_proba(self, X):
        """Predict probabilities (soft clustering)."""
        return self._e_step(X)


# Dataset
X = np.array([
    [1, 1],  # P1
    [1.2, 1.2],  # P2
    [1.1, 1.3],  # P3
    [5, 5],  # P4
    [5.2, 5.2],  # P5
    [5.1, 5.3]  # P6
])

# Initialize and fit GMM
gmm = CustomGMM(n_components=2, random_state=0)
gmm.fit(X)
labels = gmm.predict(X)
probs = gmm.predict_proba(X)

# Print results
print("Cluster labels:", labels)
print("Probabilities:\n", probs)
print("Means:\n", gmm.means_)
print("Covariances:\n", gmm.covariances_)

# Plotting
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=labels, s=100, cmap='viridis', marker='o')
plt.scatter(gmm.means_[:, 0], gmm.means_[:, 1], c='red', s=200, marker='x', label='Means')
plt.title('Custom GMM Clustering (2 components)')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.legend()
plt.grid(True)
plt.show()