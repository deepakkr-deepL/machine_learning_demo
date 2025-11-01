import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class CustomRidge:
    def __init__(self, alpha=1.0, max_iter=1000, learning_rate=0.001, tol=1e-4):

        self.alpha = alpha
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.tol = tol
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):

        n_samples, n_features = X.shape
        self.coef_ = np.zeros(n_features)
        self.intercept_ = 0.0

        for _ in range(self.max_iter):
            y_pred = np.dot(X, self.coef_) + self.intercept_
            # Clip predictions to avoid overflow
            y_pred = np.clip(y_pred, -1e10, 1e10)

            residuals = y_pred - y
            grad_coef = (2 / n_samples) * np.dot(X.T, residuals) + 2 * self.alpha * self.coef_
            grad_intercept = (2 / n_samples) * np.sum(residuals)

            # Clip gradients to avoid instability
            grad_coef = np.clip(grad_coef, -1e5, 1e5)
            grad_intercept = np.clip(grad_intercept, -1e5, 1e5)

            self.coef_ -= self.learning_rate * grad_coef
            self.intercept_ -= self.learning_rate * grad_intercept

            if np.max(np.abs(grad_coef)) < self.tol and abs(grad_intercept) < self.tol:
                break

        return self

    def predict(self, X):

        return np.clip(np.dot(X, self.coef_) + self.intercept_, -1e10, 1e10)


class CustomRidgeCV:
    def __init__(self, alphas=None, cv=5, max_iter=1000, learning_rate=0.001, tol=1e-4, random_state=None):

        if alphas is None:
            self.alphas = np.logspace(-3, 2, 50)  # 50 values from 0.001 to 100
        else:
            self.alphas = np.array(alphas)
        self.cv = cv
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.tol = tol
        self.random_state = random_state
        self.best_alpha_ = None
        self.coef_ = None
        self.intercept_ = None
        self.mse_path_ = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def fit(self, X, y):

        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

        # Ensure cv is not greater than number of samples
        n_samples = X_scaled.shape[0]
        if self.cv > n_samples:
            self.cv = n_samples
            print(f"Warning: cv={self.cv} is greater than n_samples={n_samples}. Setting cv to {n_samples} (LOOCV).")

        kf = KFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        mse_scores = np.zeros((len(self.alphas), self.cv))

        for i, alpha in enumerate(self.alphas):
            ridge = CustomRidge(alpha=alpha, max_iter=self.max_iter,
                                learning_rate=self.learning_rate, tol=self.tol)
            fold_mse = []

            for train_idx, test_idx in kf.split(X_scaled):
                X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
                y_train, y_test = y_scaled[train_idx], y_scaled[test_idx]

                ridge.fit(X_train, y_train)
                y_pred = ridge.predict(X_test)
                mse = mean_squared_error(y_test, y_pred)
                fold_mse.append(mse)

            mse_scores[i] = fold_mse

        mean_mse = np.mean(mse_scores, axis=1)
        self.mse_path_ = mse_scores
        best_idx = np.argmin(mean_mse)
        self.best_alpha_ = self.alphas[best_idx]

        # Fit final model with best alpha on scaled data
        final_ridge = CustomRidge(alpha=self.best_alpha_, max_iter=self.max_iter,
                                  learning_rate=self.learning_rate, tol=self.tol)
        final_ridge.fit(X_scaled, y_scaled)
        self.coef_ = final_ridge.coef_
        self.intercept_ = final_ridge.intercept_

        return self

    def predict(self, X):

        X_scaled = self.scaler_X.transform(X)
        ridge = CustomRidge(alpha=self.best_alpha_, max_iter=self.max_iter,
                            learning_rate=self.learning_rate, tol=self.tol)
        ridge.coef_ = self.coef_
        ridge.intercept_ = self.intercept_
        y_scaled_pred = ridge.predict(X_scaled)
        return self.scaler_y.inverse_transform(y_scaled_pred.reshape(-1, 1)).ravel()


# Example usage
if __name__ == "__main__":
    # Sample data
    X = np.array([[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8]])
    y = np.array([10, 14, 18, 22, 26])

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize and fit CustomRidgeCV
    custom_ridge_cv = CustomRidgeCV(cv=3, random_state=42, max_iter=2000, learning_rate=0.001)
    custom_ridge_cv.fit(X_train, y_train)

    # Print results
    print("Best alpha:", custom_ridge_cv.best_alpha_)
    print("Coefficients:", custom_ridge_cv.coef_)
    print("Intercept:", custom_ridge_cv.intercept_)

    # Make predictions
    y_pred = custom_ridge_cv.predict(X_test)
    print("Mean Squared Error on Test Set:", mean_squared_error(y_test, y_pred))
