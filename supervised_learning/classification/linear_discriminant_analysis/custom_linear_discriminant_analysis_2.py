import numpy as np


class CustomLDA:
    def fit(self, X, y):
        self.class_labels = np.unique(y)
        mean_overall = np.mean(X, axis=0)
        n_features = X.shape[1]
        S_W = np.zeros((n_features, n_features))
        S_B = np.zeros((n_features, n_features))
        self.class_means_proj = {}

        for c in self.class_labels:
            X_c = X[y == c]
            mean_c = np.mean(X_c, axis=0)
            S_W += (X_c - mean_c).T @ (X_c - mean_c)
            n_c = X_c.shape[0]
            mean_diff = (mean_c - mean_overall).reshape(n_features, 1)
            S_B += n_c * (mean_diff @ mean_diff.T)

        # 🔧 FIX: Use pseudo-inverse to handle singular S_W
        eig_vals, eig_vecs = np.linalg.eig(np.linalg.pinv(S_W) @ S_B)

        sorted_indices = np.argsort(-np.abs(eig_vals))
        self.w = eig_vecs[:, sorted_indices[0]]  # For binary LDA: top vector

        # Store class means in projected space
        for c in self.class_labels:
            X_c = X[y == c]
            X_c_proj = X_c @ self.w
            self.class_means_proj[c] = np.mean(X_c_proj)

    def transform(self, X):
        return X @ self.w

    def predict(self, X):
        X_proj = self.transform(X)
        preds = []

        for x in X_proj:
            # Assign to class with nearest projected class mean
            closest_class = min(
                self.class_means_proj,
                key=lambda c: np.abs(x - self.class_means_proj[c])
            )
            preds.append(closest_class)

        return np.array(preds)


if __name__ == "__main__":
    # Training data (2 features, 2 classes)
    X = np.array([
        [2, 3], [3, 4], [4, 5],  # Class 0
        [7, 8], [8, 9], [9, 10]  # Class 1
    ])
    y = np.array([0, 0, 0, 1, 1, 1])

    lda = CustomLDA()
    lda.fit(X, y)

    # Test data
    X_test = np.array([
        [3.5, 4.5],  # Close to class 0
        [8.5, 9.5]  # Close to class 1
    ])

    predictions = lda.predict(X_test)
    print("Predictions:", predictions)
