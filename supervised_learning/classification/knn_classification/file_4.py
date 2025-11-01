import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Custom k-NN Classifier
class CustomKNNClassifier:
    def __init__(self, k=4, weighted_voting=False):
        self.k = k
        self.weighted_voting = weighted_voting
        self.X_train = None
        self.y_train = None
        self.mean = None
        self.std = None

    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        self.mean = np.mean(self.X_train, axis=0)
        self.std = np.std(self.X_train, axis=0) + 1e-8
        self.X_train = (self.X_train - self.mean) / self.std

    def euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def predict(self, X):
        X = np.array(X)
        X_scaled = (X - self.mean) / self.std
        predictions = []
        for x in X_scaled:
            distances = [self.euclidean_distance(x, x_train) for x_train in self.X_train]
            k_indices = np.argsort(distances)[:self.k]
            k_labels = self.y_train[k_indices]
            unique, counts = np.unique(k_labels, return_counts=True)
            predictions.append(unique[np.argmax(counts)])
        return np.array(predictions)

# Dataset
X_train = [
    [500, 700], [800, 650], [600, 720], [450, 680],
    [1200, 800], [700, 600], [550, 690], [2000, 500]
]
y_train = [0, 1, 0, 0, 0, 1, 0, 1]

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)

# Logistic Regression
log_reg = LogisticRegression()
log_reg.fit(X_scaled, y_train)
w = log_reg.coef_[0]
b = log_reg.intercept_[0]
print("Logistic Boundary: x2 =", -w[0]/w[1], "* x1 +", -b/w[1])

# k-NN
knn = CustomKNNClassifier(k=4)
knn.fit(X_train, y_train)

# Plot
x_min, x_max = -1.5, 2.5
y_min, y_max = -2.0, 2.0
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
grid_points = np.c_[xx.ravel(), yy.ravel()]
log_pred = log_reg.predict(grid_points).reshape(xx.shape)
knn_pred = knn.predict(grid_points).reshape(xx.shape)

plt.contour(xx, yy, log_pred, levels=[0.5], colors='green', label='Logistic Boundary')
plt.contour(xx, yy, knn_pred, levels=[0.5], colors='orange', label='k-NN Boundary')
plt.scatter(X_scaled[y_train == 0][:, 0], X_scaled[y_train == 0][:, 1], c='blue', label='Low Risk')
plt.scatter(X_scaled[y_train == 1][:, 0], X_scaled[y_train == 1][:, 1], c='red', label='High Risk')
plt.plot([-1.0, 0.0, 1.0], [-1.0, -0.2, 0.6], 'g-', label='Logistic (x2 = 0.8x1 - 0.2)')
plt.plot([-1.0, 0.0, 1.0], [1.5, -0.5, -2.5], 'orange', label='k-NN Approx (x2 = -2x1 - 0.5)')
plt.xlabel('Income (Scaled)')
plt.ylabel('Credit Score (Scaled)')
plt.title('Logistic Regression vs. k-NN (k=4) Boundaries')
plt.legend()
plt.show()