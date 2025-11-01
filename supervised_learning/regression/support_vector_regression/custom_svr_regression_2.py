import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


class CustomSVR:
    def __init__(self, learning_rate=0.01, epochs=1000, C=1.0, epsilon=0.1):
        self.b = None
        self.w = None
        self.lr = learning_rate
        self.epochs = epochs
        self.C = C
        self.epsilon = epsilon

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0

        for _ in range(self.epochs):
            for i in range(n_samples):
                x_i = X[i]
                y_i = y[i]
                print(x_i,'  ', i)
                y_pred = np.dot(self.w, x_i) + self.b
                error = y_i - y_pred

                print()
                # Inside the epsilon-tube → no gradient
                if abs(error) <= self.epsilon:
                    dw = self.w  # only regularization term
                    db = 0
                elif error > self.epsilon:
                    dw = self.w - self.C * x_i
                    db = -self.C
                else:  # error < -epsilon
                    dw = self.w + self.C * x_i
                    db = self.C

                # Gradient descent update
                self.w -= self.lr * dw
                self.b -= self.lr * db


    def predict(self, X):
        return np.dot(X, self.w) + self.b


if __name__ == "__main__":
    X, y = make_regression(n_samples=10, n_features=1, noise=15, random_state=1)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    svr = CustomSVR(learning_rate=0.01, epochs=10, C=10.0, epsilon=10)
    svr.fit(X_train, y_train)

    y_pred = svr.predict(X_test)
    y_pred = svr.predict(X_test)

    print('Cofficient: ', svr.w, ", Bias : ", svr.b)

    # plt.scatter(X_test, y_test, label="Actual")
    # plt.scatter(X_test, y_pred, label="Predicted", color="r")
    # plt.legend()
    # plt.show()
