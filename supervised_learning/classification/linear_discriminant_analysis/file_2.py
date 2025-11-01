import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Dataset (3D)
X_train_3d = [
    [500, 700, 20], [800, 650, 30], [600, 720, 15], [450, 680, 25],
    [1200, 800, 10], [700, 600, 35], [550, 690, 22], [2000, 500, 50]
]
y_train = [0, 1, 0, 0, 0, 1, 0, 1]

# Feature Scaling
scaler_3d = StandardScaler()
X_scaled_3d = scaler_3d.fit_transform(X_train_3d)

# Train LDA
lda_3d = LinearDiscriminantAnalysis()
lda_3d.fit(X_scaled_3d, y_train)

# Get weights and intercept
w_3d = lda_3d.coef_[0]
b_3d = lda_3d.intercept_[0]

# 3D Plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Scatter points
ax.scatter(X_scaled_3d[y_train == 0][:, 0], X_scaled_3d[y_train == 0][:, 1], X_scaled_3d[y_train == 0][:, 2], c='blue', label='Low Risk')
ax.scatter(X_scaled_3d[y_train == 1][:, 0], X_scaled_3d[y_train == 1][:, 1], X_scaled_3d[y_train == 1][:, 2], c='red', label='High Risk')

# Decision plane
x1 = np.linspace(-1.5, 2.5, 10)
x2 = np.linspace(-2.0, 2.0, 10)
x1, x2 = np.meshgrid(x1, x2)
x3 = (-w_3d[0] * x1 - w_3d[1] * x2 - b_3d) / w_3d[2]
ax.plot_surface(x1, x2, x3, color='yellow', alpha=0.5, label='LDA Boundary')

ax.set_xlabel('Income (Scaled)')
ax.set_ylabel('Credit Score (Scaled)')
ax.set_zlabel('DTI (Scaled)')
plt.title('LDA 3D Decision Plane')
plt.legend()
plt.show()