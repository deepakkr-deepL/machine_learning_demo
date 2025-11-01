import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

# Dataset (2D)
X_train_2d = [
    [500, 700], [800, 650], [600, 720], [450, 680],
    [1200, 800], [700, 600], [550, 690], [2000, 500]
]
y_train = [0, 1, 0, 0, 0, 1, 0, 1]

# Feature Scaling
scaler_2d = StandardScaler()
X_scaled_2d = scaler_2d.fit_transform(X_train_2d)

# Train LDA
lda_2d = LinearDiscriminantAnalysis()
lda_2d.fit(X_scaled_2d, y_train)

# Get weights and intercept
w_2d = lda_2d.coef_[0]  # [w1, w2]
b_2d = lda_2d.intercept_[0]
print("2D LDA Boundary: x2 =", -w_2d[0]/w_2d[1], "* x1 +", -b_2d/w_2d[1])

# Dataset (3D)
X_train_3d = [
    [500, 700, 20], [800, 650, 30], [600, 720, 15], [450, 680, 25],
    [1200, 800, 10], [700, 600, 35], [550, 690, 22], [2000, 500, 50]
]
scaler_3d = StandardScaler()
X_scaled_3d = scaler_3d.fit_transform(X_train_3d)

# Train LDA
lda_3d = LinearDiscriminantAnalysis()
lda_3d.fit(X_scaled_3d, y_train)

# Get weights and intercept
w_3d = lda_3d.coef_[0]  # [w1, w2, w3]
b_3d = lda_3d.intercept_[0]
print("3D LDA Boundary: x3 =", -w_3d[0]/w_3d[2], "* x1 +", -w_3d[1]/w_3d[2], "* x2 +", -b_3d/w_3d[2])