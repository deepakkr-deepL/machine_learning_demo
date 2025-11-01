from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import numpy as np

# Dataset
X = [[500, 700, 20, 200, 30], [800, 650, 30, 300, 45], [600, 720, 15, 150, 28],
     [450, 680, 25, 250, 35], [1200, 800, 10, 100, 50], [700, 600, 35, 400, 40],
     [550, 690, 22, 180, 32], [2000, 500, 50, 500, 60]]
y = [0, 1, 0, 0, 0, 1, 0, 1]  # 0: Low Risk, 1: High Risk

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# k-NN Model
knn = KNeighborsClassifier(n_neighbors=4, weights='distance')  # Weighted voting
knn.fit(X_scaled, y)

# Naya Customer
new_customer = scaler.transform([[650, 670, 28, 220, 38]])
prediction = knn.predict(new_customer)
print("Predicted Class:", "Low Risk" if prediction[0] == 0 else "High Risk")  # Output: Low Risk
