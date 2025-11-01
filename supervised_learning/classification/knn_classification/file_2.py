from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import numpy as np

# Dataset
X = [[140, 70, 30.0, 35], [180, 80, 35.5, 50], [120, 65, 28.0, 28],
     [160, 75, 32.0, 45], [130, 72, 29.5, 30], [200, 85, 38.0, 55], [150, 68, 31.0, 40]]
y = [0, 1, 0, 1, 0, 1, 0]  # 0: No Diabetes, 1: Diabetes

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# k-NN Model
knn = KNeighborsClassifier(n_neighbors=4, weights='distance')  # Weighted voting
knn.fit(X_scaled, y)

# Naya Patient
new_patient = scaler.transform([[155, 73, 33.0, 42]])
prediction = knn.predict(new_patient)
print("Predicted Class:", "Diabetes" if prediction[0] == 1 else "No Diabetes")  # Output: Diabetes