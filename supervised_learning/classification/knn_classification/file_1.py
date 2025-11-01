from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Dataset
X = [[160, 5], [170, 3], [165, 6], [180, 2], [175, 4]]  # Features
y = ['Pass', 'Fail', 'Pass', 'Fail', 'Pass']  # Labels

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# k-NN Model
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_scaled, y)

# Naya Data Point
new_student = scaler.transform([[168, 5]])
prediction = knn.predict(new_student)
print(prediction)  # Output: ['Pass']