from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score

# Sample data bana
X, y = make_classification(n_samples=100, n_features=2, n_classes=2, random_state=42)

# Data baant
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# SVM bana aur train kar
svm = SVC(kernel='rbf', C=1.0, gamma='scale')  # RBF kernel
svm.fit(X_train, y_train)

# Predict kar
y_pred = svm.predict(X_test)

# Accuracy check kar

print("Accuracy:", accuracy_score(y_test, y_pred))