from sklearn.neural_network import MLPClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Generate data
X, y = make_classification(n_samples=1000, n_features=10, n_classes=3, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Test different architectures
architectures = [(10,), (50,), (100,), (50, 25), (100, 50, 25)]
for arch in architectures:
    mlp = MLPClassifier(hidden_layer_sizes=arch, activation='relu', solver='adam', max_iter=1000, random_state=42)
    mlp.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, mlp.predict(X_train))
    test_acc = accuracy_score(y_test, mlp.predict(X_test))
    print(f"Architecture: {arch}, Train Accuracy: {train_acc:.4f}, Test Accuracy: {test_acc:.4f}")