from sklearn.neural_network import MLPClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time

# Generate dummy data
X, y = make_classification(n_samples=1000, n_features=10, n_classes=2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# List of solvers
solvers = ['adam', 'sgd', 'lbfgs']

for solver in solvers:
    start_time = time.time()
    mlp = MLPClassifier(hidden_layer_sizes=(10,), activation='relu', solver=solver, max_iter=1000, random_state=42)
    mlp.fit(X_train, y_train)
    predictions = mlp.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Solver: {solver}, Accuracy: {accuracy:.4f}, Time: {time.time() - start_time:.2f} seconds")