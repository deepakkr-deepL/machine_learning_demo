from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Load MNIST digits dataset
digits = load_digits()
X = digits.data
y = digits.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

total_variance_captured = 0

for i in range(X.shape[1]):
    pca = PCA(n_components=i)
    X_pca = pca.fit_transform(X_scaled)

    # print(f"Explained variance ratio: {pca.explained_variance_ratio_}", " with ", i)
    total_variance_captured = sum(pca.explained_variance_ratio_)

    if total_variance_captured >= 0.9:
        print(f"Total explained variance: {sum(pca.explained_variance_ratio_):.4f}", " with ", i)
        break

