from sklearn.datasets import load_iris
from custom_pca import CustomPCA

# Iris dataset
iris = load_iris()
X = iris.data

# PCA with 2 components
pca = CustomPCA(n_components=2)
X_transformed = pca.fit_transform(X)

print("Transformed Data Shape:", X_transformed.shape)  # (150, 2)
print("Explained Variance Ratio:", pca.explained_variance_ratio_)
