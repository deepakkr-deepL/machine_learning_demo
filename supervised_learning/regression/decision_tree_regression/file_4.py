import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# Dataset
data = {
    'Size': [1.0, 1.5, 2.0, 2.5],
    'City': ['Delhi', 'Mumbai', 'Delhi', 'Bangalore'],
    'Age': [5, 10, 8, 3],
    'Price': [10, 15, 20, 25]
}
df = pd.DataFrame(data)

# Preprocessing: One-Hot Encode City
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(drop='first'), ['City'])
    ], remainder='passthrough')
X = preprocessor.fit_transform(df[['Size', 'City', 'Age']])
y = df['Price'].values

# Feature names after encoding
feature_names = ['City_Mumbai', 'City_Bangalore', 'Size', 'Age']

# Train model
model = DecisionTreeRegressor(max_depth=2, random_state=42)
model.fit(X, y)

# Print predictions
print("Predictions:", model.predict(X))

# Visualize tree
plt.figure(figsize=(12, 8))
plot_tree(model, feature_names=feature_names, filled=True, rounded=True, fontsize=10)
plt.title("Decision Tree Regression with Categorical Feature")
plt.show()