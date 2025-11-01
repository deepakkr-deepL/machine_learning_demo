import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Dataset
data = {
    'Size': [1.0, 1.5, 2.0, 2.5],
    'City': ['Delhi', 'Mumbai', 'Delhi', 'Bangalore'],
    'Age': [5, 10, 8, 3],
    'Price': [10, 15, 20, 25]
}
df = pd.DataFrame(data)

# One-Hot Encoding
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(drop='first'), ['City'])
    ], remainder='passthrough')
X = preprocessor.fit_transform(df[['Size', 'City', 'Age']])
y = df['Price'].values

# Train Random Forest
model = RandomForestRegressor(n_estimators=3, max_depth=2, random_state=42)
model.fit(X, y)

# Print predictions and feature importance
feature_names = ['City_Mumbai', 'City_Bangalore', 'Size', 'Age']
print("Predictions:", model.predict(X))
print("Feature Importances:", dict(zip(feature_names, model.feature_importances_)))