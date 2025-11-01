import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Dummy dataset
data = {
    'Study_Hours': [2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Attendance_Category': ['Low', 'Low', 'Medium', 'Medium', 'Medium', 'High', 'High', 'High', 'High'],
    'Grade': ['C', 'C', 'B', 'B', 'B', 'A', 'A', 'A', 'A']
}
df = pd.DataFrame(data)

# Separate features and target
X = df[['Study_Hours', 'Attendance_Category']]
y = df['Grade']

# Preprocessing pipeline
# - StandardScaler for numerical (Study_Hours)
# - OneHotEncoder for categorical (Attendance_Category)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ['Study_Hours']),
        ('cat', OneHotEncoder(drop='first'), ['Attendance_Category'])
    ])

# Create pipeline with preprocessing and model
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000))
])

# Fit model
model.fit(X, y)

# Predictions and probabilities
predictions = model.predict(X)
probabilities = model.predict_proba(X)

# Print results
print("Original Features:")
print(X)
print("Actual Labels:", y.values)
print("Predictions:", predictions)
print("Probabilities (A, B, C):")
print(probabilities)

# Get feature names after one-hot encoding
feature_names = ['Study_Hours'] + list(model.named_steps['preprocessor']
                                     .named_transformers_['cat']
                                     .get_feature_names_out(['Attendance_Category']))
print("Feature Names after Encoding:", feature_names)
print("Learned Weights:", model.named_steps['classifier'].coef_)
print("Learned Bias:", model.named_steps['classifier'].intercept_)

# Plot decision boundary (only for visualization, using Study_Hours and one-hot encoded features)
def plot_decision_boundary(X, y, model):
    h = 0.02
    x_min, x_max = X['Study_Hours'].min() - 1, X['Study_Hours'].max() + 1
    # Use dummy values for Attendance_Category (Low, Medium, High mapped to 0, 1, 2 for plotting)
    attendance_map = {'Low': 0, 'Medium': 1, 'High': 2}
    y_numeric = X['Attendance_Category'].map(attendance_map)
    y_min, y_max = -0.5, 2.5

    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_df = pd.DataFrame({
        'Study_Hours': grid[:, 0],
        'Attendance_Category': [list(attendance_map.keys())[int(min(max(v, 0), 2))] for v in grid[:, 1]]
    })

    Z = model.predict(grid_df)
    Z_numeric = pd.Series(Z).map({'A': 0, 'B': 1, 'C': 2}).values.reshape(xx.shape)

    # Plot
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])
    plt.contourf(xx, yy, Z_numeric, cmap=cmap_light, alpha=0.3)
    plt.scatter(X['Study_Hours'], y_numeric, c=pd.Series(y).map({'A': 0, 'B': 1, 'C': 2}), cmap=cmap_bold, edgecolors='k')
    plt.xlabel("Study Hours")
    plt.ylabel("Attendance Category (Low=0, Medium=1, High=2)")
    plt.title("Multinomial Logistic Regression Decision Boundary")
    plt.show()

# Plot
plot_decision_boundary(X, y, model)