import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Dataset
X = np.array([
    [22, 25, 600, 30], [28, 45, 650, 45], [35, 60, 700, 20], [40, 80, 720, 60],
    [27, 30, 580, 25], [45, 90, 740, 50], [30, 50, 620, 35], [50, 35, 600, 15],
    [33, 55, 670, 40], [25, 28, 590, 20], [38, 70, 710, 55], [29, 40, 630, 30],
    [42, 85, 730, 65], [31, 48, 660, 25], [47, 95, 750, 70], [26, 32, 610, 20],
    [34, 65, 680, 45], [41, 75, 700, 50], [23, 27, 595, 15], [37, 60, 690, 40]
])
y = np.array(['No', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'No', 'Yes', 'No',
              'Yes', 'No', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'No', 'Yes'])

# Test sample
test_sample = np.array([[32, 50, 670, 35]])

# Train Random Forest Classifier
rf = RandomForestClassifier(n_estimators=5, criterion='entropy', max_features='sqrt', random_state=42)
rf.fit(X, y)

# Predict
prediction = rf.predict(test_sample)
probabilities = rf.predict_proba(test_sample)

# Output
print(f"Prediction for Age=32, Income=50k, Credit Score=670, Browsing Time=35: {prediction[0]}")
print(f"Probabilities (No, Yes): {probabilities[0]}")

# Feature importance
features = ['Age', 'Income', 'Credit Score', 'Browsing Time']
importance = rf.feature_importances_
for feature, imp in zip(features, importance):
    print(f"{feature}: {imp:.4f}")