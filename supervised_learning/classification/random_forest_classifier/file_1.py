import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Training Data
X = np.array([[25, 30], [30, 50], [35, 40], [40, 60], [45, 55], [50, 35]])  # Age, Income
y = np.array(['No', 'Yes', 'No', 'Yes', 'Yes', 'No'])  # Buy

# Train Random Forest
rf = RandomForestClassifier(n_estimators=3, criterion='entropy', max_features='sqrt', random_state=42)
rf.fit(X, y)

# Test Data
test_sample = np.array([[32, 42]])
prediction = rf.predict(test_sample)
probabilities = rf.predict_proba(test_sample)

print(f"Prediction for Age=32, Income=42k: {prediction[0]}")
print(f"Probabilities (No, Yes): {probabilities[0]}")