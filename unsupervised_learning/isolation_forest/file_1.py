from sklearn.ensemble import IsolationForest

# Data load karo
data = [[100, 10], [200, 10.05], [1000, 2]]  # Example data

# Isolation Forest model
model = IsolationForest(n_estimators=100, contamination=0.1)
model.fit(data)

# Predictions
scores = model.decision_function(data)  # Anomaly scores
labels = model.predict(data)  # -1 for anomalies, 1 for normal

print("Scores:", scores)
print("Labels:", labels)