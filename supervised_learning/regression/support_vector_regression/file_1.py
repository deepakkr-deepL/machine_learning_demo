from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
import numpy as np

# Data
X = np.array([[100], [150], [200], [250], [300]]).reshape(-1, 1)
y = np.array([200000, 250000, 320000, 400000, 500000])

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# SVR model
svr = SVR(kernel='rbf')

# Parameter grid
param_grid = {
    'C': [0.1, 1, 10, 100, 1000],
    'gamma': ['scale', 0.001, 0.01, 0.1, 1],
    'epsilon': [0.01, 0.1, 0.5, 1]
}

# Grid Search
grid_search = GridSearchCV(svr, param_grid, cv=5, scoring='neg_mean_squared_error')
grid_search.fit(X_scaled, y)

# Best parameters
print("Best Parameters:", grid_search.best_params_)
print("Best Estimator:", grid_search.best_estimator_)