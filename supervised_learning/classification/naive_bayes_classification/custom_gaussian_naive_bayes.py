import numpy as np


# Gaussian probability density function
def gaussian_probability(x, mean, variance):
    """Calculate P(x|C) using Gaussian distribution"""
    sigma = np.sqrt(variance)
    exponent = -((x - mean) ** 2) / (2 * variance)
    return (1 / (np.sqrt(2 * np.pi * variance))) * np.exp(exponent)


# Custom Gaussian Naive Bayes class
class CustomGaussianNaiveBayes:
    def __init__(self):
        # Store parameters for each class (Spam, Non-Spam)
        self.parameters = {}
        self.priors = {}

    def fit(self, class_params, priors):
        """Store mean, variance for each feature and class, and priors"""
        self.parameters = class_params
        self.priors = priors

    def predict(self, X):
        """Predict class probabilities for input features X"""
        # X is a list of features [Email Length, Number of Links]
        posteriors = {}

        # Calculate evidence P(X)
        evidence = 0
        for class_name in self.parameters:
            likelihood = 1
            for i, feature in enumerate(X):
                mean = self.parameters[class_name][i]['mean']
                variance = self.parameters[class_name][i]['variance']
                likelihood *= gaussian_probability(feature, mean, variance)
            posteriors[class_name] = likelihood * self.priors[class_name]
            evidence += likelihood * self.priors[class_name]

        # Normalize to get probabilities (divide by P(X))
        for class_name in posteriors:
            posteriors[class_name] /= evidence

        return posteriors


# Example 1 Dataset
class_parameters = {
    'Spam': [
        {'mean': 200, 'variance': 100},  # Email Length
        {'mean': 5, 'variance': 4}  # Number of Links
    ],
    'Non-Spam': [
        {'mean': 100, 'variance': 50},  # Email Length
        {'mean': 1, 'variance': 1}  # Number of Links
    ]
}

priors = {
    'Spam': 0.6,
    'Non-Spam': 0.4
}

# Test email: [Email Length, Number of Links]
test_email = [150, 3]

# Create and train model
model = CustomGaussianNaiveBayes()
model.fit(class_parameters, priors)

# Predict probabilities
probabilities = model.predict(test_email)

# Print results
print(f"Probability of Spam: {probabilities['Spam'] * 100:.6f}%")
print(f"Probability of Non-Spam: {probabilities['Non-Spam'] * 100:.6f}%")

# Predict class
predicted_class = max(probabilities, key=probabilities.get)
print(f"Predicted Class: {predicted_class}")