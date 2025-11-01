import numpy as np


# Bernoulli Naive Bayes class
class CustomBernoulliNaiveBayes:
    def __init__(self):
        self.word_probs = {}
        self.priors = {}
        self.vocab_size = 0

    def fit(self, word_presence, doc_counts, priors, vocab_size):
        """Calculate word presence probabilities with Laplace smoothing"""
        self.vocab_size = vocab_size
        self.priors = priors
        for class_name in word_presence:
            self.word_probs[class_name] = {}
            for word in word_presence[class_name]:
                # Laplace smoothing
                self.word_probs[class_name][word] = (
                                                            word_presence[class_name][word] + 1) / (
                                                            doc_counts[class_name] + 2)

    def predict(self, X):
        """Predict class probabilities for input X (binary word presence)"""
        posteriors = {}
        evidence = 0
        for class_name in self.word_probs:
            likelihood = 1
            for word in self.word_probs[class_name]:
                if word in X and X[word] == 1:
                    likelihood *= self.word_probs[class_name][word]
                else:
                    likelihood *= (1 - self.word_probs[class_name][word])
            posteriors[class_name] = likelihood * self.priors[class_name]
            evidence += likelihood * self.priors[class_name]

        # Normalize
        for class_name in posteriors:
            posteriors[class_name] /= evidence

        return posteriors


# Example Dataset
word_presence = {
    'Spam': {'win': 2, 'money': 1},  # Number of documents where word is present
    'Non-Spam': {'win': 0, 'money': 1}
}
doc_counts = {
    'Spam': 2,  # Total documents in Spam
    'Non-Spam': 2
}
priors = {
    'Spam': 0.5,
    'Non-Spam': 0.5
}
vocab_size = 2  # ['win', 'money']

# Test email: {'win': 1, 'money': 0}
test_email = {'win': 1, 'money': 0}

# Create and train model
model = CustomBernoulliNaiveBayes()
model.fit(word_presence, doc_counts, priors, vocab_size)

# Predict probabilities
probabilities = model.predict(test_email)

# Print results
print(f"Probability of Spam: {probabilities['Spam'] * 100:.2f}%")
print(f"Probability of Non-Spam: {probabilities['Non-Spam'] * 100:.2f}%")
print(f"Predicted Class: {max(probabilities, key=probabilities.get)}")
