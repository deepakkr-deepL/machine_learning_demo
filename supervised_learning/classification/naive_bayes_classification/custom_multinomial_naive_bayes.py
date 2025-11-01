import numpy as np


# Multinomial Naive Bayes class
class CustomMultinomialNaiveBayes:
    def __init__(self):
        self.word_probs = {}
        self.priors = {}
        self.vocab_size = 0

    def fit(self, word_counts, total_words, priors, vocab_size):
        """Calculate word probabilities with Laplace smoothing and store priors"""
        self.vocab_size = vocab_size
        self.priors = priors
        for class_name in word_counts:
            self.word_probs[class_name] = {}
            for word in word_counts[class_name]:
                self.word_probs[class_name][word] = (
                                                            word_counts[class_name][word] + 1) / (
                                                            total_words[class_name] + vocab_size)

    def predict(self, X):
        """Predict class probabilities for input X (word counts)"""
        posteriors = {}
        evidence = 0
        for class_name in self.word_probs:
            likelihood = 1
            for word, count in X.items():
                if word in self.word_probs[class_name]:
                    likelihood *= self.word_probs[class_name][word] ** count
                else:
                    # If word not in training vocab, use smoothing
                    likelihood *= 1 / (self.vocab_size + sum(self.word_probs[class_name].values()))
            posteriors[class_name] = likelihood * self.priors[class_name]
            evidence += likelihood * self.priors[class_name]

        # Normalize to get probabilities
        for class_name in posteriors:
            posteriors[class_name] /= evidence

        return posteriors


# Dataset
word_counts = {
    'Spam': {'win': 4, 'money': 5},
    'Non-Spam': {'win': 1, 'money': 3}
}
total_words = {
    'Spam': 9,
    'Non-Spam': 4
}
priors = {
    'Spam': 0.5,
    'Non-Spam': 0.5
}
vocab_size = 2  # ['win', 'money']

# Test cases
test_cases = [
    {'win': 2, 'money': 1},  # Case 1
    {'win': 4, 'money': 4}  # Case 2
]

# Create and train model
model = CustomMultinomialNaiveBayes()
model.fit(word_counts, total_words, priors, vocab_size)

# Predict for each test case
for i, test_email in enumerate(test_cases, 1):
    probabilities = model.predict(test_email)
    print(f"\nTest Case {i}: {test_email}")
    print(f"Probability of Spam: {probabilities['Spam'] * 100:.2f}%")
    print(f"Probability of Non-Spam: {probabilities['Non-Spam'] * 100:.2f}%")
    print(f"Predicted Class: {max(probabilities, key=probabilities.get)}")
