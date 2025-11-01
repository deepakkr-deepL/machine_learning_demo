from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# Sample documents
texts = ["buy now", "limited time offer", "hello friend", "win a prize", "hi there"]
labels = [1, 1, 0, 1, 0]  # 1 = spam, 0 = ham

# Convert text to word count matrix
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.3)

# Train
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict
print("Prediction:", model.predict(X_test))
