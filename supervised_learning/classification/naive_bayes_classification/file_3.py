from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import BernoulliNB
from sklearn.model_selection import train_test_split

# Documents
texts = ["buy now", "limited time offer", "hello friend", "win a prize", "hi there"]
labels = [1, 1, 0, 1, 0]

# Binary word presence (use binary=True)
vectorizer = CountVectorizer(binary=True)
X = vectorizer.fit_transform(texts)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.3)

# Train
model = BernoulliNB()
model.fit(X_train, y_train)

# Predict
print("Prediction:", model.predict(X_test))
