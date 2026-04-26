import pandas as pd
import os
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

# Sample dataset
data = {
    "text": [
        "Win money now",
        "Hello friend",
        "Claim your prize",
        "How are you",
        "Free lottery",
        "Let's meet tomorrow"
    ],
    "label": [1, 0, 1, 0, 1, 0]  # 1 = Spam, 0 = Not Spam
}

df = pd.DataFrame(data)

X = df["text"]
y = df["label"]

vectorizer = CountVectorizer()
X_vec = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.3)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model
os.makedirs("app/models", exist_ok=True)

with open("app/models/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("app/models/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model saved!")