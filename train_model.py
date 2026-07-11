import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------
# Load datasets
# -----------------------------
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# -----------------------------
# Add labels
# Fake = 0
# Real = 1
# -----------------------------
fake["label"] = 0
true["label"] = 1

# -----------------------------
# Combine datasets
# -----------------------------
data = pd.concat([fake, true], axis=0)

# Shuffle the data
data = data.sample(frac=1, random_state=42)

# -----------------------------
# Select input and output
# -----------------------------
X = data["text"]
y = data["label"]

# -----------------------------
# Convert text into numbers
# -----------------------------
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)

X = vectorizer.fit_transform(X)

# -----------------------------
# Split the data
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train the model
# -----------------------------
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# -----------------------------
# Test accuracy
# -----------------------------
prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("Model Accuracy:", accuracy)

# -----------------------------
# Save model
# -----------------------------
pickle.dump(model, open("model.pkl", "wb"))

# Save vectorizer
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model saved as model.pkl")
print("Vectorizer saved as vectorizer.pkl")