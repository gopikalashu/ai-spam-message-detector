
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Define cleaning function FIRST
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Load dataset
data = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Clean messages
data["clean_message"] = data["message"].apply(clean_text)

# Separate data
X = data["clean_message"]
y = data["label"].map({"ham": 0, "spam": 1})

# Split data
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Save trained model and vectorizer
import joblib

joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("MODEL SAVED SUCCESSFULLY!")

# Evaluate model
y_pred = model.predict(X_test)


# Evaluate model
y_pred = model.predict(X_test)
print("MODEL TRAINING COMPLETED!")
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

# Custom message detector
print("\nCUSTOM MESSAGE SPAM DETECTOR")

while True:
    message = input("\nEnter a message (or type 'exit' to stop): ")

    if message.lower() == "exit":
        print("Thank you!")
        break

    cleaned_message = clean_text(message)
    message_vector = vectorizer.transform([cleaned_message])
    prediction = model.predict(message_vector)

    if prediction[0] == 1:
        print("RESULT: SPAM MESSAGE")
    else:
        print("RESULT: NOT SPAM (HAM)")
