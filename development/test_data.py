import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# Load dataset
file_path = "data/SMSSpamCollection"

df = pd.read_csv(
    file_path,
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Convert labels to numbers
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df["message"],
    df["label"],
    test_size=0.2,
    random_state=42
)

# Convert text into numerical features
vectorizer = TfidfVectorizer()

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# Train model
model = LogisticRegression()

model.fit(X_train_vectorized, y_train)

# Test model
predictions = model.predict(X_test_vectorized)

accuracy = accuracy_score(y_test, predictions)

print("StudentShield SMS Spam Detector")
print("--------------------------------")
print(f"Accuracy: {accuracy:.2%}")

print("\nClassification Report:")
print(classification_report(y_test, predictions))


# Interactive prediction
print("\n--------------------------------")
print("StudentShield is ready!")
print("--------------------------------")

while True:

    message = input("\nEnter an SMS message (or type 'exit' to stop): ")

    if message.lower() == "exit":
        print("StudentShield stopped.")
        break

    message_vectorized = vectorizer.transform([message])

    prediction = model.predict(message_vectorized)[0]

    probabilities = model.predict_proba(message_vectorized)[0]

    confidence = max(probabilities) * 100

    if prediction == 1:
        print("⚠️ SPAM MESSAGE")
    else:
        print("✅ NOT SPAM")

    print(f"Confidence: {confidence:.2f}%")