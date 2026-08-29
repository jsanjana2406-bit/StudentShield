import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# Load dataset
df = pd.read_csv("data/studentshield_dataset.csv")

# Make sure feature columns are strings
for column in ["URL", "EMAIL", "PHONE"]:
    df[column] = df[column].astype(str)

# Add URL/email/phone information to the text
df["MODEL_TEXT"] = (
    df["TEXT"].fillna("")
    + " URL_" + df["URL"].str.lower()
    + " EMAIL_" + df["EMAIL"].str.lower()
    + " PHONE_" + df["PHONE"].str.lower()
)

X = df["MODEL_TEXT"]
y = df["LABEL"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"Training messages: {len(X_train)}")
print(f"Testing messages: {len(X_test)}")


# Create two TF-IDF feature sets:
# word patterns + character patterns
features = FeatureUnion([
    (
        "word_tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=30000
        )
    ),
    (
        "char_tfidf",
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            max_features=30000
        )
    )
])


# Logistic Regression classifier
from sklearn.pipeline import Pipeline

model = Pipeline([
    ("features", features),
    (
        "classifier",
        LogisticRegression(
            max_iter=1500,
            class_weight="balanced"
        )
    )
])


# Train
print("\nTraining improved model...")
model.fit(X_train, y_train)


# Predict
y_pred = model.predict(X_test)


# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# Save model
joblib.dump(model, "studentshield_model.joblib")

print("\nImproved model saved as: studentshield_model.joblib")