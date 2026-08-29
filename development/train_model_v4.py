import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ============================================================
# 1. Load clean combined dataset
# ============================================================

df = pd.read_csv("data/studentshield_dataset_v2.csv")

print("=" * 60)
print("STUDENTSHIELD MODEL V4")
print("=" * 60)

print(f"\nTotal messages: {len(df)}")

print("\nClass distribution:")
print(df["LABEL"].value_counts())


# ============================================================
# 2. Prepare text
# ============================================================

df["TEXT"] = df["TEXT"].fillna("").astype(str)

# Add URL / EMAIL / PHONE indicators to the text
df["MODEL_TEXT"] = (
    df["TEXT"]
    + " URL_" + df["URL"].astype(str).str.lower()
    + " EMAIL_" + df["EMAIL"].astype(str).str.lower()
    + " PHONE_" + df["PHONE"].astype(str).str.lower()
)


# ============================================================
# 3. Features and labels
# ============================================================

X = df["MODEL_TEXT"]
y = df["LABEL"]


# ============================================================
# 4. Split dataset
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"\nTraining messages: {len(X_train)}")
print(f"Testing messages: {len(X_test)}")


# ============================================================
# 5. TF-IDF + Logistic Regression
# ============================================================

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=30000
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1500,
            class_weight="balanced"
        )
    )
])


# ============================================================
# 6. Train
# ============================================================

print("\nTraining StudentShield Model V4...")

model.fit(X_train, y_train)


# ============================================================
# 7. Predict
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# 8. Evaluate
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL V4 RESULTS")
print("=" * 60)

print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ============================================================
# 9. Save model
# ============================================================

joblib.dump(
    model,
    "studentshield_model_v4.joblib"
)

print("\nModel V4 saved as:")
print("studentshield_model_v4.joblib")

print("\nTraining completed successfully!")