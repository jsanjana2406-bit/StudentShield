import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ============================================================
# 1. Load existing StudentShield dataset
# ============================================================

df1 = pd.read_csv("data/studentshield_dataset.csv")

df1 = df1.rename(columns={
    "LABEL": "label",
    "TEXT": "text",
    "URL": "url",
    "EMAIL": "email",
    "PHONE": "phone"
})

df1["label"] = df1["label"].replace({
    "ham": "legitimate"
})


# ============================================================
# 2. Load new SMISHX dataset
# ============================================================

df2 = pd.read_csv("data/smishx_data.csv")

df2 = df2.rename(columns={
    "SMS": "text",
    "if_URL": "url",
    "if_email": "email",
    "if_phone": "phone"
})


# ============================================================
# 3. Keep only the columns we need
# ============================================================

df1 = df1[["label", "text", "url", "email", "phone"]]
df2 = df2[["label", "text", "url", "email", "phone"]]


# ============================================================
# 4. Combine datasets
# ============================================================

df = pd.concat([df1, df2], ignore_index=True)


# ============================================================
# 5. Clean data
# ============================================================

df["text"] = df["text"].fillna("").astype(str)

for column in ["url", "email", "phone"]:
    df[column] = df[column].fillna("").astype(str).str.lower()


# Remove empty messages
df = df[df["text"].str.strip() != ""]


# Remove duplicate messages
before_duplicates = len(df)

df = df.drop_duplicates(
    subset=["text", "label"]
).reset_index(drop=True)

after_duplicates = len(df)


# ============================================================
# 6. Display dataset information
# ============================================================

print("=" * 60)
print("STUDENTSHIELD MODEL V2")
print("=" * 60)

print(f"\nOriginal StudentShield dataset: {len(df1)} messages")
print(f"SMISHX dataset: {len(df2)} messages")
print(f"Combined messages: {len(df)}")
print(f"Duplicates removed: {before_duplicates - after_duplicates}")

print("\nFinal class distribution:")
print(df["label"].value_counts())


# ============================================================
# 7. Create model input text
# ============================================================

df["MODEL_TEXT"] = (
    df["text"]
    + " URL_" + df["url"]
    + " EMAIL_" + df["email"]
    + " PHONE_" + df["phone"]
)

X = df["MODEL_TEXT"]
y = df["label"]


# ============================================================
# 8. Split dataset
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
# 9. Word + Character TF-IDF
# ============================================================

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


# ============================================================
# 10. Logistic Regression classifier
# ============================================================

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


# ============================================================
# 11. Train Model V2
# ============================================================

print("\nTraining StudentShield Model V2...")

model.fit(X_train, y_train)


# ============================================================
# 12. Predict
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# 13. Evaluation
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL V2 RESULTS")
print("=" * 60)

print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ============================================================
# 14. Save Model V2
# ============================================================

joblib.dump(model, "studentshield_model_v2.joblib")

print("\nModel V2 saved as:")
print("studentshield_model_v2.joblib")

print("\nTraining completed successfully!")