import pandas as pd
import joblib
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ============================================================
# 1. Load datasets
# ============================================================

df1 = pd.read_csv("data/studentshield_dataset.csv")
df2 = pd.read_csv("data/smishx_data.csv")


# ============================================================
# 2. Standardize StudentShield dataset
# ============================================================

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
# 3. Standardize SMISHX dataset
# ============================================================

df2 = df2.rename(columns={
    "SMS": "text",
    "if_URL": "url",
    "if_email": "email",
    "if_phone": "phone"
})


df1 = df1[["label", "text", "url", "email", "phone"]]
df2 = df2[["label", "text", "url", "email", "phone"]]


# ============================================================
# 4. Combine datasets
# ============================================================

df = pd.concat([df1, df2], ignore_index=True)


# ============================================================
# 5. Clean
# ============================================================

df["text"] = df["text"].fillna("").astype(str)

for column in ["url", "email", "phone"]:
    df[column] = df[column].fillna("").astype(str).str.lower()

df = df[df["text"].str.strip() != ""]

df = df.drop_duplicates(
    subset=["text", "label"]
).reset_index(drop=True)


# ============================================================
# 6. Security feature extraction
# ============================================================

def security_features(text):

    text_lower = text.lower()

    features = []

    # URL
    if re.search(r"https?://|www\.|bit\.ly|tinyurl|t\.co|goo\.gl", text_lower):
        features.append("HAS_URL")

    # Phone numbers
    if re.search(r"\b\d{7,15}\b", text_lower):
        features.append("HAS_PHONE")

    # Email
    if re.search(r"\S+@\S+\.\S+", text_lower):
        features.append("HAS_EMAIL")

    # Urgency
    urgency_words = [
        "urgent",
        "immediately",
        "action required",
        "act now",
        "limited time",
        "expires",
        "last chance"
    ]

    if any(word in text_lower for word in urgency_words):
        features.append("URGENCY")

    # Prize / reward
    prize_words = [
        "won",
        "winner",
        "prize",
        "reward",
        "cash",
        "gift",
        "lottery",
        "free"
    ]

    if any(word in text_lower for word in prize_words):
        features.append("PRIZE")

    # Financial
    financial_words = [
        "bank",
        "account",
        "payment",
        "transaction",
        "refund",
        "money",
        "credit",
        "debit",
        "loan"
    ]

    if any(word in text_lower for word in financial_words):
        features.append("FINANCIAL")

    # Verification
    verification_words = [
        "verify",
        "verification",
        "confirm",
        "otp",
        "one time password",
        "login",
        "password",
        "security code"
    ]

    if any(word in text_lower for word in verification_words):
        features.append("VERIFICATION")

    # Call / reply / claim
    action_words = [
        "call",
        "reply",
        "click",
        "claim",
        "send",
        "text",
        "contact"
    ]

    if any(word in text_lower for word in action_words):
        features.append("ACTION_REQUEST")

    # Suspicious language
    suspicious_words = [
        "free",
        "guaranteed",
        "congratulations",
        "selected",
        "awarded",
        "exclusive",
        "offer",
        "deal"
    ]

    if any(word in text_lower for word in suspicious_words):
        features.append("SUSPICIOUS_LANGUAGE")

    return " ".join(features)


df["SECURITY_FEATURES"] = df["text"].apply(security_features)


# ============================================================
# 7. Create final model text
# ============================================================

df["MODEL_TEXT"] = (
    df["text"]
    + " URL_" + df["url"]
    + " EMAIL_" + df["email"]
    + " PHONE_" + df["phone"]
    + " " + df["SECURITY_FEATURES"]
)


# ============================================================
# 8. Dataset information
# ============================================================

print("=" * 60)
print("STUDENTSHIELD MODEL V3")
print("=" * 60)

print(f"\nTotal messages: {len(df)}")

print("\nClass distribution:")
print(df["label"].value_counts())


# ============================================================
# 9. Split dataset
# ============================================================

X = df["MODEL_TEXT"]
y = df["label"]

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
# 10. TF-IDF features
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
# 11. Logistic Regression
# ============================================================

model = Pipeline([
    ("features", features),

    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        )
    )
])


# ============================================================
# 12. Train
# ============================================================

print("\nTraining StudentShield Model V3...")

model.fit(X_train, y_train)


# ============================================================
# 13. Prediction
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# 14. Evaluation
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL V3 RESULTS")
print("=" * 60)

print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ============================================================
# 15. Save
# ============================================================

joblib.dump(
    model,
    "studentshield_model_v3.joblib"
)

print("\nModel V3 saved as:")
print("studentshield_model_v3.joblib")

print("\nTraining completed successfully!")