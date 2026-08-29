import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix


# Load dataset
df1 = pd.read_csv("data/studentshield_dataset.csv")
df2 = pd.read_csv("data/smishx_data.csv")

# Standardize columns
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

df2 = df2.rename(columns={
    "SMS": "text",
    "if_URL": "url",
    "if_email": "email",
    "if_phone": "phone"
})

df1 = df1[["label", "text", "url", "email", "phone"]]
df2 = df2[["label", "text", "url", "email", "phone"]]

df = pd.concat([df1, df2], ignore_index=True)

# Clean
df["text"] = df["text"].fillna("").astype(str)

for column in ["url", "email", "phone"]:
    df[column] = df[column].fillna("").astype(str).str.lower()

df = df[df["text"].str.strip() != ""]
df = df.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)

# Create model text
df["MODEL_TEXT"] = (
    df["text"]
    + " URL_" + df["url"]
    + " EMAIL_" + df["email"]
    + " PHONE_" + df["phone"]
)

X = df["MODEL_TEXT"]
y = df["label"]

# Same split used during V2 training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load V2
model = joblib.load("studentshield_model_v2.joblib")

# Predict
y_pred = model.predict(X_test)

# Create results table
results = pd.DataFrame({
    "text": X_test.values,
    "actual": y_test.values,
    "predicted": y_pred
})

# Find smishing mistakes
smishing_errors = results[
    (results["actual"] == "smishing") &
    (results["predicted"] != "smishing")
]

print("=" * 70)
print("STUDENTSHIELD MODEL V2 - SMISHING ERROR ANALYSIS")
print("=" * 70)

print(f"\nTotal test messages: {len(results)}")
print(f"Smishing messages in test set: {(results['actual'] == 'smishing').sum()}")
print(f"Smishing missed: {len(smishing_errors)}")

print("\nSmishing errors:")
print("-" * 70)

for i, row in smishing_errors.head(30).iterrows():
    print(f"\nActual:    {row['actual']}")
    print(f"Predicted: {row['predicted']}")
    print(f"Message:   {row['text'][:500]}")

# Save errors
smishing_errors.to_csv(
    "smishing_errors_v2.csv",
    index=False
)

print("\n" + "=" * 70)
print("Saved detailed errors to:")
print("smishing_errors_v2.csv")
print("=" * 70)