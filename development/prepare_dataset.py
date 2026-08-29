import pandas as pd
import re


# ============================================================
# 1. Load SMSSpamCollection
# ============================================================

sms = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["LABEL", "TEXT"]
)

# Add URL, email and phone indicators
sms["URL"] = sms["TEXT"].apply(
    lambda x: "yes"
    if re.search(r"https?://|www\.", str(x), re.I)
    else "No"
)

sms["EMAIL"] = sms["TEXT"].apply(
    lambda x: "yes"
    if re.search(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        str(x)
    )
    else "No"
)

sms["PHONE"] = sms["TEXT"].apply(
    lambda x: "yes"
    if re.search(r"\+?\d[\d\s().-]{7,}\d", str(x))
    else "No"
)


# ============================================================
# 2. Load Dataset_5971
# ============================================================

dataset_5971 = pd.read_csv("data/Dataset_5971.csv")

dataset_5971["LABEL"] = (
    dataset_5971["LABEL"]
    .astype(str)
    .str.strip()
    .str.lower()
)

dataset_5971["LABEL"] = dataset_5971["LABEL"].replace({
    "ham": "ham",
    "spam": "spam",
    "smishing": "smishing"
})

dataset_5971 = dataset_5971[
    ["LABEL", "TEXT", "URL", "EMAIL", "PHONE"]
]


# ============================================================
# 3. Load SmishX
# ============================================================

smishx = pd.read_csv("data/smishx_data.csv")

# Rename SmishX columns to our standard names
smishx = smishx.rename(columns={
    "SMS": "TEXT",
    "label": "LABEL",
    "if_URL": "URL",
    "if_phone": "PHONE",
    "if_email": "EMAIL"
})

# Normalize labels
smishx["LABEL"] = (
    smishx["LABEL"]
    .astype(str)
    .str.strip()
    .str.lower()
)

smishx["LABEL"] = smishx["LABEL"].replace({
    "legitimate": "ham",
    "spam": "spam",
    "smishing": "smishing"
})

# Convert 0/1 indicators to No/yes
for column in ["URL", "EMAIL", "PHONE"]:
    smishx[column] = smishx[column].apply(
        lambda x: "yes" if str(x).strip() == "1" else "No"
    )

smishx = smishx[
    ["LABEL", "TEXT", "URL", "EMAIL", "PHONE"]
]


# ============================================================
# 4. Combine all three datasets
# ============================================================

combined = pd.concat(
    [
        sms[["LABEL", "TEXT", "URL", "EMAIL", "PHONE"]],
        dataset_5971[["LABEL", "TEXT", "URL", "EMAIL", "PHONE"]],
        smishx[["LABEL", "TEXT", "URL", "EMAIL", "PHONE"]]
    ],
    ignore_index=True
)


# ============================================================
# 5. Clean messages
# ============================================================

combined["TEXT"] = (
    combined["TEXT"]
    .fillna("")
    .astype(str)
    .str.strip()
)

# Remove empty messages
combined = combined[combined["TEXT"] != ""]

# Keep only valid labels
combined = combined[
    combined["LABEL"].isin(["ham", "spam", "smishing"])
]

# Remove exact duplicate messages
combined = combined.drop_duplicates(
    subset=["TEXT"]
)


# ============================================================
# 6. Shuffle dataset
# ============================================================

combined = combined.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# ============================================================
# 7. Save new combined dataset
# ============================================================

combined.to_csv(
    "data/studentshield_dataset_v2.csv",
    index=False
)


# ============================================================
# 8. Display results
# ============================================================

print("\nDataset created successfully!")

print(f"\nTotal unique messages: {len(combined)}")

print("\nLabel distribution:")
print(combined["LABEL"].value_counts())

print("\nColumns:")
print(combined.columns.tolist())

print("\nMissing values:")
print(combined.isnull().sum())

print("\nSaved to:")
print("data/studentshield_dataset_v2.csv")