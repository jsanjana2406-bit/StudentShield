import joblib
import re


# Load trained model
model = joblib.load("studentshield_model_v4.joblib")


def detect_features(text):
    """Detect URL, email and phone number in the message."""

    url = "yes" if re.search(
        r"https?://|www\.",
        text,
        re.IGNORECASE
    ) else "No"

    email = "yes" if re.search(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        text
    ) else "No"

    phone = "yes" if re.search(
        r"\+?\d[\d\s().-]{7,}\d",
        text
    ) else "No"

    return url, email, phone


def predict_message(text):
    """Predict whether a message is ham, spam or smishing."""

    url, email, phone = detect_features(text)

    model_text = (
        text
        + " URL_" + url.lower()
        + " EMAIL_" + email.lower()
        + " PHONE_" + phone.lower()
    )

    prediction = model.predict([model_text])[0]

    # Get prediction probabilities
    probabilities = model.predict_proba([model_text])[0]
    classes = model.classes_

    probability_dict = dict(zip(classes, probabilities))
    confidence = probability_dict[prediction] * 100

    return prediction, confidence, url, email, phone


# ============================================================
# StudentShield interactive tester
# ============================================================

print("=" * 60)
print("🛡️ STUDENTSHIELD MESSAGE TESTER")
print("=" * 60)

print("\nEnter a message to analyze.")
print("Type 'exit' to stop.\n")


while True:

    message = input("Message: ")

    if message.lower() == "exit":
        print("\nExiting StudentShield.")
        break

    if not message.strip():
        print("Please enter a message.\n")
        continue

    prediction, confidence, url, email, phone = predict_message(message)

    print("\n" + "-" * 60)

    if prediction == "ham":
        result = "SAFE"
        risk = "LOW"
        icon = "🟢"

    elif prediction == "spam":
        result = "SPAM"
        risk = "MEDIUM"
        icon = "🟠"

    else:
        result = "SMISHING"
        risk = "HIGH"
        icon = "🔴"

    print(f"{icon} Prediction : {result}")
    print(f"Risk Level   : {risk}")
    print(f"Confidence   : {confidence:.2f}%")

    print("\nDetected Features:")
    print(f"URL   : {url}")
    print(f"Email : {email}")
    print(f"Phone : {phone}")

    print("-" * 60 + "\n")