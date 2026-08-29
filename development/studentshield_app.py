import joblib
import re
from risk_analyzer import analyze_risk


# ============================================================
# Load the trained StudentShield ML model
# ============================================================

model = joblib.load("studentshield_model_v4.joblib")


# ============================================================
# Detect URL, email and phone
# ============================================================

def detect_features(text):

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


# ============================================================
# ML prediction
# ============================================================

def predict_message(text):

    url, email, phone = detect_features(text)

    model_text = (
        text
        + " URL_" + url.lower()
        + " EMAIL_" + email.lower()
        + " PHONE_" + phone.lower()
    )

    prediction = model.predict([model_text])[0]

    probabilities = model.predict_proba([model_text])[0]
    classes = model.classes_

    probability_dict = dict(zip(classes, probabilities))
    confidence = probability_dict[prediction] * 100

    return prediction, confidence, url, email, phone


# ============================================================
# Display result
# ============================================================

def display_result(message):

    prediction, confidence, url, email, phone = predict_message(message)

    risk_result = analyze_risk(message)

    analyzer_risk = risk_result["risk_level"]

    # --------------------------------------------------------
    # Determine final risk
    # --------------------------------------------------------

    if prediction == "smishing":
        prediction_text = "SMISHING"

    elif prediction == "spam":
        prediction_text = "SPAM"

    else:
        prediction_text = "SAFE"

    # Risk is upgraded if the safety analyzer finds warnings
    if analyzer_risk == "HIGH":
        final_risk = "HIGH"

    elif analyzer_risk == "MEDIUM":

        if prediction in ["spam", "smishing"]:
            final_risk = "HIGH"
        else:
            final_risk = "MEDIUM"

    else:

        if prediction == "smishing":
            final_risk = "HIGH"

        elif prediction == "spam":
            final_risk = "MEDIUM"

        else:
            final_risk = "LOW"

    # --------------------------------------------------------
    # Icons
    # --------------------------------------------------------

    if final_risk == "HIGH":
        icon = "🔴"

    elif final_risk == "MEDIUM":
        icon = "🟠"

    else:
        icon = "🟢"

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    print("\n")
    print("=" * 60)
    print("🛡️ STUDENTSHIELD ANALYSIS")
    print("=" * 60)

    print("\nMessage:")
    print(message)

    print("\n" + "-" * 60)

    print(f"🤖 AI Classification : {prediction_text}")
    print(f"Risk Level   : {final_risk}")
    print(f"Confidence   : {confidence:.2f}%")

    print("\nDetected Features:")
    print(f"URL   : {url}")
    print(f"Email : {email}")
    print(f"Phone : {phone}")

    # --------------------------------------------------------
    # Warning signs
    # --------------------------------------------------------

    if risk_result["indicators"]:

        print("\n⚠️ Warning Signs:")

        for indicator in risk_result["indicators"]:
            print("•", indicator)

    # --------------------------------------------------------
    # Safety advice
    # --------------------------------------------------------

    if risk_result["advice"]:

        print("\n🛡️ Safety Advice:")

        for advice in risk_result["advice"]:
            print("•", advice)

    # --------------------------------------------------------
    # Basic advice for ML detections
    # --------------------------------------------------------

    if prediction == "smishing":

        print("\n⚠️ StudentShield Recommendation:")
        print("Do not click suspicious links or provide sensitive information.")

    elif prediction == "spam":

        print("\n⚠️ StudentShield Recommendation:")
        print("Be cautious before responding or interacting with this message.")

    elif not risk_result["indicators"]:

        print("\n✅ No significant warning signs detected.")


# ============================================================
# Main StudentShield application
# ============================================================

print("=" * 60)
print("🛡️ STUDENTSHIELD")
print("AI-Powered Message Safety Analyzer")
print("=" * 60)

print("\nEnter a message to analyze.")
print("Type 'exit' to close StudentShield.")

while True:

    print("\n" + "-" * 60)

    message = input("Message: ")

    if message.lower().strip() == "exit":

        print("\nThank you for using StudentShield! 🛡️")
        break

    if not message.strip():

        print("Please enter a message.")
        continue

    display_result(message)