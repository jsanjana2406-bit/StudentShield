import streamlit as st
import joblib
import re

from risk_analyzer import analyze_risk


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load("studentshield_model_v4.joblib")


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="StudentShield",
    page_icon="🛡️",
    layout="centered"
)


# ============================================================
# TITLE
# ============================================================

st.title("🛡️ StudentShield")

st.subheader(
    "AI-Powered Message Safety Analyzer"
)

st.write(
    "Analyze messages for spam, smishing, and other "
    "potential warning signs."
)


# ============================================================
# FEATURE DETECTION
# ============================================================

def detect_features(text):

    url = "Yes" if re.search(
        r"https?://|www\.",
        text,
        re.IGNORECASE
    ) else "No"

    email = "Yes" if re.search(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        text
    ) else "No"

    phone = "Yes" if re.search(
        r"\+?\d[\d\s().-]{7,}\d",
        text
    ) else "No"

    return url, email, phone


# ============================================================
# ML PREDICTION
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

    probability_dict = dict(
        zip(classes, probabilities)
    )

    confidence = probability_dict[prediction] * 100

    return (
        prediction,
        confidence,
        url,
        email,
        phone
    )


# ============================================================
# MESSAGE INPUT
# ============================================================

message = st.text_area(
    "📩 Enter a message",
    placeholder="Paste a message here...",
    height=180
)


# ============================================================
# ANALYZE BUTTON
# ============================================================

analyze_button = st.button(
    "🔍 Analyze Message",
    type="primary"
)


# ============================================================
# ANALYSIS
# ============================================================

if analyze_button:

    if not message.strip():

        st.warning(
            "Please enter a message first."
        )

    else:

        # ----------------------------------------------------
        # ML prediction
        # ----------------------------------------------------

        (
            prediction,
            confidence,
            url,
            email,
            phone
        ) = predict_message(message)


        # ----------------------------------------------------
        # Risk analysis
        # ----------------------------------------------------

        risk_result = analyze_risk(message)

        analyzer_risk = risk_result["risk_level"]


        # ====================================================
        # CLASSIFICATION
        # ====================================================

        if prediction == "smishing":

            prediction_text = "SMISHING"

        elif prediction == "spam":

            prediction_text = "SPAM"

        else:

            prediction_text = "SAFE"


        # ====================================================
        # FINAL RISK
        # ====================================================

        if analyzer_risk == "HIGH":

            final_risk = "HIGH"

        elif analyzer_risk == "MEDIUM":

            if prediction in [
                "spam",
                "smishing"
            ]:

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


        # ====================================================
        # MAIN RESULT
        # ====================================================

        st.divider()

        st.subheader(
            "🛡️ StudentShield Result"
        )

        if final_risk == "HIGH":

            st.error(
                "🔴 HIGH RISK — Do not act on this message."
            )

        elif final_risk == "MEDIUM":

            st.warning(
                "🟠 MEDIUM RISK — Verify this message before acting."
            )

        else:

            st.success(
                "🟢 LOW RISK — No major risk was detected."
            )


        # ====================================================
        # AI ANALYSIS
        # ====================================================

        st.subheader(
            "🤖 AI Analysis"
        )

        col1, col2 = st.columns(2)

        with col1:

            if prediction_text == "SAFE":

                display_classification = "Legitimate-like"

            else:

                display_classification = prediction_text

            st.metric(
                "ML Classification",
                display_classification
            )

        with col2:

            st.metric(
                "ML Confidence",
                f"{confidence:.2f}%"
            )


        # ====================================================
        # DETECTED FEATURES
        # ====================================================

        st.subheader(
            "🔍 Detected Features"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.write(
                f"🔗 **URL:** {url}"
            )

        with col2:

            st.write(
                f"📧 **Email:** {email}"
            )

        with col3:

            st.write(
                f"📱 **Phone:** {phone}"
            )


        # ====================================================
        # WHY FLAGGED
        # ====================================================

        st.subheader(
            "⚠️ Why was this message flagged?"
        )

        if risk_result["indicators"]:

            for indicator in risk_result["indicators"]:

                st.warning(
                    indicator
                )

        else:

            st.success(
                "No specific warning signs were detected."
            )


        # ====================================================
        # SAFETY ADVICE
        # ====================================================

        if risk_result["advice"]:

            st.subheader(
                "🛡️ Safety Advice"
            )

            for advice in risk_result["advice"]:

                st.info(
                    advice
                )


        # ====================================================
        # ML/RISK EXPLANATION
        # ====================================================

        if (
            prediction_text == "SAFE"
            and final_risk in [
                "HIGH",
                "MEDIUM"
            ]
        ):

            st.info(
                "The ML model did not identify a strong "
                "spam or smishing pattern, but the risk "
                "analysis detected additional warning signs. "
                "The final risk level considers both."
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "StudentShield combines machine learning and "
    "rule-based risk analysis to identify potentially "
    "suspicious messages."
)