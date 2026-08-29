import re


def analyze_risk(text):
    """
    Detect additional warning signs that the ML model may miss.
    Returns risk indicators and safety advice.
    """

    text_lower = text.lower()

    indicators = []
    advice = []

    # ---------------------------------------------------------
    # 1. Money / payment requests
    # ---------------------------------------------------------

    money_patterns = [
        r"\bsend money\b",
        r"\bpay money\b",
        r"\btransfer money\b",
        r"\bsend (?:me )?(?:the )?money\b",
        r"\bpay (?:me|now)\b",
        r"\bpayment\b",
        r"\bupi\b",
        r"\baccount number\b",
        r"\bbank transfer\b",
        r"\bdeposit\b",
        r"\bfee\b",
        r"\bpay .* fee\b"
    ]

    if any(re.search(pattern, text_lower) for pattern in money_patterns):
        indicators.append("Money or payment request detected")
        advice.append(
            "Do not send money until the person and payment request are independently verified."
        )

    # ---------------------------------------------------------
    # 2. OTP / password / PIN requests
    # ---------------------------------------------------------

    security_patterns = [
        r"\botp\b",
        r"\bone[- ]time password\b",
        r"\bpassword\b",
        r"\bpin\b",
        r"\bcvv\b",
        r"\bverification code\b",
        r"\bsecurity code\b",
        r"\bshare.*code\b"
    ]

    if any(re.search(pattern, text_lower) for pattern in security_patterns):
        indicators.append("Sensitive authentication information mentioned")
        advice.append(
            "Never share OTPs, PINs, passwords, CVVs, or verification codes with another person."
        )

    # ---------------------------------------------------------
    # 3. Bank / account threats
    # ---------------------------------------------------------

    bank_patterns = [
        r"\bbank account\b",
        r"\baccount.*blocked\b",
        r"\baccount.*suspend",
        r"\baccount.*deactiv",
        r"\bverify.*account\b",
        r"\bkyc\b",
        r"\bcredit card\b",
        r"\bdebit card\b"
    ]

    if any(re.search(pattern, text_lower) for pattern in bank_patterns):
        indicators.append("Bank or account-related warning detected")
        advice.append(
            "Verify bank-related requests using the bank's official app, website, or phone number."
        )

    # ---------------------------------------------------------
    # 4. Prize / lottery / reward scams
    # ---------------------------------------------------------

    prize_patterns = [
        r"\byou (?:have )?won\b",
        r"\bwon.*prize\b",
        r"\bprize\b",
        r"\blottery\b",
        r"\breward\b",
        r"\bcash prize\b",
        r"\bclaim.*money\b",
        r"\bcongratulations.*won\b"
    ]

    if any(re.search(pattern, text_lower) for pattern in prize_patterns):
        indicators.append("Prize, lottery, or reward claim detected")
        advice.append(
            "Be cautious of unexpected prizes. Do not pay fees or provide personal information to claim them."
        )

    # ---------------------------------------------------------
    # 5. Urgency / threats
    # ---------------------------------------------------------

    urgency_patterns = [
        r"\burgent\b",
        r"\bimmediately\b",
        r"\bact now\b",
        r"\bwithin \d+ (?:minutes?|hours?)\b",
        r"\blast chance\b",
        r"\baccount.*blocked\b",
        r"\baccount.*closed\b",
        r"\bwill be blocked\b",
        r"\bwill be suspended\b"
    ]

    if any(re.search(pattern, text_lower) for pattern in urgency_patterns):
        indicators.append("Urgent or threatening language detected")
        advice.append(
            "Do not act under pressure. Verify the request through an official source first."
        )

    # ---------------------------------------------------------
    # 6. Suspicious link
    # ---------------------------------------------------------

    url_found = bool(
        re.search(r"https?://|www\.", text_lower)
    )

    if url_found:
        indicators.append("Link detected")
        advice.append(
            "Avoid opening unfamiliar links. Check the official website directly instead."
        )

    # ---------------------------------------------------------
    # 7. Call-related money warning
    # ---------------------------------------------------------

    call_patterns = [
        r"\bcall.*money\b",
        r"\bcaller.*money\b",
        r"\bphone call.*money\b",
        r"\bcalled.*money\b",
        r"\bcall.*payment\b",
        r"\bcaller.*payment\b"
    ]

    if any(re.search(pattern, text_lower) for pattern in call_patterns):
        indicators.append("Call involving a money or payment request detected")
        advice.append(
            "Do not transfer money during an unexpected call. Verify the caller independently."
        )

    # ---------------------------------------------------------
    # Calculate risk
    # ---------------------------------------------------------

    if len(indicators) >= 3:
        risk_level = "HIGH"
    elif len(indicators) >= 1:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return {
        "risk_level": risk_level,
        "indicators": indicators,
        "advice": advice
    }


# -------------------------------------------------------------
# Test the analyzer directly
# -------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("STUDENTSHIELD RISK ANALYZER")
    print("=" * 60)

    while True:

        message = input("\nMessage: ")

        if message.lower() == "exit":
            break

        result = analyze_risk(message)

        print("\nRisk Level:", result["risk_level"])

        if result["indicators"]:
            print("\nWarning Signs:")

            for indicator in result["indicators"]:
                print("•", indicator)

        else:
            print("\nNo additional warning signs detected.")

        if result["advice"]:
            print("\nSafety Advice:")

            for item in result["advice"]:
                print("•", item)