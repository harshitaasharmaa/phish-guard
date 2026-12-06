
import re

SUSPICIOUS_PATTERNS = {
    "Urgent action": [
        r"\burgent\b",
        r"\bimmediately\b",
        r"\bact now\b",
        r"\bwithin 24 hours\b",
        r"\baccount suspended\b",
        r"\baccount blocked\b"
    ],
    "Prize or reward claim": [
        r"\byou have won\b",
        r"\bclaim your prize\b",
        r"\blottery winner\b",
        r"\bfree gift\b",
        r"\bcash reward\b"
    ],
    "Sensitive information request": [
        r"\bshare your otp\b",
        r"\bprovide your otp\b",
        r"\benter your password\b",
        r"\bconfirm your password\b",
        r"\bbank details\b",
        r"\bcard details\b",
        r"\bverify your account\b"
    ],
    "Threatening message": [
        r"\byour account will be closed\b",
        r"\blegal action\b",
        r"\bpayment failed\b",
        r"\bservice will be stopped\b"
    ]
}

SENSITIVE_WORDS = [
    "otp", "password", "pin", "cvv",
    "bank details", "card details"
]


def analyze_message(message):
    if not isinstance(message, str) or not message.strip():
        return {
            "status": "error",
            "message": "Please enter a message to analyse."
        }

    text = message.lower()
    warnings = []
    urls = []

    for category, patterns in SUSPICIOUS_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text):
                warnings.append(category)
                break

    for match in re.findall(
        r"(?:https?://|www\.)[^\s<>\"']+",
        message,
        flags=re.IGNORECASE
    ):
        clean_url = match.rstrip(".,!?;:)]}")
        if clean_url not in urls:
            urls.append(clean_url)

    asks_sensitive = any(
        word in text for word in SENSITIVE_WORDS
    )

    if asks_sensitive and "Sensitive information request" not in warnings:
        warnings.append("Possible sensitive information request")

    if warnings and urls:
        risk = "High"
        result = "Suspicious Message"
    elif warnings or urls:
        risk = "Medium"
        result = "Potentially Suspicious"
    else:
        risk = "Low"
        result = "No Obvious Warning Signs"

    return {
        "status": "success",
        "result": result,
        "risk": risk,
        "warnings": warnings,
        "urls": urls,
        "message": (
            "This analysis uses rule-based checks and cannot guarantee that a message is safe."
        )
    }
