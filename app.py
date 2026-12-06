"""PhishGuard Flask application.

The URL-only Random Forest model is used for URL scans. DNS and HTTP checks
are kept separate from the ML result. This is an academic prototype, not a
production security product.
"""
from pathlib import Path
import ipaddress
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

import url_feature_extractor as ufe
from message_analyzer import analyze_message
from qr_analyzer import decode_qr

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

URL_MODEL_PATH = MODELS_DIR / "phishing_url_only_model.joblib"
URL_METADATA_PATH = MODELS_DIR / "url_only_model_metadata.joblib"

FULL_MODEL_PATH = MODELS_DIR / "phishing_rf_model.joblib"
FULL_METADATA_PATH = MODELS_DIR / "model_metadata.joblib"

app = Flask(__name__)

url_model = None
url_metadata = {}
full_model = None
full_metadata = {}
url_feature_names = [
    "having_ip_address",
    "url_length",
    "shortining_service",
    "having_at_symbol",
    "double_slash_redirecting",
    "prefix_suffix",
    "having_sub_domain",
    "https_token",
]
full_feature_names = []


def load_artifact(metadata_path, model_path):
    """Load a model from metadata first, then from a standalone model file."""
    metadata = {}
    loaded_model = None

    if metadata_path.exists():
        metadata = joblib.load(metadata_path)
        if isinstance(metadata, dict):
            loaded_model = metadata.get("model")

    if loaded_model is None and model_path.exists():
        loaded_model = joblib.load(model_path)

    return loaded_model, metadata


try:
    url_model, url_metadata = load_artifact(URL_METADATA_PATH, URL_MODEL_PATH)
    if url_model is not None:
        names = url_metadata.get("feature_names") if isinstance(url_metadata, dict) else None
        if names:
            url_feature_names = list(names)
        elif hasattr(url_model, "feature_names_in_"):
            url_feature_names = list(url_model.feature_names_in_)
        print(f"[INIT] URL-only model loaded ({len(url_feature_names)} features).")
    else:
        print("[WARNING] URL-only model not found. URL scanning is unavailable.")
except Exception as exc:
    url_model = None
    print(f"[ERROR] Could not load URL-only model: {exc}")

try:
    full_model, full_metadata = load_artifact(FULL_METADATA_PATH, FULL_MODEL_PATH)
    if full_model is not None:
        names = full_metadata.get("feature_names") if isinstance(full_metadata, dict) else None
        if names:
            full_feature_names = list(names)
        elif hasattr(full_model, "feature_names_in_"):
            full_feature_names = list(full_model.feature_names_in_)
        print(f"[INIT] 30-feature model loaded ({len(full_feature_names)} features).")
except Exception as exc:
    full_model = None
    print(f"[WARNING] 30-feature model could not be loaded: {exc}")


def make_indicator_list(features):
    """Convert URL feature values into short, user-readable warning signs."""
    descriptions = {
        "having_ip_address": "The address uses an IP address instead of a domain name.",
        "shortining_service": "The address uses a URL-shortening service.",
        "having_at_symbol": "The address contains an @ symbol.",
        "double_slash_redirecting": "The address contains an unusual double-slash pattern.",
        "prefix_suffix": "The domain contains a hyphen.",
        "https_token": "The hostname contains the text 'https' in an unusual position.",
    }
    indicators = []

    for key, description in descriptions.items():
        if features.get(key) == -1:
            indicators.append(description)

    if features.get("url_length") == -1:
        indicators.append("The URL is unusually long.")

    if features.get("having_sub_domain") == -1:
        indicators.append("The address contains several subdomain levels.")
    elif features.get("having_sub_domain") == 0:
        indicators.append("The address has more subdomain levels than usual.")

    return indicators


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    """The URL-only model is the required model for the public URL scanner."""
    ready = url_model is not None
    return jsonify({
        "status": "healthy" if ready else "degraded",
        "service": "PhishGuard",
        "model_loaded": ready,
        "model_type": type(url_model).__name__ if ready else None,
        "features_required_count": len(url_feature_names) if ready else 0,
        "message": "URL scanner is ready." if ready else "URL-only model files are missing."
    }), (200 if ready else 503)


@app.post("/predict")
def predict():
    if not request.is_json:
        return jsonify({
            "status": "error",
            "error": "Invalid request",
            "message": "Send the URL as JSON."
        }), 400

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({
            "status": "error",
            "error": "Invalid request",
            "message": "The request body must be a JSON object."
        }), 400

    raw_url = data.get("url")
    is_valid, error_message, parsed = ufe.validate_url(raw_url)

    if not is_valid:
        return jsonify({
            "status": "invalid_url",
            "error": "Invalid URL",
            "message": error_message
        }), 400

    if url_model is None:
        return jsonify({
            "status": "model_unavailable",
            "error": "Model unavailable",
            "message": "The URL-only model could not be loaded. Check the models folder."
        }), 503

    # Step 1: Verify the hostname before asking the ML model to classify the URL.
    dns_check = ufe.check_domain_dns(raw_url)

    if dns_check["exists"] is False and dns_check["checked"]:
        return jsonify({
            "status": "domain_unresolved",
            "error": "Website domain could not be found",
            "message": "This hostname did not return a DNS address. Check the spelling or try another URL.",
            "dns_check": dns_check
        }), 422

    if dns_check["exists"] is None:
        return jsonify({
            "status": "dns_unavailable",
            "error": "Could not verify the domain",
            "message": dns_check["message"],
            "dns_check": dns_check
        }), 503

    # Step 2: A DNS record exists. Check whether the web server responds.
    availability_check = ufe.check_url_availability(raw_url)
        # Stop analysis if the server responded with no usable website.
    if (
    availability_check.get("checked") is not True
    or availability_check.get("exists") is not True
):
        return jsonify({
          "status": "website_unavailable",
"result": "Website Unavailable / Unverified",
"risk_level": "Unknown",
"summary": availability_check.get("message", "A usable website could not be verified."), 
            "dns_check": dns_check,
            "availability_check": availability_check,
            "suspicious_indicators": [],
            "notice": "Phishing prediction was not performed because the website could not be verified."
        }), 422

    # Step 3: Extract exactly the eight URL-only features used to train the model.
    try:
        extracted = ufe.extract_lexical_features(raw_url)
    except ValueError as exc:
        return jsonify({
            "status": "invalid_url",
            "error": "Invalid URL",
            "message": str(exc)
        }), 400

    missing = [name for name in url_feature_names if name not in extracted]
    if missing:
        return jsonify({
            "status": "model_feature_mismatch",
            "error": "Model feature mismatch",
            "message": "The loaded model expects features that the URL extractor does not provide.",
            "missing_features": missing
        }), 500

    row = {name: [extracted[name]] for name in url_feature_names}
    X = pd.DataFrame(row, columns=url_feature_names)

    try:
        prediction = int(url_model.predict(X)[0])
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({
            "status": "prediction_error",
            "error": "Prediction failed",
            "message": "The model could not analyze this URL."
        }), 500

    indicators = make_indicator_list(extracted)

    # Do not present Random Forest probabilities as calibrated confidence.
    # Combine the classifier output with visible lexical warning signs.
    if prediction == -1:
        result = "Potential Phishing"
        risk_level = "High"
        summary = "The model identified this URL as potentially related to phishing."
    elif indicators:
        result = "Suspicious"
        risk_level = "Medium"
        summary = "The model did not classify this URL as phishing, but some URL warning signs were detected."
    else:
        result = "Likely Legitimate"
        risk_level = "Low"
        summary = "No strong phishing signals were detected in the URL structure."

    return jsonify({
        "status": "success",
        "result": result,
        "risk_level": risk_level,
        "summary": summary,
        "prediction": prediction,
        "dns_check": dns_check,
        "availability_check": availability_check,
        "suspicious_indicators": indicators,
        "notice": "A low-risk result does not guarantee that a website is safe."
    }), 200

def scan_url_using_existing_scanner(url):
    """Reuse the existing /predict logic without changing it."""
    with app.test_request_context(
        "/predict",
        method="POST",
        json={"url": url}
    ):
        response = app.make_response(predict())
        return response.get_json(), response.status_code


@app.post("/analyze-message")
def analyze_message_route():
    if not request.is_json:
        return jsonify({
            "status": "error",
            "message": "Send the message as JSON."
        }), 400

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "status": "error",
            "message": "Invalid request body."
        }), 400

    analysis = analyze_message(data.get("message", ""))

    if analysis["status"] != "success":
        return jsonify(analysis), 400

    url_results = []

    # Scan at most three extracted URLs through the existing scanner.
    for url in analysis["urls"][:3]:
        scan_result, status_code = scan_url_using_existing_scanner(url)

        url_results.append({
            "url": url,
            "http_status": status_code,
            "scan_result": scan_result
        })

    return jsonify({
        "status": "success",
        "message_analysis": analysis,
        "url_scan_results": url_results
    }), 200


@app.post("/analyze-qr")
def analyze_qr_route():
    uploaded_file = request.files.get("image")

    if uploaded_file is None:
        return jsonify({
            "status": "error",
            "message": "Please upload a QR code image."
        }), 400

    if not uploaded_file.filename:
        return jsonify({
            "status": "error",
            "message": "No image selected."
        }), 400

    if not uploaded_file.content_type or not uploaded_file.content_type.startswith("image/"):
        return jsonify({
            "status": "error",
            "message": "Please upload a valid image file."
        }), 400

    if request.content_length and request.content_length > 5 * 1024 * 1024:
        return jsonify({
            "status": "error",
            "message": "Image size must be 5 MB or less."
        }), 413

    decoded = decode_qr(uploaded_file.read())

    if decoded["status"] != "success":
        return jsonify(decoded), 400

    qr_content = decoded["decoded_data"]

    # Only scan QR contents that contain a valid URL.
    is_valid, error_message, parsed = ufe.validate_url(qr_content)

    if not is_valid:
        return jsonify({
            "status": "invalid_qr_content",
            "message": "The QR code does not contain a valid website URL.",
            "decoded_data": qr_content
        }), 422

    scan_result, status_code = scan_url_using_existing_scanner(qr_content)

    return jsonify({
        "status": "success",
        "message": "QR code decoded. Its URL was checked by PhishGuard.",
        "decoded_url": qr_content,
        "url_scan_result": scan_result
    }), status_code


@app.errorhandler(404)
def not_found(_error):
    return jsonify({"error": "Not found", "message": "The requested page does not exist."}), 404


@app.errorhandler(405)
def method_not_allowed(_error):
    return jsonify({"error": "Method not allowed", "message": "This request method is not supported."}), 405


@app.errorhandler(500)
def server_error(_error):
    return jsonify({"error": "Server error", "message": "An unexpected server error occurred."}), 500


if __name__ == "__main__":
    print("[SERVER] PhishGuard running at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
