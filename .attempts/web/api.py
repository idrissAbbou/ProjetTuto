"""
Fraud Detection API — serves Random Forest & XGBoost models.
Run:  python api.py
"""
import os, json
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
import joblib

app = Flask(__name__, static_folder=".", static_url_path="")

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
FEATURE_COLS = [
    "amount", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest",
    "errorBalanceOrig", "errorBalanceDest",
    "type_CASH_IN", "type_CASH_OUT", "type_DEBIT",
    "type_PAYMENT", "type_TRANSFER",
]

# ---------- lazy model loading ----------
_models = {}

def get_model(name):
    if name not in _models:
        path = os.path.join(MODELS_DIR, f"{name}.pkl")
        if not os.path.exists(path):
            return None
        _models[name] = joblib.load(path)
    return _models[name]

# ---------- helpers ----------
def build_features(data: dict) -> np.ndarray:
    """Build feature vector from raw transaction dict."""
    t = data.get("type", "PAYMENT").upper()
    vec = [
        float(data.get("amount", 0)),
        float(data.get("oldbalanceOrg", 0)),
        float(data.get("newbalanceOrig", 0)),
        float(data.get("oldbalanceDest", 0)),
        float(data.get("newbalanceDest", 0)),
        float(data.get("newbalanceOrig", 0)) + float(data.get("amount", 0)) - float(data.get("oldbalanceOrg", 0)),
        float(data.get("oldbalanceDest", 0)) + float(data.get("amount", 0)) - float(data.get("newbalanceDest", 0)),
        1 if t == "CASH_IN"  else 0,
        1 if t == "CASH_OUT" else 0,
        1 if t == "DEBIT"    else 0,
        1 if t == "PAYMENT"  else 0,
        1 if t == "TRANSFER" else 0,
    ]
    return np.array(vec).reshape(1, -1)

# ---------- routes ----------
@app.route("/")
def index():
    return send_from_directory(".", "index_rf.html")

@app.route("/<path:fname>")
def static_file(fname):
    return send_from_directory(".", fname)

@app.route("/predict/<model_name>", methods=["POST"])
def predict(model_name):
    allowed = {"rf": "random_forest", "xgb": "xgboost"}
    if model_name not in allowed:
        return jsonify({"error": "Unknown model. Use 'rf' or 'xgb'."}), 400

    model = get_model(allowed[model_name])
    if model is None:
        return jsonify({"error": f"Model file not found: {allowed[model_name]}.pkl"}), 503

    data = request.get_json(force=True)
    X = build_features(data)
    proba  = float(model.predict_proba(X)[0, 1])
    label  = int(model.predict(X)[0])
    return jsonify({"fraud": bool(label), "probability": round(proba, 4)})

@app.route("/metrics/<model_name>")
def metrics(model_name):
    """Return hard-coded test-set metrics from the training notebook."""
    data = {
        "rf": {
            "name": "Random Forest",
            "strategy": "Random Undersampling",
            "pr_auc":   0.9986,
            "f1":       0.9203,
            "recall":   0.9982,
            "precision":0.8537,
            "train_size": 13140,
            "test_size":  1272524,
            "fraud_test": 1643,
        },
        "xgb": {
            "name": "XGBoost",
            "strategy": "scale_pos_weight = 773.7",
            "pr_auc":   0.9982,
            "f1":       0.9900,
            "recall":   0.9976,
            "precision":0.9826,
            "train_size": 5090096,
            "test_size":  1272524,
            "fraud_test": 1643,
        },
    }
    if model_name not in data:
        return jsonify({"error": "Unknown model"}), 400
    return jsonify(data[model_name])

if __name__ == "__main__":
    app.run(debug=True, port=5050)
