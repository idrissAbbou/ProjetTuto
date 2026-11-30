from pathlib import Path
from functools import lru_cache
from collections.abc import Mapping
from typing import Any
import math

import joblib
import pandas as pd


PROJECT_ROOT =  Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost.pkl"

TRANSACTION_TYPES = (
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
)

MODEL_FEATURES = (
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "errorBalanceOrig",
    "errorBalanceDest",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
)

REQUIRED_FIELDS = {
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
}

#loading the model once
@lru_cache(maxsize=1)
def _load_model():

  if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"xgboost model not found in: {MODEL_PATH}")

  model = joblib.load(MODEL_PATH)
  actual_features = model.get_booster().feature_names
  if actual_features != list(MODEL_FEATURES):
    raise RuntimeError("model features names or order do not match")
  return model

def _validate_transaction(transaction: Mapping[str, any]):
  if not isinstance(transaction, Mapping):
    raise TypeError("Transaction must be a dic like object")

  missing = REQUIRED_FIELDS - set(transaction)
  unexpected = set(transaction) - REQUIRED_FIELDS

  if missing:
    raise ValueError(f"Missing fields: {sorted(missing)}")

  if unexpected:
    raise ValueError(f"Unexpected fields: {sorted(unexpected)}")

  transaction_type = str(transaction["type"]).strip().upper()
  if transaction_type not in TRANSACTION_TYPES:
      raise ValueError(f"Unsupported transaction type: {transaction_type}")


  numeric_fields = REQUIRED_FIELDS - {"type"}
  validated = {}
  for field in numeric_fields :
    value = transaction[field]
    if isinstance(value, bool):
            raise ValueError(f"{field} must be numeric, not boolean.")

    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be numeric.")

    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite non-negative number.")

    validated[field] = value


  validated["type"] = transaction_type

  return validated

def _preprocess_transaction(transaction):
  amount = transaction["amount"]
  error_balance_orig = transaction["newbalanceOrig"] + amount - transaction["oldbalanceOrg"]
  error_balance_dest = transaction["oldbalanceDest"] + amount - transaction["newbalanceDest"]
  features = {
        "amount": amount,
        "oldbalanceOrg": transaction["oldbalanceOrg"],
        "newbalanceOrig": transaction["newbalanceOrig"],
        "oldbalanceDest": transaction["oldbalanceDest"],
        "newbalanceDest": transaction["newbalanceDest"],
        "errorBalanceOrig": error_balance_orig,
        "errorBalanceDest": error_balance_dest,
    }

  for transaction_type in TRANSACTION_TYPES:
        features[f"type_{transaction_type}"] = int(
            transaction["type"] == transaction_type
        )
  return pd.DataFrame(
        [features],
        columns=MODEL_FEATURES
    )

def predict_fraud(transaction: Mapping[str, Any]) -> dict:
  validated = _validate_transaction(transaction)
  model = _load_model()
  sample = _preprocess_transaction(validated)

  prediction = int(model.predict(sample)[0])
  scores = model.predict_proba(sample)[0]
  classes = [ int(c) for c in model.classes_ ]

  fraud_score = float(scores[classes.index(1)])
  legitimate_score = float(scores[classes.index(0)])

  return {
        "prediction": prediction,
        "label": "fraud" if prediction == 1 else "legitimate",
        "fraud_score": fraud_score,
        "legitimate_score": legitimate_score,
        "model": "XGBoost",
        "score_interpretation": (
            "Uncalibrated model score, not necessarily "
            "a real-world fraud probability."
        ),
    }