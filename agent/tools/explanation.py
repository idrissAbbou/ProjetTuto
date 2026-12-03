from collections.abc import Mapping
from functools import lru_cache
from typing import Any
import numpy as np
import shap

from agent.tools.prediction import ( _load_model,_validate_transaction, _preprocess_transaction )

@lru_cache(maxsize=1)
def _load_explainer():
  model = _load_model()
  return shap.TreeExplainer(model, model_output="raw")

def explain_fraud(transaction: Mapping[str, any]) -> dict:

  validated = _validate_transaction(transaction)
  sample = _preprocess_transaction(validated)
  model = _load_model()
  explainer = _load_explainer()

  explanation = explainer(sample)
  shap_values = np.asarray(explanation.values).reshape(-1)
  base_value = float( np.asarray(explanation.base_values).reshape(-1)[0] )

  if(len(shap_values) != len(sample.columns) ):
    raise RuntimeError("wrong shap output diminsions")

  #model output
  prediction = int( model.predict(sample)[0] )
  probabilities = model.predict_proba(sample)[0]
  classes = [int(c) for c in model.classes_]

  fraud_score = float( probabilities[classes.index(1)] )
  legitimate_score = float( probabilities[classes.index(0)] )

  #model raw output
  raw_output = float( model.predict(sample, output_margin=True)[0] )


  #features contributions
  contributions = []
  for feature, value in zip(sample.columns, shap_values):
    value = float(value)
    direction = ""

    if value > 0:
      direction = "toward_fraud"
    elif value < 0:
      direction = "toward_legitimate"
    else:
      direction = "neutral"

    contributions.append({
      "feature": feature,
      "feature_value": float( sample.iloc[0][feature] ),
      "shap_value": value,
      "direction": direction
    })

  contributions.sort( key= lambda item: abs(item["shap_value"]), reverse=True )

  #shap additivity test
  reconstructed_output = base_value + float( shap_values.sum() )
  additivity_error = abs( reconstructed_output - raw_output )

  return {
        "model": "XGBoost",
        "explanation_method": "SHAP TreeExplainer",

        "prediction": prediction,
        "label": "fraud" if prediction == 1 else "legitimate",

        "fraud_score": fraud_score,
        "legitimate_score": legitimate_score,

        "output_scale": "raw_log_odds",
        "baseline": base_value,
        "raw_model_output": raw_output,

        "additivity_error": additivity_error,

        "feature_contributions": contributions,

        "interpretation_note": (
            "Positive SHAP values push the model output "
            "toward fraud; negative values push it toward "
            "legitimate classification. These are model "
            "contributions, not causal explanations. "
            "Fraud scores are not necessarily calibrated "
            "real-world probabilities."
        ),
  }