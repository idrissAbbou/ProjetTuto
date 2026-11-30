
import numpy as np
import shap

from agent.tools.prediction import (
    _load_model,
    _validate_transaction,
    _preprocess_transaction
)


transaction = {
    "type": "TRANSFER",
    "amount": 181,
    "oldbalanceOrg": 181,
    "newbalanceOrig": 0,
    "oldbalanceDest": 0,
    "newbalanceDest": 0
}


print("Loading XGBoost model...")

model = _load_model()

validated = _validate_transaction(transaction)

sample = _preprocess_transaction(validated)

print("Creating SHAP TreeExplainer...")

explainer = shap.TreeExplainer(
    model,
    model_output="raw"
)


print("Calculating feature contributions...")

explanation = explainer(sample)

shap_values = np.asarray(explanation.values).squeeze()

base_value = float(
    np.asarray(explanation.base_values).squeeze()
)


prediction = int(model.predict(sample)[0])

fraud_score = float(model.predict_proba(sample)[0][1])

raw_output = float(
    model.predict(sample, output_margin=True)[0]
)

print("\n========== PREDICTION ==========")

print("Prediction:", prediction)
print("Fraud score:", fraud_score)

print("\n========== SHAP EXPLANATION ==========")

print("Baseline:", base_value)
print("Raw model output:", raw_output)

print("\nFeature contributions:")

for feature, value in zip(sample.columns, shap_values):

    value = float(value)

    direction = (
        "PUSHES TOWARD FRAUD"
        if value > 0
        else "PUSHES TOWARD LEGITIMATE"
        if value < 0
        else "NO CONTRIBUTION"
    )

    print(f"{feature:20} {value:+12.6f}  {direction}")


shap_total = base_value + float(shap_values.sum())

print("\n========== ADDITIVITY CHECK ==========")

print("Baseline + SHAP values:", shap_total)
print("XGBoost raw output:", raw_output)

print("Difference:", abs(shap_total - raw_output))
