from agent.tools.database import save_fraud_report

result = save_fraud_report(
  transaction_id=4,
  prediction=1,
  fraud_score=0.98,
  raw_model_output=3.85,
  baseline=0.12,
  explanation_method="SHAP",
  shap_explanation={
        "prediction": "Fraud",
        "feature_contributions": [
            {
                "feature": "errorBalanceDest",
                "contribution": 2.45
            }
        ]
    },
    ai_report="TEST REPORT - Suspicious transaction detected."
)

print(result)