import pyodbc
import json

CONNECTION_STRING = (
  r"DRIVER={ODBC Driver 17 for SQL Server};"
  r"SERVER=localhost\SQLEXPRESS;"
  r"DATABASE=FraudMonitoringDB;"
  r"Trusted_Connection=Yes;"
)

def get_connection():
  return pyodbc.connect(CONNECTION_STRING)


def save_fraud_report(
    transaction_id,
    prediction,
    fraud_score,
    raw_model_output,
    baseline,
    explanation_method,
    shap_explanation,
    ai_report
):
    query = """
        INSERT INTO dbo.FraudReports (
            TransactionId,
            Prediction,
            FraudScore,
            RawModelOutput,
            Baseline,
            ExplanationMethod,
            ShapExplanationJson,
            AIReport
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?);
    """

    shap_json = json.dumps(shap_explanation, ensure_ascii=False)

    with get_connection() as connection:
        cursor = connection.cursor()

        cursor.execute(
            query,
            transaction_id,
            prediction,
            fraud_score,
            raw_model_output,
            baseline,
            explanation_method,
            shap_json,
            ai_report
        )

        connection.commit()

    return {
        "success": True,
        "transaction_id": transaction_id,
        "message": "Fraud report saved successfully."
    }