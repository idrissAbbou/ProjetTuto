
import json

from agent.tools.explanation import explain_fraud


transaction = {
    "type": "TRANSFER",
    "amount": 181,
    "oldbalanceOrg": 181,
    "newbalanceOrig": 0,
    "oldbalanceDest": 0,
    "newbalanceDest": 0
}


result = explain_fraud(transaction)

print("\n========== FRAUD EXPLANATION ==========")

print(json.dumps(
    result,
    indent=4,
    ensure_ascii=False
))

print("\n========== TOP 3 CONTRIBUTORS ==========")

for item in result["feature_contributions"][:3]:

    print(
        f'{item["feature"]}: '
        f'{item["shap_value"]:+.6f} '
        f'({item["direction"]})'
    )
