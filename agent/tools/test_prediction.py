from agent.tools.prediction import predict_fraud

transaction = {
    "type": "TRANSFER",
    "amount": 181,
    "oldbalanceOrg": 181,
    "newbalanceOrig": 0,
    "oldbalanceDest": 0,
    "newbalanceDest": 0
}

result = predict_fraud(transaction)

print(result)
