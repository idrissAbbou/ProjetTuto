from agent.runner import analyze_transaction

transaction_id = 16

transaction = {
    "type": "TRANSFER",
    "amount": 1000.00,
    "oldbalanceOrg": 4560.00,
    "newbalanceOrig": 3560.00,
    "oldbalanceDest": 0.00,
    "newbalanceDest": 1000.00
}

result = analyze_transaction(transaction_id, transaction)

print("\nAgent result:")
print(result)