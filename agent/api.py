
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent.runner import analyze_transaction

app = FastAPI(title="FraudMonitor API")


class TransactionRequest(BaseModel):
    transaction_id: int = Field(gt=0)

    type: Literal[
        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER"
    ]

    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float


@app.get("/")
def home():
    return {"message": "FraudMonitor API is running"}


@app.post("/analyze")
def analyze(request: TransactionRequest):

    transaction = request.model_dump(
        exclude={"transaction_id"}
    )

    try:
        result = analyze_transaction(
            transaction_id=request.transaction_id,
            transaction=transaction
        )

        return {
            "success": True,
            "transaction_id": request.transaction_id,
            "report": result["report"],
            "save_result": result["save_result"]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
