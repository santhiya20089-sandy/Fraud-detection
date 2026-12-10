from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field
from scoring import score

app = FastAPI(title="Fraud Detection API")


class Transaction(BaseModel):
    amount: float = Field(gt=0)
    hour: int = Field(ge=0, le=23)
    tx_type: Literal["purchase", "transfer", "withdrawal", "online"]
    merchant: Literal["grocery", "travel", "electronics", "gambling", "fuel", "dining"]
    country: Literal["US", "UK", "IN", "NG", "BR", "DE"]
    device_risk: float = Field(ge=0, le=1)
    ip_risk: float = Field(ge=0, le=1)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
def score_tx(tx: Transaction):
    return score(tx.model_dump())
