from typing import Literal
from fastapi import FastAPI
from prometheus_client import Counter, Histogram, make_asgi_app
from pydantic import BaseModel, Field
from scoring import score

app = FastAPI(title="Fraud Detection API")

REQUESTS = Counter("fraud_requests_total", "Transactions scored")
FLAGGED = Counter("fraud_flagged_total", "Transactions flagged as fraud")
LATENCY = Histogram("fraud_latency_seconds", "Scoring latency in seconds")
app.mount("/metrics", make_asgi_app())  # Prometheus scrapes this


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
    with LATENCY.time():
        result = score(tx.model_dump())
    REQUESTS.inc()
    if result["flagged"]:
        FLAGGED.inc()
    return result
