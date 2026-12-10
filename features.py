import numpy as np
import pandas as pd

TX_TYPES = ["purchase", "transfer", "withdrawal", "online"]
MERCHANTS = ["grocery", "travel", "electronics", "gambling", "fuel", "dining"]
COUNTRIES = ["US", "UK", "IN", "NG", "BR", "DE"]
NUMERIC = ["amount", "hour", "device_risk", "ip_risk"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw transaction columns into a fixed model-ready matrix."""
    out = df[NUMERIC].astype(float).copy()
    out["log_amount"] = np.log1p(out["amount"])
    out["is_night"] = ((out["hour"] < 6) | (out["hour"] >= 23)).astype(int)
    for col, values in [("tx_type", TX_TYPES), ("merchant", MERCHANTS), ("country", COUNTRIES)]:
        for v in values:
            out[f"{col}_{v}"] = (df[col] == v).astype(int)
    return out


def generate_data(n=100_000, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="40s"),
        "amount": rng.lognormal(3.5, 1.1, n).round(2),
        "tx_type": rng.choice(TX_TYPES, n, p=[.5, .2, .1, .2]),
        "merchant": rng.choice(MERCHANTS, n, p=[.3, .1, .15, .05, .2, .2]),
        "country": rng.choice(COUNTRIES, n, p=[.4, .2, .2, .05, .05, .1]),
        "device_risk": rng.beta(1.5, 8, n),
        "ip_risk": rng.beta(1.5, 8, n),
    })
    df["hour"] = df["timestamp"].dt.hour
    z = (-15.0 + 18.0 * df["device_risk"] + 18.0 * df["ip_risk"]
         + 1.5 * np.log1p(df["amount"] / 100)
         + 1.8 * ((df["hour"] < 6) | (df["hour"] >= 23))
         + 2.0 * df["merchant"].isin(["gambling", "electronics"])
         + 1.8 * df["country"].isin(["NG", "BR"])
         + 1.5 * (df["tx_type"] == "transfer"))
    p = 1 / (1 + np.exp(-z))
    df["is_fraud"] = (rng.random(n) < p).astype(int)
    return df
