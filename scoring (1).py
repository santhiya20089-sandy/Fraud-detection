import json
import joblib
import pandas as pd
import shap
from features import make_features

model = joblib.load("model.joblib")
THRESHOLD = json.load(open("meta.json"))["threshold"]
explainer = shap.TreeExplainer(model)


def score(tx: dict, explain: bool = True) -> dict:
    X = make_features(pd.DataFrame([tx]))
    prob = float(model.predict_proba(X)[0, 1])
    flagged = prob >= THRESHOLD
    result = {"fraud_probability": round(prob, 4), "flagged": flagged}
    if flagged and explain:  # SHAP only for flagged transactions, to protect latency
        vals = explainer.shap_values(X)[0]
        ranked = sorted(zip(X.columns, vals), key=lambda t: t[1], reverse=True)
        result["reasons"] = [
            {"feature": f, "impact": round(float(v), 3), "direction": "raises risk"}
            for f, v in ranked[:3] if v > 0
        ]
    return result
