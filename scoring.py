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
        top = sorted(zip(X.columns, vals), key=lambda t: abs(t[1]), reverse=True)[:3]
        result["reasons"] = [
            {"feature": f, "impact": round(float(v), 3),
             "direction": "raises risk" if v > 0 else "lowers risk"} for f, v in top
        ]
    return result
