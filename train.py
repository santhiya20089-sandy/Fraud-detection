import json
import joblib
import numpy as np
from sklearn.metrics import average_precision_score, roc_curve, recall_score
from xgboost import XGBClassifier
from features import generate_data, make_features

df = generate_data()
print(f"Rows: {len(df):,} | Fraud rate: {df.is_fraud.mean():.2%}")

# Time-based split (no leakage): 70% train, 15% validation, 15% test
n = len(df)
tr, va, te = df.iloc[: int(.7 * n)], df.iloc[int(.7 * n): int(.85 * n)], df.iloc[int(.85 * n):]
X_tr, X_va, X_te = (make_features(d) for d in (tr, va, te))

model = XGBClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8,
    colsample_bytree=0.8, scale_pos_weight=(tr.is_fraud == 0).sum() / tr.is_fraud.sum(),
    eval_metric="aucpr", n_jobs=-1, random_state=42,
)
model.fit(X_tr, tr.is_fraud)

# Threshold: highest recall while keeping false positive rate under 5% (on validation)
fpr, tpr, thr = roc_curve(va.is_fraud, model.predict_proba(X_va)[:, 1])
ok = fpr < 0.05
threshold = float(thr[ok][np.argmax(tpr[ok])])

p_te = model.predict_proba(X_te)[:, 1]
pred = (p_te >= threshold).astype(int)
neg = (te.is_fraud == 0)
print(f"PR-AUC (test): {average_precision_score(te.is_fraud, p_te):.3f}")
print(f"Threshold: {threshold:.3f}")
print(f"Recall (test): {recall_score(te.is_fraud, pred):.1%}")
print(f"False positive rate (test): {pred[neg].mean():.1%}")

joblib.dump(model, "model.joblib")
json.dump({"threshold": threshold}, open("meta.json", "w"))
print("Saved model.joblib and meta.json")
