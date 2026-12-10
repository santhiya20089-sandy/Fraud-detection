# 🛡️ Real-Time Banking Fraud Detection

XGBoost fraud detector with SHAP explanations, a FastAPI scoring service and a Streamlit dashboard.

## Features
- Synthetic transaction data (amount, time, type, merchant, country, device & IP risk), ~4% fraud
- Time-based train/validation/test split (no leakage)
- Class imbalance handled with `scale_pos_weight`
- Threshold chosen for max recall at false positive rate < 5%
- SHAP top-3 reasons returned for flagged transactions only (keeps latency low)

## Files
| File | Purpose |
|---|---|
| `features.py` | Data generator and feature engineering |
| `train.py` | Trains model, picks threshold, saves `model.joblib` + `meta.json` |
| `scoring.py` | Loads model, scores and explains a transaction |
| `app.py` | FastAPI service (`POST /score`, `GET /health`) |
| `dashboard.py` | Streamlit dashboard |
| `Dockerfile` | Container for the API |

## Run
```bash
pip install -r requirements.txt
python train.py
uvicorn app:app --reload        # API docs at /docs
streamlit run dashboard.py      # dashboard
```

## Example request
```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" -d '{"amount":4000,"hour":3,"tx_type":"transfer","merchant":"gambling","country":"NG","device_risk":0.9,"ip_risk":0.85}'
```

## Docker
```bash
docker build -t fraud-api . && docker run -p 8000:8000 fraud-api
```

## Roadmap
Isolation Forest / autoencoders, Evidently drift monitoring, Prometheus + Grafana, AWS Lambda deployment, River online learning.
