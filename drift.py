"""Model drift check using Population Stability Index (PSI).
PSI < 0.1 stable | 0.1-0.25 moderate drift | > 0.25 major drift (retrain)."""
import numpy as np
from features import generate_data, NUMERIC


def psi(reference, current, bins=10):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(reference, edges)[0] / len(reference)
    c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def check_drift(reference_df, current_df):
    rows = []
    for col in NUMERIC:
        v = psi(reference_df[col].values, current_df[col].values)
        status = "STABLE" if v < 0.1 else "MODERATE" if v < 0.25 else "DRIFT - RETRAIN"
        rows.append((col, v, status))
    return rows


if __name__ == "__main__":
    reference = generate_data(seed=42)            # data the model was trained on
    today = generate_data(n=20_000, seed=7)       # pretend this is new live data
    today["device_risk"] = (today["device_risk"] * 1.8).clip(0, 1)  # simulate a shift
    print(f"{'Feature':<14}{'PSI':>8}  Status")
    for col, v, status in check_drift(reference, today):
        print(f"{col:<14}{v:>8.3f}  {status}")
