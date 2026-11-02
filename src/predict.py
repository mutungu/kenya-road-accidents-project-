"""Rank grid cells by predicted risk for a chosen week using the saved best model."""
import argparse
import joblib
import pandas as pd
from config import *


def top_risk(ml: pd.DataFrame, week: str, n: int = 15) -> pd.DataFrame:
    model = joblib.load(MODEL_DIR / "accident_classifier.pkl")
    wk = ml[ml.target_week == pd.Timestamp(week)].copy()
    if wk.empty:
        raise SystemExit(f"No rows for target week {week}. Latest available: {ml.target_week.max().date()}")
    wk["risk_score"] = model["model"].predict_proba(wk[model["features"]])[:, 1]
    wk["lat"] = LAT_MIN + (wk["cell_y"] + 0.5) * GRID_SIZE
    wk["lon"] = LON_MIN + (wk["cell_x"] + 0.5) * GRID_SIZE
    wk["flagged_high"] = wk["risk_score"] >= model["threshold"]
    return wk.sort_values("risk_score", ascending=False).head(n)[["cell_id", "lat", "lon", "risk_score", "flagged_high"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Top-risk grid cells for a target week (a Monday, YYYY-MM-DD)")
    ap.add_argument("--week", required=True); ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    ml = pd.read_csv(ML_PATH, parse_dates=["week_start", "target_week"])
    print(top_risk(ml, a.week, a.top).round(4).to_string(index=False))
