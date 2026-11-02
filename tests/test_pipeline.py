"""Checks that src/ reproduces what the notebooks produced, and that cleaning really removes the injected errors."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import *            # noqa: E402
from preprocessing import clean_crashes   # noqa: E402
from feature_engineering import build_ml_dataset   # noqa: E402


@pytest.fixture(scope="module")
def cleaned():
    return clean_crashes(pd.read_csv(RAW_PATH, dtype=str))


def test_cleaning_matches_notebook(cleaned):
    clean, _ = cleaned
    nb = pd.read_csv(CLEAN_PATH, parse_dates=["crash_datetime", "crash_date"])
    assert len(clean) == len(nb)
    assert (clean["crash_id"].to_numpy() == nb["crash_id"].to_numpy()).all()
    assert np.allclose(clean["latitude"], nb["latitude"]) and np.allclose(clean["longitude"], nb["longitude"])


def test_cleaned_data_is_valid(cleaned):
    clean, _ = cleaned
    assert clean[["crash_id", "crash_datetime", "latitude", "longitude", "n_crash_reports"]].notna().all().all()
    assert clean["latitude"].between(LAT_MIN, LAT_MAX).all() and clean["longitude"].between(LON_MIN, LON_MAX).all()
    assert clean["crash_datetime"].between(pd.Timestamp(DATA_START), pd.Timestamp(DATA_END)).all()
    assert clean["crash_id"].is_unique
    assert clean["n_crash_reports"].between(1, MAX_REPORTS).all()
    assert all(clean[c].dtype == bool for c in clean.columns if c.startswith("contains_"))


def test_features_match_notebook_and_have_no_leakage(cleaned):
    ml, thr = build_ml_dataset(cleaned[0])
    nb = pd.read_csv(ML_PATH, parse_dates=["week_start", "target_week"])
    assert len(ml) == len(nb) and ml[TARGET].sum() == nb[TARGET].sum()
    assert TARGET not in FEATURES and "next_week_crashes" not in FEATURES
    # chronological split: every training target week precedes every validation week, which precedes every test week
    mx = ml.groupby("split")["target_week"].agg(["min", "max"])
    assert mx.loc["train", "max"] < mx.loc["validation", "min"] <= mx.loc["validation", "max"] < mx.loc["test", "min"]
    # lag features only look backwards: lag1 of week t equals crashes of week t-1 in the same cell
    one = ml[ml.cell_id == ml.cell_id.iloc[0]].sort_values("week_start")
    assert (one["lag1"].iloc[1:].to_numpy() == one["crashes"].iloc[:-1].to_numpy()).all()


def test_training_reproduces_notebook_scores():
    from sklearn.metrics import average_precision_score
    from train_model import train_all
    ml = pd.read_csv(ML_PATH, parse_dates=["week_start", "target_week"])
    _, table = train_all(ml)
    nb = pd.read_csv(ROOT / "outputs/model_comparison_validation.csv").set_index("model")["PR_AUC"]
    for _, r in table.iterrows():
        assert abs(r["val_PR_AUC"] - nb[r["model"]]) < 1e-6, r["model"]
