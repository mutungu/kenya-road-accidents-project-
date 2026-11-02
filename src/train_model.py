"""Stage 6: train the four classifiers with the settings chosen in notebook 06 and save them."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from config import *


def build(name, params):
    if name == "Logistic Regression":
        return Pipeline([("prep", StandardScaler()), ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", **params))])
    if name == "Decision Tree":
        return Pipeline([("clf", DecisionTreeClassifier(class_weight="balanced", random_state=SEED, **params))])
    if name == "Random Forest":
        return Pipeline([("clf", RandomForestClassifier(n_estimators=150, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED, **params))])
    return Pipeline([("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED, **params))])


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    return float(th[np.argmax(f1)])


def train_all(ml: pd.DataFrame):
    tr, va = ml[ml.split == "train"], ml[ml.split == "validation"]
    saved, rows = {}, []
    for name, params in BEST_PARAMS.items():
        mdl = build(name, params).fit(tr[FEATURES], tr[TARGET])
        p = mdl.predict_proba(va[FEATURES])[:, 1]
        saved[name] = {"model": mdl, "threshold": best_threshold(va[TARGET], p), "features": FEATURES, "params": params, "strategy": "class_weight"}
        rows.append({"model": name, "val_PR_AUC": average_precision_score(va[TARGET], p), "threshold": saved[name]["threshold"]})
    table = pd.DataFrame(rows).sort_values("val_PR_AUC", ascending=False)
    return saved, table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train and save the four classifiers")
    ap.add_argument("--ml", default=str(ML_PATH)); ap.add_argument("--out", default=str(MODEL_DIR))
    a = ap.parse_args()
    saved, table = train_all(pd.read_csv(a.ml, parse_dates=["week_start", "target_week"]))
    print(table.round(4).to_string(index=False))
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    joblib.dump(saved, out / "all_models.pkl")
    best = table.iloc[0]["model"]
    joblib.dump({**saved[best], "name": best}, out / "accident_classifier.pkl")
    print("Saved models to", out, "| best on validation:", best)
