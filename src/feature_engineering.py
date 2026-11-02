"""Stage 4: grid cells, weekly counts, lag features, label and chronological split.
Mirrors notebooks/01_to_04_data_pipeline.ipynb (Part 4)."""
import argparse
import numpy as np
import pandas as pd
from config import *


def build_ml_dataset(df: pd.DataFrame):
    """Return (ml_df, threshold). The label threshold and active cells use TRAINING weeks only."""
    df = df.copy()
    df["cell_x"] = np.floor((df["longitude"] - LON_MIN) / GRID_SIZE).astype(int)
    df["cell_y"] = np.floor((df["latitude"] - LAT_MIN) / GRID_SIZE).astype(int)
    df["cell_id"] = df["cell_x"].astype(str) + "_" + df["cell_y"].astype(str)
    df["week_start"] = df["crash_datetime"].dt.to_period("W").dt.start_time

    weeks = pd.date_range(df["week_start"].min(), df["week_start"].max(), freq="W-MON")
    train_end, val_end = weeks[int(len(weeks) * 0.70)], weeks[int(len(weeks) * 0.85)]

    train_counts = df[df["week_start"] < train_end].groupby("cell_id").size()
    active = train_counts[train_counts >= MIN_TRAIN_CRASHES].index
    weekly = (df[df["cell_id"].isin(active)].groupby(["cell_id", "week_start"])
              .agg(crashes=("crash_id", "size"), fatal_reports=("contains_fatality_words", "sum"),
                   pedestrian_reports=("contains_pedestrian_words", "sum"), matatu_reports=("contains_matatu_words", "sum"),
                   motorcycle_reports=("contains_motorcycle_words", "sum")).reset_index())
    idx = pd.MultiIndex.from_product([active, weeks], names=["cell_id", "week_start"])
    panel = (weekly.set_index(["cell_id", "week_start"]).reindex(idx, fill_value=0).reset_index()
             .sort_values(["cell_id", "week_start"]).reset_index(drop=True))
    panel[["cell_x", "cell_y"]] = panel["cell_id"].str.split("_", expand=True).astype(int)

    g = panel.groupby("cell_id")["crashes"]
    panel["lag1"], panel["lag2"] = g.shift(1).fillna(0), g.shift(2).fillna(0)
    panel["roll4"] = g.transform(lambda s: s.rolling(4, min_periods=1).sum())
    panel["roll12"] = g.transform(lambda s: s.rolling(12, min_periods=1).sum())
    panel["cum_crashes"] = g.cumsum()
    for src, dst in [("pedestrian_reports", "roll4_pedestrian"), ("matatu_reports", "roll4_matatu"), ("motorcycle_reports", "roll4_motorcycle")]:
        panel[dst] = panel.groupby("cell_id")[src].transform(lambda s: s.rolling(4, min_periods=1).sum())

    panel["target_week"] = panel["week_start"] + pd.Timedelta(days=7)
    panel["next_week_crashes"] = g.shift(-1)
    panel["week_of_year"] = panel["target_week"].dt.isocalendar().week.astype(int)
    panel["month"], panel["year"] = panel["target_week"].dt.month, panel["target_week"].dt.year
    panel = panel.dropna(subset=["next_week_crashes"]).copy()
    panel["split"] = np.where(panel["target_week"] <= train_end, "train", np.where(panel["target_week"] <= val_end, "validation", "test"))

    nonzero = panel.loc[(panel["split"] == "train") & (panel["next_week_crashes"] > 0), "next_week_crashes"]
    threshold = max(1, int(np.ceil(nonzero.quantile(0.75))))
    panel[TARGET] = (panel["next_week_crashes"] >= threshold).astype(int)

    cols = ["cell_x", "cell_y", "week_of_year", "month", "year", "crashes", "lag1", "lag2", "roll4", "roll12", "cum_crashes",
            "roll4_pedestrian", "roll4_matatu", "roll4_motorcycle"]
    return panel[["cell_id", "week_start", "target_week", "split"] + cols + ["next_week_crashes", TARGET]], threshold


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the machine-learning table")
    ap.add_argument("--clean", default=str(CLEAN_PATH)); ap.add_argument("--out", default=str(ML_PATH))
    a = ap.parse_args()
    ml, thr = build_ml_dataset(pd.read_csv(a.clean, parse_dates=["crash_datetime", "crash_date"]))
    ml.to_csv(a.out, index=False)
    print(f"Saved {len(ml)} rows to {a.out} | label threshold = {thr} crashes per cell-week")
    print(ml.groupby("split")[TARGET].agg(["mean", "count"]).round(4))
