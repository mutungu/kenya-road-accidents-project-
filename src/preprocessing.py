"""Stage 2: data cleaning. Mirrors notebooks/01_to_04_data_pipeline.ipynb (Part 2)."""
import argparse
import numpy as np
import pandas as pd
from config import *

WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
DATE_FORMATS = ["%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M", "%m-%d-%Y %I:%M %p", "%d %b %Y %H:%M", "%Y/%m/%d"]
BOOL_MAP = {"true": True, "yes": True, "y": True, "1": True, "false": False, "no": False, "n": False, "0": False}


def clean_crashes(raw: pd.DataFrame):
    """Return (clean_df, log_df). Every step records how many rows it touched."""
    df, log = raw.copy(), []
    rec = lambda step, n, action: log.append({"step": step, "rows_affected": int(n), "action": action})

    df.columns = df.columns.str.strip().str.lower()
    before = df["crash_id"].copy()
    df["crash_id"] = df["crash_id"].str.strip().str.upper()
    rec("crash_id formatting", (before != df["crash_id"]).sum(), "stripped whitespace and upper-cased")

    for col in ["latitude", "longitude"]:
        s = df[col].astype("string").str.strip().str.replace(",", ".", regex=False)
        rec(f"{col} text cleanup", ((s != df[col]) & df[col].notna()).sum(), "stripped spaces, comma decimal -> dot")
        df[col] = pd.to_numeric(s, errors="coerce")

    swapped = df["latitude"].between(LON_MIN, LON_MAX) & df["longitude"].between(LAT_MIN, LAT_MAX)
    df.loc[swapped, ["latitude", "longitude"]] = df.loc[swapped, ["longitude", "latitude"]].to_numpy()
    rec("swapped lat/lon", swapped.sum(), "swapped back")

    inside = df["latitude"].between(LAT_MIN, LAT_MAX) & df["longitude"].between(LON_MIN, LON_MAX)
    bad = df["latitude"].notna() & df["longitude"].notna() & ~inside
    df.loc[~inside, ["latitude", "longitude"]] = np.nan
    rec("coordinates outside study area", bad.sum(), "set to missing")

    text = df["crash_datetime"].astype("string").str.strip()
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    for f in DATE_FORMATS:
        todo = parsed.isna() & text.notna()
        parsed[todo] = pd.to_datetime(text[todo], format=f, errors="coerce")
    rec("unparseable / impossible dates", (text.notna() & parsed.isna()).sum(), "set to missing")
    out_of_range = parsed.notna() & ~parsed.between(pd.Timestamp(DATA_START), pd.Timestamp(DATA_END))
    rec("dates outside study period", out_of_range.sum(), "set to missing")
    parsed[out_of_range] = pd.NaT
    df["crash_datetime"] = parsed
    mismatch = df["crash_datetime"].notna() & (df["crash_date"] != df["crash_datetime"].dt.strftime("%Y-%m-%d"))
    rec("crash_date mismatch", mismatch.sum(), "re-derived from crash_datetime")
    df["crash_date"] = df["crash_datetime"].dt.normalize()

    s = df["n_crash_reports"].astype("string").str.strip().str.lower().replace(WORDS)
    n = pd.to_numeric(s, errors="coerce")
    bad_n = (n < 1) | (n > MAX_REPORTS)
    rec("n_crash_reports invalid", bad_n.sum(), "negative / extreme values set to missing")
    n[bad_n] = np.nan
    df["n_reports_imputed"] = n.isna()
    rec("n_crash_reports missing", n.isna().sum(), "filled with the median; flag column added")
    df["n_crash_reports"] = n.fillna(n.median()).astype(int)

    for col in [c for c in df.columns if c.startswith("contains_")]:
        mapped = df[col].astype("string").str.strip().str.lower().map(BOOL_MAP)
        rec(col, mapped.isna().sum(), "missing flag assumed False")
        df[col] = mapped.fillna(False).astype(bool)

    unusable = df[["latitude", "longitude", "crash_datetime"]].isna().any(axis=1)
    rec("missing coordinates or time", unusable.sum(), "rows dropped")
    df = df[~unusable].copy()
    exact = df.duplicated()
    rec("exact duplicates", exact.sum(), "dropped")
    df = df[~exact].copy()

    df = df.sort_values(["crash_datetime", "latitude"]).reset_index(drop=True)
    keep = np.ones(len(df), dtype=bool)
    for _, g in df.groupby("crash_datetime"):
        if len(g) < 2:
            continue
        kept = []
        for i in g.index:
            if any(abs(df.at[i, "latitude"] - df.at[j, "latitude"]) < NEAR_DUP_DEG and
                   abs(df.at[i, "longitude"] - df.at[j, "longitude"]) < NEAR_DUP_DEG for j in kept):
                keep[i] = False
            else:
                kept.append(i)
    rec("near duplicates", (~keep).sum(), "dropped (same minute, within ~150 m)")
    df = df[keep].copy()
    dup_id = df["crash_id"].duplicated()
    rec("duplicate crash_id", dup_id.sum(), "dropped")
    df = df[~dup_id].sort_values("crash_datetime").reset_index(drop=True)
    return df, pd.DataFrame(log)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Clean the raw crash file")
    ap.add_argument("--raw", default=str(RAW_PATH)); ap.add_argument("--out", default=str(CLEAN_PATH))
    a = ap.parse_args()
    clean, log = clean_crashes(pd.read_csv(a.raw, dtype=str))
    clean.to_csv(a.out, index=False)
    print(log.to_string(index=False)); print(f"\nSaved {len(clean)} clean rows to {a.out}")
