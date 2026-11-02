"""
Generate a PRACTICE dataset that mimics the schema of the World Bank
"Kenya Road Traffic Crashes 2012-2023" (Ma3Route) data, with deliberate
errors injected so you can practise data cleaning.

IMPORTANT: this is synthetic data for learning the cleaning/ML workflow.
Use the real World Bank dataset for your actual findings.
Run from the project root:  python src/generate_practice_data.py
Outputs: data/raw/kenya_road_crashes_dirty.csv, data/raw/injected_errors_log.csv
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 6000

# --- 1. Clean synthetic base -------------------------------------------------
# Hotspot centres around Nairobi (lat, lon, weight)
hotspots = [
    (-1.2921, 36.8219, 0.22),  # CBD
    (-1.2185, 36.8860, 0.15),  # Thika Rd / Roysambu
    (-1.3190, 36.8280, 0.14),  # Mombasa Rd / Industrial Area
    (-1.2630, 36.8030, 0.12),  # Waiyaki Way / Westlands
    (-1.3010, 36.7600, 0.10),  # Ngong Rd / Karen
    (-1.2800, 36.9000, 0.10),  # Outer Ring Rd / Embakasi
    (None, None, 0.17),        # scattered background
]
w = np.array([h[2] for h in hotspots]); w = w / w.sum()
choice = rng.choice(len(hotspots), size=N, p=w)
lat = np.empty(N); lon = np.empty(N)
for i, c in enumerate(choice):
    if hotspots[c][0] is None:
        lat[i] = rng.uniform(-1.40, -1.15); lon[i] = rng.uniform(36.65, 37.05)
    else:
        lat[i] = rng.normal(hotspots[c][0], 0.012)
        lon[i] = rng.normal(hotspots[c][1], 0.012)

# Dates 2012-08 to 2023-07, more reports in later years; rush-hour peaks
start, end = pd.Timestamp("2012-08-01"), pd.Timestamp("2023-07-31")
days = (end - start).days
day_offset = (rng.beta(2.2, 1.2, N) * days).astype(int)
hours = rng.choice(24, size=N, p=np.array(
    [1,1,1,1,1.5,3,5,8,7,5,4,4,4.5,4,4,4.5,6,8,9,6,4,3,2,1.5], float) /
    np.array([1,1,1,1,1.5,3,5,8,7,5,4,4,4.5,4,4,4.5,6,8,9,6,4,3,2,1.5]).sum())
minutes = rng.integers(0, 60, N)
dt = start + pd.to_timedelta(day_offset, unit="D") \
     + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(minutes, unit="m")

df = pd.DataFrame({
    "crash_id": [f"CR{100000 + i}" for i in range(N)],
    "crash_datetime": dt,
    "latitude": lat.round(6),
    "longitude": lon.round(6),
    "n_crash_reports": rng.choice([1, 2, 3, 4, 5, 6], size=N,
                                  p=[.55, .23, .11, .06, .03, .02]),
    "contains_fatality_words": rng.random(N) < 0.07,
    "contains_pedestrian_words": rng.random(N) < 0.12,
    "contains_matatu_words": rng.random(N) < 0.18,
    "contains_motorcycle_words": rng.random(N) < 0.10,
})
df["crash_date"] = df["crash_datetime"].dt.strftime("%Y-%m-%d")
df["crash_datetime"] = df["crash_datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
df = df[["crash_id", "crash_datetime", "crash_date", "latitude", "longitude",
         "n_crash_reports", "contains_fatality_words",
         "contains_pedestrian_words", "contains_matatu_words",
         "contains_motorcycle_words"]]
for c in ["latitude", "longitude"]:
    df[c] = df[c].astype(object)
bool_cols = [c for c in df.columns if c.startswith("contains_")]
for c in bool_cols:
    df[c] = df[c].astype(object)

log = []
def mark(idx, kind, col):
    for i in idx:
        log.append({"row_index": int(i), "error_type": kind, "column": col})

def pick(frac):
    return rng.choice(df.index, size=int(N * frac), replace=False)

# --- 2. Inject errors --------------------------------------------------------
# a) Missing coordinates
idx = pick(0.03); df.loc[idx, "latitude"] = np.nan; mark(idx, "missing_value", "latitude")
idx = pick(0.03); df.loc[idx, "longitude"] = np.nan; mark(idx, "missing_value", "longitude")

# b) Missing datetime
idx = pick(0.02); df.loc[idx, "crash_datetime"] = np.nan; mark(idx, "missing_value", "crash_datetime")

# c) Swapped latitude/longitude
idx = pick(0.01)
for i in idx:
    df.at[i, "latitude"], df.at[i, "longitude"] = df.at[i, "longitude"], df.at[i, "latitude"]
mark(idx, "swapped_lat_lon", "latitude/longitude")

# d) Null Island (0,0) and out-of-Kenya coordinates
idx = pick(0.01); df.loc[idx, ["latitude", "longitude"]] = 0.0; mark(idx, "zero_coordinates", "latitude/longitude")
idx = pick(0.01)
df.loc[idx, "latitude"] = rng.uniform(40, 60, len(idx)).round(6)
mark(idx, "impossible_latitude", "latitude")
idx = pick(0.01)
df.loc[idx, "longitude"] = rng.uniform(-10, 10, len(idx)).round(6)
mark(idx, "outside_kenya_longitude", "longitude")

# e) Coordinates stored as text with whitespace / comma decimal
idx = pick(0.015)
df.loc[idx, "latitude"] = df.loc[idx, "latitude"].map(
    lambda v: f" {v} " if pd.notna(v) else v)
mark(idx, "text_with_whitespace", "latitude")
idx = pick(0.01)
df.loc[idx, "longitude"] = df.loc[idx, "longitude"].map(
    lambda v: str(v).replace(".", ",") if pd.notna(v) else v)
mark(idx, "comma_decimal_text", "longitude")

# f) Inconsistent datetime formats
idx = pick(0.05)
def alt_fmt(s):
    if pd.isna(s): return s
    t = pd.Timestamp(s)
    return rng.choice([t.strftime("%d/%m/%Y %H:%M"), t.strftime("%m-%d-%Y %I:%M %p"),
                       t.strftime("%d %b %Y %H:%M"), t.strftime("%Y/%m/%d")])
df.loc[idx, "crash_datetime"] = df.loc[idx, "crash_datetime"].map(alt_fmt)
mark(idx, "inconsistent_date_format", "crash_datetime")

# g) Future dates and impossible dates
idx = pick(0.005); df.loc[idx, "crash_datetime"] = "2031-05-14 08:30:00"; mark(idx, "future_date", "crash_datetime")
idx = pick(0.004); df.loc[idx, "crash_datetime"] = "2019-02-30 10:15:00"; mark(idx, "impossible_date", "crash_datetime")

# h) crash_date disagreeing with crash_datetime
idx = pick(0.02)
df.loc[idx, "crash_date"] = "2015-01-01"; mark(idx, "date_mismatch", "crash_date")

# i) n_crash_reports negative / extreme / text
idx = pick(0.01); df.loc[idx, "n_crash_reports"] = -1; mark(idx, "negative_count", "n_crash_reports")
idx = pick(0.005); df.loc[idx, "n_crash_reports"] = rng.choice([250, 999, 1500], len(idx)); mark(idx, "extreme_outlier", "n_crash_reports")
df["n_crash_reports"] = df["n_crash_reports"].astype(object)
idx = pick(0.008); df.loc[idx, "n_crash_reports"] = "two"; mark(idx, "text_in_numeric", "n_crash_reports")
idx = pick(0.01); df.loc[idx, "n_crash_reports"] = np.nan; mark(idx, "missing_value", "n_crash_reports")

# j) Mixed boolean encodings and missing flags
variants = [("True", "False"), ("Yes", "No"), ("1", "0"), ("TRUE", "FALSE"), ("y", "n")]
for c in bool_cols:
    idx = pick(0.25)
    for i in idx:
        t, f = variants[rng.integers(len(variants))]
        df.at[i, c] = t if df.at[i, c] in (True, "True") else f
    mark(idx, "mixed_boolean_encoding", c)
    idx = pick(0.015); df.loc[idx, c] = np.nan; mark(idx, "missing_value", c)

# k) crash_id whitespace/case issues
idx = pick(0.01); df.loc[idx, "crash_id"] = df.loc[idx, "crash_id"].map(lambda s: f" {s.lower()} ")
mark(idx, "id_whitespace_case", "crash_id")

# l) Exact and near duplicates (repeat reports of same crash)
dup_exact = df.sample(n=int(N * 0.03), random_state=1)
dup_near = df.sample(n=int(N * 0.02), random_state=2).copy()
dup_near["crash_id"] = [f"CR{900000 + i}" for i in range(len(dup_near))]
dup_near["latitude"] = pd.to_numeric(dup_near["latitude"], errors="coerce") + rng.normal(0, 0.0003, len(dup_near))
for i in dup_exact.index: log.append({"row_index": int(i), "error_type": "exact_duplicate_source", "column": "all"})
for i in dup_near.index: log.append({"row_index": int(i), "error_type": "near_duplicate_source", "column": "lat/time"})
df = pd.concat([df, dup_exact, dup_near], ignore_index=True)

# shuffle so errors are not grouped
df = df.sample(frac=1, random_state=7)
df.to_csv("data/raw/kenya_road_crashes_dirty.csv", index=False)
pd.DataFrame(log).to_csv("data/raw/injected_errors_log.csv", index=False)
print(f"Rows: {len(df)} | injected error records: {len(log)}")
print(pd.DataFrame(log)["error_type"].value_counts().to_string())
