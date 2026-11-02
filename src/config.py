"""Shared settings. Change values here, not inside the other modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data/raw/kenya_road_crashes_dirty.csv"      # swap for the real World Bank file
CLEAN_PATH = ROOT / "data/processed/cleaned_accidents.csv"
ML_PATH = ROOT / "data/processed/ml_dataset.csv"
MODEL_DIR = ROOT / "models"

# Study area (Nairobi bounding box) and grid
LAT_MIN, LAT_MAX = -1.45, -1.10
LON_MIN, LON_MAX = 36.60, 37.10
GRID_SIZE = 0.005                       # degrees, about 550 m
DATA_START = "2012-08-01"
DATA_END = "2023-07-31 23:59:59"

# Cleaning rules
MAX_REPORTS = 50                        # a crash with more reports than this is treated as an error
NEAR_DUP_DEG = 0.0015                   # about 150 m

# Modelling
SEED = 42
MIN_TRAIN_CRASHES = 5                   # cells with fewer training crashes get no prediction
TARGET = "high_crash_next_week"
FEATURES = ["cell_x", "cell_y", "week_of_year", "month", "crashes", "lag1", "lag2",
            "roll4", "roll12", "roll4_pedestrian", "roll4_matatu", "roll4_motorcycle"]   # chosen by ablation in notebook 06
BEST_PARAMS = {                         # chosen on the validation period in notebook 06
    "Logistic Regression": {"C": 0.01},
    "Decision Tree": {"max_depth": 6, "min_samples_leaf": 10},
    "Random Forest": {"max_depth": 6, "min_samples_leaf": 5},
    "Gradient Boosting": {"learning_rate": 0.05, "max_depth": 3, "max_iter": 150},
}
