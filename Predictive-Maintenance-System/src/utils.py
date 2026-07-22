"""
utils.py
--------
Shared constants, paths and small helper functions used by every other
module in the project (preprocessing, training, prediction, app).

Keeping these in one place means:
  - Every script/notebook agrees on column names and file locations.
  - Changing a path or a feature name only needs to happen once.
"""

from pathlib import Path
import time
import json
import joblib

# ---------------------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
ASSETS_DIR = ROOT_DIR / "assets"

for _d in (DATA_DIR, MODELS_DIR, REPORTS_DIR, ASSETS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RAW_DATA_PATH = DATA_DIR / "predictive_maintenance.csv"
HISTORY_PATH = REPORTS_DIR / "prediction_history.csv"

# ---------------------------------------------------------------------
# COLUMN NAMES (must match the Kaggle "Machine Predictive Maintenance
# Classification" / AI4I 2020 dataset schema exactly)
# ---------------------------------------------------------------------
TARGET_COL = "Target"
FAILURE_TYPE_COL = "Failure Type"
TYPE_COL = "Type"
ID_COLS = ["UDI", "Product ID"]

NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

CATEGORICAL_FEATURES = [TYPE_COL]

# Engineered features created in preprocessing.py — documented here so
# every downstream module (training / prediction / app) uses the same names.
ENGINEERED_FEATURES = [
    "Temperature difference [K]",   # Process temp - Air temp
    "Power [W]",                    # Torque * angular velocity
    "Tool wear rate",               # Tool wear / (Torque + 1)
    "Strain index",                 # Tool wear * Torque
    "Speed-Torque ratio",           # Rotational speed / (Torque + 1)
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + ENGINEERED_FEATURES + [TYPE_COL]

FAILURE_TYPES = [
    "No Failure",
    "Heat Dissipation Failure",
    "Power Failure",
    "Overstrain Failure",
    "Tool Wear Failure",
    "Random Failures",
]

RISK_LEVELS = ["Low", "Medium", "High", "Critical"]


def risk_level_from_probability(prob: float) -> str:
    """Map a failure probability (0-1) to a human-readable risk bucket."""
    if prob < 0.25:
        return "Low"
    elif prob < 0.5:
        return "Medium"
    elif prob < 0.75:
        return "High"
    else:
        return "Critical"


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


class Timer:
    """Small context manager used to time training / prediction calls."""
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start


def save_model(model, name: str, directory: Path = MODELS_DIR):
    path = directory / f"{name}.joblib"
    joblib.dump(model, path)
    return path


def load_model(name: str, directory: Path = MODELS_DIR):
    path = directory / f"{name}.joblib"
    return joblib.load(path)
