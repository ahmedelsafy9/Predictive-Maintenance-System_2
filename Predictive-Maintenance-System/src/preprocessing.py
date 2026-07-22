"""
preprocessing.py
-----------------
All data-cleaning, feature-engineering and pipeline-building logic lives
here so that the EXACT same transformations are applied during:
  1. Model training  (training.py)
  2. Live prediction  (prediction.py / app.py)

This is the single biggest source of "training/serving skew" bugs in real
ML systems, so we centralize it in one reusable pipeline object that gets
saved with joblib and loaded again at inference time.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

from src.utils import (
    NUMERIC_FEATURES, ENGINEERED_FEATURES, CATEGORICAL_FEATURES,
    TARGET_COL, ID_COLS, FAILURE_TYPE_COL, RAW_DATA_PATH
)


# ---------------------------------------------------------------------
# 1. LOAD + CLEAN
# ---------------------------------------------------------------------
def load_raw_data(path=RAW_DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Drop exact duplicate rows
    - Impute missing numeric values with the column median (robust to outliers)
    - Strip whitespace from string columns
    """
    df = df.copy()

    df = df.drop_duplicates()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()

    for col in NUMERIC_FEATURES:
        if col in df.columns and df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ---------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds 5 physically-motivated engineered features:

    Temperature difference [K]
        Process temp - Air temp. Low values combined with low rotational
        speed drive "Heat Dissipation Failure" in the real machine.

    Power [W]
        Torque * angular velocity (rad/s). Mechanical power delivered by
        the tool head. Too low or too high drives "Power Failure".

    Tool wear rate
        Tool wear normalised by torque; a proxy for how hard the worn
        tool is currently working.

    Strain index
        Tool wear * Torque. High values (with a type-dependent threshold
        in the real machine) drive "Overstrain Failure".

    Speed-Torque ratio
        Captures the inverse relationship between rotational speed and
        torque; unusual ratios often precede mechanical failure.
    """
    df = df.copy()

    df["Temperature difference [K]"] = (
        df["Process temperature [K]"] - df["Air temperature [K]"]
    )

    omega = df["Rotational speed [rpm]"] * (2 * np.pi / 60)
    df["Power [W]"] = df["Torque [Nm]"] * omega

    df["Tool wear rate"] = df["Tool wear [min]"] / (df["Torque [Nm]"] + 1)

    df["Strain index"] = df["Tool wear [min]"] * df["Torque [Nm]"]

    df["Speed-Torque ratio"] = df["Rotational speed [rpm]"] / (df["Torque [Nm]"] + 1)

    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature prep applied identically at train and inference time."""
    df = clean_data(df)
    df = engineer_features(df)
    return df


# ---------------------------------------------------------------------
# 3. SKLEARN TRANSFORM PIPELINE (scaling + one-hot encoding)
# ---------------------------------------------------------------------
def build_preprocessing_pipeline() -> ColumnTransformer:
    numeric_cols = NUMERIC_FEATURES + ENGINEERED_FEATURES
    categorical_cols = CATEGORICAL_FEATURES

    pipeline = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), categorical_cols),
        ],
        remainder="drop",
    )
    return pipeline


def get_feature_names(pipeline: ColumnTransformer) -> list:
    """Retrieve human-readable feature names after the ColumnTransformer runs."""
    return list(pipeline.get_feature_names_out())


# ---------------------------------------------------------------------
# 4. TRAIN/TEST SPLIT + SMOTE
# ---------------------------------------------------------------------
def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Stratified split on the binary Target column (preserves class ratio)."""
    feature_cols = NUMERIC_FEATURES + ENGINEERED_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


def apply_smote(X_train_transformed, y_train, random_state: int = 42):
    """
    Balances the training set only (never touch the test set — that would
    leak synthetic information into evaluation and inflate metrics).
    """
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train_transformed, y_train)
    return X_res, y_res


# ---------------------------------------------------------------------
# 5. FULL PREP FROM RAW CSV -> MODEL-READY ARRAYS (used by training.py)
# ---------------------------------------------------------------------
def full_preprocessing_run(path=RAW_DATA_PATH, test_size=0.2, random_state=42):
    df = load_raw_data(path)
    df = prepare_features(df)

    X_train, X_test, y_train, y_test = split_data(df, test_size, random_state)

    pipeline = build_preprocessing_pipeline()
    X_train_t = pipeline.fit_transform(X_train)
    X_test_t = pipeline.transform(X_test)

    feature_names = get_feature_names(pipeline)

    X_train_res, y_train_res = apply_smote(X_train_t, y_train, random_state)

    return {
        "df_clean": df,
        "pipeline": pipeline,
        "feature_names": feature_names,
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "X_train": X_train_res,
        "y_train": y_train_res,
        "X_test": X_test_t,
        "y_test": y_test,
    }


if __name__ == "__main__":
    result = full_preprocessing_run()
    print("Clean data shape:", result["df_clean"].shape)
    print("Train shape (after SMOTE):", result["X_train"].shape)
    print("Test shape:", result["X_test"].shape)
    print("Feature names:", result["feature_names"])
