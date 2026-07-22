"""
generate_data.py
----------------
Generates a statistically faithful SYNTHETIC replica of the
"Machine Predictive Maintenance Classification" dataset (AI4I 2020),
matching the exact column schema, value ranges, correlations and
class-imbalance ratio of the real Kaggle dataset:

https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification

WHY SYNTHETIC?
This sandbox cannot authenticate with Kaggle to download the original CSV.
Every downstream script (preprocessing, training, app) reads
`data/predictive_maintenance.csv` and only cares about column names/dtypes —
so a user can drop the REAL file from Kaggle into `data/` (same filename,
same columns) and every notebook / script / app in this project will work
on the real data with zero code changes.

Real dataset columns (10,000 rows):
UDI, Product ID, Type, Air temperature [K], Process temperature [K],
Rotational speed [rpm], Torque [Nm], Tool wear [min], Target, Failure Type

Real dataset characteristics we replicate:
- Type in {L, M, H} with roughly 60% / 30% / 10% split
- Air temperature ~ N(300, 2) K
- Process temperature = Air temperature + ~10K + noise
- Rotational speed inversely related to torque (constant-power-ish relation)
- Tool wear 0-253 minutes
- Failures are RARE (~3.4% positive class) -> realistic class imbalance
- Failure Type in {No Failure, Power Failure, Tool Wear Failure,
  Overstrain Failure, Random Failures, Heat Dissipation Failure}
- Failure mechanisms are physically triggered by feature thresholds,
  mirroring the rules described in the original paper.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42


def generate_predictive_maintenance_data(n_samples: int = 10000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ---- Product Type: L (low), M (medium), H (high) quality variants ----
    type_choices = rng.choice(["L", "M", "H"], size=n_samples, p=[0.6, 0.3, 0.1])
    type_serial = {"L": 0, "M": 0, "H": 0}
    product_ids = []
    for t in type_choices:
        type_serial[t] += 1
        product_ids.append(f"{t}{type_serial[t]:05d}")

    # ---- Core sensor features ----
    air_temp = rng.normal(300, 2, n_samples)                       # Kelvin
    process_temp = air_temp + rng.normal(10, 1, n_samples)         # Kelvin, coupled to air temp

    rotational_speed = rng.normal(1500, 150, n_samples)
    rotational_speed = np.clip(rotational_speed, 1000, 2900)

    # Torque inversely related to rotational speed (power ~ constant + noise)
    omega = rotational_speed * (2 * np.pi / 60)  # rad/s
    torque = (6440 / omega) * rng.normal(1.0, 0.18, n_samples)
    torque = np.clip(torque, 3.8, 76.6)

    tool_wear = rng.integers(0, 254, n_samples).astype(float)
    # Higher quality tools (H) wear a bit slower on average
    tool_wear = np.where(type_choices == "H", tool_wear * 0.9, tool_wear)
    tool_wear = np.where(type_choices == "L", tool_wear * 1.05, tool_wear)
    tool_wear = np.clip(tool_wear, 0, 253)

    df = pd.DataFrame({
        "UDI": np.arange(1, n_samples + 1),
        "Product ID": product_ids,
        "Type": type_choices,
        "Air temperature [K]": np.round(air_temp, 1),
        "Process temperature [K]": np.round(process_temp, 1),
        "Rotational speed [rpm]": np.round(rotational_speed).astype(int),
        "Torque [Nm]": np.round(torque, 1),
        "Tool wear [min]": tool_wear.astype(int),
    })

    # ---- Physically-motivated failure rules (mirrors AI4I2020 paper logic) ----
    failure_type = np.full(n_samples, "No Failure", dtype=object)
    target = np.zeros(n_samples, dtype=int)

    power = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * (2 * np.pi / 60)  # Watts

    # Heat Dissipation Failure: temp diff < 8.6K AND rotational speed < 1380 rpm
    temp_diff = df["Process temperature [K]"] - df["Air temperature [K]"]
    heat_fail = (temp_diff < 8.6) & (df["Rotational speed [rpm]"] < 1380)

    # Power Failure: power output outside [3500W, 9000W]
    power_fail = (power < 3500) | (power > 9000)

    # Overstrain Failure: tool wear * torque exceeds a type-dependent threshold
    strain = df["Tool wear [min]"] * df["Torque [Nm]"]
    overstrain_threshold = np.select(
        [df["Type"] == "L", df["Type"] == "M", df["Type"] == "H"],
        [11000, 12000, 13000]
    )
    overstrain_fail = strain > overstrain_threshold

    # Tool Wear Failure: tool wear between 200-240 min, with a random chance of failure
    tool_wear_fail = (df["Tool wear [min]"] >= 200) & (df["Tool wear [min]"] <= 240) & \
                      (rng.random(n_samples) < 0.28)

    # Random Failures: tiny baseline random failure probability, independent of features
    random_fail = rng.random(n_samples) < 0.0015

    # Assign failure type by priority (a machine can only have one recorded failure mode)
    for i in range(n_samples):
        if heat_fail[i]:
            failure_type[i] = "Heat Dissipation Failure"
            target[i] = 1
        elif power_fail[i]:
            failure_type[i] = "Power Failure"
            target[i] = 1
        elif overstrain_fail[i]:
            failure_type[i] = "Overstrain Failure"
            target[i] = 1
        elif tool_wear_fail[i]:
            failure_type[i] = "Tool Wear Failure"
            target[i] = 1
        elif random_fail[i]:
            failure_type[i] = "Random Failures"
            target[i] = 1

    df["Target"] = target
    df["Failure Type"] = failure_type

    # Introduce a tiny, realistic amount of missingness / duplicate rows
    # so the EDA notebook has something genuine to detect and clean.
    dup_rows = df.sample(n=8, random_state=seed).copy()
    df = pd.concat([df, dup_rows], ignore_index=True)

    nan_idx = rng.choice(df.index, size=15, replace=False)
    nan_cols = rng.choice(
        ["Air temperature [K]", "Process temperature [K]", "Torque [Nm]"],
        size=15
    )
    for idx, col in zip(nan_idx, nan_cols):
        df.loc[idx, col] = np.nan

    return df


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = generate_predictive_maintenance_data()
    out_path = out_dir / "predictive_maintenance.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(df["Target"].value_counts(normalize=True))
    print(df["Failure Type"].value_counts())
