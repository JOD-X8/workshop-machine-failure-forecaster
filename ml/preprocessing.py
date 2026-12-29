"""Causal preprocessing and missing-sensor handling (ML-10)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config

DEFAULT_SENSOR_FALLBACKS = {
    "temperature": 54.0,
    "vibration": 2.2,
    "load": 65.0,
}


def preprocess_sensor_data(
    raw_df: pd.DataFrame,
    save_path: Path | None = config.PROCESSED_DATASET_PATH,
) -> pd.DataFrame:
    """Clean raw sensor data without future leakage.

    - Parses timestamps and sorts chronologically per machine.
    - Records explicit binary missing-sensor indicator flags before imputation.
    - Imputes missing sensor values causally using forward-fill within each
      machine's maintenance cycle (never backward-fill from future readings).
    - Falls back to safe baseline constants only if the start of a cycle has
      missing values.
    """
    df = raw_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

    # Ensure numeric types
    for col in ["operating_hours", "temperature", "vibration", "load"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["maintenance_event", "fault_event", "censoring_flag"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        else:
            df[col] = 0

    if "operating_state" not in df.columns:
        df["operating_state"] = np.where(df["fault_event"] == 1, "faulted", "running")

    # Explicit missingness indicators (created BEFORE imputation)
    df["temp_missing_flag"] = df["temperature"].isna().astype(int)
    df["vib_missing_flag"] = df["vibration"].isna().astype(int)
    df["load_missing_flag"] = df["load"].isna().astype(int)

    # Track maintenance cycle boundary so forward-fill never crosses a reset
    df["cycle_id"] = df.groupby("machine_id")["maintenance_event"].cumsum()

    # Causal forward-fill within each (machine_id, cycle_id)
    for col, fallback in DEFAULT_SENSOR_FALLBACKS.items():
        df[col] = df.groupby(["machine_id", "cycle_id"])[col].ffill()
        df[col] = df[col].fillna(fallback)

    # Forward-fill operating_hours if any gap exists
    df["operating_hours"] = df.groupby("machine_id")["operating_hours"].ffill().fillna(0.0)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df
