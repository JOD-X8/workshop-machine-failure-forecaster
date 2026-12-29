"""Leakage-free feature engineering and 24h operating-hour target construction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import config


def build_features_and_targets(
    processed_df: pd.DataFrame,
    horizon_hours: float = config.PREDICTION_HORIZON_HOURS,
    save_path: Path | None = config.FEATURES_DATASET_PATH,
) -> pd.DataFrame:
    """Engineer strictly causal features and binary 24-operating-hour fault targets.

    Key guarantees:
    1. Rolling statistics are computed within (machine_id, cycle_id) so a
       maintenance reset cleanly restarts the sensor window and never blends
       pre-maintenance degradation with post-maintenance readings.
    2. No future sensor readings or post-fault measurements are used as features.
    3. Already-faulted rows and right-censored rows with unobserved horizon are
       flagged out of `is_at_risk_population`.
    """
    df = processed_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

    if "cycle_id" not in df.columns:
        df["cycle_id"] = df.groupby("machine_id")["maintenance_event"].cumsum()

    # Hours since last maintenance reset (strictly causal)
    cycle_start_op = df.groupby(["machine_id", "cycle_id"])["operating_hours"].transform("first")
    df["hours_since_maintenance"] = (df["operating_hours"] - cycle_start_op).clip(lower=0.0)

    # Machine usage age in operating hours
    df["machine_usage_age"] = df["operating_hours"].astype(float)

    # Flag indicating recent maintenance reset (within 6 operating hours)
    df["recent_maintenance_flag"] = (
        (df["maintenance_event"] == 1) | (df["hours_since_maintenance"] <= 6.0)
    ).astype(int)

    # Rolling sensor features computed strictly within (machine_id, cycle_id)
    grouped = df.groupby(["machine_id", "cycle_id"], sort=False)

    df["temp_rolling_mean_12h"] = grouped["temperature"].transform(
        lambda s: s.rolling(window=12, min_periods=1).mean()
    )
    df["temp_rolling_std_12h"] = grouped["temperature"].transform(
        lambda s: s.rolling(window=12, min_periods=1).std().fillna(0.0)
    )
    df["vib_rolling_mean_6h"] = grouped["vibration"].transform(
        lambda s: s.rolling(window=6, min_periods=1).mean()
    )
    df["vib_rolling_std_12h"] = grouped["vibration"].transform(
        lambda s: s.rolling(window=12, min_periods=1).std().fillna(0.0)
    )
    df["load_rolling_max_12h"] = grouped["load"].transform(
        lambda s: s.rolling(window=12, min_periods=1).max()
    )

    # Construct binary target ONLY for label generation (never used as input features)
    df["target"] = 0
    df["hours_to_next_fault"] = np.nan

    for machine_id, idx in df.groupby("machine_id", sort=False).groups.items():
        m_df = df.loc[idx]
        fault_rows = m_df[m_df["fault_event"] == 1]
        if fault_rows.empty:
            continue

        fault_ops = fault_rows["operating_hours"].to_numpy()
        fault_ts = fault_rows["timestamp"].to_numpy()
        row_ops = m_df["operating_hours"].to_numpy()
        row_ts = m_df["timestamp"].to_numpy()

        # For each row, find the earliest future fault (ts_f > ts_i)
        next_op_diffs = np.full(len(m_df), np.nan, dtype=float)
        targets = np.zeros(len(m_df), dtype=int)

        for i in range(len(m_df)):
            # Faults strictly after this timestamp
            future_mask = fault_ts > row_ts[i]
            if not np.any(future_mask):
                continue
            next_fault_op = fault_ops[future_mask][0]
            op_diff = float(next_fault_op - row_ops[i])
            next_op_diffs[i] = op_diff
            if 0.0 < op_diff <= horizon_hours:
                targets[i] = 1

        df.loc[idx, "hours_to_next_fault"] = next_op_diffs
        df.loc[idx, "target"] = targets

    # Exclude already-faulted rows and right-censored rows where horizon is unobserved
    is_faulted = (df["operating_state"] == "faulted") | (df["fault_event"] == 1)
    is_censored_unknown = (df["censoring_flag"] == 1) & (df["target"] == 0)
    df["is_at_risk_population"] = (~is_faulted & ~is_censored_unknown).astype(int)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df
