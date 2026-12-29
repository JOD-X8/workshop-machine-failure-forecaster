"""Unit tests for causal preprocessing and feature engineering."""

import numpy as np
import pandas as pd

from ml.feature_engineering import build_features_and_targets
from ml.preprocessing import preprocess_sensor_data


def test_causal_imputation_and_missing_flags():
    raw = pd.DataFrame(
        [
            {
                "machine_id": "MCH-01",
                "timestamp": "2026-01-01 00:00:00",
                "operating_hours": 100.0,
                "temperature": 55.0,
                "vibration": 2.0,
                "load": 60.0,
                "maintenance_event": 0,
                "fault_event": 0,
                "censoring_flag": 0,
            },
            {
                "machine_id": "MCH-01",
                "timestamp": "2026-01-01 01:00:00",
                "operating_hours": 101.0,
                "temperature": np.nan,
                "vibration": 2.5,
                "load": np.nan,
                "maintenance_event": 0,
                "fault_event": 0,
                "censoring_flag": 0,
            },
            {
                "machine_id": "MCH-01",
                "timestamp": "2026-01-01 02:00:00",
                "operating_hours": 102.0,
                "temperature": 72.0,
                "vibration": 3.0,
                "load": 85.0,
                "maintenance_event": 0,
                "fault_event": 0,
                "censoring_flag": 0,
            },
        ]
    )

    proc = preprocess_sensor_data(raw, save_path=None)

    assert proc.loc[1, "temp_missing_flag"] == 1
    assert proc.loc[1, "load_missing_flag"] == 1
    assert proc.loc[1, "vib_missing_flag"] == 0
    # Must forward-fill from past (55.0), never backward-fill from future (72.0)
    assert proc.loc[1, "temperature"] == 55.0
    assert proc.loc[1, "load"] == 60.0


def test_faulted_and_censored_rows_excluded_from_at_risk_population():
    raw = pd.DataFrame(
        [
            {
                "machine_id": "MCH-01",
                "timestamp": "2026-01-01 00:00:00",
                "operating_hours": 10.0,
                "temperature": 55.0,
                "vibration": 2.0,
                "load": 60.0,
                "operating_state": "running",
                "maintenance_event": 0,
                "fault_event": 0,
                "censoring_flag": 0,
            },
            {
                "machine_id": "MCH-01",
                "timestamp": "2026-01-01 01:00:00",
                "operating_hours": 11.0,
                "temperature": 70.0,
                "vibration": 5.0,
                "load": 80.0,
                "operating_state": "faulted",
                "maintenance_event": 0,
                "fault_event": 1,
                "censoring_flag": 0,
            },
            {
                "machine_id": "MCH-01",
                "timestamp": "2026-01-01 02:00:00",
                "operating_hours": 11.0,
                "temperature": 35.0,
                "vibration": 0.3,
                "load": 0.0,
                "operating_state": "faulted",
                "maintenance_event": 0,
                "fault_event": 0,
                "censoring_flag": 1,
            },
        ]
    )
    proc = preprocess_sensor_data(raw, save_path=None)
    feat = build_features_and_targets(proc, save_path=None)

    assert feat.loc[0, "target"] == 1
    assert feat.loc[0, "is_at_risk_population"] == 1
    assert feat.loc[1, "is_at_risk_population"] == 0
    assert feat.loc[2, "is_at_risk_population"] == 0
