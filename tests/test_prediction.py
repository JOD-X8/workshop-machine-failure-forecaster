"""Unit tests for prediction engine and uncertainty/data-quality reporting."""

import pandas as pd

from ml.prediction import FailurePredictor, classify_risk


def test_risk_classification_thresholds():
    assert classify_risk(0.10) == "Low Risk"
    assert classify_risk(0.30) == "Medium Risk"
    assert classify_risk(0.60) == "High Risk"
    assert classify_risk(0.85) == "Critical Risk"


def test_missing_sensor_data_quality_warning():
    predictor = FailurePredictor()
    row = pd.Series(
        {
            "machine_id": "MCH-TEST",
            "machine_type": "CNC Lathe",
            "operating_state": "running",
            "operating_hours": 300.0,
            "hours_since_maintenance": 100.0,
            "machine_usage_age": 300.0,
            "temperature": 55.0,
            "vibration": 2.2,
            "load": 65.0,
            "temp_rolling_mean_12h": 55.0,
            "temp_rolling_std_12h": 1.0,
            "vib_rolling_mean_6h": 2.2,
            "vib_rolling_std_12h": 0.2,
            "load_rolling_max_12h": 70.0,
            "temp_missing_flag": 1,
            "vib_missing_flag": 1,
            "load_missing_flag": 0,
            "recent_maintenance_flag": 0,
        }
    )
    res = predictor.predict_row(row, history_hours=200.0)
    assert "Degraded" in res["data_quality_status"]
    assert res["has_warning"] is True
    assert "imputed" in res["applicability_warning"].lower()
    assert 0.0 <= res["failure_probability"] <= 1.0
