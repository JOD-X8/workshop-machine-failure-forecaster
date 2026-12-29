"""Acceptance tests AT-01, AT-02, and AT-03 for ML-10."""

import pandas as pd

from app import app
from ml.feature_engineering import build_features_and_targets
from ml.prediction import FailurePredictor
from ml.preprocessing import preprocess_sensor_data
from ml.scheduler import schedule_inspections


def test_at01_maintenance_reset_boundary():
    """AT-01: Maintenance resets vibration; rolling features must not treat reset as improvement."""
    raw = pd.DataFrame(
        [
            {
                "machine_id": "MCH-01",
                "timestamp": "2026-01-01 00:00:00",
                "operating_hours": 200.0,
                "temperature": 74.0,
                "vibration": 8.0,
                "load": 80.0,
                "operating_state": "running",
                "maintenance_event": 0,
                "fault_event": 0,
                "censoring_flag": 0,
            },
            {
                "machine_id": "MCH-01",
                "timestamp": "2026-01-01 01:00:00",
                "operating_hours": 201.0,
                "temperature": 76.0,
                "vibration": 8.2,
                "load": 82.0,
                "operating_state": "running",
                "maintenance_event": 0,
                "fault_event": 0,
                "censoring_flag": 0,
            },
            {
                "machine_id": "MCH-01",
                "timestamp": "2026-01-01 02:00:00",
                "operating_hours": 202.0,
                "temperature": 52.0,
                "vibration": 2.0,
                "load": 60.0,
                "operating_state": "running",
                "maintenance_event": 1,
                "fault_event": 0,
                "censoring_flag": 0,
            },
        ]
    )

    proc = preprocess_sensor_data(raw, save_path=None)
    feat = build_features_and_targets(proc, save_path=None)

    # Cycle ID must increment at maintenance_event == 1
    assert feat.loc[1, "cycle_id"] == 0
    assert feat.loc[2, "cycle_id"] == 1
    # Hours since maintenance must reset to 0.0
    assert feat.loc[2, "hours_since_maintenance"] == 0.0
    assert feat.loc[2, "recent_maintenance_flag"] == 1
    # Rolling vibration at reset must NOT include pre-maintenance 8.0 / 8.2 readings
    assert feat.loc[2, "vib_rolling_mean_6h"] == 2.0


def test_at02_new_machine_applicability_warning():
    """AT-02: New machine without failure history displays applicability warning & no certainty."""
    predictor = FailurePredictor()
    new_machine_row = pd.Series(
        {
            "machine_id": "MCH-NEW-99",
            "machine_type": "CNC Lathe",
            "operating_state": "running",
            "operating_hours": 8.0,
            "hours_since_maintenance": 8.0,
            "machine_usage_age": 8.0,
            "temperature": 53.0,
            "vibration": 2.0,
            "load": 62.0,
            "temp_rolling_mean_12h": 53.0,
            "temp_rolling_std_12h": 0.4,
            "vib_rolling_mean_6h": 2.0,
            "vib_rolling_std_12h": 0.1,
            "load_rolling_max_12h": 65.0,
            "temp_missing_flag": 0,
            "vib_missing_flag": 0,
            "load_missing_flag": 0,
            "recent_maintenance_flag": 0,
        }
    )

    res = predictor.predict_row(new_machine_row, history_hours=8.0)
    assert res["has_warning"] is True
    assert "insufficient history" in res["applicability_warning"].lower()
    assert "not a guarantee" in res["disclaimer"].lower()

    # Also verify via Flask /predictions route
    client = app.test_client()
    resp = client.post(
        "/predictions",
        data={
            "action": "custom_predict",
            "custom_machine_id": "MCH-NEW-99",
            "history_hours": "8",
            "operating_hours": "8",
            "hours_since_maintenance": "8",
            "temperature": "53.0",
            "vibration": "2.0",
            "load": "62.0",
        },
    )
    assert resp.status_code == 200
    html = resp.data.decode("utf-8")
    assert "MCH-NEW-99" in html
    assert "insufficient history" in html.lower()


def test_at03_reduced_technician_capacity():
    """AT-03: Reducing technician capacity recalculates schedule and shows missed-event trade-offs."""
    preds = [
        {"machine_id": f"MCH-{i:02d}", "failure_probability": 0.9 - i * 0.08, "risk_level": "High Risk" if i < 6 else "Low Risk", "operating_state": "running"}
        for i in range(10)
    ]

    full_sched = schedule_inspections(preds, technician_hours=8, inspection_duration=1)
    reduced_sched = schedule_inspections(preds, technician_hours=3, inspection_duration=1)

    assert len(full_sched["scheduled"]) == 8
    assert len(reduced_sched["scheduled"]) == 3
    assert len(reduced_sched["unscheduled"]) == 7
    assert reduced_sched["expected_missed_events"] > full_sched["expected_missed_events"]
    assert reduced_sched["unscheduled_high_risk_count"] > 0

    # Also verify via Flask /scheduling route
    client = app.test_client()
    resp = client.get("/scheduling?technician_hours=3&inspection_duration=1")
    assert resp.status_code == 200
    html = resp.data.decode("utf-8")
    assert "Unscheduled (Capacity Limit)" in html
    assert "Est. Missed-Event Risk" in html


def test_all_flask_pages_end_to_end():
    """Verify all 7 dashboard pages and JSON APIs return HTTP 200 with real data."""
    client = app.test_client()
    for route in [
        "/",
        "/machines",
        "/predictions",
        "/scheduling",
        "/evaluation",
        "/history",
        "/replay",
        "/api/replay/MCH-01?limit=10",
        "/api/schedule?technician_hours=6",
    ]:
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} returned {resp.status_code}"

