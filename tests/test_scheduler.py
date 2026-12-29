"""Unit tests for inspection scheduling algorithm."""

from ml.scheduler import compare_capacity_policies, schedule_inspections


def _sample_predictions():
    return [
        {"machine_id": "MCH-01", "failure_probability": 0.85, "risk_level": "Critical Risk", "operating_state": "running"},
        {"machine_id": "MCH-02", "failure_probability": 0.62, "risk_level": "High Risk", "operating_state": "running"},
        {"machine_id": "MCH-03", "failure_probability": 0.35, "risk_level": "Medium Risk", "operating_state": "running"},
        {"machine_id": "MCH-04", "failure_probability": 0.12, "risk_level": "Low Risk", "operating_state": "running"},
    ]


def test_scheduler_ranks_and_respects_capacity():
    preds = _sample_predictions()
    sched = schedule_inspections(preds, technician_hours=2, inspection_duration=1)

    assert len(sched["scheduled"]) == 2
    assert len(sched["unscheduled"]) == 2
    assert sched["scheduled"][0]["machine_id"] == "MCH-01"
    assert sched["scheduled"][1]["machine_id"] == "MCH-02"
    assert sched["expected_faults_covered"] == 1.47
    assert sched["expected_missed_events"] == 0.47


def test_capacity_comparison():
    preds = _sample_predictions()
    comp = compare_capacity_policies(preds, capacities=[4, 2, 1], inspection_duration=1)
    assert len(comp) == 3
    assert comp[0]["machines_inspected"] == 4
    assert comp[1]["machines_inspected"] == 2
    assert comp[2]["machines_inspected"] == 1
