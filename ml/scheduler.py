"""Inspection scheduling algorithm under technician capacity constraints (ML-10)."""

from __future__ import annotations

from typing import Any

import config


def schedule_inspections(
    predictions: list[dict[str, Any]],
    technician_hours: float = config.DEFAULT_TECHNICIAN_HOURS,
    inspection_duration: float = config.INSPECTION_DURATION_HOURS,
) -> dict[str, Any]:
    """Rank machines by predicted failure risk and schedule within capacity.

    Never automatically marks a machine as repaired after inspection.
    """
    tech_hours = max(0.0, float(technician_hours))
    duration = max(0.25, float(inspection_duration))
    capacity_slots = int(tech_hours // duration)

    # Exclude already-faulted machines from preventive inspection queue
    eligible = [p for p in predictions if p.get("operating_state") != "faulted"]
    ranked = sorted(eligible, key=lambda x: x["failure_probability"], reverse=True)

    scheduled: list[dict[str, Any]] = []
    unscheduled: list[dict[str, Any]] = []

    for idx, item in enumerate(ranked, start=1):
        entry = dict(item)
        entry["priority_rank"] = idx
        if len(scheduled) < capacity_slots:
            entry["inspection_status"] = "Scheduled"
            scheduled.append(entry)
        else:
            entry["inspection_status"] = "Unscheduled (Capacity Limit)"
            unscheduled.append(entry)

    expected_covered = sum(m["failure_probability"] for m in scheduled)
    expected_missed = sum(m["failure_probability"] for m in unscheduled)
    unscheduled_high_risk = sum(
        1 for m in unscheduled if m["risk_level"] in ("High Risk", "Critical Risk")
    )

    return {
        "technician_hours": tech_hours,
        "inspection_duration": duration,
        "max_inspections": capacity_slots,
        "total_eligible_machines": len(ranked),
        "scheduled": scheduled,
        "unscheduled": unscheduled,
        "expected_faults_covered": round(expected_covered, 2),
        "expected_missed_events": round(expected_missed, 2),
        "unscheduled_high_risk_count": unscheduled_high_risk,
    }


def compare_capacity_policies(
    predictions: list[dict[str, Any]],
    capacities: list[float] | None = None,
    inspection_duration: float = config.INSPECTION_DURATION_HOURS,
) -> list[dict[str, Any]]:
    """Compare how inspection coverage and missed-event trade-offs change with capacity."""
    levels = capacities or [12, 8, 6, 4, 2]
    comparisons = []
    for cap in levels:
        res = schedule_inspections(
            predictions,
            technician_hours=cap,
            inspection_duration=inspection_duration,
        )
        comparisons.append(
            {
                "technician_hours": cap,
                "machines_inspected": len(res["scheduled"]),
                "machines_unscheduled": len(res["unscheduled"]),
                "expected_faults_covered": res["expected_faults_covered"],
                "expected_missed_events": res["expected_missed_events"],
                "unscheduled_high_risk_count": res["unscheduled_high_risk_count"],
            }
        )
    return comparisons
