"""Reproducible synthetic workshop sensor dataset generator (ML-10)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config


MACHINE_TYPES = [
    ("CNC Lathe", 52.0, 1.8, 65.0),
    ("Milling Unit", 55.0, 2.1, 70.0),
    ("Hydraulic Press", 60.0, 2.4, 75.0),
    ("Grinding Station", 49.0, 2.6, 60.0),
]

SHIFT_PATTERNS = [
    "continuous_24h",
    "two_shift_16h",
    "day_shift_10h",
]


def generate_synthetic_dataset(
    num_machines: int = config.NUM_MACHINES,
    days: int = config.SIMULATION_DAYS,
    seed: int = config.RANDOM_SEED,
    raw_output_path: Path = config.RAW_DATASET_PATH,
    manifest_output_path: Path = config.DATASET_MANIFEST_PATH,
) -> pd.DataFrame:
    """Generate a reproducible hourly synthetic dataset for workshop machines.

    Args:
        num_machines: Number of simulated machines.
        days: Number of simulated days per machine.
        seed: Fixed random seed for reproducibility.
        raw_output_path: Destination CSV path for the raw dataset.
        manifest_output_path: Destination JSON path for the dataset manifest.

    Returns:
        DataFrame containing the generated raw sensor records.
    """
    rng = np.random.default_rng(seed)
    start_time = datetime(2026, 1, 1, 0, 0, 0)
    total_hours = days * 24

    records: list[dict[str, Any]] = []
    machine_profiles: list[dict[str, Any]] = []

    for m_idx in range(1, num_machines + 1):
        machine_id = f"MCH-{m_idx:02d}"
        m_type, base_temp, base_vib, base_load = MACHINE_TYPES[(m_idx - 1) % len(MACHINE_TYPES)]
        shift_pattern = SHIFT_PATTERNS[(m_idx - 1) % len(SHIFT_PATTERNS)]

        # Individual machine characteristics
        temp_offset = float(rng.normal(0.0, 2.5))
        vib_offset = float(rng.normal(0.0, 0.25))
        wear_rate = float(rng.uniform(0.0018, 0.0042))
        initial_age = float(rng.uniform(100.0, 1800.0))

        machine_profiles.append(
            {
                "machine_id": machine_id,
                "machine_type": m_type,
                "shift_pattern": shift_pattern,
                "wear_rate": round(wear_rate, 5),
                "initial_operating_hours": round(initial_age, 1),
            }
        )

        operating_hours = initial_age
        wear = float(rng.uniform(0.0, 0.2))
        downtime_remaining = 0
        hours_since_maint = float(rng.uniform(10.0, 120.0))
        scheduled_maint_interval = float(rng.uniform(220.0, 340.0))

        for h in range(total_hours):
            ts = start_time + timedelta(hours=h)
            hour_of_day = ts.hour

            # Determine if machine is scheduled to run based on shift pattern
            if shift_pattern == "continuous_24h":
                is_scheduled_on = True
            elif shift_pattern == "two_shift_16h":
                is_scheduled_on = 6 <= hour_of_day < 22
            else:
                is_scheduled_on = 8 <= hour_of_day < 18

            fault_event = 0
            maintenance_event = 0
            fault_date_val = ""
            operating_state = "idle"

            if downtime_remaining > 0:
                operating_state = "faulted"
                downtime_remaining -= 1
                # Machine is offline for repair; last hour of downtime triggers maintenance reset
                if downtime_remaining == 0:
                    maintenance_event = 1
                    wear = 0.0
                    hours_since_maint = 0.0
                temp = base_temp * 0.55 + float(rng.normal(0.0, 1.2))
                vib = 0.25 + float(rng.normal(0.0, 0.05))
                load = 0.0
            elif not is_scheduled_on:
                operating_state = "idle"
                temp = base_temp * 0.6 + float(rng.normal(0.0, 1.5))
                vib = 0.3 + float(rng.normal(0.0, 0.06))
                load = 0.0
            else:
                operating_state = "running"
                operating_hours += 1.0
                hours_since_maint += 1.0

                # Load varies with work cycle and occasional heavy jobs
                load_cycle = 8.0 * np.sin(2 * np.pi * hour_of_day / 24.0)
                heavy_job = 15.0 if rng.random() < 0.08 else 0.0
                load = float(np.clip(base_load + load_cycle + heavy_job + rng.normal(0.0, 6.0), 15.0, 100.0))

                # Wear accumulates faster under high load
                load_factor = 0.7 + 0.8 * (load / 100.0)
                wear = float(np.clip(wear + wear_rate * load_factor + rng.normal(0.0005, 0.0004), 0.0, 1.6))

                # Occasional false-alarm transient spike that does NOT reflect true wear
                transient_spike = 1.0 if rng.random() < 0.015 else 0.0

                # Sensor readings correlated with wear + load + noise
                temp = (
                    base_temp
                    + temp_offset
                    + 18.0 * (wear ** 1.15)
                    + 0.12 * (load - base_load)
                    + (9.5 * transient_spike)
                    + float(rng.normal(0.0, 1.8))
                )
                vib = (
                    base_vib
                    + vib_offset
                    + 4.2 * (wear ** 1.3)
                    + 0.015 * (load - base_load)
                    + (2.2 * transient_spike)
                    + float(rng.normal(0.0, 0.28))
                )
                vib = max(0.1, vib)

                # Preventive maintenance event (resets wear and sensor baselines)
                if hours_since_maint >= scheduled_maint_interval and rng.random() < 0.35:
                    maintenance_event = 1
                    wear = float(rng.uniform(0.0, 0.05))
                    hours_since_maint = 0.0
                    scheduled_maint_interval = float(rng.uniform(220.0, 340.0))
                    # Immediately reflect post-maintenance baseline on reset
                    temp = base_temp + temp_offset + float(rng.normal(0.0, 1.5))
                    vib = max(0.1, base_vib + vib_offset + float(rng.normal(0.0, 0.2)))
                else:
                    # Stochastic failure hazard driven by wear, high temp, and high vibration
                    hazard = (
                        0.00015
                        + 0.0045 * max(0.0, wear - 0.55) ** 2
                        + 0.0012 * max(0.0, (vib - (base_vib + 2.8)) / 3.0)
                        + 0.0008 * max(0.0, (temp - (base_temp + 14.0)) / 10.0)
                    )
                    hazard = float(np.clip(hazard, 0.0, 0.18))
                    if rng.random() < hazard:
                        fault_event = 1
                        operating_state = "faulted"
                        fault_date_val = ts.strftime("%Y-%m-%d %H:%M:%S")
                        downtime_remaining = int(rng.integers(6, 13))

            # Inject realistic missing sensor readings (~2.5% per sensor, plus rare multi-sensor dropout)
            if rng.random() < 0.005:
                temp = np.nan
                vib = np.nan
                load = np.nan
            else:
                if rng.random() < 0.025:
                    temp = np.nan
                if rng.random() < 0.025:
                    vib = np.nan
                if rng.random() < 0.02:
                    load = np.nan

            censoring_flag = 1 if (total_hours - 1 - h) < config.PREDICTION_HORIZON_HOURS else 0

            records.append(
                {
                    "machine_id": machine_id,
                    "machine_type": m_type,
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "operating_hours": round(operating_hours, 2),
                    "temperature": round(float(temp), 2) if not np.isnan(temp) else np.nan,
                    "vibration": round(float(vib), 3) if not np.isnan(vib) else np.nan,
                    "load": round(float(load), 2) if not np.isnan(load) else np.nan,
                    "operating_state": operating_state,
                    "maintenance_event": maintenance_event,
                    "fault_event": fault_event,
                    "fault_date": fault_date_val,
                    "censoring_flag": censoring_flag,
                }
            )

    df = pd.DataFrame(records)
    raw_output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_output_path, index=False)

    manifest = {
        "project_code": config.PROJECT_INFO["code"],
        "dataset_name": "Synthetic Workshop Machine Sensor Dataset",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "random_seed": seed,
        "num_machines": num_machines,
        "simulation_days": days,
        "total_records": int(len(df)),
        "total_fault_events": int(df["fault_event"].sum()),
        "total_maintenance_events": int(df["maintenance_event"].sum()),
        "fault_rate_percent": round(100.0 * float(df["fault_event"].mean()), 4),
        "missing_counts": {
            "temperature": int(df["temperature"].isna().sum()),
            "vibration": int(df["vibration"].isna().sum()),
            "load": int(df["load"].isna().sum()),
        },
        "generation_rules": [
            "20 simulated machines across 4 industrial types (CNC Lathe, Milling Unit, Hydraulic Press, Grinding Station).",
            "3 shift patterns (continuous 24h, two-shift 16h, day-shift 10h) creating realistic operating-hour variations.",
            "Latent mechanical wear accumulates with operating hours and load; wear drives temperature and vibration upward.",
            "Transient sensor spikes (1.5% probability) simulate false alarms that do not cause failures.",
            "Preventive and post-fault maintenance events (maintenance_event=1) reset latent wear and sensor baselines.",
            "Missing sensor readings (~2-2.5% per channel + 0.5% full dropouts) are injected randomly.",
            "Right-censoring flag (censoring_flag=1) marks the final 24 hours where the full prediction horizon cannot be observed.",
        ],
        "limitations": [
            "Synthetic data generated from parametric wear and hazard equations; not calibrated against physical workshop telemetry.",
            "Assumes hourly sampling resolution and stationary machine types.",
            "Post-fault downtime is simulated as 6-12 hours before maintenance reset.",
        ],
        "machine_profiles": machine_profiles,
    }
    manifest_output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return df


if __name__ == "__main__":
    generated = generate_synthetic_dataset()
    print(
        f"Generated {len(generated)} records | "
        f"Faults: {int(generated['fault_event'].sum())} | "
        f"Maintenance: {int(generated['maintenance_event'].sum())}"
    )
