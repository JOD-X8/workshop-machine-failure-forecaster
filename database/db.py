"""SQLite database layer for event audit log, inspection decisions, and human overrides."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

import config


def get_connection(db_path: Path = config.DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = config.DB_PATH) -> None:
    """Create tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS inspection_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                machine_id TEXT NOT NULL,
                decision_time TEXT NOT NULL,
                predicted_probability REAL NOT NULL,
                risk_level TEXT NOT NULL,
                scheduled_flag INTEGER NOT NULL,
                technician_hours_available REAL NOT NULL,
                notes TEXT
            );

            CREATE TABLE IF NOT EXISTS human_overrides (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                machine_id TEXT NOT NULL,
                override_time TEXT NOT NULL,
                original_risk_level TEXT NOT NULL,
                override_action TEXT NOT NULL,
                operator_name TEXT NOT NULL,
                reason TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_time TEXT NOT NULL,
                event_type TEXT NOT NULL,
                machine_id TEXT NOT NULL,
                details TEXT NOT NULL
            );
            """
        )


def seed_events_from_dataset(
    df: pd.DataFrame,
    db_path: Path = config.DB_PATH,
) -> None:
    """Populate initial maintenance, sensor-reset, and fault events once if empty."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
        if existing > 0:
            return

        rows_to_insert: list[tuple[str, str, str, str]] = []

        maint = df[df["maintenance_event"] == 1].tail(80)
        for _, r in maint.iterrows():
            rows_to_insert.append(
                (
                    str(r["timestamp"]),
                    "MAINTENANCE_RESET",
                    str(r["machine_id"]),
                    f"Maintenance event recorded at {r['operating_hours']:.1f} op-hours; vibration/wear baseline reset.",
                )
            )

        faults = df[df["fault_event"] == 1].tail(80)
        for _, r in faults.iterrows():
            rows_to_insert.append(
                (
                    str(r["timestamp"]),
                    "RECORDED_FAULT",
                    str(r["machine_id"]),
                    f"Fault occurred at {r['operating_hours']:.1f} op-hours (Temp={r['temperature']}, Vib={r['vibration']}).",
                )
            )

        rows_to_insert.sort(key=lambda x: x[0], reverse=True)
        conn.executemany(
            "INSERT INTO audit_log (event_time, event_type, machine_id, details) VALUES (?, ?, ?, ?)",
            rows_to_insert,
        )


def log_audit_event(
    event_type: str,
    machine_id: str,
    details: str,
    event_time: str | None = None,
    db_path: Path = config.DB_PATH,
) -> None:
    init_db(db_path)
    ts = event_time or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO audit_log (event_time, event_type, machine_id, details) VALUES (?, ?, ?, ?)",
            (ts, event_type, machine_id, details),
        )


def log_inspection_decision(
    machine_id: str,
    predicted_probability: float,
    risk_level: str,
    scheduled_flag: bool,
    technician_hours_available: float,
    notes: str = "",
    db_path: Path = config.DB_PATH,
) -> None:
    init_db(db_path)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO inspection_decisions
            (machine_id, decision_time, predicted_probability, risk_level, scheduled_flag, technician_hours_available, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                machine_id,
                ts,
                float(predicted_probability),
                risk_level,
                1 if scheduled_flag else 0,
                float(technician_hours_available),
                notes,
            ),
        )
    status_label = "Scheduled" if scheduled_flag else "Deferred (Capacity)"
    log_audit_event(
        "INSPECTION_DECISION",
        machine_id,
        f"{status_label} | P(fault)={predicted_probability:.1%}, Risk={risk_level}, Capacity={technician_hours_available}h. {notes}".strip(),
        event_time=ts,
        db_path=db_path,
    )


def log_human_override(
    machine_id: str,
    original_risk_level: str,
    override_action: str,
    operator_name: str,
    reason: str,
    db_path: Path = config.DB_PATH,
) -> None:
    init_db(db_path)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO human_overrides
            (machine_id, override_time, original_risk_level, override_action, operator_name, reason)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (machine_id, ts, original_risk_level, override_action, operator_name, reason),
        )
    log_audit_event(
        "HUMAN_OVERRIDE",
        machine_id,
        f"Operator {operator_name} overrode {original_risk_level} -> {override_action}. Reason: {reason}",
        event_time=ts,
        db_path=db_path,
    )


def get_recent_audit_events(limit: int = 100, db_path: Path = config.DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM audit_log ORDER BY event_time DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_human_overrides(limit: int = 50, db_path: Path = config.DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM human_overrides ORDER BY override_time DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_inspection_decisions(limit: int = 50, db_path: Path = config.DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM inspection_decisions ORDER BY decision_time DESC, id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
