"""Flask web application for Workshop Machine Failure Forecaster (ML-10)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, url_for

import config
from database import db
from ml.prediction import FailurePredictor
from ml.scheduler import compare_capacity_policies, schedule_inspections
from ml.train_models import run_training_pipeline

app = Flask(__name__)

# In-memory cache so tab navigation doesn't re-read 86k CSV rows or reload models
_CACHE: dict[str, Any] = {
    "df": None,
    "predictor": None,
    "latest_predictions": None,
    "overview_charts_ready": False,
    "machine_charts_ready": set(),
    "experiment_data": None,
}


def _ensure_artifacts_ready() -> None:
    """Ensure dataset, trained models, charts, and SQLite DB exist."""
    if not config.FEATURES_DATASET_PATH.exists() or not config.RF_MODEL_PATH.exists():
        run_training_pipeline(regenerate_data=True)
    if _CACHE["df"] is None:
        df = pd.read_csv(config.FEATURES_DATASET_PATH)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        _CACHE["df"] = df
        db.seed_events_from_dataset(df)


def _load_featured_df() -> pd.DataFrame:
    _ensure_artifacts_ready()
    return _CACHE["df"]


def _get_predictor() -> FailurePredictor:
    _ensure_artifacts_ready()
    if _CACHE["predictor"] is None:
        _CACHE["predictor"] = FailurePredictor()
    return _CACHE["predictor"]


def _get_latest_predictions() -> list[dict[str, Any]]:
    if _CACHE["latest_predictions"] is None:
        df = _load_featured_df()
        predictor = _get_predictor()
        _CACHE["latest_predictions"] = predictor.predict_latest_all(df)
    return _CACHE["latest_predictions"]


def _generate_overview_charts(df: pd.DataFrame, predictions: list[dict[str, Any]]) -> None:
    """Generate dark-themed Matplotlib monitoring charts once and cache them."""
    if _CACHE["overview_charts_ready"]:
        return
    config.STATIC_CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Fleet hourly average temperature & vibration (last 7 days)
    recent_cutoff = df["timestamp"].max() - pd.Timedelta(days=7)
    recent = df[df["timestamp"] >= recent_cutoff].copy()
    hourly = recent.groupby("timestamp")[["temperature", "vibration"]].mean().reset_index()

    # Temperature chart
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=120)
    fig.patch.set_facecolor("#111c33")
    ax.set_facecolor("#0b1324")
    ax.plot(hourly["timestamp"], hourly["temperature"], color="#38bdf8", linewidth=1.6)
    ax.set_title("Fleet Mean Temperature (Last 7 Days)", color="#e2e8f0", fontsize=10, pad=8)
    ax.set_ylabel("Temp (°C)", color="#94a3b8", fontsize=8)
    ax.tick_params(colors="#94a3b8", labelsize=7)
    fig.autofmt_xdate()
    for s in ax.spines.values():
        s.set_color("#1e293b")
    plt.tight_layout()
    plt.savefig(config.STATIC_CHARTS_DIR / "temp_overview.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Vibration chart
    fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=120)
    fig.patch.set_facecolor("#111c33")
    ax.set_facecolor("#0b1324")
    ax.plot(hourly["timestamp"], hourly["vibration"], color="#f59e0b", linewidth=1.6)
    ax.set_title("Fleet Mean Vibration (Last 7 Days)", color="#e2e8f0", fontsize=10, pad=8)
    ax.set_ylabel("Vibration (mm/s)", color="#94a3b8", fontsize=8)
    ax.tick_params(colors="#94a3b8", labelsize=7)
    fig.autofmt_xdate()
    for s in ax.spines.values():
        s.set_color("#1e293b")
    plt.tight_layout()
    plt.savefig(config.STATIC_CHARTS_DIR / "vib_overview.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Risk distribution bar chart
    categories = ["Low Risk", "Medium Risk", "High Risk", "Critical Risk"]
    counts = [sum(1 for p in predictions if p["risk_level"] == c) for c in categories]
    colors = ["#22c55e", "#eab308", "#f97316", "#ef4444"]

    fig, ax = plt.subplots(figsize=(5.5, 2.8), dpi=120)
    fig.patch.set_facecolor("#111c33")
    ax.set_facecolor("#0b1324")
    bars = ax.bar(categories, counts, color=colors, width=0.55)
    ax.set_title("Current Machine Risk Distribution", color="#e2e8f0", fontsize=10, pad=8)
    ax.set_ylabel("Machines", color="#94a3b8", fontsize=8)
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            str(count),
            ha="center",
            color="#f8fafc",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts + [1]) + 2)
    for s in ax.spines.values():
        s.set_color("#1e293b")
    plt.tight_layout()
    plt.savefig(config.STATIC_CHARTS_DIR / "risk_distribution.png", facecolor=fig.get_facecolor())
    plt.close(fig)
    _CACHE["overview_charts_ready"] = True


def _generate_machine_history_chart(machine_df: pd.DataFrame, machine_id: str) -> str:
    """Generate and cache sensor history chart for a selected machine."""
    chart_filename = f"machine_history_{machine_id}.png"
    if machine_id in _CACHE["machine_charts_ready"]:
        return chart_filename

    config.STATIC_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    tail = machine_df.sort_values("timestamp").tail(96)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 4.4), dpi=120, sharex=True)
    fig.patch.set_facecolor("#111c33")

    ax1.set_facecolor("#0b1324")
    ax1.plot(tail["timestamp"], tail["temperature"], color="#38bdf8", linewidth=1.5, label="Temp (°C)")
    ax1.set_ylabel("Temp (°C)", color="#94a3b8", fontsize=8)
    ax1.set_title(f"{machine_id} — Last 96 Hours Sensor History", color="#e2e8f0", fontsize=10)
    ax1.tick_params(colors="#94a3b8", labelsize=7)
    for s in ax1.spines.values():
        s.set_color("#1e293b")

    ax2.set_facecolor("#0b1324")
    ax2.plot(tail["timestamp"], tail["vibration"], color="#f59e0b", linewidth=1.5, label="Vibration (mm/s)")
    maint_pts = tail[tail["maintenance_event"] == 1]
    if not maint_pts.empty:
        ax2.scatter(maint_pts["timestamp"], maint_pts["vibration"], color="#22c55e", s=45, zorder=5, label="Maintenance Reset")
    ax2.set_ylabel("Vibration (mm/s)", color="#94a3b8", fontsize=8)
    ax2.tick_params(colors="#94a3b8", labelsize=7)
    ax2.legend(loc="upper right", fontsize=7, facecolor="#111c33", labelcolor="#cbd5e1")
    for s in ax2.spines.values():
        s.set_color("#1e293b")

    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(config.STATIC_CHARTS_DIR / chart_filename, facecolor=fig.get_facecolor())
    plt.close(fig)
    _CACHE["machine_charts_ready"].add(machine_id)
    return chart_filename


@app.route("/favicon.ico")
def favicon():
    return ("", 204)


@app.route("/")
def dashboard():
    df = _load_featured_df()
    predictions = _get_latest_predictions()
    _generate_overview_charts(df, predictions)

    total_machines = len(predictions)
    healthy_machines = sum(1 for p in predictions if p["risk_level"] == "Low Risk")
    high_risk_machines = sum(
        1 for p in predictions if p["risk_level"] in ("High Risk", "Critical Risk")
    )
    schedule = schedule_inspections(
        predictions,
        technician_hours=config.DEFAULT_TECHNICIAN_HOURS,
        inspection_duration=config.INSPECTION_DURATION_HOURS,
    )
    machines_requiring_inspection = len(schedule["scheduled"])
    recent_alerts = [p for p in predictions if p["risk_level"] != "Low Risk"][:6]

    return render_template(
        "dashboard.html",
        active_page="dashboard",
        project=config.PROJECT_INFO,
        total_machines=total_machines,
        healthy_machines=healthy_machines,
        high_risk_machines=high_risk_machines,
        machines_requiring_inspection=machines_requiring_inspection,
        recent_alerts=recent_alerts,
        schedule=schedule,
    )


@app.route("/machines")
def machines():
    df = _load_featured_df()
    predictions = _get_latest_predictions()
    machine_ids = sorted(df["machine_id"].unique().tolist())

    selected_id = request.args.get("machine_id", machine_ids[0] if machine_ids else "MCH-01")
    if selected_id not in machine_ids and machine_ids:
        selected_id = machine_ids[0]

    m_df = df[df["machine_id"] == selected_id].sort_values("timestamp")
    chart_filename = _generate_machine_history_chart(m_df, selected_id)
    history_rows = m_df.tail(24).iloc[::-1].to_dict(orient="records")

    return render_template(
        "machines.html",
        active_page="machines",
        project=config.PROJECT_INFO,
        predictions=sorted(predictions, key=lambda x: x["machine_id"]),
        machine_ids=machine_ids,
        selected_id=selected_id,
        history_rows=history_rows,
        chart_filename=chart_filename,
    )


@app.route("/predictions", methods=["GET", "POST"])
def predictions_page():
    df = _load_featured_df()
    predictor = _get_predictor()
    machine_ids = sorted(df["machine_id"].unique().tolist())
    selected_id = request.values.get("machine_id", machine_ids[0] if machine_ids else "MCH-01")

    prediction_result: dict[str, Any]
    custom_mode = False

    if request.method == "POST" and request.form.get("action") == "custom_predict":
        custom_mode = True
        custom_id = request.form.get("custom_machine_id", "MCH-NEW-01").strip() or "MCH-NEW-01"
        hist_hours = float(request.form.get("history_hours", 12))
        temp_val = request.form.get("temperature", "").strip()
        vib_val = request.form.get("vibration", "").strip()
        load_val = request.form.get("load", "").strip()
        op_hours = float(request.form.get("operating_hours", 12))
        hrs_maint = float(request.form.get("hours_since_maintenance", 12))

        temp_missing = 1 if temp_val == "" else 0
        vib_missing = 1 if vib_val == "" else 0
        load_missing = 1 if load_val == "" else 0

        t_num = float(temp_val) if temp_val != "" else 54.0
        v_num = float(vib_val) if vib_val != "" else 2.2
        l_num = float(load_val) if load_val != "" else 65.0

        row = pd.Series(
            {
                "machine_id": custom_id,
                "machine_type": "Custom / New Unit",
                "operating_state": "running",
                "operating_hours": op_hours,
                "hours_since_maintenance": hrs_maint,
                "machine_usage_age": op_hours,
                "temperature": t_num,
                "vibration": v_num,
                "load": l_num,
                "temp_rolling_mean_12h": t_num,
                "temp_rolling_std_12h": 0.0,
                "vib_rolling_mean_6h": v_num,
                "vib_rolling_std_12h": 0.0,
                "load_rolling_max_12h": l_num,
                "temp_missing_flag": temp_missing,
                "vib_missing_flag": vib_missing,
                "load_missing_flag": load_missing,
                "recent_maintenance_flag": 1 if hrs_maint <= 6 else 0,
            }
        )
        prediction_result = predictor.predict_row(row, history_hours=hist_hours)
    elif request.method == "POST" and request.form.get("action") == "override":
        db.log_human_override(
            machine_id=request.form.get("override_machine_id", selected_id),
            original_risk_level=request.form.get("original_risk_level", "Unknown"),
            override_action=request.form.get("override_action", "Defer Inspection"),
            operator_name=request.form.get("operator_name", "Technician").strip() or "Technician",
            reason=request.form.get("reason", "Manual engineering judgment").strip() or "Manual judgment",
        )
        return redirect(url_for("history"))
    else:
        m_df = df[df["machine_id"] == selected_id].sort_values("timestamp")
        latest_row = m_df.iloc[-1]
        prediction_result = predictor.predict_row(latest_row, history_hours=float(len(m_df)))

    return render_template(
        "predictions.html",
        active_page="predictions",
        project=config.PROJECT_INFO,
        machine_ids=machine_ids,
        selected_id=selected_id,
        prediction=prediction_result,
        custom_mode=custom_mode,
    )


@app.route("/scheduling", methods=["GET", "POST"])
def scheduling():
    predictions = _get_latest_predictions()

    try:
        tech_hours = float(request.values.get("technician_hours", config.DEFAULT_TECHNICIAN_HOURS))
    except ValueError:
        tech_hours = float(config.DEFAULT_TECHNICIAN_HOURS)
    try:
        duration = float(request.values.get("inspection_duration", config.INSPECTION_DURATION_HOURS))
    except ValueError:
        duration = float(config.INSPECTION_DURATION_HOURS)

    schedule = schedule_inspections(predictions, technician_hours=tech_hours, inspection_duration=duration)
    comparisons = compare_capacity_policies(predictions, inspection_duration=duration)

    committed = False
    if request.method == "POST" and request.form.get("action") == "commit_schedule":
        for item in schedule["scheduled"]:
            db.log_inspection_decision(
                machine_id=item["machine_id"],
                predicted_probability=item["failure_probability"],
                risk_level=item["risk_level"],
                scheduled_flag=True,
                technician_hours_available=tech_hours,
                notes="Scheduled via Inspection Planner",
            )
        for item in schedule["unscheduled"][:5]:
            db.log_inspection_decision(
                machine_id=item["machine_id"],
                predicted_probability=item["failure_probability"],
                risk_level=item["risk_level"],
                scheduled_flag=False,
                technician_hours_available=tech_hours,
                notes="Deferred due to technician capacity",
            )
        committed = True

    return render_template(
        "scheduling.html",
        active_page="scheduling",
        project=config.PROJECT_INFO,
        schedule=schedule,
        comparisons=comparisons,
        committed=committed,
    )


@app.route("/evaluation")
def evaluation():
    _ensure_artifacts_ready()
    if _CACHE["experiment_data"] is None:
        with open(config.EXPERIMENT_LOG_PATH, "r", encoding="utf-8") as f:
            _CACHE["experiment_data"] = json.load(f)
    exp_data = _CACHE["experiment_data"]

    return render_template(
        "evaluation.html",
        active_page="evaluation",
        project=config.PROJECT_INFO,
        experiment=exp_data["experiment"],
        models=exp_data["models"],
    )


@app.route("/history")
def history():
    _ensure_artifacts_ready()
    event_filter = request.args.get("type", "ALL")
    events = db.get_recent_audit_events(limit=150)
    if event_filter != "ALL":
        events = [e for e in events if e["event_type"] == event_filter]

    overrides = db.get_human_overrides(limit=50)
    decisions = db.get_inspection_decisions(limit=50)

    return render_template(
        "history.html",
        active_page="history",
        project=config.PROJECT_INFO,
        events=events,
        overrides=overrides,
        decisions=decisions,
        event_filter=event_filter,
    )


@app.route("/replay")
def replay():
    df = _load_featured_df()
    machine_ids = sorted(df["machine_id"].unique().tolist())
    selected_id = request.args.get("machine_id", machine_ids[0] if machine_ids else "MCH-01")

    return render_template(
        "replay.html",
        active_page="replay",
        project=config.PROJECT_INFO,
        machine_ids=machine_ids,
        selected_id=selected_id,
    )


@app.route("/api/replay/<machine_id>")
def api_replay(machine_id: str):
    """Return a slice of historical records with live model predictions for offline replay."""
    df = _load_featured_df()
    m_df = df[df["machine_id"] == machine_id].sort_values("timestamp").reset_index(drop=True)
    if m_df.empty:
        return jsonify({"error": f"Machine {machine_id} not found", "records": []}), 404

    offset = max(0, int(request.args.get("offset", max(0, len(m_df) - 120))))
    limit = min(200, max(1, int(request.args.get("limit", 80))))
    subset = m_df.iloc[offset : offset + limit]

    predictor = _get_predictor()
    records = predictor.predict_batch(subset, history_offset=offset)

    return jsonify(
        {
            "machine_id": machine_id,
            "total_records": int(len(m_df)),
            "offset": offset,
            "records": records,
        }
    )


@app.route("/api/schedule")
def api_schedule():
    """JSON endpoint for live inspection schedule recalculation."""
    predictions = _get_latest_predictions()
    tech_hours = float(request.args.get("technician_hours", config.DEFAULT_TECHNICIAN_HOURS))
    duration = float(request.args.get("inspection_duration", config.INSPECTION_DURATION_HOURS))
    return jsonify(schedule_inspections(predictions, technician_hours=tech_hours, inspection_duration=duration))


if __name__ == "__main__":
    _ensure_artifacts_ready()
    app.run(host="127.0.0.1", port=5000, debug=False)
