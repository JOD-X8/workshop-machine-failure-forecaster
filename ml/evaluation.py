"""Model evaluation metrics, event-level recall, lead time, and charts (ML-10)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import config


def compute_event_level_metrics(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
) -> tuple[float, float, int, int]:
    """Compute event-level recall and average warning lead time (hours).

    A fault event in the test period is considered detected if at least one
    positive prediction (y_pred == 1) occurs for that machine within the 24
    operating hours preceding the fault (where target == 1).
    """
    eval_df = test_df[["machine_id", "timestamp", "operating_hours", "hours_to_next_fault", "target"]].copy()
    eval_df["y_pred"] = y_pred

    # Identify distinct fault events using approximate fault operating hour per machine
    pos_rows = eval_df[eval_df["target"] == 1].copy()
    if pos_rows.empty:
        return 0.0, 0.0, 0, 0

    pos_rows["fault_op_approx"] = (pos_rows["operating_hours"] + pos_rows["hours_to_next_fault"]).round(0)
    events = pos_rows.groupby(["machine_id", "fault_op_approx"])

    total_events = 0
    detected_events = 0
    lead_times: list[float] = []

    for _, group in events:
        total_events += 1
        alerts = group[group["y_pred"] == 1]
        if not alerts.empty:
            detected_events += 1
            # Earliest alert gives the maximum warning lead time in operating hours
            lead_times.append(float(alerts["hours_to_next_fault"].max()))

    event_recall = detected_events / total_events if total_events > 0 else 0.0
    avg_lead_time = float(np.mean(lead_times)) if lead_times else 0.0
    return round(event_recall, 4), round(avg_lead_time, 2), detected_events, total_events


def plot_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    output_path: Path,
) -> None:
    """Save a clean dark-themed confusion matrix PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 3.8), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(f"{model_name} Confusion Matrix", color="#e2e8f0", fontsize=11, pad=10)
    tick_marks = np.arange(2)
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(["No Fault", "Fault <=24h"], color="#cbd5e1", fontsize=9)
    ax.set_yticklabels(["No Fault", "Fault <=24h"], color="#cbd5e1", fontsize=9)
    ax.set_ylabel("Actual", color="#94a3b8", fontsize=9)
    ax.set_xlabel("Predicted", color="#94a3b8", fontsize=9)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#0f172a",
                fontsize=10,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    output_path: Path,
) -> None:
    """Save horizontal bar chart of Random Forest feature importances."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    order = np.argsort(importances)
    sorted_names = [feature_names[i] for i in order]
    sorted_vals = importances[order]

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    ax.barh(sorted_names, sorted_vals, color="#38bdf8", edgecolor="#0284c7")
    ax.set_title("Random Forest Feature Importance", color="#e2e8f0", fontsize=12, pad=10)
    ax.set_xlabel("Importance Score", color="#94a3b8", fontsize=9)
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")

    plt.tight_layout()
    plt.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def evaluate_model(
    model_name: str,
    slug: str,
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute all classification, PR-AUC, false-alarm, and event-level metrics."""
    y_pred = (y_prob >= threshold).astype(int)

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    pr_auc = float(average_precision_score(y_true, y_prob)) if np.sum(y_true) > 0 else 0.0

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    ts = pd.to_datetime(test_df["timestamp"])
    test_days = max(1.0, (ts.max() - ts.min()).total_seconds() / 86400.0)
    false_alarms_per_day = fp / test_days

    event_recall, avg_lead_time, detected_events, total_events = compute_event_level_metrics(
        test_df, y_pred
    )

    cm_path = config.CONFUSION_MATRICES_DIR / f"{slug}_cm.png"
    plot_confusion_matrix(cm, model_name, cm_path)

    # Also copy to static/charts for web display
    static_cm_path = config.STATIC_CHARTS_DIR / f"{slug}_cm.png"
    plot_confusion_matrix(cm, model_name, static_cm_path)

    return {
        "model_name": model_name,
        "slug": slug,
        "threshold": threshold,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "pr_auc": round(pr_auc, 4),
        "false_alarms_per_day": round(false_alarms_per_day, 2),
        "event_level_recall": event_recall,
        "avg_warning_lead_time_hours": avg_lead_time,
        "detected_events": detected_events,
        "total_test_events": total_events,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "test_days": round(test_days, 1),
    }


def save_evaluation_results(
    results: list[dict[str, Any]],
    experiment_meta: dict[str, Any],
) -> None:
    """Persist model comparison CSV and full experiment log JSON."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(config.MODEL_COMPARISON_PATH, index=False)

    payload = {
        "experiment": experiment_meta,
        "models": results,
    }
    with open(config.EXPERIMENT_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
