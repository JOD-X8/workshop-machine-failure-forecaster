"""Prediction engine with uncertainty estimation and applicability warnings (ML-10)."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config


def classify_risk(
    probability: float,
    thresholds: dict[str, float] | None = None,
) -> str:
    """Map predicted probability to a risk category using configurable thresholds."""
    t = thresholds or config.RISK_THRESHOLDS
    if probability < t["low_max"]:
        return "Low Risk"
    if probability < t["medium_max"]:
        return "Medium Risk"
    if probability < t["high_max"]:
        return "High Risk"
    return "Critical Risk"


class FailurePredictor:
    """Loads persisted Random Forest model and produces transparent predictions."""

    def __init__(self) -> None:
        self.model = None
        self.metadata: dict[str, Any] = {}
        self.load_artifacts()

    def load_artifacts(self) -> None:
        if config.RF_MODEL_PATH.exists():
            self.model = joblib.load(config.RF_MODEL_PATH)
        if config.MODEL_METADATA_PATH.exists():
            with open(config.MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

    def _compute_contributing_factors(
        self,
        row: pd.Series,
    ) -> list[dict[str, Any]]:
        """Identify transparent sensor-based factors weighted by model importances."""
        importances = {
            item["feature"]: item["importance"]
            for item in self.metadata.get("feature_importances", [])
        }
        factors: list[dict[str, Any]] = []

        checks = [
            (
                "vibration",
                float(row.get("vibration", 0.0)),
                3.5,
                f"Vibration at {float(row.get('vibration', 0.0)):.2f} mm/s",
            ),
            (
                "vib_rolling_mean_6h",
                float(row.get("vib_rolling_mean_6h", 0.0)),
                3.2,
                f"6h avg vibration at {float(row.get('vib_rolling_mean_6h', 0.0)):.2f} mm/s",
            ),
            (
                "temperature",
                float(row.get("temperature", 0.0)),
                65.0,
                f"Temperature at {float(row.get('temperature', 0.0)):.1f} °C",
            ),
            (
                "hours_since_maintenance",
                float(row.get("hours_since_maintenance", 0.0)),
                180.0,
                f"{float(row.get('hours_since_maintenance', 0.0)):.0f} operating hours since maintenance",
            ),
            (
                "load_rolling_max_12h",
                float(row.get("load_rolling_max_12h", 0.0)),
                85.0,
                f"12h peak load at {float(row.get('load_rolling_max_12h', 0.0)):.1f}%",
            ),
        ]

        for feat_name, value, ref_threshold, description in checks:
            imp = importances.get(feat_name, 0.05)
            elevated = value >= ref_threshold
            factors.append(
                {
                    "feature": feat_name,
                    "description": description,
                    "importance": round(imp, 3),
                    "elevated": elevated,
                }
            )

        # Sort elevated factors first, then by model feature importance
        factors.sort(key=lambda x: (x["elevated"], x["importance"]), reverse=True)
        return factors[:4]

    def predict_row(
        self,
        row: pd.Series,
        history_hours: float | None = None,
        thresholds: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Generate a failure risk prediction for a single machine observation."""
        machine_id = str(row.get("machine_id", "UNKNOWN"))
        operating_state = str(row.get("operating_state", "running"))

        missing_flags = [
            int(row.get("temp_missing_flag", 0)),
            int(row.get("vib_missing_flag", 0)),
            int(row.get("load_missing_flag", 0)),
        ]
        missing_count = sum(missing_flags)
        if missing_count == 0:
            data_quality = "Good"
        elif missing_count < 3:
            data_quality = f"Degraded ({missing_count} sensor(s) imputed)"
        else:
            data_quality = "Poor (All sensors missing/imputed)"

        # Check history length for applicability warning (AT-02)
        if history_hours is None:
            history_hours = float(row.get("machine_usage_age", row.get("operating_hours", 0.0)))

        warnings: list[str] = []
        if history_hours < config.MIN_HISTORY_HOURS:
            warnings.append(
                f"New machine or insufficient history ({history_hours:.1f}h < {config.MIN_HISTORY_HOURS}h). "
                "Model estimate has high uncertainty; do not treat as guaranteed."
            )
        if missing_count > 0:
            warnings.append(
                "Missing sensor readings were causally imputed; prediction reliability is reduced."
            )
        if operating_state == "faulted":
            warnings.append(
                "Machine is currently in faulted/offline state and excluded from active at-risk population."
            )

        if self.model is None:
            return {
                "machine_id": machine_id,
                "failure_probability": 0.0,
                "uncertainty_std": 0.0,
                "risk_level": "Low Risk",
                "prediction_horizon": f"Next {config.PREDICTION_HORIZON_HOURS} operating hours",
                "contributing_factors": [],
                "data_quality_status": data_quality,
                "applicability_warning": "Model artifact not found. Run training pipeline first.",
                "disclaimer": "Model estimate only; never guarantees failure prevention.",
            }

        X = np.array([[float(row.get(col, 0.0)) for col in config.FEATURE_COLUMNS]], dtype=float)
        prob = float(self.model.predict_proba(X)[0, 1])

        # Tree-ensemble disagreement as transparent uncertainty estimate
        tree_probs = [float(tree.predict_proba(X)[0, 1]) for tree in self.model.estimators_]
        uncertainty_std = float(np.std(tree_probs))

        risk_level = classify_risk(prob, thresholds)
        factors = self._compute_contributing_factors(row)

        return {
            "machine_id": machine_id,
            "machine_type": str(row.get("machine_type", "Workshop Unit")),
            "operating_state": operating_state,
            "operating_hours": round(float(row.get("operating_hours", 0.0)), 1),
            "hours_since_maintenance": round(float(row.get("hours_since_maintenance", 0.0)), 1),
            "temperature": round(float(row.get("temperature", 0.0)), 1),
            "vibration": round(float(row.get("vibration", 0.0)), 2),
            "load": round(float(row.get("load", 0.0)), 1),
            "failure_probability": round(prob, 4),
            "failure_probability_pct": round(prob * 100.0, 1),
            "uncertainty_std": round(uncertainty_std, 4),
            "prediction_interval": (
                f"{max(0.0, (prob - uncertainty_std) * 100):.1f}% – "
                f"{min(100.0, (prob + uncertainty_std) * 100):.1f}%"
            ),
            "risk_level": risk_level,
            "prediction_horizon": f"Next {config.PREDICTION_HORIZON_HOURS} operating hours",
            "contributing_factors": factors,
            "data_quality_status": data_quality,
            "applicability_warning": " ".join(warnings) if warnings else "Within model applicability domain.",
            "has_warning": len(warnings) > 0,
            "disclaimer": "Model probability estimate only; not a guarantee of failure or prevention.",
        }

    def predict_latest_all(self, featured_df: pd.DataFrame) -> list[dict[str, Any]]:
        """Predict failure risk for the latest observation of every machine."""
        counts = featured_df.groupby("machine_id").size().to_dict()
        latest = featured_df.sort_values("timestamp").groupby("machine_id", as_index=False).tail(1)
        results = []
        for _, row in latest.iterrows():
            m_id = str(row["machine_id"])
            hist_hours = float(counts.get(m_id, 0))
            results.append(self.predict_row(row, history_hours=hist_hours))
        results.sort(key=lambda r: r["failure_probability"], reverse=True)
        return results

    def predict_batch(
        self,
        df_subset: pd.DataFrame,
        history_offset: int = 0,
        thresholds: dict[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        """Vectorized batch prediction for fast offline replay."""
        if df_subset.empty or self.model is None:
            return []

        X = df_subset[config.FEATURE_COLUMNS].to_numpy(dtype=float)
        probs = self.model.predict_proba(X)[:, 1]
        records: list[dict[str, Any]] = []

        for i, (_, row) in enumerate(df_subset.iterrows()):
            prob = float(probs[i])
            risk_level = classify_risk(prob, thresholds)
            missing_count = (
                int(row.get("temp_missing_flag", 0))
                + int(row.get("vib_missing_flag", 0))
                + int(row.get("load_missing_flag", 0))
            )
            if missing_count == 0:
                dq = "Good"
            elif missing_count < 3:
                dq = f"Degraded ({missing_count} sensor(s) imputed)"
            else:
                dq = "Poor (All sensors missing/imputed)"

            hist_hours = float(history_offset + i + 1)
            warn = (
                f"Limited history ({hist_hours:.0f}h < {config.MIN_HISTORY_HOURS}h)."
                if hist_hours < config.MIN_HISTORY_HOURS
                else "Within model applicability domain."
            )

            records.append(
                {
                    "step": int(history_offset + i + 1),
                    "timestamp": str(row["timestamp"]),
                    "operating_hours": round(float(row["operating_hours"]), 1),
                    "hours_since_maintenance": round(float(row["hours_since_maintenance"]), 1),
                    "temperature": round(float(row["temperature"]), 1),
                    "vibration": round(float(row["vibration"]), 2),
                    "load": round(float(row["load"]), 1),
                    "maintenance_event": int(row["maintenance_event"]),
                    "fault_event": int(row["fault_event"]),
                    "operating_state": str(row["operating_state"]),
                    "failure_probability_pct": round(prob * 100.0, 1),
                    "risk_level": risk_level,
                    "data_quality_status": dq,
                    "applicability_warning": warn,
                }
            )
        return records
