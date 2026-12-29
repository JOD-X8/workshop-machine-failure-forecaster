"""Model training pipeline: Usage-Age Baseline, Random Forest, and Logistic Regression."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from ml.evaluation import evaluate_model, plot_feature_importance, save_evaluation_results
from ml.feature_engineering import build_features_and_targets
from ml.generate_data import generate_synthetic_dataset
from ml.preprocessing import preprocess_sensor_data


class UsageAgeBaseline:
    """Simple threshold-based baseline using hours_since_maintenance."""

    def __init__(self, threshold_hours: float = 220.0, scale_hours: float = 320.0) -> None:
        self.threshold_hours = threshold_hours
        self.scale_hours = scale_hours

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "UsageAgeBaseline":
        # Derive threshold from positive training cases' median hours_since_maintenance
        pos = df.loc[y == 1, "hours_since_maintenance"]
        if not pos.empty:
            self.threshold_hours = float(np.clip(pos.quantile(0.35), 120.0, 320.0))
            self.scale_hours = float(max(self.threshold_hours * 1.4, 250.0))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        hrs = df["hours_since_maintenance"].to_numpy(dtype=float)
        # Smoothly map hours_since_maintenance to [0.02, 0.95] centered around threshold
        z = (hrs - self.threshold_hours) / 45.0
        prob_pos = np.clip(1.0 / (1.0 + np.exp(-z)), 0.01, 0.95)
        return np.column_stack([1.0 - prob_pos, prob_pos])


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = config.TRAIN_SPLIT_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Split at-risk observations chronologically without future leakage."""
    at_risk = df[df["is_at_risk_population"] == 1].copy()
    at_risk["timestamp"] = pd.to_datetime(at_risk["timestamp"])
    at_risk = at_risk.sort_values("timestamp").reset_index(drop=True)

    unique_ts = np.sort(at_risk["timestamp"].unique())
    split_idx = int(len(unique_ts) * train_ratio)
    cutoff_ts = pd.Timestamp(unique_ts[split_idx])

    train_df = at_risk[at_risk["timestamp"] < cutoff_ts].copy()
    test_df = at_risk[at_risk["timestamp"] >= cutoff_ts].copy()
    return train_df, test_df, cutoff_ts.isoformat()


def run_training_pipeline(regenerate_data: bool = False) -> dict[str, Any]:
    """Execute end-to-end data prep, training, evaluation, and model persistence."""
    if regenerate_data or not config.RAW_DATASET_PATH.exists():
        raw_df = generate_synthetic_dataset()
    else:
        raw_df = pd.read_csv(config.RAW_DATASET_PATH)

    processed_df = preprocess_sensor_data(raw_df)
    featured_df = build_features_and_targets(processed_df)

    train_df, test_df, cutoff_ts = chronological_split(featured_df)

    X_train = train_df[config.FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_df["target"].to_numpy(dtype=int)
    X_test = test_df[config.FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test_df["target"].to_numpy(dtype=int)

    # 1. Model A: Usage-Age Baseline
    baseline = UsageAgeBaseline().fit(train_df, y_train)
    baseline_probs = baseline.predict_proba(test_df)[:, 1]

    # 2. Model B: Random Forest Classifier (primary model)
    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_probs = rf_model.predict_proba(X_test)[:, 1]

    # 3. Model C: Logistic Regression with StandardScaler
    lr_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=config.RANDOM_SEED,
                ),
            ),
        ]
    )
    lr_model.fit(X_train, y_train)
    lr_probs = lr_model.predict_proba(X_test)[:, 1]

    # Persist models
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_model, config.RF_MODEL_PATH)
    joblib.dump(lr_model, config.LR_MODEL_PATH)

    # Feature importance chart
    importances = rf_model.feature_importances_
    plot_feature_importance(
        config.FEATURE_COLUMNS,
        importances,
        config.STATIC_CHARTS_DIR / "feature_importance.png",
    )
    importance_list = [
        {"feature": feat, "importance": round(float(imp), 4)}
        for feat, imp in sorted(
            zip(config.FEATURE_COLUMNS, importances), key=lambda x: x[1], reverse=True
        )
    ]

    # Evaluate all 3 models on the held-out future test period
    results = [
        evaluate_model("Usage-Age Baseline", "baseline", test_df, y_test, baseline_probs, threshold=0.5),
        evaluate_model("Random Forest", "random_forest", test_df, y_test, rf_probs, threshold=0.5),
        evaluate_model("Logistic Regression", "logistic_regression", test_df, y_test, lr_probs, threshold=0.5),
    ]

    experiment_meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "random_seed": config.RANDOM_SEED,
        "split_method": "chronological",
        "cutoff_timestamp": cutoff_ts,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_positive_rate": round(float(y_train.mean()), 4),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "baseline_threshold_hours": round(baseline.threshold_hours, 1),
        "feature_columns": config.FEATURE_COLUMNS,
        "feature_importances": importance_list,
    }
    save_evaluation_results(results, experiment_meta)

    with open(config.MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(experiment_meta, f, indent=2)

    return {"experiment": experiment_meta, "results": results}


if __name__ == "__main__":
    summary = run_training_pipeline(regenerate_data=True)
    for row in summary["results"]:
        print(
            f"{row['model_name']:20s} | P={row['precision']:.3f} R={row['recall']:.3f} "
            f"F1={row['f1_score']:.3f} PR-AUC={row['pr_auc']:.3f} FA/day={row['false_alarms_per_day']:.2f} "
            f"EventRec={row['event_level_recall']:.3f} Lead={row['avg_warning_lead_time_hours']:.1f}h"
        )
