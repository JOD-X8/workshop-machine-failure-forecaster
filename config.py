"""Central configuration for Workshop Machine Failure Forecaster (ML-10)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_DATASET_PATH = RAW_DATA_DIR / "sensor_data_raw.csv"
PROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "sensor_data_processed.csv"
FEATURES_DATASET_PATH = PROCESSED_DATA_DIR / "features_dataset.csv"
DATASET_MANIFEST_PATH = DATA_DIR / "dataset_manifest.json"

MODELS_DIR = BASE_DIR / "models"
RF_MODEL_PATH = MODELS_DIR / "random_forest.joblib"
LR_MODEL_PATH = MODELS_DIR / "logistic_regression.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

RESULTS_DIR = BASE_DIR / "results"
CONFUSION_MATRICES_DIR = RESULTS_DIR / "confusion_matrices"
MODEL_COMPARISON_PATH = RESULTS_DIR / "model_comparison.csv"
EXPERIMENT_LOG_PATH = RESULTS_DIR / "experiment_log.json"
TEST_RESULTS_PATH = RESULTS_DIR / "test_results.txt"

STATIC_CHARTS_DIR = BASE_DIR / "static" / "charts"
DB_PATH = BASE_DIR / "database" / "workshop_forecaster.db"

# Reproducibility and simulation parameters
RANDOM_SEED = 42
NUM_MACHINES = 20
SIMULATION_DAYS = 180
PREDICTION_HORIZON_HOURS = 24
TRAIN_SPLIT_RATIO = 0.75  # Chronological split: first 75% train, last 25% test

# Inspection scheduler defaults
DEFAULT_TECHNICIAN_HOURS = 8
INSPECTION_DURATION_HOURS = 1

# Risk classification thresholds (configurable)
RISK_THRESHOLDS = {
    "low_max": 0.25,
    "medium_max": 0.50,
    "high_max": 0.75,
}

# Minimum history required before trusting predictions without an applicability warning
MIN_HISTORY_HOURS = 48

# Engineered feature columns used by ML models (strictly leakage-free)
FEATURE_COLUMNS = [
    "operating_hours",
    "hours_since_maintenance",
    "machine_usage_age",
    "temperature",
    "vibration",
    "load",
    "temp_rolling_mean_12h",
    "temp_rolling_std_12h",
    "vib_rolling_mean_6h",
    "vib_rolling_std_12h",
    "load_rolling_max_12h",
    "temp_missing_flag",
    "vib_missing_flag",
    "load_missing_flag",
    "recent_maintenance_flag",
]

PROJECT_INFO = {
    "name": "Workshop Machine Failure Forecaster",
    "code": "ML-10",
    "organization": "CYBERNAUT EDTECH",
    "domain": "Predictive Maintenance + Machine Learning + Uncertainty Estimation",
}
