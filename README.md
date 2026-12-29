# Workshop Machine Failure Forecaster (ML-10)

**Organization:** CYBERNAUT EDTECH  
**Domain:** Predictive Maintenance + Machine Learning + Uncertainty Estimation  
**Mode:** Advisory Decision Support Only (never automatically stops or controls machinery)

---

## 1. Overview & Architecture

The **Workshop Machine Failure Forecaster** is a local, end-to-end predictive maintenance web application built with Python, Flask, Scikit-learn, Pandas, NumPy, Matplotlib, SQLite, HTML5, CSS3, and Vanilla JavaScript.

It predicts whether a workshop machine is likely to experience a fault within the **next 24 operating hours**, quantifies prediction uncertainty and data quality, and schedules inspections under limited technician capacity.

### Architecture Layers
- **Data Generation (`ml/generate_data.py`)**: Produces a reproducible 180-day hourly synthetic dataset across 20 machines (`data/raw/sensor_data_raw.csv`) and documents rules in `data/dataset_manifest.json`.
- **Causal Preprocessing (`ml/preprocessing.py`)**: Creates missing-sensor indicator flags before imputation and applies strictly causal forward-fill within each maintenance cycle (no future leakage).
- **Feature Engineering (`ml/feature_engineering.py`)**: Computes rolling temperature, vibration, and load statistics strictly within `(machine_id, cycle_id)` boundaries so maintenance resets are never misinterpreted as gradual improvement. Excludes already-faulted and right-censored unknown-horizon rows from the at-risk population.
- **ML Training & Evaluation (`ml/train_models.py`, `ml/evaluation.py`)**: Compares a Usage-Age Baseline, Random Forest Classifier (`models/random_forest.joblib`), and Logistic Regression (`models/logistic_regression.joblib`) using a chronological 75%/25% split.
- **Prediction & Uncertainty Engine (`ml/prediction.py`)**: Returns failure probability, tree-ensemble uncertainty interval, risk classification (`Low`, `Medium`, `High`, `Critical`), top contributing factors, data-quality status, and applicability warnings for new machines or missing sensors.
- **Inspection Scheduler (`ml/scheduler.py`)**: Ranks eligible machines by predicted failure risk, assigns inspections within available technician hours, and estimates missed-event trade-offs.
- **SQLite Audit Layer (`database/db.py`)**: Persists maintenance resets, recorded faults, inspection decisions, and human overrides in `database/workshop_forecaster.db`.
- **Flask Web Dashboard (`app.py`, `templates/`, `static/`)**: 7 interactive pages including Overview Dashboard, Machine Monitoring, Failure Prediction, Inspection Scheduling, Model Evaluation, Maintenance & Event History, and Offline Replay.

---

## 2. Setup & Installation

```powershell
pip install -r requirements.txt
```

Dependencies (`requirements.txt`): `Flask`, `Jinja2`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `joblib`, `pytest`.

---

## 3. Dataset Generation & Model Training

Run the training pipeline (which also generates the raw dataset, processed features, confusion matrices, and evaluation logs):

```powershell
python -m ml.train_models
```

### Synthetic Dataset Rules (`RANDOM_SEED = 42`)
- **20 machines** (`MCH-01` to `MCH-20`) across 4 industrial types (`CNC Lathe`, `Milling Unit`, `Hydraulic Press`, `Grinding Station`) and 3 shift patterns (`continuous_24h`, `two_shift_16h`, `day_shift_10h`).
- **180 days** at hourly resolution (`86,400` total records).
- Latent mechanical wear accumulates with operating hours and load, driving temperature and vibration upward.
- Transient sensor spikes (1.5% probability) simulate false alarms without failure.
- Maintenance events (`maintenance_event = 1`) reset latent wear and sensor baselines.
- Random missing sensor readings (~2–2.5% per channel + 0.5% full dropouts) and right-censoring (`censoring_flag = 1`) in the final 24 hours.

---

## 4. Experiment Configuration & Evaluation Results

- **Random Seed:** `42`
- **Split Method:** Chronological (first 75% timestamps for training, last 25% future timestamps for testing)
- **Saved Results:** `results/model_comparison.csv`, `results/experiment_log.json`, `results/confusion_matrices/`

| Model | Precision | Recall | F1-Score | PR-AUC | False Alarms / Day | Event-Level Recall | Avg Lead Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Usage-Age Baseline** | 0.062 | 0.869 | 0.116 | 0.049 | 115.95 | 92.3% | 21.7h |
| **Random Forest** | 0.058 | 0.220 | 0.092 | **0.055** | **31.58** | 61.5% | 18.8h |
| **Logistic Regression** | 0.051 | 0.884 | 0.096 | 0.049 | 147.31 | 100.0% | 23.6h |

---

## 5. Running the Web Application

```powershell
python app.py
```

Open in your browser:
- **URL:** `http://127.0.0.1:5000`

---

## 6. Automated & Acceptance Tests

Run the full Pytest suite:

```powershell
python -m pytest tests -v
```

Latest saved results (`results/test_results.txt`): **10 passed**
- `AT-01` (`test_at01_maintenance_reset_boundary`): Verifies maintenance resets increment `cycle_id`, reset `hours_since_maintenance` to `0.0`, and isolate post-maintenance rolling vibration.
- `AT-02` (`test_at02_new_machine_applicability_warning`): Verifies new machines (`< 48h` history) trigger an applicability warning and never claim certainty.
- `AT-03` (`test_at03_reduced_technician_capacity`): Verifies reducing technician hours recalculates scheduled vs. unscheduled machines and missed-event trade-offs.
- End-to-end tests verify all 7 Flask routes and JSON APIs return HTTP 200.

---

## 7. Known Limitations

1. **Synthetic Telemetry:** Trained on simulated workshop sensor patterns rather than physical factory PLC/SCADA logs.
2. **Severe Class Imbalance:** Rare fault events (~1–2% positive window rate) result in modest point-level precision; event-level recall and PR-AUC are more informative for maintenance planning.
3. **Hourly Granularity:** Sub-hour sudden mechanical shocks cannot be detected with 1-hour sampling.
4. **Advisory Scope:** Predictions are statistical estimates and never guarantee failure prevention.

---

## 8. AI-Assisted Development Disclosure Template

- **Project:** Workshop Machine Failure Forecaster (ML-10)
- **AI Assistance Used:** Code scaffolding, synthetic data simulation design, and UI template generation were assisted by an AI coding assistant.
- **Human Verification:** All dataset rules, leakage-prevention logic, model evaluation metrics, acceptance tests (`AT-01` to `AT-03`), and dashboard behaviors were executed and verified locally on the project codebase.
