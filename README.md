# TurbineOps AI

**Industrial intelligence demo for turbine yield, emissions, sensor anomalies and model monitoring.**

TurbineOps AI is an end-to-end portfolio project built around the public UCI Gas Turbine CO and NOx dataset. It demonstrates data validation, leakage-aware time-based model selection, regression, high-emission risk classification, unsupervised anomaly detection, empirical prediction intervals, explainability, drift monitoring, a REST API, a dashboard and prediction history.

> **Important:** This is a historical-data portfolio demo. It is not connected to a live turbine, it does not control equipment, it does not predict verified failures, and its high-emission flags are not regulatory compliance decisions.

## What it does

- Predicts turbine energy yield (`TEY`), carbon monoxide (`CO`) and nitrogen oxides (`NOX`) from eight sensor measurements.
- Compares a mean baseline, linear regression, Extra Trees and HistGradientBoosting.
- Uses chronological evaluation instead of random splitting.
- Estimates empirical 90% prediction intervals using a separate calibration year.
- Flags dataset-relative high-emission risk using the training-period 95th percentile.
- Detects unusual sensor combinations with Isolation Forest.
- Shows global permutation importance and local one-feature-at-a-time sensitivity, with optional SHAP attributions.
- Compares incoming sensor batches against training distributions using PSI.
- Serves predictions through FastAPI and displays them in Streamlit.
- Stores prediction history in SQLite locally or PostgreSQL in Docker Compose.
- Includes a retrieval assistant over project notes; optional local Ollama generation can be enabled.

## Dataset and research protocol

Dataset: [UCI Gas Turbine CO and NOx Emission Dataset](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set)  
DOI: `10.24432/C5WC95`  
License: CC BY 4.0. Please cite UCI when reusing the dataset.

The dataset has 36,733 hourly aggregated observations from one gas turbine in north-western Turkey, covering 2011–2015. The original files provide year-separated records in chronological order, but **do not include exact timestamps**. This application uses the year and row order; it never invents timestamps.

The eight API inputs are `AT`, `AP`, `AH`, `AFDP`, `GTEP`, `TIT`, `TAT` and `CDP`. The targets are `TEY`, `CO` and `NOX`. To keep a consistent inference schema, the same eight sensor inputs are used for all targets, and no target variable is fed into another target's model.

### Chronological experiment

| Period | Purpose |
|---|---|
| 2011–2012 | Fit candidate models |
| 2013 | Select candidate model using MAE |
| 2011–2013 | Fit the selected final model |
| 2014 | Calibrate empirical 90% prediction intervals |
| 2015 | Locked future-period test |

This is intentionally a forward-only design. The 2015 test set must not be used to tune models. The first three years are the model-development period and the last two years are kept for calibration/testing.

## Quick start (Windows PowerShell)

Use Python 3.10 or 3.11. The code is CPU-friendly; a GPU is not required.

```powershell
# 1. Open this folder in VS Code and create a virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install the project and developer tools
python -m pip install --upgrade pip
pip install -e ".[dev]"

# 3. Download and extract the official UCI data
python scripts/download_data.py

# 4. Train models and produce the evaluation report
python scripts/train.py

# 5. In terminal 1, start the API
uvicorn turbineops.api:app --reload

# 6. In terminal 2, start the dashboard
streamlit run dashboard/app.py
```

Open `http://localhost:8501` for the dashboard and `http://localhost:8000/docs` for interactive API documentation.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
python scripts/download_data.py
python scripts/train.py
uvicorn turbineops.api:app --reload
# In a second terminal:
streamlit run dashboard/app.py
```

### If automatic download is unavailable

Download the ZIP from the [official UCI dataset page](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set), then place `gt_2011.csv`, `gt_2012.csv`, `gt_2013.csv`, `gt_2014.csv` and `gt_2015.csv` inside `data/raw/`. Then run `python scripts/train.py`.

## Run with Docker Compose

Docker must be installed and running. Compose downloads the UCI data, trains the models, starts PostgreSQL, FastAPI and Streamlit.

```bash
docker compose up --build
```

Then open `http://localhost:8501` and `http://localhost:8000/docs`. Stop with `Ctrl+C`; remove the containers with `docker compose down`. To also delete the local PostgreSQL volume, use `docker compose down -v` (this deletes saved database history).

## Optional features

### SHAP

The default dashboard uses global permutation importance and a local one-feature-at-a-time sensitivity check. The local check is **not SHAP** and is not causal. To enable the optional SHAP permutation explainer in the dashboard and API, install:

```bash
pip install -e ".[explain]"
```

### MLflow experiment tracking

```bash
pip install -e ".[tracking]"
# PowerShell
$env:ENABLE_MLFLOW="1"
python scripts/train.py
# macOS / Linux
# ENABLE_MLFLOW=1 python scripts/train.py
mlflow ui
```

### Local Ollama RAG assistant

The knowledge assistant always supports retrieval over `knowledge_base/`. To add local LLM generation, install and run Ollama, pull a model that fits your machine, and set:

```powershell
$env:OLLAMA_MODEL="your-installed-model-name"
$env:OLLAMA_BASE_URL="http://localhost:11434"
uvicorn turbineops.api:app --reload
```

Inside Docker Compose, the API is configured to reach the host at `host.docker.internal`. You must set `OLLAMA_MODEL` in your environment before starting Compose. If Ollama is unavailable, the API falls back to retrieval-only mode.

## Project structure

```text
turbineops-ai/
├── data/raw/                 # Downloaded yearly UCI CSVs (not committed)
├── artifacts/                # Trained bundle and evaluation report (not committed)
├── dashboard/app.py          # Streamlit user interface
├── knowledge_base/           # Grounded assistant reference notes
├── scripts/
│   ├── download_data.py      # Fetch official dataset
│   └── train.py               # Train and evaluate the models
├── src/turbineops/
│   ├── api.py                 # FastAPI routes
│   ├── config.py              # Features and settings
│   ├── data.py                # Loading and validation
│   ├── database.py            # Prediction history
│   ├── knowledge.py           # Retrieval / optional Ollama generation
│   ├── modeling.py            # Model fitting and evaluation
│   ├── monitoring.py          # PSI and drift comparison
│   ├── schemas.py              # API input validation
│   └── service.py              # Inference and explanation logic
├── tests/                     # Automated tests
└── docs/                       # Architecture, model card and interview prep
```

## API examples

Health:

```bash
curl http://localhost:8000/health
```

Prediction:

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"AT":17.71,"AP":1013.07,"AH":77.87,"AFDP":3.93,"GTEP":25.56,"TIT":1081.43,"TAT":546.16,"CDP":12.06}'
```

Explain a TEY prediction:

```bash
curl -X POST http://localhost:8000/api/v1/explain \
  -H "Content-Type: application/json" \
  -d '{"target":"TEY","AT":17.71,"AP":1013.07,"AH":77.87,"AFDP":3.93,"GTEP":25.56,"TIT":1081.43,"TAT":546.16,"CDP":12.06}'
```

## Tests

```bash
pytest -q
```

## What the metrics mean

- **MAE:** average absolute prediction error, in the target's unit.
- **RMSE:** gives larger errors more weight.
- **R²:** comparison with a mean baseline; it can be negative on a future test period.
- **Interval coverage:** fraction of 2015 outcomes that fall inside the empirical 90% interval. It may differ from 90% under temporal shift.
- **Precision / recall / average precision:** evaluate the dataset-relative high-emission classifier. These metrics do not describe legal compliance.
- **PSI:** a feature-distribution change signal. It does not prove accuracy has degraded.

## Engineering decisions and limitations

1. Year is used for chronological splitting, not as a model feature.
2. Exact timestamps are not in the source data; the UI does not claim live streaming.
3. Anomaly detection is not failure prediction. Failure labels and maintenance histories are absent.
4. High-emission thresholds are based on the training-period 95th percentile, not permit limits.
5. Prediction intervals are calibrated on historical residuals; distribution shift can reduce their coverage.
6. SHAP is optional. The included default local explanation is a sensitivity check, not causal attribution.
7. The dataset represents one plant and one turbine, so transfer to other plants must be validated.
8. Do not use the system for actual plant operation, safety decisions or emissions compliance.

## Suggested next research step

To turn anomaly screening into defensible predictive maintenance, obtain a permitted dataset containing timestamps, turbine identifiers, maintenance work orders, alarms, verified failure events and repair outcomes. Then define a forecast horizon and evaluate precision-recall, lead time, false alarms per operating hour and performance across separate turbine units.
