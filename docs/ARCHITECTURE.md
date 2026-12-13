# Architecture

## Data flow

1. `scripts/download_data.py` downloads the original UCI ZIP and extracts its five yearly CSV files.
2. `turbineops.data` validates the expected sensor and target columns, numeric values and year labels.
3. `turbineops.modeling` selects a regression model per target using forward validation, fits the model on 2011-2013, calibrates residual intervals on 2014 and evaluates once on 2015.
4. The same training process fits two dataset-relative high-emission classifiers and an Isolation Forest sensor anomaly detector.
5. Models, feature reference ranges, calibration radii, global permutation importance and evaluation metrics are saved in one versioned Joblib bundle.
6. FastAPI loads the bundle and exposes prediction, batch prediction, local sensitivity, data-drift and knowledge-retrieval endpoints.
7. Streamlit calls the API and displays the results. Prediction requests are stored in SQLite locally or PostgreSQL in Docker Compose.

## Why the service is split this way

- `data.py` owns file parsing and data validation.
- `modeling.py` owns fitting and evaluation.
- `service.py` owns inference and explanations that can be called without HTTP.
- `api.py` only translates HTTP requests into service calls.
- `database.py` owns prediction history.
- `monitoring.py` owns PSI and reference distributions.
- `knowledge.py` owns document retrieval and optional local LLM generation.

This separation keeps business logic testable and avoids putting model training inside an API request.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service and model readiness |
| GET | `/api/v1/metadata` | Model versions, evaluation and feature references |
| POST | `/api/v1/predict` | One sensor reading |
| POST | `/api/v1/predict/batch` | Up to 500 readings |
| POST | `/api/v1/explain` | One-feature-at-a-time sensitivity and global importance |
| POST | `/api/v1/explain/shap` | Optional SHAP permutation attributions |
| POST | `/api/v1/monitoring/drift` | PSI for a batch of at least 30 readings |
| GET | `/api/v1/predictions/recent` | Recent prediction history |
| POST | `/api/v1/assistant/ask` | Retrieve project knowledge; optional Ollama generation |

## Production hardening still required

A real industrial deployment would need plant-approved data interfaces, identity and access management, secrets management, audit retention, network segmentation, load and resilience testing, model approval, site-specific validation, cybersecurity review, safety engineering and a human-governed operational workflow. This project intentionally does not connect to OT networks or control equipment.
