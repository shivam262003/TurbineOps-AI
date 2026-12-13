"""FastAPI application exposing predictions, explanations and monitoring."""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from turbineops.config import ARTIFACT_DIR, BUNDLE_PATH, DATABASE_URL, SENSOR_FEATURES
from turbineops.database import initialize_database, recent_predictions, save_prediction
from turbineops.knowledge import answer_question
from turbineops.monitoring import compare_drift
from turbineops.schemas import AssistantRequest, BatchPredictionRequest, DriftRequest, ExplainRequest, SensorInput
from turbineops.service import explain_local_prediction, explain_shap_prediction, make_prediction


def _load_bundle():
    if not Path(BUNDLE_PATH).exists():
        return None
    # Only load artifacts created by this project from a trusted location.
    return joblib.load(BUNDLE_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database(DATABASE_URL)
    app.state.bundle = _load_bundle()
    yield


app = FastAPI(
    title="TurbineOps AI API",
    description="Historical-data demo for turbine yield, emissions, anomaly screening and ML monitoring.",
    version="1.0.0",
    lifespan=lifespan,
)


def _bundle_or_503(request: Request):
    bundle = getattr(request.app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Models are not trained yet. Run `python scripts/download_data.py` and `python scripts/train.py`.",
        )
    return bundle


@app.get("/health")
def health(request: Request):
    bundle = getattr(request.app.state, "bundle", None)
    return {
        "status": "ready" if bundle else "needs_training",
        "model_version": bundle["model_version"] if bundle else None,
    }


@app.get("/")
def root():
    return {"message": "TurbineOps AI API", "docs": "/docs", "health": "/health"}


@app.get("/api/v1/metadata")
def metadata(request: Request):
    bundle = _bundle_or_503(request)
    return {
        "model_version": bundle["model_version"],
        "trained_at_utc": bundle["trained_at_utc"],
        "features": bundle["features"],
        "targets": bundle["targets"],
        "feature_reference_ranges": bundle["feature_reference_ranges"],
        "data_summary": bundle["data_summary"],
        "metrics": bundle["metrics"],
        "feature_importance": bundle["feature_importance"],
    }


@app.post("/api/v1/predict")
def predict(payload: SensorInput, request: Request):
    bundle = _bundle_or_503(request)
    inputs = payload.model_dump()
    output = make_prediction(bundle, inputs)
    record_id = save_prediction(bundle["model_version"], inputs, output)
    output["prediction_record_id"] = record_id
    return output


@app.post("/api/v1/predict/batch")
def predict_batch(payload: BatchPredictionRequest, request: Request):
    bundle = _bundle_or_503(request)
    results = [make_prediction(bundle, row.model_dump()) for row in payload.readings]
    return {"count": len(results), "model_version": bundle["model_version"], "results": results}


@app.post("/api/v1/explain")
def explain(payload: ExplainRequest, request: Request):
    bundle = _bundle_or_503(request)
    values = payload.model_dump(exclude={"target"})
    try:
        return explain_local_prediction(bundle, payload.target, values)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/explain/shap")
def explain_shap(payload: ExplainRequest, request: Request):
    bundle = _bundle_or_503(request)
    values = payload.model_dump(exclude={"target"})
    try:
        return explain_shap_prediction(bundle, payload.target, values)
    except RuntimeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/monitoring/drift")
def drift(payload: DriftRequest, request: Request):
    bundle = _bundle_or_503(request)
    frame = pd.DataFrame([row.model_dump() for row in payload.readings], columns=SENSOR_FEATURES)
    try:
        return compare_drift(bundle["drift_reference"], frame)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/v1/predictions/recent")
def prediction_history(limit: int = 25):
    if limit < 1 or limit > 100:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 100")
    return {"results": recent_predictions(limit)}


@app.post("/api/v1/assistant/ask")
def assistant(payload: AssistantRequest):
    return answer_question(payload.question)
