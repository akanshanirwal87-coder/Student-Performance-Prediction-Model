"""FastAPI REST service for Student Performance Prediction, Explainability, and Monitoring."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, status

from src.config import get_logger, load_model_config, load_params, resolve_project_path
from src.data.validate_data import DataValidationError
from src.models.explain import CAUSALITY_DISCLAIMER, explain_single_prediction
from src.models.predict import StudentPerformancePredictor
from src.monitoring.prediction_monitor import (
    compute_monitoring_summary,
    log_prediction_event,
)
from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    PredictionResponse,
    StudentFeaturesInput,
)

logger = get_logger(__name__)

app = FastAPI(
    title="Student Performance Prediction API",
    description=(
        "REST API for predicting student final grades (G3) and performance tiers "
        "(`At Risk`, `Average`, `Good`, `Excellent`) with input validation, local "
        "explainability, and SQLite prediction monitoring."
    ),
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_predictor() -> StudentPerformancePredictor:
    """Load and cache the trained StudentPerformancePredictor."""
    return StudentPerformancePredictor()


@app.get("/health", tags=["System"])
def health_check() -> dict[str, Any]:
    """Return service health and loaded model metadata."""
    try:
        predictor = get_predictor()
        return {
            "status": "ok",
            "models_loaded": True,
            "classifier": predictor.classifier_meta.get("selected_model", "best_classifier"),
            "regressor": predictor.regressor_meta.get("selected_model", "best_regressor"),
            "version": predictor.classifier_meta.get("model_version", "v1"),
        }
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model artifacts unavailable: {exc}",
        ) from exc


@app.get("/model-info", tags=["Models"])
def model_info(
    predictor: StudentPerformancePredictor = Depends(get_predictor),
) -> dict[str, Any]:
    """Return active model registry metadata and evaluation summary."""
    cfg = load_model_config()
    eval_dir = resolve_project_path(cfg["paths"]["evaluation_dir"])
    eval_path = eval_dir / "evaluation_metrics.json"
    eval_summary = (
        json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    )
    return {
        "classifier": predictor.classifier_meta,
        "regressor": predictor.regressor_meta,
        "evaluation_summary": eval_summary,
        "explainability_disclaimer": CAUSALITY_DISCLAIMER,
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
def predict_student(
    payload: StudentFeaturesInput,
    predictor: StudentPerformancePredictor = Depends(get_predictor),
) -> PredictionResponse:
    """Predict final grade (G3) and performance tier for a single student record."""
    record = payload.model_dump()
    try:
        result = predictor.predict_one(record)
        log_prediction_event(record, result)
        explanation = explain_single_prediction(record, predictor.regressor)
    except (DataValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return PredictionResponse(
        **result,
        explainability_disclaimer=explanation["disclaimer"],
        local_contributions=explanation.get("local_contributions", []),
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Predictions"])
def predict_batch_students(
    payload: BatchPredictionRequest,
    predictor: StudentPerformancePredictor = Depends(get_predictor),
) -> BatchPredictionResponse:
    """Predict performance for a batch of 1 to 100 validated student records."""
    records = [item.model_dump() for item in payload.students]
    try:
        results = predictor.predict_batch(records)
    except (DataValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    responses: list[PredictionResponse] = []
    for record, res in zip(records, results):
        log_prediction_event(record, res)
        explanation = explain_single_prediction(record, predictor.regressor)
        responses.append(
            PredictionResponse(
                **res,
                explainability_disclaimer=explanation["disclaimer"],
                local_contributions=explanation.get("local_contributions", []),
            )
        )
    return BatchPredictionResponse(count=len(responses), predictions=responses)


@app.get("/monitoring/summary", tags=["Monitoring"])
def monitoring_summary() -> dict[str, Any]:
    """Return live prediction counts, unusual input alerts, and drift status."""
    params = load_params()
    train_path = resolve_project_path(params["data"]["processed_dir"]) / "train.csv"
    ref_df = pd.read_csv(train_path) if train_path.exists() else None
    return compute_monitoring_summary(reference_df=ref_df)
