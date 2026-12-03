"""Prometheus metrics instrumentation for FastAPI HTTP requests and ML predictions."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

HTTP_REQUESTS_TOTAL = Counter(
    "spp_http_requests_total",
    "Total HTTP requests served by the Student Performance Prediction API.",
    ["method", "endpoint", "status_code"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "spp_http_request_duration_seconds",
    "HTTP request latency in seconds.",
    ["method", "endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

PREDICTIONS_TOTAL = Counter(
    "spp_predictions_total",
    "Total ML predictions served grouped by predicted tier and model version.",
    ["predicted_category", "model_version"],
)

PREDICTED_G3_HISTOGRAM = Histogram(
    "spp_predicted_g3_score",
    "Distribution of predicted final grades (G3 on 0-20 scale).",
    buckets=(0, 4, 8, 9.5, 10, 12, 13.5, 14, 16, 17, 20),
)

UNUSUAL_INPUTS_TOTAL = Counter(
    "spp_unusual_inputs_total",
    "Total requests flagged for statistically unusual input values.",
)

MODEL_LOADED_INFO = Gauge(
    "spp_model_loaded",
    "Indicates whether selected classification and regression pipelines are loaded.",
    ["classifier", "regressor", "version"],
)


def record_prediction_metrics(
    predicted_category: str,
    predicted_g3: float,
    model_version: str,
    is_unusual: bool,
) -> None:
    """Increment prediction counters and grade distribution histogram."""
    PREDICTIONS_TOTAL.labels(
        predicted_category=predicted_category,
        model_version=model_version,
    ).inc()
    PREDICTED_G3_HISTOGRAM.observe(float(predicted_g3))
    if is_unusual:
        UNUSUAL_INPUTS_TOTAL.inc()


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Return Prometheus exposition payload and content type."""
    return generate_latest(), CONTENT_TYPE_LATEST
