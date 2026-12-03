"""API endpoint tests for the FastAPI Student Performance Prediction service."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Return a FastAPI TestClient with isolated SQLite monitoring storage."""
    monkeypatch.setenv("MONITORING_DB_PATH", str(tmp_path / "api_test_mon.db"))
    return TestClient(app)


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True


def test_model_info_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/model-info")
    assert resp.status_code == 200
    body = resp.json()
    assert "classifier" in body
    assert "regressor" in body
    assert "explainability_disclaimer" in body


def test_predict_single_valid_student(api_client: TestClient) -> None:
    payload = {
        "G1": 14,
        "G2": 15,
        "studytime": 3,
        "absences": 2,
        "failures": 0,
        "schoolsup": "no",
        "famsup": "yes",
    }
    resp = api_client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["predicted_g3"] <= 20.0
    assert body["predicted_category"] in {"At Risk", "Average", "Good", "Excellent"}
    assert body["class_probabilities"] is not None
    assert len(body["recommendations"]) >= 1
    assert "local_contributions" in body

    # Monitoring summary should record this prediction
    mon_resp = api_client.get("/monitoring/summary")
    assert mon_resp.status_code == 200
    assert mon_resp.json()["total_predictions"] == 1


def test_predict_rejects_invalid_grade_and_target_leakage(
    api_client: TestClient,
) -> None:
    # Out-of-range grade
    bad_grade = {"G1": 25, "G2": 12}
    assert api_client.post("/predict", json=bad_grade).status_code == 422

    # Target leakage (G3 forbidden by extra="forbid")
    leaked_payload = {"G1": 12, "G2": 13, "G3": 14}
    assert api_client.post("/predict", json=leaked_payload).status_code == 422


def test_predict_batch_students(api_client: TestClient) -> None:
    payload = {
        "students": [
            {"G1": 6, "G2": 6, "absences": 16, "failures": 2},
            {"G1": 17, "G2": 18, "absences": 0, "failures": 0},
        ]
    }
    resp = api_client.post("/predict/batch", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2


def test_prometheus_metrics_endpoint(api_client: TestClient) -> None:
    assert api_client.get("/health").status_code == 200
    assert (
        api_client.post(
            "/predict",
            json={"G1": 12, "G2": 13, "absences": 35, "failures": 0},
        ).status_code
        == 200
    )

    metrics_resp = api_client.get("/metrics")
    assert metrics_resp.status_code == 200
    text = metrics_resp.text
    assert "spp_http_requests_total" in text
    assert "spp_predictions_total" in text
    assert "spp_unusual_inputs_total" in text
    assert "spp_model_loaded" in text
