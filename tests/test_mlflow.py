"""Tests for MLflow URI resolution and SQLite experiment tracking configuration."""

from __future__ import annotations

from pathlib import Path

from mlflow.tracking import MlflowClient

from src.models.mlflow_tracking import get_or_create_experiment, resolve_mlflow_uris


def test_resolve_mlflow_uris_relative() -> None:
    uri, art_dir = resolve_mlflow_uris(
        tracking_uri="sqlite:///mlflow.db",
        artifact_root="./mlartifacts",
    )
    assert uri.startswith("sqlite:///")
    assert uri.endswith("mlflow.db")
    assert art_dir.exists()


def test_get_or_create_experiment_sqlite(tmp_path: Path) -> None:
    db_file = (tmp_path / "test_mlflow.db").resolve()
    art_dir = (tmp_path / "artifacts").resolve()
    art_dir.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{db_file.as_posix()}"

    client = MlflowClient(tracking_uri=uri)
    exp_id_1 = get_or_create_experiment(client, "Test-Experiment", art_dir)
    exp_id_2 = get_or_create_experiment(client, "Test-Experiment", art_dir)
    assert exp_id_1 == exp_id_2
