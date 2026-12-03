"""End-to-end isolated integration test for the full ML pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.config import load_model_config, load_params
from src.data.preprocess import run_preprocessing
from src.data.validate_data import validate_raw_file
from src.features.build_features import run_feature_engineering
from src.models.evaluate import evaluate_all_models
from src.models.predict import StudentPerformancePredictor
from src.models.train import train_all_models
from src.monitoring.prediction_monitor import (
    compute_monitoring_summary,
    log_prediction_event,
)
from tests.test_data import _sample_uci_row


def test_full_pipeline_end_to_end_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify validate -> preprocess -> features -> train -> evaluate -> predict -> monitor."""
    raw_csv = tmp_path / "student-mat.csv"
    proc_dir = tmp_path / "processed"
    art_dir = tmp_path / "artifacts"
    fig_dir = tmp_path / "figures"
    eval_dir = tmp_path / "evaluation"
    mon_db = tmp_path / "monitoring.db"

    # Build 24 distinct rows covering all 4 categories so 2-fold stratified CV is exact
    rows = []
    profiles = [
        (5, 5, 5, 16, 2),
        (8, 8, 8, 12, 1),
        (11, 11, 11, 4, 0),
        (12, 13, 13, 3, 0),
        (15, 15, 15, 1, 0),
        (18, 19, 19, 0, 0),
    ]
    for copy_idx in range(4):
        for g1, g2, g3, abs_cnt, fail_cnt in profiles:
            rows.append(
                _sample_uci_row(
                    sex="F" if copy_idx % 2 == 0 else "M",
                    age=15 + copy_idx,
                    G1=g1,
                    G2=g2,
                    G3=g3,
                    absences=abs_cnt + copy_idx,
                    failures=fail_cnt,
                )
            )
    pd.DataFrame(rows).to_csv(raw_csv, sep=";", index=False)

    # Create isolated params.yaml and model_config.yaml inside tmp_path
    params = load_params()
    params["data"]["raw_file"] = str(raw_csv)
    params["data"]["processed_dir"] = str(proc_dir)
    params["data"]["test_size"] = 0.25
    params["training"]["cv_folds"] = 2
    params["training"]["decision_tree"] = {
        "max_depth": [3],
        "min_samples_split": [2],
        "min_samples_leaf": [1],
    }
    params["training"]["random_forest"] = {
        "n_estimators": [10],
        "max_depth": [4],
        "min_samples_split": [2],
        "min_samples_leaf": [1],
    }
    params_path = tmp_path / "params.yaml"
    params_path.write_text(yaml.safe_dump(params), encoding="utf-8")

    cfg = load_model_config()
    cfg["paths"]["raw_data"] = str(raw_csv)
    cfg["paths"]["processed_dir"] = str(proc_dir)
    cfg["paths"]["artifacts_dir"] = str(art_dir)
    cfg["paths"]["figures_dir"] = str(fig_dir)
    cfg["paths"]["evaluation_dir"] = str(eval_dir)
    cfg["paths"]["monitoring_db"] = str(mon_db)
    cfg_path = tmp_path / "model_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    monkeypatch.setenv("PARAMS_PATH", str(params_path))
    monkeypatch.setenv("CONFIG_PATH", str(cfg_path))
    monkeypatch.setenv("MONITORING_DB_PATH", str(mon_db))

    # Execute full pipeline stages
    val_report = validate_raw_file(input_path=raw_csv, report_path=eval_dir / "val.json")
    assert val_report.is_valid is True

    prep_summary = run_preprocessing(input_path=raw_csv, processed_dir=proc_dir)
    assert prep_summary["train_rows"] + prep_summary["test_rows"] == 24

    feat_summary = run_feature_engineering(processed_dir=proc_dir)
    assert feat_summary["transformed_feature_count"] > 10

    train_summary = train_all_models(processed_dir=proc_dir, artifacts_dir=art_dir, model_version="int_v1")
    assert len(train_summary["models"]) == 4

    eval_summary = evaluate_all_models(processed_dir=proc_dir, artifacts_dir=art_dir, model_version="int_v1")
    assert eval_summary["classification"]["selected_model"] in {
        "decision_tree_classifier",
        "random_forest_classifier",
    }
    assert (art_dir / "best_classifier.joblib").exists()
    assert (art_dir / "best_regressor.joblib").exists()
    assert (eval_dir / "model_selection_report.md").exists()

    # Predict & Monitor
    predictor = StudentPerformancePredictor(artifacts_dir=art_dir)
    sample_input = _sample_uci_row(G1=15, G2=16, absences=2)
    sample_input.pop("G3")
    pred = predictor.predict_one(sample_input)
    assert 0.0 <= pred["predicted_g3"] <= 20.0

    log_prediction_event(sample_input, pred, db_path=mon_db)
    mon_summary = compute_monitoring_summary(db_path=mon_db)
    assert mon_summary["total_predictions"] == 1
    assert json.loads((art_dir / "model_registry.json").read_text(encoding="utf-8"))["active_version"] == "int_v1"
