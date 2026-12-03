"""Unit and integration tests for validated student performance prediction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from src.config import load_params
from src.data.preprocess import clean_and_prepare_dataframe
from src.data.validate_data import DataValidationError
from src.models.model_utils import save_model_bundle
from src.models.predict import StudentPerformancePredictor
from src.models.train import train_and_tune_model
from tests.test_data import _sample_uci_row


@pytest.fixture
def artifacts_fixture(tmp_path: Path) -> Path:
    """Train minimal valid classifier & regressor artifacts in tmp_path for fast tests."""
    base_profiles = [
        (6, 6, 6, 14, 2),
        (8, 8, 8, 10, 1),
        (11, 11, 11, 4, 0),
        (12, 13, 13, 3, 0),
        (15, 15, 15, 1, 0),
        (18, 19, 19, 0, 0),
    ]
    rows = [
        _sample_uci_row(
            sex="F" if idx == 0 else "M",
            age=16 + idx,
            G1=g1,
            G2=g2,
            G3=g3,
            absences=abs_cnt + idx,
            failures=fail_cnt,
        )
        for idx in range(2)
        for g1, g2, g3, abs_cnt, fail_cnt in base_profiles
    ]
    df = pd.DataFrame(rows)
    cleaned, _ = clean_and_prepare_dataframe(df)
    X_train = cleaned.drop(columns=["G3", "performance_category"])
    y_clf = cleaned["performance_category"]
    y_reg = cleaned["G3"]

    params = load_params()
    params["training"]["cv_folds"] = 2

    clf_pipe, clf_info = train_and_tune_model(
        X_train,
        y_clf,
        RandomForestClassifier(random_state=42),
        {"n_estimators": [10], "max_depth": [4]},
        "classification",
        "rf_clf",
        params,
    )
    reg_pipe, reg_info = train_and_tune_model(
        X_train,
        y_reg,
        RandomForestRegressor(random_state=42),
        {"n_estimators": [10], "max_depth": [4]},
        "regression",
        "rf_reg",
        params,
    )

    save_model_bundle(
        clf_pipe,
        tmp_path / "best_classifier.joblib",
        {**clf_info, "selected_model": "rf_clf", "model_version": "test_v1"},
    )
    save_model_bundle(
        reg_pipe,
        tmp_path / "best_regressor.joblib",
        {**reg_info, "selected_model": "rf_reg", "model_version": "test_v1"},
    )
    return tmp_path


def test_predict_one_valid_student(artifacts_fixture: Path) -> None:
    predictor = StudentPerformancePredictor(artifacts_dir=artifacts_fixture)
    record = _sample_uci_row(G1=15, G2=16, absences=2, studytime=3)
    record.pop("G3")

    result = predictor.predict_one(record)
    assert 0.0 <= result["predicted_g3"] <= 20.0
    assert result["predicted_category"] in {"At Risk", "Average", "Good", "Excellent"}
    assert result["class_probabilities"] is not None
    assert pytest.approx(sum(result["class_probabilities"].values()), abs=1e-2) == 1.0
    assert len(result["recommendations"]) >= 1
    assert len(result["top_classifier_features"]) == 5


def test_predict_with_partial_inputs_and_defaults(artifacts_fixture: Path) -> None:
    predictor = StudentPerformancePredictor(artifacts_dir=artifacts_fixture)
    partial_input = {
        "G1": 7,
        "G2": 6,
        "studytime": 1,
        "absences": 18,
        "failures": 2,
        "schoolsup": "no",
    }
    result = predictor.predict_one(partial_input, fill_optional_defaults=True)
    assert 0.0 <= result["predicted_g3"] <= 20.0
    assert any("absences" in rec.lower() or "failure" in rec.lower() for rec in result["recommendations"])


def test_predict_rejects_invalid_inputs_and_leakage(artifacts_fixture: Path) -> None:
    predictor = StudentPerformancePredictor(artifacts_dir=artifacts_fixture)

    # Out-of-range G1
    bad_grade = _sample_uci_row(G1=25)
    bad_grade.pop("G3")
    with pytest.raises(DataValidationError):
        predictor.predict_one(bad_grade)

    # Target leakage (G3 present in input)
    leaked = _sample_uci_row()
    with pytest.raises(ValueError, match="Target leakage"):
        predictor.predict_one(leaked)


def test_missing_artifact_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        StudentPerformancePredictor(artifacts_dir=tmp_path)
