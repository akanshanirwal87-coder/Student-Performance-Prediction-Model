"""Unit and integration tests for model training, evaluation, and artifact generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import load_params
from src.data.preprocess import clean_and_prepare_dataframe, split_train_test
from src.models.evaluate import evaluate_classifier, evaluate_regressor
from src.models.model_utils import extract_feature_importances, load_model_bundle, save_model_bundle
from src.models.train import train_and_tune_model
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from tests.test_data import _sample_uci_row


@pytest.fixture
def train_test_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Build a small reproducible dataset split covering all 4 performance categories."""
    rows = []
    # Create 24 varied records across categories so CV folds work reliably
    grade_profiles = [
        (5, 5, 5, 16, 2),
        (7, 7, 7, 12, 1),
        (8, 8, 8, 10, 1),
        (10, 10, 10, 4, 0),
        (11, 11, 11, 3, 0),
        (12, 12, 12, 2, 0),
        (14, 14, 14, 1, 0),
        (15, 15, 15, 2, 0),
        (16, 16, 16, 0, 0),
        (17, 18, 18, 0, 0),
        (18, 19, 19, 0, 0),
        (19, 19, 20, 0, 0),
    ]
    for idx in range(2):
        for g1, g2, g3, abs_cnt, fail_cnt in grade_profiles:
            rows.append(
                _sample_uci_row(
                    sex="F" if idx == 0 else "M",
                    G1=g1,
                    G2=g2,
                    G3=g3,
                    absences=abs_cnt + idx,
                    failures=fail_cnt,
                    studytime=(idx % 4) + 1,
                )
            )
    df = pd.DataFrame(rows)
    cleaned, _ = clean_and_prepare_dataframe(df)
    train_df, test_df = split_train_test(cleaned, test_size=0.25, random_state=42)
    X_train = train_df.drop(columns=["G3", "performance_category"])
    X_test = test_df.drop(columns=["G3", "performance_category"])
    return (
        X_train,
        X_test,
        train_df["performance_category"],
        test_df["performance_category"],
        train_df["G3"],
        test_df["G3"],
    )


def test_train_and_evaluate_classifiers(train_test_splits: tuple) -> None:
    X_train, X_test, y_train_clf, y_test_clf, _, _ = train_test_splits
    params = load_params()
    params["training"]["cv_folds"] = 2

    dt_pipe, dt_info = train_and_tune_model(
        X_train=X_train,
        y_train=y_train_clf,
        estimator=DecisionTreeClassifier(random_state=42),
        param_grid={"max_depth": [3, 5], "min_samples_split": [2]},
        task_type="classification",
        model_name="dt_clf_test",
        params=params,
    )
    rf_pipe, rf_info = train_and_tune_model(
        X_train=X_train,
        y_train=y_train_clf,
        estimator=RandomForestClassifier(random_state=42),
        param_grid={"n_estimators": [10], "max_depth": [5]},
        task_type="classification",
        model_name="rf_clf_test",
        params=params,
    )

    dt_metrics = evaluate_classifier(dt_pipe, X_test, y_test_clf)
    rf_metrics = evaluate_classifier(rf_pipe, X_test, y_test_clf)

    assert 0.0 <= dt_metrics["accuracy"] <= 1.0
    assert 0.0 <= rf_metrics["f1_weighted"] <= 1.0
    assert "confusion_matrix" in rf_metrics
    assert dt_info["algorithm"] == "DecisionTreeClassifier"
    assert rf_info["algorithm"] == "RandomForestClassifier"


def test_train_and_evaluate_regressors(train_test_splits: tuple) -> None:
    X_train, X_test, _, _, y_train_reg, y_test_reg = train_test_splits
    params = load_params()
    params["training"]["cv_folds"] = 2

    dt_pipe, _ = train_and_tune_model(
        X_train=X_train,
        y_train=y_train_reg,
        estimator=DecisionTreeRegressor(random_state=42),
        param_grid={"max_depth": [3, 5]},
        task_type="regression",
        model_name="dt_reg_test",
        params=params,
    )
    rf_pipe, _ = train_and_tune_model(
        X_train=X_train,
        y_train=y_train_reg,
        estimator=RandomForestRegressor(random_state=42),
        param_grid={"n_estimators": [10], "max_depth": [5]},
        task_type="regression",
        model_name="rf_reg_test",
        params=params,
    )

    dt_metrics = evaluate_regressor(dt_pipe, X_test, y_test_reg)
    rf_metrics = evaluate_regressor(rf_pipe, X_test, y_test_reg)
    assert dt_metrics["mae"] >= 0.0
    assert rf_metrics["rmse"] >= 0.0
    assert "r2" in rf_metrics


def test_save_load_bundle_and_feature_importance(
    tmp_path: Path, train_test_splits: tuple
) -> None:
    X_train, _, y_train_clf, _, _, _ = train_test_splits
    params = load_params()
    params["training"]["cv_folds"] = 2

    pipe, info = train_and_tune_model(
        X_train=X_train,
        y_train=y_train_clf,
        estimator=RandomForestClassifier(random_state=42),
        param_grid={"n_estimators": [10], "max_depth": [4]},
        task_type="classification",
        model_name="rf_bundle_test",
        params=params,
    )
    saved_path = save_model_bundle(pipe, tmp_path / "model.joblib", metadata=info)
    loaded_pipe, loaded_meta = load_model_bundle(saved_path)

    assert loaded_meta["model_name"] == "rf_bundle_test"
    imp_df = extract_feature_importances(loaded_pipe, top_n=5)
    assert len(imp_df) == 5
    assert set(imp_df.columns) == {"feature", "importance"}
