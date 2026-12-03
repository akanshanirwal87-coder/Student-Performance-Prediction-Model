"""Unit tests for global and local model explainability."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from src.config import load_params
from src.data.preprocess import clean_and_prepare_dataframe
from src.models.explain import (
    CAUSALITY_DISCLAIMER,
    compute_baseline_profile,
    explain_single_prediction,
    get_global_explainability_summary,
)
from src.models.train import train_and_tune_model
from tests.test_data import _sample_uci_row


def _fit_tiny_models() -> tuple:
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

    clf_pipe, _ = train_and_tune_model(
        X_train,
        y_clf,
        RandomForestClassifier(random_state=42),
        {"n_estimators": [10], "max_depth": [4]},
        "classification",
        "rf_clf_exp",
        params,
    )
    reg_pipe, _ = train_and_tune_model(
        X_train,
        y_reg,
        RandomForestRegressor(random_state=42),
        {"n_estimators": [10], "max_depth": [4]},
        "regression",
        "rf_reg_exp",
        params,
    )
    return X_train, clf_pipe, reg_pipe


def test_global_explainability_summary_includes_disclaimer() -> None:
    _, clf_pipe, reg_pipe = _fit_tiny_models()
    summary = get_global_explainability_summary(clf_pipe, reg_pipe, top_n=5)
    assert summary["disclaimer"] == CAUSALITY_DISCLAIMER
    assert len(summary["classification_top_features"]) == 5
    assert len(summary["regression_top_features"]) == 5
    assert any("does not" in line.lower() or "do not prove" in line.lower() for line in summary["summary_points"])


def test_local_prediction_explanation_and_baseline() -> None:
    X_train, _, reg_pipe = _fit_tiny_models()
    baseline = compute_baseline_profile(X_train)
    assert "G2" in baseline
    assert isinstance(baseline["school"], str)

    high_student = _sample_uci_row(G1=18, G2=19, absences=0, failures=0)
    high_student.pop("G3")

    explanation = explain_single_prediction(
        high_student, regressor=reg_pipe, reference_df=X_train
    )
    assert explanation["disclaimer"] == CAUSALITY_DISCLAIMER
    assert len(explanation["local_contributions"]) >= 5
    assert len(explanation["explanation_bullets"]) >= 2

    # Empty reference fallback handles gracefully without raising
    fallback = explain_single_prediction(
        high_student, regressor=reg_pipe, reference_df=pd.DataFrame()
    )
    assert fallback["local_contributions"] == []
    assert fallback["disclaimer"] == CAUSALITY_DISCLAIMER
