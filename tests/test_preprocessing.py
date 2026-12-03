"""Unit and leakage-prevention tests for preprocessing and feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.preprocess import clean_and_prepare_dataframe, split_train_test
from src.features.build_features import (
    StudentFeatureEngineer,
    assert_no_target_leakage,
    build_preprocessing_pipeline,
)
from tests.test_data import _sample_uci_row


@pytest.fixture
def sample_dataset() -> pd.DataFrame:
    """Small valid dataset fixture with varied grades across categories."""
    rows = [
        _sample_uci_row(G1=6, G2=7, G3=7, absences=14, failures=2, schoolsup="yes"),
        _sample_uci_row(G1=9, G2=10, G3=11, absences=4, failures=0, sex="M"),
        _sample_uci_row(G1=14, G2=15, G3=15, absences=2, failures=0, famsup="no"),
        _sample_uci_row(G1=17, G2=18, G3=19, absences=0, failures=0, studytime=4),
        _sample_uci_row(G1=8, G2=8, G3=8, absences=12, failures=1, Mjob="other"),
        _sample_uci_row(G1=11, G2=12, G3=12, absences=3, failures=0, Fjob="health"),
        _sample_uci_row(G1=15, G2=14, G3=14, absences=1, failures=0, higher="yes"),
        _sample_uci_row(G1=18, G2=18, G3=18, absences=0, failures=0, internet="yes"),
        _sample_uci_row(G1=5, G2=6, G3=5, absences=20, failures=3, romantic="yes"),
        _sample_uci_row(G1=12, G2=13, G3=13, absences=5, failures=0, activities="no"),
    ]
    return pd.DataFrame(rows)


def test_clean_and_prepare_removes_duplicates(sample_dataset: pd.DataFrame) -> None:
    duplicated_df = pd.concat(
        [sample_dataset, sample_dataset.iloc[[0, 1]]], ignore_index=True
    )
    cleaned, stats = clean_and_prepare_dataframe(duplicated_df)
    assert stats["initial_rows"] == len(sample_dataset) + 2
    assert stats["duplicates_removed"] == 2
    assert len(cleaned) == len(sample_dataset)
    assert "performance_category" in cleaned.columns


def test_target_leakage_raises_error(sample_dataset: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Target leakage detected"):
        assert_no_target_leakage(sample_dataset)

    engineer = StudentFeatureEngineer()
    with pytest.raises(ValueError, match="Target leakage detected"):
        engineer.fit_transform(sample_dataset)


def test_split_train_test_reproducibility(sample_dataset: pd.DataFrame) -> None:
    cleaned, _ = clean_and_prepare_dataframe(sample_dataset)
    train_a, test_a = split_train_test(cleaned, test_size=0.2, random_state=42)
    train_b, test_b = split_train_test(cleaned, test_size=0.2, random_state=42)
    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(test_a, test_b)
    assert len(train_a) + len(test_a) == len(cleaned)


def test_preprocessing_handles_missing_and_unseen_categories(
    sample_dataset: pd.DataFrame,
) -> None:
    X = sample_dataset.drop(columns=["G3"])
    X_train = X.iloc[:7].copy()
    X_test = X.iloc[7:].copy()

    # Introduce missing values and an unseen category in test set
    X_test.iloc[0, X_test.columns.get_loc("absences")] = np.nan
    X_test.iloc[1, X_test.columns.get_loc("Mjob")] = "unseen_job"

    pipe = build_preprocessing_pipeline(X_train, schema_mode="uci_absences")
    X_train_t = pipe.fit_transform(X_train)
    X_test_t = pipe.transform(X_test)

    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()
    assert X_train_t.shape[1] == X_test_t.shape[1]


def test_no_data_leakage_from_test_to_train(sample_dataset: pd.DataFrame) -> None:
    X = sample_dataset.drop(columns=["G3"])
    X_train = X.iloc[:7].copy()
    X_test_normal = X.iloc[7:].copy()
    X_test_extreme = X.iloc[7:].copy()
    X_test_extreme["absences"] = 9999  # Extreme outlier only in test

    pipe_a = build_preprocessing_pipeline(X_train)
    train_out_a = pipe_a.fit_transform(X_train)
    _ = pipe_a.transform(X_test_normal)

    pipe_b = build_preprocessing_pipeline(X_train)
    train_out_b = pipe_b.fit_transform(X_train)
    _ = pipe_b.transform(X_test_extreme)

    np.testing.assert_allclose(train_out_a, train_out_b)


def test_feature_engineer_engineered_columns(sample_dataset: pd.DataFrame) -> None:
    X = sample_dataset.drop(columns=["G3"])
    engineer = StudentFeatureEngineer(
        schema_mode="uci_absences", create_engineered_features=True
    )
    out = engineer.transform(X)
    expected_cols = {
        "grade_avg_g1_g2",
        "grade_trend_g2_g1",
        "parent_edu_avg",
        "alcohol_avg",
        "support_count",
        "high_absence_flag",
    }
    assert expected_cols.issubset(set(out.columns))
    assert (out["grade_avg_g1_g2"] == (X["G1"] + X["G2"]) / 2.0).all()


def test_feature_engineer_attendance_enabled_mode(sample_dataset: pd.DataFrame) -> None:
    X = sample_dataset.drop(columns=["G3", "absences"]).copy()
    X["total_classes"] = 100
    X["attended_classes"] = 80
    engineer = StudentFeatureEngineer(
        schema_mode="attendance_enabled", create_engineered_features=True
    )
    out = engineer.transform(X)
    assert "attendance_percentage" in out.columns
    assert (out["attendance_percentage"] == 80.0).all()
