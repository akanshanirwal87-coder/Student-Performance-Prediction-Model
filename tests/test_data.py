"""Unit and validation tests for dataset loading, schema validation, and attendance utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.eda import map_grade_to_category
from src.data.validate_data import (
    DataValidationError,
    compute_attendance_percentage,
    load_dataset,
    validate_dataframe,
)


def _sample_uci_row(**overrides: object) -> dict[str, object]:
    """Return a minimal valid UCI student-mat record dictionary."""
    row: dict[str, object] = {
        "school": "GP",
        "sex": "F",
        "age": 17,
        "address": "U",
        "famsize": "GT3",
        "Pstatus": "T",
        "Medu": 4,
        "Fedu": 3,
        "Mjob": "teacher",
        "Fjob": "services",
        "reason": "course",
        "guardian": "mother",
        "traveltime": 1,
        "studytime": 2,
        "failures": 0,
        "schoolsup": "no",
        "famsup": "yes",
        "paid": "no",
        "activities": "yes",
        "nursery": "yes",
        "higher": "yes",
        "internet": "yes",
        "romantic": "no",
        "famrel": 4,
        "freetime": 3,
        "goout": 3,
        "Dalc": 1,
        "Walc": 1,
        "health": 4,
        "absences": 4,
        "G1": 14,
        "G2": 15,
        "G3": 15,
    }
    row.update(overrides)
    return row


@pytest.fixture
def valid_uci_df() -> pd.DataFrame:
    """Small valid UCI-format DataFrame fixture (no network download required)."""
    return pd.DataFrame(
        [
            _sample_uci_row(G1=14, G2=15, G3=15, absences=2),
            _sample_uci_row(sex="M", G1=8, G2=7, G3=7, absences=12, failures=1),
        ]
    )


def test_validate_valid_uci_dataframe(valid_uci_df: pd.DataFrame) -> None:
    report = validate_dataframe(valid_uci_df, schema_mode="uci_absences")
    assert report.is_valid is True
    assert report.row_count == 2
    assert report.column_count == 33
    assert report.total_missing_values == 0
    assert report.duplicate_rows == 0


def test_validate_missing_column_raises(valid_uci_df: pd.DataFrame) -> None:
    broken_df = valid_uci_df.drop(columns=["G1"])
    with pytest.raises(DataValidationError, match="missing_columns"):
        validate_dataframe(broken_df, schema_mode="uci_absences")


def test_validate_out_of_range_grade_raises(valid_uci_df: pd.DataFrame) -> None:
    invalid_df = valid_uci_df.copy()
    invalid_df.loc[0, "G2"] = 25
    with pytest.raises(DataValidationError, match="range_errors"):
        validate_dataframe(invalid_df, schema_mode="uci_absences")


def test_validate_invalid_category_raises(valid_uci_df: pd.DataFrame) -> None:
    invalid_df = valid_uci_df.copy()
    invalid_df.loc[0, "school"] = "INVALID_SCHOOL"
    with pytest.raises(DataValidationError, match="category_errors"):
        validate_dataframe(invalid_df, schema_mode="uci_absences")


def test_validate_reports_missing_values_and_duplicates(valid_uci_df: pd.DataFrame) -> None:
    df_with_issues = pd.concat([valid_uci_df, valid_uci_df.iloc[[0]]], ignore_index=True)
    df_with_issues.loc[1, "absences"] = None
    report = validate_dataframe(
        df_with_issues,
        schema_mode="uci_absences",
        raise_on_error=False,
    )
    assert report.total_missing_values == 1
    assert report.missing_values_by_column == {"absences": 1}
    assert report.duplicate_rows == 1


def test_attendance_percentage_calculation_and_validation() -> None:
    df = pd.DataFrame({"total_classes": [40, 50], "attended_classes": [36, 25]})
    pct = compute_attendance_percentage(df)
    assert list(pct) == [90.0, 50.0]

    invalid_attended = pd.DataFrame({"total_classes": [40], "attended_classes": [45]})
    with pytest.raises(DataValidationError):
        compute_attendance_percentage(invalid_attended)

    zero_total = pd.DataFrame({"total_classes": [0], "attended_classes": [0]})
    with pytest.raises(DataValidationError):
        compute_attendance_percentage(zero_total)


def test_validate_attendance_enabled_schema() -> None:
    row = _sample_uci_row()
    row.pop("absences")
    row["total_classes"] = 100
    row["attended_classes"] = 85
    df = pd.DataFrame([row])
    report = validate_dataframe(df, schema_mode="attendance_enabled")
    assert report.is_valid is True
    assert report.schema_mode == "attendance_enabled"


def test_map_grade_to_category() -> None:
    grades = pd.Series([0, 9, 10, 13, 14, 16, 17, 20])
    categories = list(map_grade_to_category(grades))
    assert categories == [
        "At Risk",
        "At Risk",
        "Average",
        "Average",
        "Good",
        "Good",
        "Excellent",
        "Excellent",
    ]


def test_load_dataset_from_csv(tmp_path: Path, valid_uci_df: pd.DataFrame) -> None:
    csv_path = tmp_path / "sample.csv"
    valid_uci_df.to_csv(csv_path, sep=";", index=False)
    loaded = load_dataset(csv_path, delimiter=";")
    assert loaded.shape == valid_uci_df.shape
