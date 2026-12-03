"""Schema, data type, missing value, and duplicate validation for student performance data."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    get_logger,
    load_model_config,
    load_params,
    resolve_project_path,
)

logger = get_logger(__name__)


class DataValidationError(ValueError):
    """Raised when an input dataset fails schema or integrity validation."""


@dataclass
class ValidationReport:
    """Structured summary produced by dataset validation."""

    is_valid: bool
    schema_mode: str
    row_count: int
    column_count: int
    missing_columns: list[str] = field(default_factory=list)
    unexpected_columns: list[str] = field(default_factory=list)
    dtype_errors: dict[str, str] = field(default_factory=dict)
    range_errors: dict[str, str] = field(default_factory=dict)
    category_errors: dict[str, list[Any]] = field(default_factory=dict)
    missing_values_by_column: dict[str, int] = field(default_factory=dict)
    total_missing_values: int = 0
    duplicate_rows: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dictionary."""
        return asdict(self)


def load_dataset(
    file_path: str | Path,
    delimiter: str = ";",
) -> pd.DataFrame:
    """Load a CSV dataset into a DataFrame without modifying the source file."""
    resolved = resolve_project_path(file_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset file not found: {resolved}")
    df = pd.read_csv(resolved, sep=delimiter)
    if df.empty:
        raise DataValidationError(f"Dataset is empty: {resolved}")
    return df


def compute_attendance_percentage(df: pd.DataFrame) -> pd.Series:
    """Compute attendance percentage strictly from attended_classes and total_classes.

    Formula: (attended_classes / total_classes) * 100.
    Never derives attendance from the UCI `absences` feature.
    """
    if "total_classes" not in df.columns or "attended_classes" not in df.columns:
        raise DataValidationError(
            "Both 'total_classes' and 'attended_classes' are required to compute attendance_percentage."
        )
    total = pd.to_numeric(df["total_classes"], errors="coerce")
    attended = pd.to_numeric(df["attended_classes"], errors="coerce")
    if total.isna().any() or attended.isna().any():
        raise DataValidationError(
            "'total_classes' and 'attended_classes' must contain valid numeric values."
        )
    if (total <= 0).any():
        raise DataValidationError("'total_classes' must be strictly greater than 0.")
    if (attended < 0).any() or (attended > total).any():
        raise DataValidationError(
            "'attended_classes' must be between 0 and 'total_classes'."
        )
    return (attended / total) * 100.0


def _validate_columns_and_types(
    df: pd.DataFrame,
    numeric_spec: dict[str, dict[str, float]],
    categorical_spec: dict[str, list[str]],
    report: ValidationReport,
) -> None:
    """Check column presence, data types, numeric bounds, and allowed categories."""
    expected_cols = set(numeric_spec.keys()) | set(categorical_spec.keys())
    actual_cols = set(df.columns)

    report.missing_columns = sorted(expected_cols - actual_cols)
    report.unexpected_columns = sorted(actual_cols - expected_cols)

    for col, bounds in numeric_spec.items():
        if col not in df.columns:
            continue
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series):
            report.dtype_errors[col] = f"Expected numeric dtype, got {series.dtype}"
            continue
        non_null = series.dropna()
        if non_null.empty:
            continue
        min_val = bounds.get("min")
        max_val = bounds.get("max")
        below = int((non_null < min_val).sum()) if min_val is not None else 0
        above = int((non_null > max_val).sum()) if max_val is not None else 0
        if below or above:
            report.range_errors[col] = (
                f"{below} values below {min_val}, {above} values above {max_val}"
            )

    for col, allowed_values in categorical_spec.items():
        if col not in df.columns:
            continue
        series = df[col]
        if not (
            pd.api.types.is_string_dtype(series)
            or pd.api.types.is_object_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            report.dtype_errors[col] = (
                f"Expected string/categorical dtype, got {series.dtype}"
            )
            continue
        observed = set(series.dropna().astype(str).unique())
        invalid = sorted(observed - set(allowed_values))
        if invalid:
            report.category_errors[col] = invalid


def validate_dataframe(
    df: pd.DataFrame,
    schema_mode: str = "uci_absences",
    require_target: bool = True,
    raise_on_error: bool = True,
) -> ValidationReport:
    """Validate a student performance DataFrame against configured schema rules."""
    if df.empty:
        raise DataValidationError("Cannot validate an empty DataFrame.")

    model_cfg = load_model_config()
    uci_schema = model_cfg["uci_schema"]
    numeric_spec: dict[str, dict[str, float]] = dict(uci_schema["numeric_columns"])
    categorical_spec: dict[str, list[str]] = dict(uci_schema["categorical_columns"])
    target_col = uci_schema.get("target_column", "G3")

    if not require_target and target_col in numeric_spec:
        numeric_spec.pop(target_col)

    if schema_mode == "attendance_enabled":
        numeric_spec.pop("absences", None)
        numeric_spec["total_classes"] = {"min": 1, "max": 1000}
        numeric_spec["attended_classes"] = {"min": 0, "max": 1000}
    elif schema_mode != "uci_absences":
        raise ValueError(
            f"Unsupported schema_mode '{schema_mode}'. Expected 'uci_absences' or 'attendance_enabled'."
        )

    missing_counts = {
        col: int(cnt) for col, cnt in df.isna().sum().items() if int(cnt) > 0
    }
    total_missing = int(sum(missing_counts.values()))
    duplicate_rows = int(df.duplicated().sum())

    report = ValidationReport(
        is_valid=True,
        schema_mode=schema_mode,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        missing_values_by_column=missing_counts,
        total_missing_values=total_missing,
        duplicate_rows=duplicate_rows,
    )

    _validate_columns_and_types(df, numeric_spec, categorical_spec, report)

    if schema_mode == "attendance_enabled" and not report.missing_columns:
        try:
            compute_attendance_percentage(df)
        except DataValidationError as exc:
            report.range_errors["attended_classes"] = str(exc)

    if total_missing > 0:
        report.warnings.append(
            f"Detected {total_missing} missing cell(s) across {len(missing_counts)} column(s)."
        )
    if duplicate_rows > 0:
        report.warnings.append(f"Detected {duplicate_rows} duplicate row(s).")
    if report.unexpected_columns:
        report.warnings.append(
            f"Unexpected columns present: {report.unexpected_columns}"
        )

    has_critical_errors = bool(
        report.missing_columns
        or report.dtype_errors
        or report.range_errors
        or report.category_errors
    )
    report.is_valid = not has_critical_errors

    if has_critical_errors and raise_on_error:
        raise DataValidationError(
            f"Dataset validation failed: "
            f"missing_columns={report.missing_columns}, "
            f"dtype_errors={report.dtype_errors}, "
            f"range_errors={report.range_errors}, "
            f"category_errors={report.category_errors}"
        )

    return report


def validate_raw_file(
    input_path: str | Path | None = None,
    report_path: str | Path | None = None,
    schema_mode: str | None = None,
) -> ValidationReport:
    """Load the configured raw dataset, validate it, and save a JSON report."""
    params = load_params()
    model_cfg = load_model_config()
    data_cfg = params.get("data", {})

    raw_file = input_path or data_cfg.get("raw_file", "data/raw/student-mat.csv")
    delimiter = data_cfg.get("delimiter", ";")
    mode = schema_mode or data_cfg.get("schema_mode", "uci_absences")

    df = load_dataset(raw_file, delimiter=delimiter)
    report = validate_dataframe(df, schema_mode=mode, require_target=True)

    eval_dir = resolve_project_path(
        model_cfg["paths"].get("evaluation_dir", "reports/evaluation")
    )
    out_path = (
        resolve_project_path(report_path)
        if report_path
        else eval_dir / "data_validation_report.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    logger.info(
        "Validated %s (%d rows, %d cols) -> valid=%s, missing=%d, duplicates=%d. Report: %s",
        raw_file,
        report.row_count,
        report.column_count,
        report.is_valid,
        report.total_missing_values,
        report.duplicate_rows,
        out_path,
    )
    return report


def main() -> None:
    """CLI entrypoint for dataset validation."""
    parser = argparse.ArgumentParser(
        description="Validate student performance dataset schema and integrity."
    )
    parser.add_argument("--input", type=str, default=None, help="Path to CSV file.")
    parser.add_argument(
        "--report", type=str, default=None, help="Output path for JSON report."
    )
    parser.add_argument(
        "--schema-mode",
        type=str,
        default=None,
        choices=["uci_absences", "attendance_enabled"],
        help="Schema mode to validate against.",
    )
    args = parser.parse_args()
    validate_raw_file(
        input_path=args.input,
        report_path=args.report,
        schema_mode=args.schema_mode,
    )


if __name__ == "__main__":
    main()
