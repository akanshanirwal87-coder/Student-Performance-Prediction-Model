"""Leakage-safe feature engineering and sklearn preprocessing pipeline builders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    get_logger,
    load_model_config,
    load_params,
    resolve_project_path,
)
from src.data.validate_data import compute_attendance_percentage

logger = get_logger(__name__)

TARGET_LEAKAGE_COLUMNS = {"G3", "performance_category"}


def assert_no_target_leakage(df: pd.DataFrame) -> None:
    """Raise ValueError if any target column is present in model feature inputs."""
    leaked = sorted(TARGET_LEAKAGE_COLUMNS.intersection(df.columns))
    if leaked:
        raise ValueError(
            f"Target leakage detected! Forbidden target column(s) in features: {leaked}"
        )


class StudentFeatureEngineer(BaseEstimator, TransformerMixin):
    """Deterministic row-wise feature transformer for student performance records.

    Creates domain features strictly from input predictors (never from G3).
    Supports both `uci_absences` and `attendance_enabled` schemas.
    """

    def __init__(
        self,
        schema_mode: str = "uci_absences",
        create_engineered_features: bool = True,
    ) -> None:
        self.schema_mode = schema_mode
        self.create_engineered_features = create_engineered_features

    def fit(self, X: pd.DataFrame, y: Any = None) -> "StudentFeatureEngineer":
        """Stateless transformer fit (validates no target leakage)."""
        if isinstance(X, pd.DataFrame):
            assert_no_target_leakage(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform input features into engineered DataFrame without modifying input."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("StudentFeatureEngineer expects a pandas DataFrame.")
        assert_no_target_leakage(X)

        df = X.copy()

        if self.schema_mode == "attendance_enabled":
            if "total_classes" in df.columns and "attended_classes" in df.columns:
                df["attendance_percentage"] = compute_attendance_percentage(df)

        if self.create_engineered_features:
            if "G1" in df.columns and "G2" in df.columns:
                g1 = pd.to_numeric(df["G1"], errors="coerce")
                g2 = pd.to_numeric(df["G2"], errors="coerce")
                df["grade_avg_g1_g2"] = (g1 + g2) / 2.0
                df["grade_trend_g2_g1"] = g2 - g1

            if "Medu" in df.columns and "Fedu" in df.columns:
                medu = pd.to_numeric(df["Medu"], errors="coerce")
                fedu = pd.to_numeric(df["Fedu"], errors="coerce")
                df["parent_edu_avg"] = (medu + fedu) / 2.0

            if "Dalc" in df.columns and "Walc" in df.columns:
                dalc = pd.to_numeric(df["Dalc"], errors="coerce")
                walc = pd.to_numeric(df["Walc"], errors="coerce")
                df["alcohol_avg"] = (dalc + walc) / 2.0

            if "schoolsup" in df.columns and "famsup" in df.columns:
                df["support_count"] = (
                    (df["schoolsup"].astype(str) == "yes").astype(int)
                    + (df["famsup"].astype(str) == "yes").astype(int)
                )

            if "absences" in df.columns and self.schema_mode == "uci_absences":
                absences_num = pd.to_numeric(df["absences"], errors="coerce").fillna(0)
                df["high_absence_flag"] = (absences_num > 10).astype(int)

        return df


def get_feature_column_lists(
    df: pd.DataFrame,
    drop_columns: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Identify numeric and categorical predictor columns, excluding target columns."""
    drop_set = set(drop_columns or []) | TARGET_LEAKAGE_COLUMNS
    candidate_cols = [c for c in df.columns if c not in drop_set]

    numeric_cols = [
        c for c in candidate_cols if pd.api.types.is_numeric_dtype(df[c])
    ]
    categorical_cols = [
        c for c in candidate_cols if c not in numeric_cols
    ]
    return numeric_cols, categorical_cols


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Construct a ColumnTransformer with imputation, encoding, and optional scaling."""
    num_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ),
    ]

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        transformers.append(("num", Pipeline(num_steps), numeric_cols))
    if categorical_cols:
        transformers.append(("cat", Pipeline(cat_steps), categorical_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_preprocessing_pipeline(
    sample_X: pd.DataFrame,
    schema_mode: str = "uci_absences",
    create_engineered_features: bool = True,
    scale_numeric: bool = True,
    drop_columns: list[str] | None = None,
) -> Pipeline:
    """Create an end-to-end feature engineering + ColumnTransformer sklearn Pipeline."""
    assert_no_target_leakage(sample_X)
    engineer = StudentFeatureEngineer(
        schema_mode=schema_mode,
        create_engineered_features=create_engineered_features,
    )
    engineered_sample = engineer.transform(sample_X)
    numeric_cols, categorical_cols = get_feature_column_lists(
        engineered_sample, drop_columns=drop_columns
    )
    preprocessor = build_preprocessor(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        scale_numeric=scale_numeric,
    )
    return Pipeline(
        steps=[
            ("feature_engineer", engineer),
            ("preprocessor", preprocessor),
        ]
    )


def run_feature_engineering(
    processed_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fit feature engineering + preprocessing ONLY on train split and transform train/test."""
    params = load_params()
    model_cfg = load_model_config()
    data_cfg = params["data"]
    feat_cfg = params["features"]
    target_cfg = params["target"]

    proc_dir = resolve_project_path(processed_dir or data_cfg["processed_dir"])
    train_path = proc_dir / "train.csv"
    test_path = proc_dir / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Processed train/test splits not found in {proc_dir}. Run preprocess.py first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    reg_col = target_cfg["regression_column"]
    clf_col = target_cfg["classification_column"]
    target_cols = [reg_col, clf_col]

    X_train_raw = train_df.drop(columns=target_cols)
    X_test_raw = test_df.drop(columns=target_cols)
    y_train = train_df[target_cols].copy()
    y_test = test_df[target_cols].copy()

    assert_no_target_leakage(X_train_raw)
    assert_no_target_leakage(X_test_raw)

    prep_pipeline = build_preprocessing_pipeline(
        sample_X=X_train_raw,
        schema_mode=data_cfg.get("schema_mode", "uci_absences"),
        create_engineered_features=feat_cfg.get("create_engineered_features", True),
        scale_numeric=feat_cfg.get("scale_numeric", True),
        drop_columns=feat_cfg.get("drop_columns", []),
    )

    # Fit strictly on training data to prevent data leakage
    X_train_arr = prep_pipeline.fit_transform(X_train_raw)
    X_test_arr = prep_pipeline.transform(X_test_raw)

    feature_names = list(
        prep_pipeline.named_steps["preprocessor"].get_feature_names_out()
    )

    X_train_df = pd.DataFrame(X_train_arr, columns=feature_names)
    X_test_df = pd.DataFrame(X_test_arr, columns=feature_names)

    X_train_df.to_csv(proc_dir / "X_train_features.csv", index=False)
    X_test_df.to_csv(proc_dir / "X_test_features.csv", index=False)
    y_train.to_csv(proc_dir / "y_train.csv", index=False)
    y_test.to_csv(proc_dir / "y_test.csv", index=False)

    preprocessor_path = proc_dir / "preprocessor.joblib"
    joblib.dump(prep_pipeline, preprocessor_path)

    summary = {
        "train_samples": int(len(X_train_df)),
        "test_samples": int(len(X_test_df)),
        "raw_feature_count": int(X_train_raw.shape[1]),
        "transformed_feature_count": int(X_train_df.shape[1]),
        "feature_names": feature_names,
        "preprocessor_path": str(preprocessor_path),
    }

    eval_dir = resolve_project_path(model_cfg["paths"]["evaluation_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary_path = eval_dir / "feature_engineering_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info(
        "Feature engineering complete: %d raw -> %d transformed features (train=%d, test=%d)",
        summary["raw_feature_count"],
        summary["transformed_feature_count"],
        summary["train_samples"],
        summary["test_samples"],
    )
    return summary


def main() -> None:
    """CLI entrypoint for feature engineering."""
    parser = argparse.ArgumentParser(
        description="Build engineered features and fit preprocessing pipeline on training split."
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=None,
        help="Directory containing train.csv and test.csv.",
    )
    args = parser.parse_args()
    run_feature_engineering(processed_dir=args.processed_dir)


if __name__ == "__main__":
    main()
