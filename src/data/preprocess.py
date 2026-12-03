"""Data cleaning, target categorization, and reproducible train/test splitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    get_logger,
    load_model_config,
    load_params,
    resolve_project_path,
)
from src.data.eda import map_grade_to_category
from src.data.validate_data import load_dataset, validate_dataframe

logger = get_logger(__name__)


def clean_and_prepare_dataframe(
    df: pd.DataFrame,
    schema_mode: str = "uci_absences",
    thresholds: dict[str, list[int]] | None = None,
    reg_col: str = "G3",
    clf_col: str = "performance_category",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate raw DataFrame, remove exact duplicates, and derive target category."""
    report = validate_dataframe(
        df,
        schema_mode=schema_mode,
        require_target=True,
        raise_on_error=True,
    )

    cleaned = df.copy()
    initial_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_rows - len(cleaned)

    if duplicates_removed > 0:
        logger.info("Removed %d duplicate record(s).", duplicates_removed)

    cleaned[clf_col] = map_grade_to_category(cleaned[reg_col], thresholds=thresholds)

    stats = {
        "initial_rows": int(initial_rows),
        "duplicates_removed": int(duplicates_removed),
        "clean_rows": int(len(cleaned)),
        "missing_values_in_raw": int(report.total_missing_values),
    }
    return cleaned, stats


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify_col: str = "performance_category",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a reproducible train/test split (stratified when class counts permit)."""
    stratify_series = None
    if stratify_col in df.columns:
        counts = df[stratify_col].value_counts()
        min_class_count = int(counts.min())
        n_classes = len(counts)
        n_test = int(round(len(df) * test_size)) if isinstance(test_size, float) else int(test_size)
        n_train = len(df) - n_test
        if min_class_count >= 2 and n_test >= n_classes and n_train >= n_classes:
            stratify_series = df[stratify_col]
        else:
            logger.warning(
                "Skipping stratification (min_class_count=%d, n_classes=%d, n_train=%d, n_test=%d).",
                min_class_count,
                n_classes,
                n_train,
                n_test,
            )

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_series,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def run_preprocessing(
    input_path: str | Path | None = None,
    processed_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute data cleaning and train/test splitting, saving outputs to data/processed/."""
    params = load_params()
    model_cfg = load_model_config()

    data_cfg = params["data"]
    target_cfg = params["target"]
    random_state = int(params["project"]["random_state"])

    raw_file = input_path or data_cfg["raw_file"]
    delimiter = data_cfg.get("delimiter", ";")
    schema_mode = data_cfg.get("schema_mode", "uci_absences")
    test_size = float(data_cfg.get("test_size", 0.2))
    reg_col = target_cfg.get("regression_column", "G3")
    clf_col = target_cfg.get("classification_column", "performance_category")
    thresholds = target_cfg["performance_thresholds"]

    raw_df = load_dataset(raw_file, delimiter=delimiter)
    cleaned_df, clean_stats = clean_and_prepare_dataframe(
        raw_df,
        schema_mode=schema_mode,
        thresholds=thresholds,
        reg_col=reg_col,
        clf_col=clf_col,
    )

    train_df, test_df = split_train_test(
        cleaned_df,
        test_size=test_size,
        random_state=random_state,
        stratify_col=clf_col,
    )

    out_dir = resolve_project_path(processed_dir or data_cfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.csv"
    test_path = out_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    summary = {
        **clean_stats,
        "schema_mode": schema_mode,
        "test_size": test_size,
        "random_state": random_state,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_category_distribution": {
            str(k): int(v) for k, v in train_df[clf_col].value_counts().items()
        },
        "test_category_distribution": {
            str(k): int(v) for k, v in test_df[clf_col].value_counts().items()
        },
        "train_path": str(train_path),
        "test_path": str(test_path),
    }

    eval_dir = resolve_project_path(model_cfg["paths"]["evaluation_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary_path = eval_dir / "preprocess_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info(
        "Preprocessing complete: train=%d rows, test=%d rows saved to %s",
        len(train_df),
        len(test_df),
        out_dir,
    )
    return summary


def main() -> None:
    """CLI entrypoint for data preprocessing."""
    parser = argparse.ArgumentParser(
        description="Clean raw dataset and create reproducible train/test splits."
    )
    parser.add_argument("--input", type=str, default=None, help="Raw CSV input path.")
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=None,
        help="Output directory for processed splits.",
    )
    args = parser.parse_args()
    run_preprocessing(input_path=args.input, processed_dir=args.processed_dir)


if __name__ == "__main__":
    main()
