"""End-to-end pipeline runner executing validation, EDA, preprocessing, training, and evaluation."""

from __future__ import annotations

import argparse

from src.config import get_logger
from src.data.download_data import download_uci_dataset
from src.data.eda import run_eda
from src.data.preprocess import run_preprocessing
from src.data.validate_data import validate_raw_file
from src.features.build_features import run_feature_engineering
from src.models.evaluate import evaluate_all_models
from src.models.mlflow_tracking import log_experiments_to_mlflow
from src.models.train import train_all_models

logger = get_logger(__name__)


def run_full_pipeline(
    download: bool = False,
    with_eda: bool = True,
    with_mlflow: bool = False,
    model_version: str = "v1",
) -> None:
    """Execute all ML pipeline stages in order."""
    if download:
        logger.info("Step 0: Downloading raw dataset...")
        download_uci_dataset()

    logger.info("Step 1: Validating raw dataset...")
    validate_raw_file()

    if with_eda:
        logger.info("Step 2: Generating EDA charts and summary...")
        run_eda()

    logger.info("Step 3: Preprocessing and splitting dataset...")
    run_preprocessing()

    logger.info("Step 4: Engineering features and fitting preprocessor...")
    run_feature_engineering()

    logger.info("Step 5: Training and tuning models...")
    train_all_models(model_version=model_version)

    logger.info("Step 6: Evaluating models and updating model registry...")
    evaluate_all_models(model_version=model_version)

    if with_mlflow:
        logger.info("Step 7: Logging experiments to MLflow...")
        log_experiments_to_mlflow(model_version=model_version)

    logger.info("End-to-end pipeline finished successfully.")


def main() -> None:
    """CLI entrypoint for running the complete ML pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the end-to-end Student Performance ML pipeline."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download raw UCI dataset if not present.",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip EDA chart regeneration.",
    )
    parser.add_argument(
        "--with-mlflow",
        action="store_true",
        help="Log all runs and artifacts to MLflow after evaluation.",
    )
    parser.add_argument("--version", type=str, default="v1")
    args = parser.parse_args()
    run_full_pipeline(
        download=args.download,
        with_eda=not args.skip_eda,
        with_mlflow=args.with_mlflow,
        model_version=args.version,
    )


if __name__ == "__main__":
    main()
