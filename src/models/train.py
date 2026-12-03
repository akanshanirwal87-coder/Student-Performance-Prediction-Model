"""Model training and hyperparameter tuning for Decision Tree and Random Forest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.config import (
    get_logger,
    load_model_config,
    load_params,
    resolve_project_path,
)
from src.features.build_features import (
    assert_no_target_leakage,
    build_preprocessing_pipeline,
)
from src.models.model_utils import (
    get_dataset_fingerprint,
    save_model_bundle,
)

logger = get_logger(__name__)


def _prefix_param_grid(raw_grid: dict[str, list[Any]], step_name: str = "model") -> dict[str, list[Any]]:
    """Prefix hyperparameter names with the sklearn Pipeline step name."""
    return {f"{step_name}__{key}": values for key, values in raw_grid.items()}


def _build_full_pipeline(
    X_sample: pd.DataFrame,
    estimator: Any,
    params: dict[str, Any],
) -> Pipeline:
    """Create a full end-to-end Pipeline (feature engineering -> preprocessing -> estimator)."""
    data_cfg = params["data"]
    feat_cfg = params["features"]
    prep = build_preprocessing_pipeline(
        sample_X=X_sample,
        schema_mode=data_cfg.get("schema_mode", "uci_absences"),
        create_engineered_features=feat_cfg.get("create_engineered_features", True),
        scale_numeric=feat_cfg.get("scale_numeric", True),
        drop_columns=feat_cfg.get("drop_columns", []),
    )
    return Pipeline(
        steps=[
            ("feature_engineer", prep.named_steps["feature_engineer"]),
            ("preprocessor", prep.named_steps["preprocessor"]),
            ("model", estimator),
        ]
    )


def train_and_tune_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    estimator: Any,
    param_grid: dict[str, list[Any]],
    task_type: str,
    model_name: str,
    params: dict[str, Any],
) -> tuple[Pipeline, dict[str, Any]]:
    """Tune an end-to-end Pipeline via GridSearchCV and return the best fitted model."""
    assert_no_target_leakage(X_train)
    random_state = int(params["project"]["random_state"])
    train_cfg = params["training"]
    cv_folds = int(train_cfg.get("cv_folds", 5))

    pipeline = _build_full_pipeline(X_train, estimator=estimator, params=params)
    prefixed_grid = _prefix_param_grid(param_grid, step_name="model")

    if task_type == "classification":
        scoring = train_cfg.get("classification_scoring", "f1_weighted")
        min_class = int(y_train.value_counts().min())
        effective_folds = max(2, min(cv_folds, min_class))
        cv = StratifiedKFold(
            n_splits=effective_folds, shuffle=True, random_state=random_state
        )
    elif task_type == "regression":
        scoring = train_cfg.get("regression_scoring", "r2")
        effective_folds = max(2, min(cv_folds, len(X_train)))
        cv = KFold(
            n_splits=effective_folds, shuffle=True, random_state=random_state
        )
    else:
        raise ValueError(f"Unsupported task_type: {task_type}")

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=prefixed_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_pipeline: Pipeline = search.best_estimator_

    y_train_pred = best_pipeline.predict(X_train)
    if task_type == "classification":
        train_score = float(f1_score(y_train, y_train_pred, average="weighted"))
    else:
        train_score = float(r2_score(y_train, y_train_pred))

    clean_best_params = {
        k.replace("model__", ""): v for k, v in search.best_params_.items()
    }

    run_info = {
        "model_name": model_name,
        "task_type": task_type,
        "algorithm": type(estimator).__name__,
        "best_params": clean_best_params,
        "cv_folds": effective_folds,
        "cv_scoring": scoring,
        "cv_best_score": round(float(search.best_score_), 4),
        "train_score": round(train_score, 4),
        "random_state": random_state,
    }
    logger.info(
        "Trained %s (%s): CV %s=%.4f, Train=%.4f, params=%s",
        model_name,
        task_type,
        scoring,
        run_info["cv_best_score"],
        run_info["train_score"],
        clean_best_params,
    )
    return best_pipeline, run_info


def train_all_models(
    processed_dir: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
    model_version: str = "v1",
) -> dict[str, Any]:
    """Train Decision Tree and Random Forest models for classification and regression."""
    params = load_params()
    model_cfg = load_model_config()

    proc_dir = resolve_project_path(processed_dir or params["data"]["processed_dir"])
    art_dir = resolve_project_path(artifacts_dir or model_cfg["paths"]["artifacts_dir"])
    eval_dir = resolve_project_path(model_cfg["paths"]["evaluation_dir"])

    train_path = proc_dir / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(
            f"Processed training split not found at {train_path}. Run preprocess.py first."
        )

    train_df = pd.read_csv(train_path)
    reg_col = params["target"]["regression_column"]
    clf_col = params["target"]["classification_column"]

    X_train = train_df.drop(columns=[reg_col, clf_col])
    y_train_clf = train_df[clf_col]
    y_train_reg = train_df[reg_col]
    assert_no_target_leakage(X_train)

    random_state = int(params["project"]["random_state"])
    dt_grid = params["training"]["decision_tree"]
    rf_grid = params["training"]["random_forest"]
    dataset_fp = get_dataset_fingerprint(params["data"]["raw_file"])

    model_specs = [
        (
            "decision_tree_classifier",
            "classification",
            DecisionTreeClassifier(random_state=random_state),
            dt_grid,
            y_train_clf,
        ),
        (
            "random_forest_classifier",
            "classification",
            RandomForestClassifier(random_state=random_state),
            rf_grid,
            y_train_clf,
        ),
        (
            "decision_tree_regressor",
            "regression",
            DecisionTreeRegressor(random_state=random_state),
            dt_grid,
            y_train_reg,
        ),
        (
            "random_forest_regressor",
            "regression",
            RandomForestRegressor(random_state=random_state),
            rf_grid,
            y_train_reg,
        ),
    ]

    trained_results: dict[str, Any] = {}
    for name, task_type, estimator, grid, y_target in model_specs:
        pipeline, info = train_and_tune_model(
            X_train=X_train,
            y_train=y_target,
            estimator=estimator,
            param_grid=grid,
            task_type=task_type,
            model_name=name,
            params=params,
        )
        info["model_version"] = model_version
        info["dataset_fingerprint"] = dataset_fp
        info["schema_mode"] = params["data"].get("schema_mode", "uci_absences")
        info["train_rows"] = int(len(X_train))

        artifact_file = art_dir / f"{name}_{model_version}.joblib"
        saved_path = save_model_bundle(pipeline, artifact_file, metadata=info)
        info["artifact_path"] = str(saved_path)
        trained_results[name] = info

    eval_dir.mkdir(parents=True, exist_ok=True)
    summary_path = eval_dir / "training_summary.json"
    summary_payload = {
        "model_version": model_version,
        "dataset_fingerprint": dataset_fp,
        "models": trained_results,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    logger.info("Saved training summary to %s", summary_path)
    return summary_payload


def main() -> None:
    """CLI entrypoint for training all candidate models."""
    parser = argparse.ArgumentParser(
        description="Train and tune Decision Tree and Random Forest models."
    )
    parser.add_argument(
        "--processed-dir", type=str, default=None, help="Processed splits directory."
    )
    parser.add_argument(
        "--artifacts-dir", type=str, default=None, help="Model artifacts directory."
    )
    parser.add_argument(
        "--version", type=str, default="v1", help="Model artifact version label."
    )
    args = parser.parse_args()
    train_all_models(
        processed_dir=args.processed_dir,
        artifacts_dir=args.artifacts_dir,
        model_version=args.version,
    )


if __name__ == "__main__":
    main()
