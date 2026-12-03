"""MLflow experiment tracking, artifact logging, and model registration."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.config import (
    PROJECT_ROOT,
    get_logger,
    load_model_config,
    load_params,
    resolve_project_path,
)
from src.models.model_utils import load_model_bundle

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
logger = get_logger(__name__)


def resolve_mlflow_uris(
    tracking_uri: str | None = None,
    artifact_root: str | None = None,
) -> tuple[str, Path]:
    """Resolve SQLite tracking URI and local artifact directory relative to PROJECT_ROOT."""
    params = load_params()
    mlflow_cfg = params.get("mlflow", {})
    raw_uri = tracking_uri or os.getenv(
        "MLFLOW_TRACKING_URI", mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db")
    )
    raw_art = artifact_root or os.getenv(
        "MLFLOW_ARTIFACT_ROOT", mlflow_cfg.get("artifact_root", "./mlartifacts")
    )

    if raw_uri.startswith("sqlite:///"):
        db_rel = raw_uri.replace("sqlite:///", "", 1)
        db_path = Path(db_rel)
        if not db_path.is_absolute():
            db_path = (PROJECT_ROOT / db_path).resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_uri = f"sqlite:///{db_path.as_posix()}"
    else:
        resolved_uri = raw_uri

    art_dir = resolve_project_path(raw_art).resolve()
    art_dir.mkdir(parents=True, exist_ok=True)
    return resolved_uri, art_dir


def get_or_create_experiment(
    client: MlflowClient,
    experiment_name: str,
    artifact_dir: Path,
) -> str:
    """Retrieve or create the MLflow experiment with a local artifact store."""
    existing = client.get_experiment_by_name(experiment_name)
    if existing is not None:
        return existing.experiment_id
    return client.create_experiment(
        name=experiment_name,
        artifact_location=artifact_dir.as_uri(),
    )


def log_experiments_to_mlflow(
    tracking_uri: str | None = None,
    artifact_root: str | None = None,
    experiment_name: str | None = None,
    model_version: str = "v1",
    register_selected: bool = True,
) -> dict[str, Any]:
    """Log all trained models, parameters, metrics, plots, and register selected models."""
    params = load_params()
    model_cfg = load_model_config()
    mlflow_cfg = params.get("mlflow", {})

    exp_name = experiment_name or os.getenv(
        "MLFLOW_EXPERIMENT_NAME",
        mlflow_cfg.get("experiment_name", "Student-Performance-Prediction"),
    )
    resolved_uri, art_dir = resolve_mlflow_uris(tracking_uri, artifact_root)
    mlflow.set_tracking_uri(resolved_uri)
    client = MlflowClient(tracking_uri=resolved_uri)
    experiment_id = get_or_create_experiment(client, exp_name, art_dir)
    mlflow.set_experiment(exp_name)

    eval_dir = resolve_project_path(model_cfg["paths"]["evaluation_dir"])
    fig_dir = resolve_project_path(model_cfg["paths"]["figures_dir"])
    artifacts_dir = resolve_project_path(model_cfg["paths"]["artifacts_dir"])
    proc_dir = resolve_project_path(params["data"]["processed_dir"])

    eval_metrics_path = eval_dir / "evaluation_metrics.json"
    feat_summary_path = eval_dir / "feature_engineering_summary.json"
    if not eval_metrics_path.exists():
        raise FileNotFoundError(
            f"Evaluation metrics not found at {eval_metrics_path}. Run evaluate.py first."
        )

    eval_data = json.loads(eval_metrics_path.read_text(encoding="utf-8"))
    feat_summary = (
        json.loads(feat_summary_path.read_text(encoding="utf-8"))
        if feat_summary_path.exists()
        else {}
    )

    train_sample_df = pd.read_csv(proc_dir / "train.csv").drop(
        columns=[
            params["target"]["regression_column"],
            params["target"]["classification_column"],
        ]
    )
    input_example = train_sample_df.head(3)

    feature_config_str = (
        f"schema={params['data'].get('schema_mode', 'uci_absences')};"
        f"engineered={params['features'].get('create_engineered_features', True)};"
        f"scaled={params['features'].get('scale_numeric', True)};"
        f"n_features={feat_summary.get('transformed_feature_count', 'unknown')}"
    )

    logged_runs: list[dict[str, Any]] = []

    def _log_single_run(
        task_group: str,
        model_name: str,
        model_entry: dict[str, Any],
        is_selected: bool,
        registered_name: str | None,
    ) -> dict[str, Any]:
        bundle_path = artifacts_dir / f"{model_name}_{model_version}.joblib"
        pipeline, meta = load_model_bundle(bundle_path)
        metrics = model_entry["metrics"]
        best_params = meta.get("best_params", {})

        run_name = f"{model_name}_{model_version}"
        with mlflow.start_run(
            experiment_id=experiment_id, run_name=run_name
        ) as run:
            mlflow.log_params(
                {
                    "algorithm": meta.get("algorithm", model_name),
                    "task_type": task_group,
                    "max_depth": str(best_params.get("max_depth", "None")),
                    "n_estimators": str(best_params.get("n_estimators", "N/A")),
                    "min_samples_split": best_params.get("min_samples_split", "N/A"),
                    "min_samples_leaf": best_params.get("min_samples_leaf", "N/A"),
                    "random_state": meta.get(
                        "random_state", params["project"]["random_state"]
                    ),
                    "training_dataset_version": meta.get(
                        "dataset_fingerprint", "unknown"
                    ),
                    "feature_configuration": feature_config_str,
                    "model_version": model_version,
                }
            )

            numeric_metrics: dict[str, float] = {
                "cv_best_score": float(meta.get("cv_best_score", 0.0)),
                "train_score": float(meta.get("train_score", 0.0)),
                "generalization_gap": float(
                    model_entry.get("generalization_gap", 0.0)
                ),
            }
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    numeric_metrics[k] = float(v)
            mlflow.log_metrics(numeric_metrics)

            mlflow.set_tags(
                {
                    "selected_model": str(is_selected).lower(),
                    "dataset_name": params["data"].get("dataset_name", "uci-student-math"),
                    "schema_mode": params["data"].get("schema_mode", "uci_absences"),
                    "model_name": model_name,
                }
            )

            # Log common evaluation & explainability artifacts
            for artifact_file in [
                fig_dir / "model_evaluation_comparison.png",
                fig_dir / "feature_importance.png",
                eval_dir / "model_selection_report.md",
                eval_dir / "evaluation_metrics.json",
            ]:
                if artifact_file.exists():
                    mlflow.log_artifact(str(artifact_file), artifact_path="reports")

            if task_group == "classification":
                short = model_name.replace("_classifier", "")
                cm_fig = fig_dir / f"confusion_matrix_{short}.png"
                if cm_fig.exists():
                    mlflow.log_artifact(str(cm_fig), artifact_path="plots")
            else:
                reg_fig = fig_dir / "regression_predictions_vs_actual.png"
                if reg_fig.exists():
                    mlflow.log_artifact(str(reg_fig), artifact_path="plots")

            preds_sample = pipeline.predict(input_example)
            signature = infer_signature(input_example, preds_sample)

            reg_target_name = (
                registered_name if (register_selected and is_selected) else None
            )
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                signature=signature,
                input_example=input_example,
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                pip_requirements=[
                    "scikit-learn",
                    "pandas",
                    "numpy",
                    "joblib",
                ],
                registered_model_name=reg_target_name,
            )

            return {
                "run_id": run.info.run_id,
                "run_name": run_name,
                "model_name": model_name,
                "task_type": task_group,
                "selected": is_selected,
                "registered_model_name": reg_target_name,
                "metrics": numeric_metrics,
            }

    best_clf = eval_data["classification"]["selected_model"]
    for name, entry in eval_data["classification"]["models"].items():
        logged_runs.append(
            _log_single_run(
                task_group="classification",
                model_name=name,
                model_entry=entry,
                is_selected=(name == best_clf),
                registered_name="StudentPerformanceClassifier",
            )
        )

    best_reg = eval_data["regression"]["selected_model"]
    for name, entry in eval_data["regression"]["models"].items():
        logged_runs.append(
            _log_single_run(
                task_group="regression",
                model_name=name,
                model_entry=entry,
                is_selected=(name == best_reg),
                registered_name="StudentPerformanceRegressor",
            )
        )

    summary = {
        "tracking_uri": resolved_uri,
        "artifact_root": str(art_dir),
        "experiment_name": exp_name,
        "experiment_id": experiment_id,
        "runs": logged_runs,
    }

    out_path = eval_dir / "mlflow_runs_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Logged %d MLflow runs to experiment '%s' (%s). Summary: %s",
        len(logged_runs),
        exp_name,
        resolved_uri,
        out_path,
    )
    return summary


def main() -> None:
    """CLI entrypoint for logging trained models and evaluations to MLflow."""
    parser = argparse.ArgumentParser(
        description="Log model runs, metrics, plots, and registered models to MLflow."
    )
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--artifact-root", type=str, default=None)
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--version", type=str, default="v1")
    parser.add_argument(
        "--no-register",
        action="store_true",
        help="Skip registering selected models in MLflow Model Registry.",
    )
    args = parser.parse_args()
    log_experiments_to_mlflow(
        tracking_uri=args.tracking_uri,
        artifact_root=args.artifact_root,
        experiment_name=args.experiment_name,
        model_version=args.version,
        register_selected=not args.no_register,
    )


if __name__ == "__main__":
    main()
