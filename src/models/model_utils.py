"""Shared model artifact management, feature importance extraction, and schema helpers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import get_logger, load_model_config, resolve_project_path
from src.data.download_data import compute_sha256

logger = get_logger(__name__)

CLASS_ORDER = ["At Risk", "Average", "Good", "Excellent"]


def get_dataset_fingerprint(raw_file: str | Path) -> str:
    """Return short SHA-256 fingerprint of the raw dataset if available."""
    resolved = resolve_project_path(raw_file)
    if resolved.exists():
        return compute_sha256(resolved)[:12]
    return "unknown"


def save_model_bundle(
    pipeline: Pipeline,
    model_path: str | Path,
    metadata: dict[str, Any],
) -> Path:
    """Persist a trained sklearn Pipeline and its accompanying JSON metadata."""
    resolved_model = resolve_project_path(model_path)
    resolved_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, resolved_model)

    meta_path = resolved_model.with_suffix(".metadata.json")
    payload = {
        **metadata,
        "artifact_path": str(resolved_model),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved model artifact to %s", resolved_model)
    return resolved_model


def load_model_bundle(model_path: str | Path) -> tuple[Pipeline, dict[str, Any]]:
    """Load a persisted sklearn Pipeline and optional metadata JSON."""
    resolved = resolve_project_path(model_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Model artifact not found: {resolved}")
    pipeline = joblib.load(resolved)
    meta_path = resolved.with_suffix(".metadata.json")
    metadata: dict[str, Any] = {}
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return pipeline, metadata


def extract_feature_importances(
    pipeline: Pipeline,
    top_n: int = 15,
) -> pd.DataFrame:
    """Extract normalized feature importances from a tree-based sklearn Pipeline."""
    if "preprocessor" not in pipeline.named_steps or "model" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain 'preprocessor' and 'model' steps.")

    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        raise ValueError(
            f"Estimator {type(estimator).__name__} does not expose feature_importances_."
        )

    feature_names = list(preprocessor.get_feature_names_out())
    importances = np.asarray(estimator.feature_importances_, dtype=float)

    df_imp = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return df_imp.head(top_n) if top_n > 0 else df_imp


def update_model_registry(
    registry_entries: dict[str, Any],
    artifacts_dir: str | Path | None = None,
) -> Path:
    """Write a versioned model registry JSON summarizing trained and selected artifacts."""
    cfg = load_model_config()
    art_dir = resolve_project_path(artifacts_dir or cfg["paths"]["artifacts_dir"])
    art_dir.mkdir(parents=True, exist_ok=True)
    registry_path = art_dir / "model_registry.json"
    registry_payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        **registry_entries,
    }
    registry_path.write_text(json.dumps(registry_payload, indent=2), encoding="utf-8")
    logger.info("Updated model registry at %s", registry_path)
    return registry_path
