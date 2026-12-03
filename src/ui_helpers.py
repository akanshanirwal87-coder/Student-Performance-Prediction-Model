"""Shared cached data loaders and UI formatting helpers for the Streamlit dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_model_config, load_params, resolve_project_path
from src.data.eda import map_grade_to_category
from src.data.validate_data import load_dataset
from src.models.predict import StudentPerformancePredictor

CATEGORY_COLORS = {
    "At Risk": "#DC2626",
    "Average": "#D97706",
    "Good": "#2563EB",
    "Excellent": "#16A34A",
}

CATEGORY_ORDER = ["At Risk", "Average", "Good", "Excellent"]


def inject_custom_css() -> None:
    """Apply clean dashboard card and badge styling across all Streamlit pages."""
    st.markdown(
        """
        <style>
        .metric-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 16px 20px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        }
        .status-badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.9rem;
            color: #FFFFFF;
        }
        .info-callout {
            background-color: #EFF6FF;
            border-left: 4px solid #2563EB;
            padding: 12px 16px;
            border-radius: 6px;
            margin: 8px 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _read_json_safe(path: Path) -> dict[str, Any]:
    """Load JSON file if present, returning empty dict otherwise."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


@st.cache_data(show_spinner=False)
def load_dashboard_artifacts() -> dict[str, Any]:
    """Load evaluation metrics, EDA summary, feature importances, and MLflow summary."""
    cfg = load_model_config()
    eval_dir = resolve_project_path(cfg["paths"]["evaluation_dir"])
    art_dir = resolve_project_path(cfg["paths"]["artifacts_dir"])

    report_md_path = eval_dir / "model_selection_report.md"
    return {
        "params": load_params(),
        "model_config": cfg,
        "eda_summary": _read_json_safe(eval_dir / "eda_summary.json"),
        "evaluation_metrics": _read_json_safe(eval_dir / "evaluation_metrics.json"),
        "feature_importance": _read_json_safe(eval_dir / "feature_importance.json"),
        "mlflow_summary": _read_json_safe(eval_dir / "mlflow_runs_summary.json"),
        "model_registry": _read_json_safe(art_dir / "model_registry.json"),
        "selection_report_md": (
            report_md_path.read_text(encoding="utf-8") if report_md_path.exists() else ""
        ),
    }


@st.cache_data(show_spinner=False)
def load_analytics_dataframe() -> pd.DataFrame | None:
    """Load raw dataset for aggregated analytics charts (never exposes student PII)."""
    params = load_params()
    raw_path = resolve_project_path(params["data"]["raw_file"])
    if not raw_path.exists():
        return None
    df = load_dataset(raw_path, delimiter=params["data"].get("delimiter", ";"))
    df["performance_category"] = map_grade_to_category(
        df["G3"], thresholds=params["target"]["performance_thresholds"]
    )
    return df


@st.cache_resource(show_spinner=False)
def get_predictor() -> StudentPerformancePredictor:
    """Load and cache the trained classification and regression pipelines."""
    return StudentPerformancePredictor()
