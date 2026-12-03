"""Page 5: Project Overview, Architecture, MLOps/DevOps Workflows, and Monitoring."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.ui_helpers import inject_custom_css, load_analytics_dataframe, load_dashboard_artifacts
from src.monitoring.prediction_monitor import compute_monitoring_summary

st.set_page_config(
    page_title="Project Information | Student Performance",
    page_icon="📘",
    layout="wide",
)

inject_custom_css()
st.title("📘 Project Information & Architecture")

artifacts = load_dashboard_artifacts()
params = artifacts["params"]
df_ref = load_analytics_dataframe()
mon_summary = compute_monitoring_summary(reference_df=df_ref)

st.markdown(
    """
    ### 1. Project Objective
    The **Student Performance Prediction System** is a complete end-to-end MLOps and DevOps application
    designed to predict final academic grades (**G3**, 0–20 scale) and performance tiers
    (`At Risk`, `Average`, `Good`, `Excellent`) using historical grades, study habits, school absences,
    and educational support indicators—helping educators identify students needing early support.
    """
)

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """
        ### 2. Technology Stack
        - **Language:** Python 3.11
        - **ML & Data:** Scikit-learn, Pandas, NumPy, Joblib
        - **Visualization:** Plotly, Matplotlib, Seaborn
        - **MLOps:** MLflow (SQLite backend), DVC (local remote & `dvc.yaml`)
        - **Frontend:** Streamlit (multi-page dashboard)
        - **DevOps & Testing:** Pytest, Docker, Docker Compose, GitHub Actions
        - **Persistence:** SQLite (`mlflow.db`, `data/monitoring.db`)
        """
    )
with c2:
    st.markdown(
        """
        ### 3. Dataset & Leakage Policy
        - **Source:** UCI Machine Learning Repository — *Student Performance (Math)* (`student-mat.csv`, 395 records, 33 columns)
        - **Schema Integrity:** Raw data in `data/raw/` is never modified in place.
        - **Absences vs. Attendance:** The UCI dataset provides `absences` (count of missed classes), not attendance percentage. An optional `attendance_enabled` schema calculates `(attended_classes / total_classes) * 100`.
        - **No Target Leakage:** `G3` and `performance_category` are strictly excluded from all feature engineering and inference inputs; preprocessing is fit exclusively on `train.csv`.
        """
    )

st.divider()

st.subheader("4. System Architecture & MLOps / DevOps Workflow")
st.code(
    """
    UCI Dataset (data/raw/student-mat.csv, tracked by DVC)
        │
        ▼
    [1] Schema Validation (src/data/validate_data.py)
        │
        ▼
    [2] Preprocessing & Stratified Split (src/data/preprocess.py) ──► data/processed/train.csv & test.csv
        │
        ▼
    [3] Leakage-Free Feature Engineering (src/features/build_features.py)
        │
        ▼
    [4] GridSearchCV Training (src/models/train.py: DecisionTree & RandomForest)
        │
        ▼
    [5] Multi-Criteria Evaluation & Selection (src/models/evaluate.py) ──► models/artifacts/best_*.joblib
        │
        ├──► MLflow Tracking & Registry (sqlite:///mlflow.db + ./mlartifacts)
        └──► Streamlit Dashboard (app/app.py) ──► SQLite Monitoring (data/monitoring.db)
    """,
    language="text",
)

st.divider()

st.subheader("5. Live Prediction Monitoring & Drift Status")
m1, m2, m3 = st.columns(3)
with m1:
    st.metric("Total Logged Predictions", mon_summary["total_predictions"])
with m2:
    st.metric("Unusual Input Alerts", mon_summary["unusual_input_count"])
with m3:
    drift_eval = mon_summary["drift_status"]["evaluated"]
    st.metric("Distribution Shift Check", "Active" if drift_eval else "Collecting Baseline")

st.caption(mon_summary["drift_status"]["reason"])

if mon_summary["drift_status"]["evaluated"] and mon_summary["drift_status"]["feature_shifts"]:
    shift_rows = [
        {"Feature": feat, **vals}
        for feat, vals in mon_summary["drift_status"]["feature_shifts"].items()
    ]
    st.dataframe(pd.DataFrame(shift_rows), hide_index=True, width="stretch")

st.info(
    "**Retraining Policy:** The system never automatically retrains on a single unusual input. "
    "Retraining is triggered deliberately via `dvc repro` only when sustained distribution shift is "
    "measured across sufficient records or when a newly validated student cohort dataset is added."
)

with st.expander("Configured Performance Thresholds (params.yaml)"):
    st.json(params.get("target", {}).get("performance_thresholds", {}))
