"""Home Dashboard for the Student Performance Prediction System."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui_helpers import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    inject_custom_css,
    load_dashboard_artifacts,
)
from src.monitoring.prediction_monitor import get_recent_predictions

st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
artifacts = load_dashboard_artifacts()
eda = artifacts["eda_summary"]
eval_data = artifacts["evaluation_metrics"]
registry = artifacts["model_registry"]
params = artifacts["params"]

# Sidebar system status
with st.sidebar:
    st.markdown("### System Status")
    st.caption(f"Dataset: `{params.get('data', {}).get('dataset_name', 'uci-math')}`")
    st.caption(f"Schema Mode: `{params.get('data', {}).get('schema_mode', 'uci_absences')}`")
    st.caption(f"Model Version: `{registry.get('active_version', 'v1')}`")
    st.info(
        "Use the navigation menu above to run predictions, explore analytics, "
        "inspect model metrics, or view system architecture."
    )

st.title("🎓 Student Performance Prediction System")
st.markdown(
    "An end-to-end **MLOps & Analytics Dashboard** for early identification of students "
    "who may benefit from additional academic support."
)

# Top KPI Cards
total_records = eda.get("rows", 0)
clf_section = eval_data.get("classification", {})
reg_section = eval_data.get("regression", {})

selected_clf = clf_section.get("selected_model", "N/A")
selected_reg = reg_section.get("selected_model", "N/A")

clf_metrics = clf_section.get("models", {}).get(selected_clf, {}).get("metrics", {})
reg_metrics = reg_section.get("models", {}).get(selected_reg, {}).get("metrics", {})

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Student Records", f"{total_records:,}")
with col2:
    st.metric(
        "Selected Classifier",
        selected_clf.replace("_", " ").title(),
        f"F1 (W): {clf_metrics.get('f1_weighted', 0):.3f}",
    )
with col3:
    st.metric(
        "Selected Regressor",
        selected_reg.replace("_", " ").title(),
        f"R²: {reg_metrics.get('r2', 0):.3f} | RMSE: {reg_metrics.get('rmse', 0):.2f}",
    )
with col4:
    st.metric(
        "At-Risk Recall",
        f"{clf_metrics.get('at_risk_recall', 0) * 100:.1f}%",
        f"Accuracy: {clf_metrics.get('accuracy', 0) * 100:.1f}%",
    )

st.divider()

# Performance Distribution & Evaluation Summary
left_col, right_col = st.columns([1.3, 1.0])

with left_col:
    st.subheader("Performance Tier Distribution (Dataset Baseline)")
    cat_counts = eda.get("performance_category_counts", {})
    if cat_counts:
        dist_df = pd.DataFrame(
            [
                {"Category": cat, "Students": cat_counts.get(cat, 0)}
                for cat in CATEGORY_ORDER
            ]
        )
        fig = px.bar(
            dist_df,
            x="Category",
            y="Students",
            color="Category",
            color_discrete_map=CATEGORY_COLORS,
            text="Students",
        )
        fig.update_layout(
            showlegend=False,
            xaxis_title="Performance Category (Derived from G3)",
            yaxis_title="Number of Students",
            height=360,
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(fig, width="stretch")
    else:
        st.warning("EDA summary not found. Run `python -m src.data.eda` to generate baseline statistics.")

with right_col:
    st.subheader("Model Evaluation Summary")
    if clf_metrics and reg_metrics:
        summary_df = pd.DataFrame(
            [
                {
                    "Task": "Classification",
                    "Selected Model": selected_clf.replace("_", " ").title(),
                    "Primary Metrics": (
                        f"Acc: {clf_metrics['accuracy']:.3f} | "
                        f"F1(W): {clf_metrics['f1_weighted']:.3f} | "
                        f"At-Risk Recall: {clf_metrics['at_risk_recall']:.3f}"
                    ),
                },
                {
                    "Task": "Regression (G3)",
                    "Selected Model": selected_reg.replace("_", " ").title(),
                    "Primary Metrics": (
                        f"R²: {reg_metrics['r2']:.3f} | "
                        f"RMSE: {reg_metrics['rmse']:.3f} | "
                        f"MAE: {reg_metrics['mae']:.3f}"
                    ),
                },
            ]
        )
        st.dataframe(summary_df, hide_index=True, width="stretch")

        st.markdown(
            f"""
            <div class="info-callout">
            <strong>Selection Policy:</strong> Models are selected using balanced multi-metric criteria
            (weighted/macro F1, At-Risk recall, RMSE/MAE/R², and generalization gap) rather than raw accuracy alone.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning("Evaluation metrics not found. Run `python -m src.models.evaluate`.")

st.divider()

# Recent Prediction Activity
st.subheader("Recent Prediction Activity (Anonymized Log)")
recent_df = get_recent_predictions(limit=10)
session_preds = st.session_state.get("recent_predictions", [])

if not recent_df.empty:
    display_cols = [
        "timestamp_utc",
        "g1",
        "g2",
        "absences",
        "studytime",
        "failures",
        "predicted_g3",
        "predicted_category",
        "model_version",
        "unusual_input_flag",
    ]
    st.dataframe(recent_df[display_cols], hide_index=True, width="stretch")
elif session_preds:
    st.dataframe(pd.DataFrame(session_preds), hide_index=True, width="stretch")
else:
    st.info(
        "No predictions logged yet. Open **1 Predict Performance** from the sidebar "
        "to evaluate a student profile."
    )
