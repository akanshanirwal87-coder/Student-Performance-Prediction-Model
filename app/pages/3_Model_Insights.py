"""Page 4: Model Comparison, Explainability, Confusion Matrices, and MLflow Insights."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.models.explain import CAUSALITY_DISCLAIMER
from src.ui_helpers import inject_custom_css, load_dashboard_artifacts

st.set_page_config(
    page_title="Model Insights | Student Performance",
    page_icon="🧠",
    layout="wide",
)

inject_custom_css()
st.title("🧠 Model Insights & Explainability")

artifacts = load_dashboard_artifacts()
eval_data = artifacts["evaluation_metrics"]
feat_imp = artifacts["feature_importance"]
mlflow_sum = artifacts["mlflow_summary"]

if not eval_data:
    st.error("Evaluation metrics not found. Run `python -m src.models.evaluate` first.")
    st.stop()

clf_sec = eval_data["classification"]
reg_sec = eval_data["regression"]

# Selected Models Summary
c1, c2 = st.columns(2)
with c1:
    st.success(f"**Selected Classifier:** `{clf_sec['selected_model']}`")
    st.caption(clf_sec["selection_rationale"])
with c2:
    st.success(f"**Selected Regressor:** `{reg_sec['selected_model']}`")
    st.caption(reg_sec["selection_rationale"])

st.divider()

# Classification Comparison & Confusion Matrices
st.subheader("1. Classification Evaluation (`performance_category`)")
clf_rows = []
for name, res in clf_sec["models"].items():
    m = res["metrics"]
    meta = res["metadata"]
    clf_rows.append(
        {
            "Model": name,
            "Accuracy": m["accuracy"],
            "Precision (W)": m["precision_weighted"],
            "Recall (W)": m["recall_weighted"],
            "F1 (W)": m["f1_weighted"],
            "F1 (Macro)": m["f1_macro"],
            "At-Risk Recall": m["at_risk_recall"],
            "CV F1 (W)": meta.get("cv_best_score"),
            "Train F1 (W)": meta.get("train_score"),
            "Gen. Gap": res.get("generalization_gap"),
        }
    )
clf_df = pd.DataFrame(clf_rows)
st.dataframe(clf_df, hide_index=True, width="stretch")

cm_cols = st.columns(len(clf_sec["models"]))
for col, (name, res) in zip(cm_cols, clf_sec["models"].items()):
    with col:
        cm = np.array(res["metrics"]["confusion_matrix"])
        labels = res["metrics"]["labels"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=labels,
            y=labels,
            color_continuous_scale="Blues",
            labels={"x": "Predicted", "y": "Actual", "color": "Count"},
            title=f"Confusion Matrix: {name}",
        )
        fig_cm.update_layout(height=360)
        st.plotly_chart(fig_cm, width="stretch")

st.divider()

# Regression Comparison
st.subheader("2. Regression Evaluation (`G3` Final Grade)")
reg_rows = []
for name, res in reg_sec["models"].items():
    m = res["metrics"]
    meta = res["metadata"]
    reg_rows.append(
        {
            "Model": name,
            "MAE": m["mae"],
            "MSE": m["mse"],
            "RMSE": m["rmse"],
            "R²": m["r2"],
            "CV R²": meta.get("cv_best_score"),
            "Train R²": meta.get("train_score"),
            "Gen. Gap": res.get("generalization_gap"),
        }
    )
reg_df = pd.DataFrame(reg_rows)
st.dataframe(reg_df, hide_index=True, width="stretch")

st.divider()

# Feature Importance & Explainability
st.subheader("3. Tree-Based Feature Importance (Model Explainability)")
st.warning(f"**Causal Distinction:** {CAUSALITY_DISCLAIMER}")

if feat_imp:
    top_clf_list = feat_imp.get("classification_importances", [])
    top_reg_list = feat_imp.get("regression_importances", [])
    if top_clf_list and top_reg_list:
        st.markdown(
            f"- **Top Classification Driver (`{feat_imp.get('classification_model')}`):** "
            f"`{top_clf_list[0]['feature']}` (relative importance `{top_clf_list[0]['importance']:.3f}`)\n"
            f"- **Top Regression Driver (`{feat_imp.get('regression_model')}`):** "
            f"`{top_reg_list[0]['feature']}` (relative importance `{top_reg_list[0]['importance']:.3f}`)"
        )
    fi_c1, fi_c2 = st.columns(2)
    with fi_c1:
        clf_imp_df = pd.DataFrame(feat_imp.get("classification_importances", [])).head(12)
        if not clf_imp_df.empty:
            fig_fi_clf = px.bar(
                clf_imp_df.iloc[::-1],
                x="importance",
                y="feature",
                orientation="h",
                title=f"Top Features — {feat_imp.get('classification_model')}",
                color="importance",
                color_continuous_scale="Viridis",
            )
            fig_fi_clf.update_layout(height=400, coloraxis_showscale=False)
            st.plotly_chart(fig_fi_clf, width="stretch")
    with fi_c2:
        reg_imp_df = pd.DataFrame(feat_imp.get("regression_importances", [])).head(12)
        if not reg_imp_df.empty:
            fig_fi_reg = px.bar(
                reg_imp_df.iloc[::-1],
                x="importance",
                y="feature",
                orientation="h",
                title=f"Top Features — {feat_imp.get('regression_model')}",
                color="importance",
                color_continuous_scale="Plasma",
            )
            fig_fi_reg.update_layout(height=400, coloraxis_showscale=False)
            st.plotly_chart(fig_fi_reg, width="stretch")

st.divider()

# MLflow Experiment Information
st.subheader("4. MLflow Experiment Tracking Summary")
if mlflow_sum and mlflow_sum.get("runs"):
    st.caption(
        f"Experiment: `{mlflow_sum.get('experiment_name')}` | "
        f"Tracking URI: `{mlflow_sum.get('tracking_uri')}`"
    )
    run_rows = []
    for run in mlflow_sum["runs"]:
        m = run.get("metrics", {})
        run_rows.append(
            {
                "Run Name": run.get("run_name"),
                "Task": run.get("task_type"),
                "Selected": run.get("selected"),
                "Registered Model": run.get("registered_model_name") or "—",
                "CV Score": m.get("cv_best_score"),
                "Test F1(W) / R²": m.get("f1_weighted", m.get("r2")),
                "Run ID": run.get("run_id"),
            }
        )
    st.dataframe(pd.DataFrame(run_rows), hide_index=True, width="stretch")
    st.code(".\\venv\\Scripts\\python.exe -m scripts.start_mlflow --port 5000", language="powershell")
else:
    st.info("MLflow run summary not found. Run `python -m src.models.mlflow_tracking` to log runs.")
