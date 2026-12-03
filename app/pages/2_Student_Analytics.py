"""Page 3: Interactive Student Analytics (Aggregated & Privacy-Safe)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import plotly.express as px
import streamlit as st

from src.ui_helpers import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    inject_custom_css,
    load_analytics_dataframe,
)

st.set_page_config(
    page_title="Student Analytics | Student Performance",
    page_icon="📊",
    layout="wide",
)

inject_custom_css()
st.title("📊 Student Analytics")
st.markdown(
    "Interactive aggregated visualizations of academic grades, study habits, and school absences "
    "from the UCI Student Performance Mathematics dataset (individual student tables are not exposed)."
)

df = load_analytics_dataframe()
if df is None:
    st.error("Dataset not found at `data/raw/student-mat.csv`. Run `python -m src.data.download_data`.")
    st.stop()

# Sidebar filters
with st.sidebar:
    st.markdown("### Analytics Filters")
    selected_cats = st.multiselect(
        "Performance Categories",
        options=CATEGORY_ORDER,
        default=CATEGORY_ORDER,
    )
    study_filter = st.multiselect(
        "Weekly Study Time (1–4)",
        options=[1, 2, 3, 4],
        default=[1, 2, 3, 4],
    )
    support_filter = st.selectbox(
        "School Support (schoolsup)",
        options=["All", "yes", "no"],
        index=0,
    )

filtered = df[
    df["performance_category"].isin(selected_cats)
    & df["studytime"].isin(study_filter)
].copy()

if support_filter != "All":
    filtered = filtered[filtered["schoolsup"] == support_filter]

if filtered.empty:
    st.warning("No records match the selected filters. Adjust filters in the sidebar.")
    st.stop()

# Aggregated KPIs
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric("Filtered Cohort Size", f"{len(filtered)}")
with k2:
    st.metric("Mean Final Grade (G3)", f"{filtered['G3'].mean():.2f} / 20")
with k3:
    st.metric("Mean School Absences", f"{filtered['absences'].mean():.2f}")
with k4:
    at_risk_pct = (filtered["performance_category"] == "At Risk").mean() * 100.0
    st.metric("At-Risk Share", f"{at_risk_pct:.1f}%")

st.divider()

# Row 1: Grade Distributions & Absences vs G3
c1, c2 = st.columns(2)
with c1:
    st.subheader("Grade Distributions (G1, G2, G3)")
    melted_grades = filtered[["G1", "G2", "G3"]].melt(
        var_name="Period", value_name="Grade"
    )
    fig_grades = px.histogram(
        melted_grades,
        x="Grade",
        color="Period",
        barmode="overlay",
        nbins=21,
        opacity=0.65,
    )
    fig_grades.update_layout(height=380, xaxis_title="Grade (0–20)", yaxis_title="Count")
    st.plotly_chart(fig_grades, width="stretch")

with c2:
    st.subheader("School Absences vs. Final Grade (G3)")
    fig_abs = px.scatter(
        filtered,
        x="absences",
        y="G3",
        color="performance_category",
        color_discrete_map=CATEGORY_COLORS,
        category_orders={"performance_category": CATEGORY_ORDER},
        opacity=0.75,
    )
    fig_abs.update_layout(
        height=380,
        xaxis_title="Number of Absences (UCI Feature)",
        yaxis_title="Final Grade (G3)",
        legend_title="Category",
    )
    st.plotly_chart(fig_abs, width="stretch")

# Row 2: Study Time Analysis & Previous Grades vs Final Grade
c3, c4 = st.columns(2)
with c3:
    st.subheader("Final Grade (G3) by Weekly Study Time")
    study_map = {1: "1 (<2h)", 2: "2 (2–5h)", 3: "3 (5–10h)", 4: "4 (>10h)"}
    filtered["studytime_label"] = filtered["studytime"].map(study_map)
    fig_study = px.box(
        filtered,
        x="studytime_label",
        y="G3",
        color="studytime_label",
        category_orders={"studytime_label": [study_map[i] for i in [1, 2, 3, 4]]},
    )
    fig_study.update_layout(
        showlegend=False,
        height=380,
        xaxis_title="Weekly Study Time",
        yaxis_title="Final Grade (G3)",
    )
    st.plotly_chart(fig_study, width="stretch")

with c4:
    st.subheader("Second Period Grade (G2) vs. Final Grade (G3)")
    fig_g2 = px.scatter(
        filtered,
        x="G2",
        y="G3",
        color="performance_category",
        color_discrete_map=CATEGORY_COLORS,
        category_orders={"performance_category": CATEGORY_ORDER},
        opacity=0.75,
    )
    fig_g2.update_layout(
        height=380,
        xaxis_title="Second Period Grade (G2)",
        yaxis_title="Final Grade (G3)",
        legend_title="Category",
    )
    st.plotly_chart(fig_g2, width="stretch")

# Row 3: Numeric Correlation Heatmap
st.subheader("Numeric Feature Correlation Heatmap")
num_cols = filtered.select_dtypes(include=[np.number]).columns.tolist()
corr = filtered[num_cols].corr().round(2)
fig_corr = px.imshow(
    corr,
    text_auto=True,
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    aspect="auto",
)
fig_corr.update_layout(height=550)
st.plotly_chart(fig_corr, width="stretch")
