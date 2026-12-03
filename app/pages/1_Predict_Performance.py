"""Page 2: Interactive Student Performance Prediction Form & Explainability."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui_helpers import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    get_predictor,
    inject_custom_css,
)
from src.data.validate_data import DataValidationError, compute_attendance_percentage
from src.models.explain import explain_single_prediction
from src.monitoring.prediction_monitor import detect_unusual_input, log_prediction_event

st.set_page_config(
    page_title="Predict Performance | Student Performance",
    page_icon="🎯",
    layout="wide",
)

inject_custom_css()
st.title("🎯 Student Performance Prediction")
st.markdown(
    "Enter a student's academic history, study habits, and support indicators to predict "
    "their final grade (**G3**, 0–20 scale) and performance tier."
)

STUDYTIME_OPTIONS = {
    1: "1 — Less than 2 hours/week",
    2: "2 — 2 to 5 hours/week",
    3: "3 — 5 to 10 hours/week",
    4: "4 — More than 10 hours/week",
}

if "recent_predictions" not in st.session_state:
    st.session_state["recent_predictions"] = []

try:
    predictor = get_predictor()
except FileNotFoundError as exc:
    st.error(
        f"Model artifacts are missing ({exc}). Please run `python -m scripts.run_pipeline` first."
    )
    st.stop()

with st.expander("Optional: Attendance Percentage Reference Calculator (Separate Schema)"):
    st.caption(
        "Note: The UCI model uses `absences` (count of missed classes), not attendance percentage. "
        "If your institution records total and attended classes, calculate percentage here using "
        "`(attended_classes / total_classes) * 100`."
    )
    att_c1, att_c2, att_c3 = st.columns(3)
    with att_c1:
        total_classes = st.number_input("Total Classes", min_value=1, max_value=1000, value=100)
    with att_c2:
        attended_classes = st.number_input(
            "Attended Classes", min_value=0, max_value=1000, value=88
        )
    with att_c3:
        try:
            att_df = pd.DataFrame(
                {"total_classes": [total_classes], "attended_classes": [attended_classes]}
            )
            att_pct = float(compute_attendance_percentage(att_df).iloc[0])
            st.metric("Calculated Attendance %", f"{att_pct:.1f}%")
        except DataValidationError as err:
            st.warning(str(err))

with st.form("prediction_form"):
    st.subheader("Core Academic & Behavioral Inputs")
    c1, c2, c3 = st.columns(3)

    with c1:
        g1 = st.number_input("First Period Grade (G1, 0–20)", min_value=0, max_value=20, value=11)
        g2 = st.number_input("Second Period Grade (G2, 0–20)", min_value=0, max_value=20, value=12)
        failures = st.number_input("Previous Class Failures (0–4)", min_value=0, max_value=4, value=0)

    with c2:
        absences = st.number_input(
            "School Absences Count (UCI feature, 0–93)",
            min_value=0,
            max_value=93,
            value=4,
        )
        studytime = st.selectbox(
            "Weekly Study Time",
            options=list(STUDYTIME_OPTIONS.keys()),
            index=1,
            format_func=lambda x: STUDYTIME_OPTIONS[x],
        )
        higher = st.selectbox("Desires Higher Education (higher)", ["yes", "no"], index=0)

    with c3:
        schoolsup = st.selectbox("Extra School Support (schoolsup)", ["no", "yes"], index=0)
        famsup = st.selectbox("Family Educational Support (famsup)", ["yes", "no"], index=0)
        activities = st.selectbox("Extracurricular Activities", ["yes", "no"], index=0)

    with st.expander("Additional Student Context (Optional — Defaults Pre-filled)"):
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            age = st.number_input("Age", min_value=15, max_value=22, value=17)
            sex = st.selectbox("Sex", ["F", "M"], index=0)
            school = st.selectbox("School", ["GP", "MS"], index=0)
            address = st.selectbox("Address", ["U", "R"], index=0)
            famsize = st.selectbox("Family Size", ["GT3", "LE3"], index=0)
            pstatus = st.selectbox("Parent Cohabitation", ["T", "A"], index=0)
        with e2:
            medu = st.slider("Mother Education (0–4)", 0, 4, 2)
            fedu = st.slider("Father Education (0–4)", 0, 4, 2)
            mjob = st.selectbox("Mother Job", ["other", "services", "teacher", "health", "at_home"])
            fjob = st.selectbox("Father Job", ["other", "services", "teacher", "health", "at_home"])
            guardian = st.selectbox("Guardian", ["mother", "father", "other"])
        with e3:
            reason = st.selectbox("School Choice Reason", ["course", "home", "reputation", "other"])
            traveltime = st.slider("Travel Time (1–4)", 1, 4, 1)
            paid = st.selectbox("Extra Paid Classes", ["no", "yes"], index=0)
            nursery = st.selectbox("Attended Nursery", ["yes", "no"], index=0)
            internet = st.selectbox("Home Internet Access", ["yes", "no"], index=0)
            romantic = st.selectbox("Romantic Relationship", ["no", "yes"], index=0)
        with e4:
            famrel = st.slider("Family Relationship Quality (1–5)", 1, 5, 4)
            freetime = st.slider("Free Time After School (1–5)", 1, 5, 3)
            goout = st.slider("Going Out Frequency (1–5)", 1, 5, 3)
            dalc = st.slider("Workday Alcohol Consumption (1–5)", 1, 5, 1)
            walc = st.slider("Weekend Alcohol Consumption (1–5)", 1, 5, 1)
            health = st.slider("Current Health Status (1–5)", 1, 5, 3)

    submitted = st.form_submit_button("Predict Student Performance", type="primary", width="stretch")

if submitted:
    student_record = {
        "school": school,
        "sex": sex,
        "age": int(age),
        "address": address,
        "famsize": famsize,
        "Pstatus": pstatus,
        "Medu": int(medu),
        "Fedu": int(fedu),
        "Mjob": mjob,
        "Fjob": fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": int(traveltime),
        "studytime": int(studytime),
        "failures": int(failures),
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": int(famrel),
        "freetime": int(freetime),
        "goout": int(goout),
        "Dalc": int(dalc),
        "Walc": int(walc),
        "health": int(health),
        "absences": int(absences),
        "G1": int(g1),
        "G2": int(g2),
    }

    try:
        result = predictor.predict_one(student_record)
        unusual_reasons = detect_unusual_input(student_record)
        log_prediction_event(student_record, result)
        st.session_state["recent_predictions"].insert(
            0,
            {
                "G1": g1,
                "G2": g2,
                "absences": absences,
                "predicted_g3": result["predicted_g3"],
                "predicted_category": result["predicted_category"],
            },
        )
        st.session_state["recent_predictions"] = st.session_state["recent_predictions"][:10]
    except (DataValidationError, ValueError) as exc:
        st.error(f"Input validation failed: {exc}")
        st.stop()

    st.divider()
    st.subheader("Prediction Results")

    if unusual_reasons:
        st.warning(
            "Unusual input values detected for monitoring awareness: "
            + "; ".join(unusual_reasons)
        )

    pred_g3 = result["predicted_g3"]
    pred_cat = result["predicted_category"]
    badge_color = CATEGORY_COLORS.get(pred_cat, "#2563EB")

    r1, r2, r3 = st.columns(3)
    with r1:
        st.metric("Predicted Final Grade (G3)", f"{pred_g3:.2f} / 20")
    with r2:
        st.markdown("**Predicted Performance Category**")
        st.markdown(
            f"<span class='status-badge' style='background-color:{badge_color};'>{pred_cat}</span>",
            unsafe_allow_html=True,
        )
    with r3:
        st.metric(
            "Model Pair",
            result["model_versions"]["classifier"].replace("_", " ").title(),
            f"Reg: {result['model_versions']['regressor'].replace('_', ' ').title()}",
        )

    # Input summary & probabilities
    res_left, res_right = st.columns([1.0, 1.2])
    with res_left:
        st.markdown("#### Input Summary")
        summary_tbl = pd.DataFrame(
            [
                {"Feature": "G1 / G2 Grades", "Value": f"{g1} / {g2}"},
                {"Feature": "Absences", "Value": str(absences)},
                {"Feature": "Study Time", "Value": STUDYTIME_OPTIONS[studytime]},
                {"Feature": "Prior Failures", "Value": str(failures)},
                {"Feature": "School / Family Support", "Value": f"{schoolsup} / {famsup}"},
                {"Feature": "Higher Ed Goal", "Value": higher},
            ]
        )
        st.dataframe(summary_tbl, hide_index=True, width="stretch")

    with res_right:
        st.markdown("#### Class Probability Estimates (`predict_proba`)")
        probs = result.get("class_probabilities")
        if probs:
            prob_df = pd.DataFrame(
                [
                    {"Category": cat, "Probability": probs.get(cat, 0.0)}
                    for cat in CATEGORY_ORDER
                ]
            )
            fig = px.bar(
                prob_df,
                x="Category",
                y="Probability",
                color="Category",
                color_discrete_map=CATEGORY_COLORS,
                text=prob_df["Probability"].map(lambda v: f"{v * 100:.1f}%"),
            )
            fig.update_layout(
                showlegend=False,
                yaxis=dict(range=[0, 1.05], title="Model Probability"),
                xaxis_title="",
                height=280,
                margin=dict(t=15, b=15, l=15, r=15),
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Probabilistic confidence estimates are not exposed by the active classifier.")

    # Interpretation & support recommendations
    st.markdown("#### Performance Interpretation & Suggested Academic Support")
    if pred_cat == "At Risk":
        st.error(
            f"Predicted final grade ({pred_g3:.2f}/20) falls in the **At Risk** tier (<10/20). "
            "Proactive academic support is recommended."
        )
    elif pred_cat == "Average":
        st.warning(
            f"Predicted final grade ({pred_g3:.2f}/20) falls in the **Average** tier (10–13/20)."
        )
    else:
        st.success(
            f"Predicted final grade ({pred_g3:.2f}/20) falls in the **{pred_cat}** tier."
        )

    for rec in result["recommendations"]:
        st.markdown(f"- {rec}")

    # Local Explainability & Global Drivers
    st.markdown("#### Model Explainability: Key Factors Behind This Prediction")
    explanation = explain_single_prediction(student_record, predictor.regressor)
    st.info(explanation["disclaimer"])

    local_rows = explanation.get("local_contributions", [])
    if local_rows:
        exp_left, exp_right = st.columns([1.15, 1.0])
        with exp_left:
            local_df = pd.DataFrame(local_rows).head(8)
            fig_local = px.bar(
                local_df.iloc[::-1],
                x="associated_g3_shift",
                y="feature",
                orientation="h",
                color="associated_g3_shift",
                color_continuous_scale="RdBu",
                color_continuous_midpoint=0,
                title="Local Feature Sensitivity vs. Training Cohort Baseline",
            )
            fig_local.update_layout(
                height=320,
                xaxis_title="Associated Grade Shift (G3 points vs. baseline)",
                yaxis_title="Input Feature",
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_local, width="stretch")
        with exp_right:
            st.markdown("**Plain-Language Factor Summary**")
            for bullet in explanation["explanation_bullets"][1:]:
                st.markdown(f"- {bullet}")
            st.dataframe(
                pd.DataFrame(local_rows)[
                    ["feature", "student_value", "cohort_baseline", "associated_g3_shift"]
                ].head(6),
                hide_index=True,
                width="stretch",
            )

    with st.expander("Global Model Feature Importances"):
        st.caption(explanation["disclaimer"])
        imp_df = pd.DataFrame(result["top_regressor_features"])
        st.dataframe(imp_df, hide_index=True, width="stretch")
