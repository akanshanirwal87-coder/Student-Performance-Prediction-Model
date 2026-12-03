"""Model explainability: global feature importance and local cohort sensitivity analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import get_logger, load_params, resolve_project_path
from src.models.model_utils import extract_feature_importances

logger = get_logger(__name__)

CAUSALITY_DISCLAIMER = (
    "Explainability Note: Feature importance and local sensitivity scores measure statistical "
    "association within the trained tree models—they do not prove that changing attendance, "
    "study time, or any single input directly causes a specific final grade."
)

EXPLAINED_INPUT_FEATURES = [
    "G2",
    "G1",
    "absences",
    "failures",
    "studytime",
    "schoolsup",
    "famsup",
    "higher",
    "Medu",
    "Fedu",
]


def load_training_baseline(
    processed_dir: str | Path | None = None,
) -> pd.DataFrame | None:
    """Load training split predictors (without target columns) as a cohort reference."""
    params = load_params()
    proc_dir = resolve_project_path(processed_dir or params["data"]["processed_dir"])
    train_path = proc_dir / "train.csv"
    if not train_path.exists():
        return None
    df = pd.read_csv(train_path)
    drop_cols = [
        c
        for c in [
            params["target"]["regression_column"],
            params["target"]["classification_column"],
        ]
        if c in df.columns
    ]
    return df.drop(columns=drop_cols)


def compute_baseline_profile(reference_df: pd.DataFrame) -> dict[str, Any]:
    """Compute training cohort median (numeric) and mode (categorical) baseline record."""
    baseline: dict[str, Any] = {}
    for col in reference_df.columns:
        series = reference_df[col].dropna()
        if series.empty:
            continue
        if pd.api.types.is_numeric_dtype(series):
            baseline[col] = float(series.median())
        else:
            baseline[col] = str(series.mode().iloc[0])
    return baseline


def get_global_explainability_summary(
    classifier: Pipeline,
    regressor: Pipeline,
    top_n: int = 10,
) -> dict[str, Any]:
    """Return top influential global features and plain-language summaries."""
    clf_imp = extract_feature_importances(classifier, top_n=top_n)
    reg_imp = extract_feature_importances(regressor, top_n=top_n)

    top_reg = reg_imp.iloc[0] if not reg_imp.empty else None
    top_clf = clf_imp.iloc[0] if not clf_imp.empty else None

    summary_lines = [CAUSALITY_DISCLAIMER]
    if top_clf is not None:
        summary_lines.append(
            f"For performance tier classification, the strongest predictive split driver is "
            f"`{top_clf['feature']}` (relative importance {top_clf['importance']:.3f})."
        )
    if top_reg is not None:
        summary_lines.append(
            f"For numeric final grade (G3) regression, the strongest predictive split driver is "
            f"`{top_reg['feature']}` (relative importance {top_reg['importance']:.3f})."
        )

    return {
        "disclaimer": CAUSALITY_DISCLAIMER,
        "classification_top_features": clf_imp.to_dict(orient="records"),
        "regression_top_features": reg_imp.to_dict(orient="records"),
        "summary_points": summary_lines,
    }


def explain_single_prediction(
    student_record: dict[str, Any],
    regressor: Pipeline,
    reference_df: pd.DataFrame | None = None,
    features_to_explain: list[str] | None = None,
) -> dict[str, Any]:
    """Compute local single-feature baseline perturbation sensitivity for one student.

    For each feature, compares the model's predicted G3 for the student against the
    prediction when that single feature is set to the training cohort median/mode.
    """
    ref = reference_df if reference_df is not None else load_training_baseline()
    if ref is None or ref.empty:
        return {
            "disclaimer": CAUSALITY_DISCLAIMER,
            "local_contributions": [],
            "explanation_bullets": [
                CAUSALITY_DISCLAIMER,
                "Training cohort baseline unavailable; showing global model drivers only.",
            ],
        }

    baseline = compute_baseline_profile(ref)
    candidate_features = features_to_explain or [
        f for f in EXPLAINED_INPUT_FEATURES if f in student_record and f in baseline
    ]

    full_record = {**baseline, **student_record}
    student_df = pd.DataFrame([full_record])
    base_pred = float(regressor.predict(student_df)[0])

    contributions: list[dict[str, Any]] = []
    for feat in candidate_features:
        perturbed = dict(full_record)
        perturbed[feat] = baseline[feat]
        perturbed_pred = float(regressor.predict(pd.DataFrame([perturbed]))[0])
        delta = base_pred - perturbed_pred
        contributions.append(
            {
                "feature": feat,
                "student_value": student_record[feat],
                "cohort_baseline": (
                    round(float(baseline[feat]), 2)
                    if isinstance(baseline[feat], (int, float))
                    else baseline[feat]
                ),
                "associated_g3_shift": round(delta, 3),
                "abs_shift": round(abs(delta), 3),
            }
        )

    contributions.sort(key=lambda item: item["abs_shift"], reverse=True)

    bullets = [CAUSALITY_DISCLAIMER]
    for item in contributions[:4]:
        shift = item["associated_g3_shift"]
        direction = "higher" if shift > 0 else ("lower" if shift < 0 else "unchanged")
        if abs(shift) >= 0.05:
            bullets.append(
                f"**{item['feature']}** (`{item['student_value']}` vs cohort baseline `{item['cohort_baseline']}`): "
                f"associated with a **{shift:+.2f}** point ({direction}) model prediction relative to baseline."
            )
        else:
            bullets.append(
                f"**{item['feature']}** (`{item['student_value']}` vs cohort baseline `{item['cohort_baseline']}`): "
                "minimal individual shift from the cohort baseline prediction."
            )

    return {
        "disclaimer": CAUSALITY_DISCLAIMER,
        "base_predicted_g3": round(base_pred, 3),
        "local_contributions": contributions,
        "explanation_bullets": bullets,
    }
