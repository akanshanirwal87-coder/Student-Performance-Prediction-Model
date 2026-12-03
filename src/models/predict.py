"""Validated inference utilities for student performance classification and regression."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    get_logger,
    load_model_config,
    load_params,
    resolve_project_path,
)
from src.data.validate_data import DataValidationError, validate_dataframe
from src.features.build_features import assert_no_target_leakage
from src.models.model_utils import extract_feature_importances, load_model_bundle

logger = get_logger(__name__)

# Reasonable defaults for optional secondary UCI background attributes when only core inputs are supplied
DEFAULT_UCI_BACKGROUND: dict[str, Any] = {
    "school": "GP",
    "sex": "F",
    "age": 17,
    "address": "U",
    "famsize": "GT3",
    "Pstatus": "T",
    "Medu": 2,
    "Fedu": 2,
    "Mjob": "other",
    "Fjob": "other",
    "reason": "course",
    "guardian": "mother",
    "traveltime": 1,
    "studytime": 2,
    "failures": 0,
    "schoolsup": "no",
    "famsup": "no",
    "paid": "no",
    "activities": "no",
    "nursery": "yes",
    "higher": "yes",
    "internet": "yes",
    "romantic": "no",
    "famrel": 4,
    "freetime": 3,
    "goout": 3,
    "Dalc": 1,
    "Walc": 1,
    "health": 3,
    "absences": 4,
}


def build_recommendations(
    student_record: dict[str, Any],
    predicted_category: str,
    predicted_g3: float,
) -> list[str]:
    """Generate actionable, non-causal academic support suggestions from input profile."""
    recs: list[str] = []

    if predicted_category == "At Risk" or predicted_g3 < 10.0:
        recs.append(
            "Priority academic advising recommended: schedule an early one-on-one check-in with the subject instructor."
        )
    elif predicted_category == "Average":
        recs.append(
            "Targeted practice on weak assessment topics can help move performance into the Good tier (14+)."
        )
    else:
        recs.append(
            "Student is currently on a strong academic trajectory; encourage continued structured revision."
        )

    absences = student_record.get("absences")
    if absences is not None and float(absences) > 10:
        recs.append(
            f"High recorded absences ({int(absences)}): review attendance barriers and provide catch-up study materials."
        )

    failures = student_record.get("failures", 0)
    if int(failures) > 0:
        recs.append(
            f"History of previous class failure(s) ({int(failures)}): consider foundational topic tutoring or peer mentoring."
        )

    studytime = student_record.get("studytime", 2)
    if int(studytime) <= 1:
        recs.append(
            "Weekly study time is in the lowest bracket (<2 hrs/week): build a structured weekly study schedule."
        )

    if str(student_record.get("schoolsup", "no")) == "no" and predicted_category in {
        "At Risk",
        "Average",
    }:
        recs.append(
            "Evaluate eligibility for school-provided extra educational support (schoolsup)."
        )

    return recs


class StudentPerformancePredictor:
    """Loads selected classifier and regressor pipelines and serves validated predictions."""

    def __init__(
        self,
        artifacts_dir: str | Path | None = None,
        schema_mode: str | None = None,
    ) -> None:
        cfg = load_model_config()
        params = load_params()

        self.artifacts_dir = resolve_project_path(
            artifacts_dir or cfg["paths"]["artifacts_dir"]
        )
        self.schema_mode = schema_mode or params["data"].get(
            "schema_mode", "uci_absences"
        )

        self.classifier, self.classifier_meta = load_model_bundle(
            self.artifacts_dir / "best_classifier.joblib"
        )
        self.regressor, self.regressor_meta = load_model_bundle(
            self.artifacts_dir / "best_regressor.joblib"
        )

    def _prepare_input_dataframe(
        self,
        records: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
        fill_optional_defaults: bool = False,
    ) -> pd.DataFrame:
        """Convert inputs to a validated DataFrame without target columns."""
        if isinstance(records, dict):
            df = pd.DataFrame([records])
        elif isinstance(records, list):
            if not records:
                raise DataValidationError("Input record list cannot be empty.")
            df = pd.DataFrame(records)
        elif isinstance(records, pd.DataFrame):
            df = records.copy()
        else:
            raise TypeError(
                "Input must be a dictionary, list of dictionaries, or pandas DataFrame."
            )

        assert_no_target_leakage(df)

        if fill_optional_defaults:
            for col, default_val in DEFAULT_UCI_BACKGROUND.items():
                if self.schema_mode == "attendance_enabled" and col == "absences":
                    continue
                if col not in df.columns:
                    df[col] = default_val

        validate_dataframe(
            df,
            schema_mode=self.schema_mode,
            require_target=False,
            raise_on_error=True,
        )
        return df

    def predict_batch(
        self,
        records: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
        fill_optional_defaults: bool = False,
    ) -> list[dict[str, Any]]:
        """Predict final marks, performance category, probabilities, and support actions."""
        df = self._prepare_input_dataframe(
            records, fill_optional_defaults=fill_optional_defaults
        )

        raw_reg_preds = self.regressor.predict(df)
        clf_preds = self.classifier.predict(df)

        class_probs: list[dict[str, float]] | None = None
        if hasattr(self.classifier, "predict_proba"):
            proba_matrix = self.classifier.predict_proba(df)
            classes = [str(c) for c in self.classifier.classes_]
            class_probs = [
                {cls: round(float(prob), 4) for cls, prob in zip(classes, row)}
                for row in proba_matrix
            ]

        clf_imp = extract_feature_importances(self.classifier, top_n=5).to_dict(
            orient="records"
        )
        reg_imp = extract_feature_importances(self.regressor, top_n=5).to_dict(
            orient="records"
        )

        results: list[dict[str, Any]] = []
        for idx in range(len(df)):
            raw_g3 = float(raw_reg_preds[idx])
            clipped_g3 = round(max(0.0, min(20.0, raw_g3)), 2)
            category = str(clf_preds[idx])
            row_dict = df.iloc[idx].to_dict()

            results.append(
                {
                    "predicted_g3": clipped_g3,
                    "raw_predicted_g3": round(raw_g3, 4),
                    "predicted_category": category,
                    "class_probabilities": class_probs[idx] if class_probs else None,
                    "model_versions": {
                        "classifier": self.classifier_meta.get(
                            "selected_model", "best_classifier"
                        ),
                        "regressor": self.regressor_meta.get(
                            "selected_model", "best_regressor"
                        ),
                        "version": self.classifier_meta.get("model_version", "v1"),
                    },
                    "top_classifier_features": clf_imp,
                    "top_regressor_features": reg_imp,
                    "recommendations": build_recommendations(
                        row_dict, category, clipped_g3
                    ),
                }
            )
        return results

    def predict_one(
        self,
        record: dict[str, Any],
        fill_optional_defaults: bool = False,
    ) -> dict[str, Any]:
        """Predict performance for a single student record dictionary."""
        return self.predict_batch(
            [record], fill_optional_defaults=fill_optional_defaults
        )[0]
