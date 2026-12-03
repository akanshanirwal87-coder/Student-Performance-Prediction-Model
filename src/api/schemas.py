"""Pydantic request and response schemas for the Student Performance Prediction REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StudentFeaturesInput(BaseModel):
    """Validated student input payload (strictly forbids target column G3)."""

    model_config = ConfigDict(extra="forbid")

    G1: int = Field(..., ge=0, le=20, description="First period grade (0-20)")
    G2: int = Field(..., ge=0, le=20, description="Second period grade (0-20)")
    studytime: int = Field(default=2, ge=1, le=4, description="Weekly study time (1-4)")
    absences: int = Field(default=4, ge=0, le=93, description="School absences count (0-93)")
    failures: int = Field(default=0, ge=0, le=4, description="Past class failures (0-4)")

    schoolsup: Literal["yes", "no"] = "no"
    famsup: Literal["yes", "no"] = "no"
    paid: Literal["yes", "no"] = "no"
    activities: Literal["yes", "no"] = "no"
    nursery: Literal["yes", "no"] = "yes"
    higher: Literal["yes", "no"] = "yes"
    internet: Literal["yes", "no"] = "yes"
    romantic: Literal["yes", "no"] = "no"

    school: Literal["GP", "MS"] = "GP"
    sex: Literal["F", "M"] = "F"
    age: int = Field(default=17, ge=15, le=22)
    address: Literal["U", "R"] = "U"
    famsize: Literal["LE3", "GT3"] = "GT3"
    Pstatus: Literal["T", "A"] = "T"
    Medu: int = Field(default=2, ge=0, le=4)
    Fedu: int = Field(default=2, ge=0, le=4)
    Mjob: Literal["teacher", "health", "services", "at_home", "other"] = "other"
    Fjob: Literal["teacher", "health", "services", "at_home", "other"] = "other"
    reason: Literal["home", "reputation", "course", "other"] = "course"
    guardian: Literal["mother", "father", "other"] = "mother"
    traveltime: int = Field(default=1, ge=1, le=4)
    famrel: int = Field(default=4, ge=1, le=5)
    freetime: int = Field(default=3, ge=1, le=5)
    goout: int = Field(default=3, ge=1, le=5)
    Dalc: int = Field(default=1, ge=1, le=5)
    Walc: int = Field(default=1, ge=1, le=5)
    health: int = Field(default=3, ge=1, le=5)


class BatchPredictionRequest(BaseModel):
    """Batch prediction payload containing 1 to 100 validated student records."""

    students: list[StudentFeaturesInput] = Field(..., min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    """Structured prediction response including probabilities, recommendations, and explainability."""

    predicted_g3: float
    raw_predicted_g3: float
    predicted_category: str
    class_probabilities: dict[str, float] | None = None
    model_versions: dict[str, Any]
    top_classifier_features: list[dict[str, Any]]
    top_regressor_features: list[dict[str, Any]]
    recommendations: list[str]
    explainability_disclaimer: str
    local_contributions: list[dict[str, Any]] = Field(default_factory=list)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""

    count: int
    predictions: list[PredictionResponse]
