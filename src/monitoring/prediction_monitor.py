"""SQLite-backed prediction monitoring, input anomaly checks, and drift summary utilities."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import get_logger, load_model_config, resolve_project_path

logger = get_logger(__name__)


def get_monitoring_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve SQLite monitoring database path."""
    cfg = load_model_config()
    target = db_path or os.getenv(
        "MONITORING_DB_PATH",
        cfg.get("paths", {}).get("monitoring_db", "data/monitoring.db"),
    )
    resolved = resolve_project_path(target)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def init_monitoring_db(db_path: str | Path | None = None) -> Path:
    """Create the prediction_logs SQLite table if it does not already exist."""
    resolved = get_monitoring_db_path(db_path)
    with sqlite3.connect(resolved) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                model_version TEXT NOT NULL,
                classifier_name TEXT NOT NULL,
                regressor_name TEXT NOT NULL,
                g1 REAL NOT NULL,
                g2 REAL NOT NULL,
                absences REAL,
                studytime INTEGER,
                failures INTEGER,
                predicted_g3 REAL NOT NULL,
                predicted_category TEXT NOT NULL,
                unusual_input_flag INTEGER NOT NULL DEFAULT 0,
                unusual_reasons TEXT
            )
            """
        )
        conn.commit()
    return resolved


def detect_unusual_input(record: dict[str, Any]) -> list[str]:
    """Check whether an input record contains statistically unusual or extreme values."""
    reasons: list[str] = []
    absences = record.get("absences")
    if absences is not None and float(absences) > 30:
        reasons.append(f"High absences count ({absences} > 30)")

    g1 = record.get("g1", record.get("G1"))
    g2 = record.get("g2", record.get("G2"))
    if g1 is not None and g2 is not None and abs(float(g2) - float(g1)) >= 8:
        reasons.append(f"Large G1-to-G2 score shift ({g1} -> {g2})")

    failures = record.get("failures")
    if failures is not None and int(failures) >= 3:
        reasons.append(f"Repeated prior failures ({failures} >= 3)")

    return reasons


def log_prediction_event(
    input_record: dict[str, Any],
    prediction_result: dict[str, Any],
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Persist an anonymized prediction record and anomaly flag to SQLite."""
    resolved = init_monitoring_db(db_path)
    reasons = detect_unusual_input(input_record)
    versions = prediction_result.get("model_versions", {})

    event = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": str(versions.get("version", "v1")),
        "classifier_name": str(versions.get("classifier", "best_classifier")),
        "regressor_name": str(versions.get("regressor", "best_regressor")),
        "g1": float(input_record.get("G1", 0.0)),
        "g2": float(input_record.get("G2", 0.0)),
        "absences": (
            float(input_record["absences"])
            if input_record.get("absences") is not None
            else None
        ),
        "studytime": (
            int(input_record["studytime"])
            if input_record.get("studytime") is not None
            else None
        ),
        "failures": (
            int(input_record["failures"])
            if input_record.get("failures") is not None
            else None
        ),
        "predicted_g3": float(prediction_result["predicted_g3"]),
        "predicted_category": str(prediction_result["predicted_category"]),
        "unusual_input_flag": 1 if reasons else 0,
        "unusual_reasons": json.dumps(reasons),
    }

    with sqlite3.connect(resolved) as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (
                timestamp_utc, model_version, classifier_name, regressor_name,
                g1, g2, absences, studytime, failures,
                predicted_g3, predicted_category, unusual_input_flag, unusual_reasons
            ) VALUES (
                :timestamp_utc, :model_version, :classifier_name, :regressor_name,
                :g1, :g2, :absences, :studytime, :failures,
                :predicted_g3, :predicted_category, :unusual_input_flag, :unusual_reasons
            )
            """,
            event,
        )
        conn.commit()

    return event


def get_recent_predictions(
    limit: int = 20,
    db_path: str | Path | None = None,
) -> pd.DataFrame:
    """Retrieve recent anonymized prediction logs ordered newest-first."""
    resolved = init_monitoring_db(db_path)
    with sqlite3.connect(resolved) as conn:
        df = pd.read_sql_query(
            """
            SELECT timestamp_utc, model_version, classifier_name, regressor_name,
                   g1, g2, absences, studytime, failures,
                   predicted_g3, predicted_category, unusual_input_flag, unusual_reasons
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=(int(limit),),
        )
    return df


def compute_monitoring_summary(
    reference_df: pd.DataFrame | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute prediction counts, unusual input count, and measured distribution shifts."""
    resolved = init_monitoring_db(db_path)
    cfg = load_model_config().get("monitoring", {})
    min_records = int(cfg.get("min_records_for_drift", 20))
    abs_z_thresh = float(cfg.get("drift_absences_z_threshold", 2.5))
    grade_z_thresh = float(cfg.get("drift_grade_z_threshold", 2.5))

    with sqlite3.connect(resolved) as conn:
        logs = pd.read_sql_query("SELECT * FROM prediction_logs", conn)

    total_predictions = int(len(logs))
    unusual_count = int(logs["unusual_input_flag"].sum()) if total_predictions else 0
    category_counts = (
        {str(k): int(v) for k, v in logs["predicted_category"].value_counts().items()}
        if total_predictions
        else {}
    )

    drift_status: dict[str, Any] = {
        "evaluated": False,
        "reason": f"Need at least {min_records} logged predictions to measure distribution shift (currently {total_predictions}).",
        "feature_shifts": {},
    }

    if reference_df is not None and total_predictions >= min_records:
        shifts: dict[str, Any] = {}
        checks = [
            ("G1", "g1", grade_z_thresh),
            ("G2", "g2", grade_z_thresh),
            ("absences", "absences", abs_z_thresh),
        ]
        for ref_col, log_col, z_thresh in checks:
            if ref_col in reference_df.columns and log_col in logs.columns:
                ref_series = pd.to_numeric(reference_df[ref_col], errors="coerce").dropna()
                cur_series = pd.to_numeric(logs[log_col], errors="coerce").dropna()
                if len(ref_series) > 1 and len(cur_series) >= min_records:
                    ref_mean = float(ref_series.mean())
                    ref_std = float(ref_series.std())
                    cur_mean = float(cur_series.mean())
                    se = ref_std / np.sqrt(len(cur_series)) if ref_std > 0 else 0.0
                    z_score = (cur_mean - ref_mean) / se if se > 0 else 0.0
                    shifts[ref_col] = {
                        "reference_mean": round(ref_mean, 3),
                        "current_mean": round(cur_mean, 3),
                        "z_score": round(float(z_score), 3),
                        "shift_detected": bool(abs(z_score) > z_thresh),
                    }
        drift_status = {
            "evaluated": True,
            "reason": "Evaluated using two-sample mean z-test against training baseline.",
            "feature_shifts": shifts,
        }

    return {
        "total_predictions": total_predictions,
        "unusual_input_count": unusual_count,
        "category_counts": category_counts,
        "drift_status": drift_status,
    }


def run_synthetic_monitoring_demo(
    n_samples: int = 25,
    db_path: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate synthetic anonymized test predictions to demonstrate monitoring & drift detection.

    Note: Uses synthetic test inputs strictly for monitoring demonstration; never treated as real students.
    """
    from src.config import load_params
    from src.models.predict import StudentPerformancePredictor

    params = load_params()
    train_path = resolve_project_path(params["data"]["processed_dir"]) / "train.csv"
    ref_df = pd.read_csv(train_path) if train_path.exists() else None
    demo_db = db_path or resolve_project_path("data/monitoring_demo.db")

    rng = np.random.default_rng(seed)
    predictor = StudentPerformancePredictor()

    for idx in range(n_samples):
        g1 = int(rng.integers(4, 19))
        g2 = int(np.clip(g1 + int(rng.integers(-2, 3)), 0, 20))
        absences = int(rng.integers(0, 20))
        if idx == 0:
            absences = 36  # One synthetic unusual input for alert demonstration
        record = {
            "G1": g1,
            "G2": g2,
            "studytime": int(rng.integers(1, 5)),
            "absences": absences,
            "failures": int(rng.choice([0, 0, 0, 1, 2])),
            "schoolsup": str(rng.choice(["yes", "no"])),
            "famsup": str(rng.choice(["yes", "no"])),
        }
        result = predictor.predict_one(record, fill_optional_defaults=True)
        log_prediction_event(record, result, db_path=demo_db)

    summary = compute_monitoring_summary(reference_df=ref_df, db_path=demo_db)
    logger.info(
        "Synthetic monitoring demo complete (%d records -> %s): %s",
        n_samples,
        demo_db,
        summary["drift_status"]["reason"],
    )
    return summary


def main() -> None:
    """CLI entrypoint for inspecting monitoring metrics or running a synthetic demo."""
    import argparse

    parser = argparse.ArgumentParser(description="Inspect prediction monitoring & drift metrics.")
    parser.add_argument("--demo", action="store_true", help="Run synthetic monitoring demonstration.")
    parser.add_argument("--samples", type=int, default=25, help="Number of synthetic demo records.")
    parser.add_argument("--db-path", type=str, default=None, help="Override SQLite monitoring DB path.")
    args = parser.parse_args()

    if args.demo:
        summary = run_synthetic_monitoring_demo(n_samples=args.samples, db_path=args.db_path)
    else:
        from src.config import load_params

        params = load_params()
        train_path = resolve_project_path(params["data"]["processed_dir"]) / "train.csv"
        ref_df = pd.read_csv(train_path) if train_path.exists() else None
        summary = compute_monitoring_summary(reference_df=ref_df, db_path=args.db_path)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
