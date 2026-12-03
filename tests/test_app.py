"""Integration and AppTest tests for Streamlit pages and prediction monitoring."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT
from src.monitoring.prediction_monitor import (
    compute_monitoring_summary,
    detect_unusual_input,
    get_recent_predictions,
    log_prediction_event,
)
from tests.test_data import _sample_uci_row


def test_app_home_loads_without_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MONITORING_DB_PATH", str(tmp_path / "home_test_mon.db"))
    at = AppTest.from_file(PROJECT_ROOT / "app" / "app.py", default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "Student Performance Prediction System" in at.title[0].value


def test_app_pages_load_without_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MONITORING_DB_PATH", str(tmp_path / "pages_test_mon.db"))
    for page_rel in [
        "app/pages/1_Predict_Performance.py",
        "app/pages/2_Student_Analytics.py",
        "app/pages/3_Model_Insights.py",
        "app/pages/4_Project_Information.py",
    ]:
        at = AppTest.from_file(PROJECT_ROOT / page_rel, default_timeout=25)
        at.run()
        assert not at.exception, f"Page {page_rel} raised exception: {at.exception}"


def test_predict_page_form_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "predict_page_mon.db"
    monkeypatch.setenv("MONITORING_DB_PATH", str(db_file))
    at = AppTest.from_file(
        PROJECT_ROOT / "app" / "pages" / "1_Predict_Performance.py",
        default_timeout=25,
    )
    at.run()
    assert not at.exception

    # Click the form submit button with default valid values
    at.button(key="FormSubmitter:prediction_form-Predict Student Performance").click().run()
    assert not at.exception
    logged = get_recent_predictions(limit=5, db_path=db_file)
    assert len(logged) == 1


def test_monitoring_logging_and_drift_check(tmp_path: Path) -> None:
    db_file = tmp_path / "test_monitoring.db"
    ref_df = pd.DataFrame(
        [_sample_uci_row(G1=11, G2=11, absences=4) for _ in range(30)]
    )

    normal_rec = _sample_uci_row(G1=11, G2=12, absences=4)
    unusual_rec = _sample_uci_row(G1=4, G2=14, absences=35, failures=3)
    assert detect_unusual_input(normal_rec) == []
    assert len(detect_unusual_input(unusual_rec)) == 3

    for idx in range(22):
        rec = unusual_rec if idx == 0 else normal_rec
        log_prediction_event(
            rec,
            {
                "predicted_g3": 12.0,
                "predicted_category": "Average",
                "model_versions": {
                    "version": "v1",
                    "classifier": "decision_tree_classifier",
                    "regressor": "random_forest_regressor",
                },
            },
            db_path=db_file,
        )

    recent = get_recent_predictions(limit=5, db_path=db_file)
    assert len(recent) == 5

    summary = compute_monitoring_summary(reference_df=ref_df, db_path=db_file)
    assert summary["total_predictions"] == 22
    assert summary["unusual_input_count"] == 1
    assert summary["drift_status"]["evaluated"] is True
    assert "G1" in summary["drift_status"]["feature_shifts"]
