# Automated Testing Report

## 1. Test Execution Summary
- **Command:** `.\venv\Scripts\pytest.exe -v`
- **Python Environment:** Python 3.11.18, Pytest 9.2.0
- **Result:** **32 passed, 0 failed, 0 skipped** (execution time: `31.11s`)
- **Isolation Policy:** All tests use small synthetic DataFrames or isolated `tmp_path` directories and environment overrides; no network downloads or mutations to production artifacts occur during test execution.

---

## 2. Test Modules & Coverage Breakdown

| Test File | Test Count | Covered Capabilities |
| :--- | :---: | :--- |
| `tests/test_data.py` | 9 | CSV loading, valid UCI & `attendance_enabled` schema validation, missing column rejection, out-of-range grade rejection, invalid category rejection, missing value & duplicate reporting, `(attended_classes / total_classes) * 100` calculation & validation, configurable grade-to-category mapping |
| `tests/test_preprocessing.py` | 7 | Duplicate removal, target leakage rejection (`G3` / `performance_category`), reproducible splitting, missing value & unseen category imputation/encoding, zero test-to-train scaling leakage, engineered domain columns |
| `tests/test_training.py` | 3 | `DecisionTreeClassifier` & `RandomForestClassifier` tuning/evaluation, `DecisionTreeRegressor` & `RandomForestRegressor` tuning/evaluation, artifact save/load & feature importance extraction |
| `tests/test_prediction.py` | 4 | Valid single-student prediction, partial inputs with defaults, invalid input & `G3` leakage rejection, missing model artifact error handling |
| `tests/test_explainability.py` | 2 | Global tree-based feature importance summary with non-causality disclaimer, local cohort sensitivity explanation & empty-baseline fallback |
| `tests/test_mlflow.py` | 2 | Relative SQLite tracking URI resolution, idempotent MLflow experiment creation |
| `tests/test_app.py` | 4 | Streamlit `AppTest` page rendering (`app/app.py` + all 4 `app/pages/*.py`), prediction form submission into isolated SQLite DB, unusual-input detection & statistical drift evaluation |
| `tests/test_pipeline_integration.py` | 1 | Full end-to-end isolated pipeline (`validate_raw_file` → `run_preprocessing` → `run_feature_engineering` → `train_all_models` → `evaluate_all_models` → `StudentPerformancePredictor` → `log_prediction_event`) |

---

## 3. Running Tests Locally (Windows PowerShell)

```powershell
# Run full suite
.\venv\Scripts\pytest.exe -v

# Run a single module
.\venv\Scripts\pytest.exe -v tests/test_pipeline_integration.py
```
