# System Architecture Documentation

## 1. High-Level Overview
The **Student Performance Prediction System** follows a modular, layered MLOps architecture designed for local execution on Windows 10/11 and portable containerized deployment with Docker.

```mermaid
flowchart TD
    A["UCI Raw Dataset (data/raw/student-mat.csv, DVC tracked)"] --> B["Schema & Integrity Validation (src/data/validate_data.py)"]
    B --> C["Exploratory Data Analysis (src/data/eda.py -> reports/figures/)"]
    B --> D["Cleaning & Stratified Split (src/data/preprocess.py -> data/processed/)"]
    D --> E["Leakage-Free Feature Engineering (src/features/build_features.py)"]
    E --> F["GridSearchCV Training (src/models/train.py)"]
    F --> G["Multi-Criteria Evaluation & Selection (src/models/evaluate.py)"]
    G --> H["Versioned Artifacts (models/artifacts/best_*.joblib)"]
    G --> I["MLflow Experiment Tracking & Registry (sqlite:///mlflow.db)"]
    H --> J["Validated Inference & Explainability (src/models/predict.py, src/models/explain.py)"]
    J --> K["Multi-Page Streamlit Dashboard (app/app.py & app/pages/*.py)"]
    K --> L["SQLite Monitoring & Drift Check (src/monitoring/prediction_monitor.py)"]
```

---

## 2. Layer Responsibilities

1. **Configuration Layer (`params.yaml`, `configs/model_config.yaml`, `src/config.py`)**:
   - Externalizes dataset paths, schema constraints, `G3` category thresholds, hyperparameter tuning grids, and monitoring thresholds.
   - Resolves paths relative to `PROJECT_ROOT` via `pathlib` for cross-platform compatibility.
2. **Data & Validation Layer (`src/data/`)**:
   - `download_data.py`: Downloads raw UCI archive and extracts `student-mat.csv` verbatim.
   - `validate_data.py`: Enforces column names, data types, numeric bounds, and allowed categories for `uci_absences` and optional `attendance_enabled` (`(attended_classes / total_classes) * 100`) schemas.
   - `preprocess.py`: Deduplicates records, derives `performance_category` target from `G3`, and performs a reproducible stratified split (`random_state=42`).
3. **Feature & Pipeline Layer (`src/features/build_features.py`)**:
   - `StudentFeatureEngineer` (stateless `BaseEstimator`/`TransformerMixin`): generates deterministic domain features (`grade_avg_g1_g2`, `grade_trend_g2_g1`, `parent_edu_avg`, `alcohol_avg`, `support_count`, `high_absence_flag`) and blocks target leakage (`G3` / `performance_category`).
   - `ColumnTransformer`: fits `SimpleImputer`, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` strictly on training data.
4. **Modeling, Evaluation & Explainability Layer (`src/models/`)**:
   - `train.py`: Tunes `DecisionTree` and `RandomForest` pipelines via 5-fold `GridSearchCV`.
   - `evaluate.py`: Computes classification and regression metrics, selects winners via balanced multi-metric criteria, and saves comparison charts and `model_selection_report.md`.
   - `mlflow_tracking.py`: Logs runs, metrics, plots, and registered models to `sqlite:///mlflow.db` and `./mlartifacts`.
   - `predict.py` & `explain.py`: Serves validated predictions, `predict_proba` class probabilities, tailored academic support suggestions, and local cohort sensitivity explanations.
5. **Presentation & Monitoring Layer (`app/`, `src/monitoring/`)**:
   - Multi-page Streamlit UI (`app/app.py` + 4 subpages) backed by `src/ui_helpers.py` and `src/monitoring/prediction_monitor.py` (`data/monitoring.db`).
