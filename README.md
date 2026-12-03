# Student Performance Prediction System

An end-to-end **Machine Learning, MLOps, and DevOps** software engineering system that predicts student final grades (`G3`, 0–20 scale) and performance tiers (`At Risk`, `Average`, `Good`, `Excellent`) to help educators identify students who may benefit from early academic support. Designed to run locally on **Windows 10/11** and inside **Docker** with zero paid cloud dependencies.

---

## 1. Project Overview
The Student Performance Prediction System pairs dual predictive modeling (**Regression** + **Multi-class Classification**) with automated schema validation, leakage-free scikit-learn pipelines, DVC data/pipeline versioning, SQLite-backed MLflow experiment tracking, a 5-page interactive Streamlit dashboard, SQLite prediction monitoring, Pytest automation, Docker containerization, and GitHub Actions CI/CD.

---

## 2. Problem Statement
Educational institutions often identify struggling students only after final exams, when intervention opportunities have passed. Using prior term assessments (`G1`, `G2`), school absences, study habits, past class failures, and support indicators, educators need a transparent, reproducible, and reliable early-warning tool—without leaking target grades or confusing statistical predictors with causal proof.

---

## 3. Objectives
1. Collect, version, and strictly validate the real-world UCI Student Performance dataset without modifying raw data.
2. Perform reproducible Exploratory Data Analysis (EDA) and leakage-free preprocessing.
3. Train, tune, and compare Decision Tree and Random Forest models for both **Classification** and **Regression**.
4. Select winning models using multi-criteria evaluation (not raw accuracy alone) and document model explainability carefully.
5. Track experiments, parameters, plots, and registered models locally with MLflow + SQLite.
6. Version datasets and reproducible stages with DVC.
7. Serve predictions, analytics, explainability, and monitoring through an interactive Streamlit dashboard.
8. Automate quality checks, testing, and Docker builds via Pytest and GitHub Actions.

---

## 4. Key Features
- **Dual Prediction Tasks:** Numeric grade estimation (`G3` via `RandomForestRegressor`) and tier classification (`performance_category` via `DecisionTreeClassifier`), with configurable thresholds in `params.yaml`.
- **Leakage & Schema Guards:** Supports UCI `absences` natively and a separate `attendance_enabled` schema (`(attended_classes / total_classes) * 100`), never mislabeling `absences` as attendance percentage and explicitly rejecting `G3` in feature inputs.
- **Model Explainability:** Global tree feature importance plus per-student local cohort sensitivity analysis with explicit predictive-association vs. causation disclaimers.
- **Full MLOps & DevOps Stack:** DVC (`dvc.yaml`, `dvc.lock`), MLflow (`sqlite:///mlflow.db`), SQLite monitoring (`data/monitoring.db`), Docker/Compose, and GitHub Actions CI/CD.

---

## 5. Technology Stack
- **Language:** Python 3.11
- **ML & Data:** Scikit-learn, Pandas, NumPy, Joblib
- **Visualization:** Plotly, Matplotlib, Seaborn
- **MLOps:** MLflow, DVC
- **Frontend:** Streamlit
- **DevOps & CI/CD:** Git, GitHub, Docker, Docker Compose, GitHub Actions
- **Testing & Config:** Pytest, PyYAML, python-dotenv, SQLite

---

## 6. System Architecture
See [docs/architecture.md](docs/architecture.md) for the full Mermaid diagram and layer breakdown.

```text
data/raw/student-mat.csv (DVC tracked)
  └─► validate_data.py ─► preprocess.py (train/test split) ─► build_features.py (ColumnTransformer fit on train only)
        └─► train.py (5-fold GridSearchCV) ─► evaluate.py (multi-criteria selection + plots)
              ├─► models/artifacts/best_*.joblib
              ├─► mlflow.db & ./mlartifacts (MLflow tracking & registry)
              └─► app/app.py (5-page Streamlit UI) ─► data/monitoring.db (SQLite monitoring)
```

---

## 7. Dataset Source & Description
- **Source:** [UCI Machine Learning Repository — Student Performance (ID 320)](https://archive.ics.uci.edu/dataset/320/student+performance), Mathematics dataset (`student-mat.csv`, 395 records, 33 columns).
- **Important Feature Note:** The UCI dataset provides school **`absences`** (integer count 0–93), not attendance percentages. Attendance percentages are supported separately via the `attendance_enabled` schema (`(attended_classes / total_classes) * 100`).
- **Full Documentation:** [docs/dataset.md](docs/dataset.md)

---

## 8. Folder Structure
```text
Student-Performance-Prediction-Model/
├── .github/workflows/          # ci.yml & docker-build.yml
├── .streamlit/config.toml      # Dashboard theme & server config
├── app/
│   ├── app.py                  # Page 1: Home Dashboard
│   └── pages/
│       ├── 1_Predict_Performance.py
│       ├── 2_Student_Analytics.py
│       ├── 3_Model_Insights.py
│       └── 4_Project_Information.py
├── configs/model_config.yaml   # Schema constraints, paths, monitoring config
├── data/
│   ├── raw/                    # Immutable raw UCI CSV + .dvc pointer
│   └── processed/              # Stratified train/test splits & transformed features
├── docs/                       # Architecture, model card, dataset, testing, MLOps, deployment docs
├── models/artifacts/           # Versioned .joblib pipelines & model_registry.json
├── notebooks/01_eda.ipynb      # Interactive Exploratory Data Analysis notebook
├── reports/
│   ├── evaluation/             # JSON summaries & model_selection_report.md
│   └── figures/                # EDA & model evaluation PNG charts
├── scripts/                    # run_pipeline.py, start_mlflow.py, docker_entrypoint.py
├── src/
│   ├── config.py
│   ├── ui_helpers.py
│   ├── data/                   # download_data.py, validate_data.py, eda.py, preprocess.py
│   ├── features/               # build_features.py
│   ├── models/                 # train.py, evaluate.py, predict.py, explain.py, mlflow_tracking.py, model_utils.py
│   └── monitoring/             # prediction_monitor.py
├── tests/                      # 8 Pytest unit & integration test modules
├── Dockerfile
├── docker-compose.yml
├── dvc.yaml & dvc.lock
├── params.yaml
├── pyproject.toml
├── requirements.txt & requirements-dev.txt
└── README.md
```

---

## 9. Installation Instructions (Windows PowerShell)

```powershell
# 1. Clone repository
git clone https://github.com/akanshanirwal87-coder/Student-Performance-Prediction-Model.git
cd Student-Performance-Prediction-Model

# 2. Create Python 3.11 virtual environment
python -m venv venv

# (Optional, once per user if PowerShell blocks scripts)
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# 3. Activate environment & install dependencies
.\venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

# 4. Copy environment template
Copy-Item .env.example .env
```

---

## 10. Preprocessing & EDA Instructions
```powershell
# Download raw UCI dataset (without modifying raw data)
.\venv\Scripts\python.exe -m src.data.download_data

# Validate schema, missing values, and duplicates
.\venv\Scripts\python.exe -m src.data.validate_data

# Generate EDA charts (reports/figures/) and summary JSON
.\venv\Scripts\python.exe -m src.data.eda

# Clean & split train/test (80/20 stratified, random_state=42)
.\venv\Scripts\python.exe -m src.data.preprocess

# Fit feature engineering & ColumnTransformer strictly on training split
.\venv\Scripts\python.exe -m src.features.build_features
```

---

## 11. Model Training & Evaluation Instructions
```powershell
# Train & tune DecisionTree and RandomForest (Classification + Regression)
.\venv\Scripts\python.exe -m src.models.train

# Evaluate models, generate plots, select winners, and write model_selection_report.md
.\venv\Scripts\python.exe -m src.models.evaluate

# Or run the entire pipeline in one command:
.\venv\Scripts\python.exe -m scripts.run_pipeline --download --with-mlflow
```
See [reports/evaluation/model_selection_report.md](reports/evaluation/model_selection_report.md) and [docs/model_card.md](docs/model_card.md) for full comparison metrics and selection rationale.

---

## 12. MLflow Instructions
```powershell
# Log runs, metrics, plots, and register winning models in sqlite:///mlflow.db
.\venv\Scripts\python.exe -m src.models.mlflow_tracking

# Launch local MLflow Tracking UI at http://127.0.0.1:5000
.\venv\Scripts\python.exe -m scripts.start_mlflow --host 127.0.0.1 --port 5000
```

---

## 13. DVC Instructions
Ensure `.\venv\Scripts` is active or prepended to `PATH` on Windows so DVC executes the venv's Python:
```powershell
$env:Path = "$PWD\venv\Scripts;$env:Path"

# View pipeline DAG
dvc dag

# Reproduce pipeline stages (respects params.yaml & dvc.lock)
dvc repro

# Verify status and push tracked data/models to local DVC remote
dvc status
dvc push
```
See [docs/mlops_workflow.md](docs/mlops_workflow.md) for Git vs. DVC responsibilities and dataset versioning examples.

---

## 14. Streamlit Instructions
```powershell
.\venv\Scripts\streamlit.exe run app/app.py
```
Access the dashboard at **http://localhost:8501**.

---

## 15. Docker Instructions
```powershell
# Build and run with Docker Compose
docker compose up --build

# Or build and run directly
docker build -t student-performance:latest .
docker run -p 8501:8501 student-performance:latest

# Stop containers
docker compose down
```
See [docs/deployment_guide.md](docs/deployment_guide.md) for troubleshooting and optional Streamlit Community Cloud / Hugging Face Spaces notes.

---

## 16. GitHub Actions CI/CD
- **`.github/workflows/ci.yml`:** Runs on `push` and `pull_request` (`main`, `develop`, `feature/**`) — checks Python syntax & `ruff` lint rules, executes `pytest -v`, and verifies `docker build`.
- **`.github/workflows/docker-build.yml`:** Runs on `main` pushes — executes `pytest -v`, builds the Docker image, and optionally pushes to Docker Hub using `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` GitHub Secrets.
- See [.github/README.md](.github/README.md) for branching conventions and pinned action versions.

---

## 17. Testing Instructions
```powershell
.\venv\Scripts\pytest.exe -v
```
See [docs/testing_report.md](docs/testing_report.md) for the full breakdown of the **32 passing unit & integration tests**.

---

## 18. Monitoring & Retraining Instructions
- Live predictions made in Streamlit are logged (anonymized, without PII) to SQLite (`data/monitoring.db`) with timestamps, model versions, and unusual-input alerts.
- Statistical distribution shift checks require at least `20` logged predictions (`configs/model_config.yaml`: `min_records_for_drift: 20`) and never trigger blind retraining from a single input.
```powershell
# Inspect current monitoring metrics
.\venv\Scripts\python.exe -m src.monitoring.prediction_monitor

# Run synthetic anonymized demonstration (writes to data/monitoring_demo.db)
.\venv\Scripts\python.exe -m src.monitoring.prediction_monitor --demo --samples 25
```
When sustained drift is observed or new validated cohort data is collected, retrain via `dvc repro` and log updated runs with `src.models.mlflow_tracking`.

---

## 19. Generated Visualizations & Dashboard Views
All static EDA and evaluation charts are generated inside `reports/figures/`:
- `grade_distribution.png` — Period grade histograms (`G1`, `G2`, `G3`)
- `studytime_distribution.png` — Weekly study-time counts and `G3` boxplots
- `absences_vs_final_grade.png` — Absences vs. `G3` scatter & regression fit
- `previous_grades_vs_final_grade.png` — `G1` & `G2` vs. `G3` correlations
- `correlation_heatmap.png` — Numeric feature correlation matrix
- `performance_category_distribution.png` — Tier counts (`At Risk`, `Average`, `Good`, `Excellent`)
- `confusion_matrix_decision_tree.png` & `confusion_matrix_random_forest.png`
- `model_evaluation_comparison.png` & `regression_predictions_vs_actual.png`
- `feature_importance.png` — Top global predictors (classification & regression)

---

## 20. Limitations
- Trained on 395 Mathematics records from two Portuguese secondary schools (2005–2006); generalization to other institutions or curricula requires local validation.
- Predictive models capture historical correlations, not causal mechanisms.
- Contains 38 `G3 = 0` records that introduce error variance near borderline dropout cases.

---

## 21. Future Enhancements
- Multi-subject support (`student-mat.csv` + `student-por.csv`) and configurable institutional `attendance_enabled` data ingestion.
- FastAPI REST inference microservice alongside Streamlit.
- Scheduled automated drift evaluation and alerting reports.

---

## 22. Author & License
- **Repository:** [Student-Performance-Prediction-Model](https://github.com/akanshanirwal87-coder/Student-Performance-Prediction-Model)
- **License:** [MIT License](LICENSE)
