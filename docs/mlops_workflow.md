# MLOps Workflow Documentation (DVC + MLflow + Git)

## 1. Git vs. DVC Responsibilities

| Artifact Category | Managed By | Tracked Files |
| :--- | :--- | :--- |
| Source code, tests, Docker, CI/CD | **Git** | `src/`, `app/`, `tests/`, `scripts/`, `Dockerfile`, `.github/` |
| Pipeline & parameter definitions | **Git** | `params.yaml`, `configs/model_config.yaml`, `dvc.yaml`, `dvc.lock` |
| Dataset & model pointer files | **Git** | `data/raw/student-mat.csv.dvc`, `.dvc/config`, `.dvcignore` |
| Compact evaluation reports & plots | **Git** (via `cache: false` in `dvc.yaml`) | `reports/evaluation/*`, `reports/figures/*`, `models/artifacts/model_registry.json` |
| Raw & processed datasets | **DVC** | `data/raw/student-mat.csv`, `data/processed/*.csv`, `data/processed/preprocessor.joblib` |
| Trained binary model pipelines | **DVC** | `models/artifacts/*.joblib` |
| Experiment metrics, params & registry DB | **MLflow (Local SQLite)** | `mlflow.db`, `mlartifacts/` (gitignored local tracking store) |

---

## 2. DVC Pipeline Stages (`dvc.yaml`)

1. **`validate_data`** (`src.data.validate_data`): Checks schema, dtypes, bounds, missing values, and duplicates on `data/raw/student-mat.csv`.
2. **`preprocess`** (`src.data.preprocess`): Cleans duplicates, derives `performance_category` target from `G3` using `params.yaml` thresholds, and creates reproducible stratified `train.csv` / `test.csv`.
3. **`build_features`** (`src.features.build_features`): Fits `StudentFeatureEngineer` and `ColumnTransformer` strictly on `train.csv` and transforms train/test splits.
4. **`train`** (`src.models.train`): Runs `GridSearchCV` (5-fold CV) for `DecisionTreeClassifier`, `RandomForestClassifier`, `DecisionTreeRegressor`, and `RandomForestRegressor`.
5. **`evaluate`** (`src.models.evaluate`): Computes classification and regression metrics, generates evaluation/feature-importance plots, selects `best_classifier.joblib` and `best_regressor.joblib` using multi-criteria scoring, and updates `model_selection_report.md` and `model_registry.json`.

---

## 3. Common DVC Commands (Windows PowerShell)

Ensure the virtual environment `Scripts` directory is active or on `PATH` so `python` inside `dvc.yaml` resolves to `venv\Scripts\python.exe`:

```powershell
# Activate virtual environment (or prepend to PATH for current session)
$env:Path = "$PWD\venv\Scripts;$env:Path"

# Initialize DVC and configure local remote (already done once)
dvc init
dvc remote add -d local_storage .dvc-local-remote

# Track raw dataset version
dvc add data/raw/student-mat.csv

# View pipeline Directed Acyclic Graph
dvc dag

# Reproduce pipeline (skips unchanged stages automatically)
dvc repro

# Check pipeline & data status
dvc status

# Show tracked metrics
dvc metrics show

# Push DVC-tracked data and models to configured DVC remote
dvc push
```

---

## 4. Demonstrating Dataset & Parameter Version Changes

1. **Parameter Change:** Edit a parameter in `params.yaml` (e.g., `data.test_size` or `target.performance_thresholds`), then run:
   ```powershell
   dvc repro
   dvc diff
   ```
   DVC automatically detects which stages depend on the changed parameter in `params.yaml` and re-runs only affected downstream stages, updating `dvc.lock`.

2. **Dataset Version Change:** Replace or update `data/raw/student-mat.csv`, then run:
   ```powershell
   dvc add data/raw/student-mat.csv
   dvc repro
   dvc push
   git add data/raw/student-mat.csv.dvc dvc.lock
   git commit -m "Update dataset version and reproduce pipeline"
   ```

3. **Pushing to Git & Remote Storage:**
   ```powershell
   # Push DVC artifacts to configured remote (local_storage or e.g. DagsHub/SSH/GDrive)
   dvc push

   # Push code, dvc.yaml, dvc.lock, and .dvc pointer files to GitHub
   git push origin main
   ```

---

## 5. MLflow Experiment Reproduction

```powershell
# Log current models, parameters, metrics, plots, and register winners in sqlite:///mlflow.db
.\venv\Scripts\python.exe -m src.models.mlflow_tracking

# Launch MLflow UI at http://127.0.0.1:5000
.\venv\Scripts\python.exe -m scripts.start_mlflow --host 127.0.0.1 --port 5000
```
