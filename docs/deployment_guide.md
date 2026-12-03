# Deployment & Troubleshooting Guide

## 1. Local Deployment — Method 1 (Direct Streamlit on Windows 10/11)

```powershell
# 1. Activate virtual environment (or use .\venv\Scripts\python.exe directly)
.\venv\Scripts\Activate.ps1

# 2. Ensure data & trained model artifacts exist (skip if already generated)
.\venv\Scripts\python.exe -m scripts.run_pipeline --download

# 3. Start Streamlit dashboard
.\venv\Scripts\streamlit.exe run app/app.py
```

Open **http://localhost:8501** in your browser.

### Optional: Start Local MLflow Tracking UI
```powershell
.\venv\Scripts\python.exe -m scripts.start_mlflow --host 127.0.0.1 --port 5000
```
Open **http://127.0.0.1:5000**.

---

## 2. Local Deployment — Method 2 (Docker & Docker Compose)

Requires **Docker Desktop** (Windows) or Docker Engine + Compose v2.

```powershell
# Build and launch with Docker Compose
docker compose up --build

# Stop and remove container (monitoring volume is preserved)
docker compose down
```

Or using `docker` directly:
```powershell
docker build -t student-performance:latest .
docker run -p 8501:8501 student-performance:latest
```

Open **http://localhost:8501**.

---

## 3. Troubleshooting

| Issue | Likely Cause | Fix |
| :--- | :--- | :--- |
| **PowerShell blocks `Activate.ps1`** | Windows script execution policy is `Restricted` | Run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`, or run `.\venv\Scripts\python.exe` / `.\venv\Scripts\streamlit.exe` directly |
| **Port `8501` already in use** | Previous Streamlit or container instance is running | Stop the existing process (`Get-Process streamlit` / `docker compose down`), or run `streamlit run app/app.py --server.port 8502` |
| **Missing model file (`best_classifier.joblib`)** | Training/evaluation has not been run yet | Run `.\venv\Scripts\python.exe -m scripts.run_pipeline --download` |
| **Missing Python dependencies** | Wrong Python interpreter or incomplete install | Reinstall inside `venv`: `.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt` |
| **Dataset not found (`student-mat.csv`)** | Raw CSV missing or not pulled via DVC | Run `.\venv\Scripts\python.exe -m src.data.download_data` or `.\venv\Scripts\dvc.exe pull` |
| **Docker build failure** | Docker Desktop stopped, network blocked during UCI download, or stale cache | Start Docker Desktop, verify internet access for `pip` & UCI download, and retry `docker build --no-cache -t student-performance:latest .` |
| **MLflow tracking server errors** | Port `5000` conflict or invalid relative SQLite path | Run `.\venv\Scripts\python.exe -m scripts.start_mlflow --port 5001` or check `.env` / `params.yaml` `mlflow.tracking_uri` |

---

## 4. Optional Public Hosting (Separate from Core Local Setup)

These free-tier options require no AWS or Kubernetes:
- **Streamlit Community Cloud:** Connect the GitHub repository, set entrypoint to `app/app.py` and Python `3.11`, and ensure `models/artifacts/best_*.joblib` are either committed on a deployment branch or bootstrapped cleanly at app startup via `scripts.docker_entrypoint.ensure_artifacts_ready()`.
- **Hugging Face Spaces (Docker Space):** Create a Docker Space using the existing `Dockerfile` (note: Hugging Face Spaces expects port `7860` by default unless configured via `app_port: 8501` in the Space `README.md` YAML header).
