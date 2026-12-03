"""Container entrypoint ensuring model artifacts are prepared before starting Streamlit."""

from __future__ import annotations

import os
import subprocess
import sys

from src.config import PROJECT_ROOT, get_logger, load_model_config, load_params, resolve_project_path
from scripts.run_pipeline import run_full_pipeline

logger = get_logger(__name__)


def ensure_artifacts_ready() -> None:
    """Verify raw data and selected model bundles exist; build them if missing."""
    params = load_params()
    cfg = load_model_config()

    raw_file = resolve_project_path(params["data"]["raw_file"])
    art_dir = resolve_project_path(cfg["paths"]["artifacts_dir"])
    best_clf = art_dir / "best_classifier.joblib"
    best_reg = art_dir / "best_regressor.joblib"

    if raw_file.exists() and best_clf.exists() and best_reg.exists():
        logger.info("Verified dataset and trained model artifacts are present.")
        return

    logger.warning(
        "Required dataset or model artifacts missing in container; running bootstrap pipeline..."
    )
    run_full_pipeline(download=True, with_eda=True, with_mlflow=False)


def main() -> None:
    """Ensure artifacts exist and launch the Streamlit server."""
    ensure_artifacts_ready()

    port = os.getenv("STREAMLIT_SERVER_PORT", "8501")
    address = os.getenv("STREAMLIT_SERVER_ADDRESS", "0.0.0.0")
    app_path = str(PROJECT_ROOT / "app" / "app.py")

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        app_path,
        f"--server.port={port}",
        f"--server.address={address}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
    ]
    logger.info("Launching Streamlit: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
