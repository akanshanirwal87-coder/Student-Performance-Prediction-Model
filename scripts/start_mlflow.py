"""Launch the local MLflow Tracking Server with SQLite backend and local artifact store."""

from __future__ import annotations

import argparse
import subprocess
import sys

from src.config import PROJECT_ROOT, get_logger, load_params
from src.models.mlflow_tracking import resolve_mlflow_uris

logger = get_logger(__name__)


def main() -> None:
    """Start MLflow server locally on Windows or Linux."""
    params = load_params()
    mlflow_cfg = params.get("mlflow", {})
    tracking_uri, art_dir = resolve_mlflow_uris(
        tracking_uri=mlflow_cfg.get("tracking_uri"),
        artifact_root=mlflow_cfg.get("artifact_root"),
    )

    parser = argparse.ArgumentParser(description="Start local MLflow tracking UI/server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    cmd = [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--backend-store-uri",
        tracking_uri,
        "--default-artifact-root",
        art_dir.as_uri(),
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    logger.info("Starting MLflow server at http://%s:%d", args.host, args.port)
    logger.info("Command: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
