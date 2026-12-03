"""Configuration and logging utilities for the Student Performance Prediction System."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Repository root resolved dynamically regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a formatted logger for project modules."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file relative to PROJECT_ROOT if not absolute."""
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {resolved}")
    return data


def load_params(params_path: str | Path | None = None) -> dict[str, Any]:
    """Load pipeline parameters from params.yaml."""
    target = params_path or os.getenv("PARAMS_PATH", "params.yaml")
    return load_yaml(target)


def load_model_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load model and schema configuration from configs/model_config.yaml."""
    target = config_path or os.getenv("CONFIG_PATH", "configs/model_config.yaml")
    return load_yaml(target)


def resolve_project_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT unless already absolute."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p
