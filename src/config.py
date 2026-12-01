"""Configuration loading and path resolution.

All configuration paths are relative to the project root, never to the current
working directory. This keeps notebooks, CLIs, tests, and Streamlit consistent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "config.yaml"
DEFAULT_TRAINING_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "training_config.yaml"
DEFAULT_DATA_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "data_config.yaml"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping, raising a clear error when the file is invalid."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the application/data configuration."""
    return load_yaml(path or DEFAULT_CONFIG_PATH)


def load_training_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the training configuration."""
    return load_yaml(path or DEFAULT_TRAINING_CONFIG_PATH)


def load_data_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the data-pipeline configuration (source, cleaning, split, loaders)."""
    return load_yaml(path or DEFAULT_DATA_CONFIG_PATH)


def resolve_path(path: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve a configured path against the project root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate
