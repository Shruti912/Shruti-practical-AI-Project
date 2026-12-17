"""Configuration loading and repository path helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPOSITORY_ROOT / "configs" / "experiment.yaml"
RESULTS_DIRECTORY = REPOSITORY_ROOT / "results"
ARTIFACTS_DIRECTORY = REPOSITORY_ROOT / "artifacts"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load the experiment configuration from YAML.

    Args:
        config_path: Optional path to a YAML file. Defaults to ``configs/experiment.yaml``.

    Returns:
        Nested dictionary of configuration values.
    """
    path = config_path or DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as config_file:
        loaded: dict[str, Any] = yaml.safe_load(config_file)
    return loaded


def resolve_path(relative_path: str) -> Path:
    """Resolve a repository-relative path so code never depends on a local machine layout."""
    return REPOSITORY_ROOT / relative_path


def ensure_output_directories() -> None:
    """Create the results and artifacts directories if they do not exist."""
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
