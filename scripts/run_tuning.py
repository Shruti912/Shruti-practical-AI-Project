"""Stage 1: tune each neural architecture on the validation split and save the winners.

Every training run is appended to ``results/tuning_results.csv`` as soon as it finishes, so the
search can be stopped and restarted without losing work.

Usage (from the repository root):
    uv run python scripts/run_tuning.py
"""

from __future__ import annotations

import yaml

from turbofan_rul.config import RESULTS_DIRECTORY, ensure_output_directories, load_config, resolve_path
from turbofan_rul.experiments.tuning import tune_architecture


def main() -> None:
    """Run (or resume) the one-at-a-time search for every architecture listed in the config."""
    config = load_config()
    ensure_output_directories()
    checkpoint_path = RESULTS_DIRECTORY / "tuning_results.csv"
    selected_hyperparameters = {}
    for architecture in config["tuning"]["architectures"]:
        selected_hyperparameters[architecture] = tune_architecture(config, architecture, checkpoint_path)
        print(architecture, selected_hyperparameters[architecture], flush=True)
    with resolve_path("configs/tuned_hyperparameters.yaml").open("w", encoding="utf-8") as output_file:
        yaml.safe_dump(selected_hyperparameters, output_file, sort_keys=True)


if __name__ == "__main__":
    main()
