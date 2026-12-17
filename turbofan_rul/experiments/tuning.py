"""One-parameter-at-a-time hyperparameter search on the validation split.

Order follows the class practice: learning rate first, then window length, then model capacity
(hidden size). Each step changes a single parameter while holding the previous winners fixed,
and every setting is repeated over several seeds so differences are not just seed noise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from turbofan_rul.data.pipeline import prepare_data
from turbofan_rul.experiments.common import (
    architecture_settings,
    fit_network,
    training_settings,
    validation_rmse_cycles,
)

RUN_KEY_COLUMNS = ["stage", "architecture", "seed", "learning_rate", "window_length_cycles", "hidden_size"]
RESULT_COLUMNS = [*RUN_KEY_COLUMNS, "epochs_trained", "validation_rmse_cycles"]


def _already_run(finished: pd.DataFrame, run: dict[str, Any]) -> bool:
    """True when an identical (stage, architecture, seed, hyperparameters) run is already saved."""
    if finished.empty:
        return False
    matches = pd.Series(True, index=finished.index)
    for column in RUN_KEY_COLUMNS:
        matches &= finished[column] == run[column]
    return bool(matches.any())


def _evaluate_setting(
    config: dict[str, Any],
    run_settings: dict[str, Any],
    checkpoint_path: Path,
) -> None:
    """Train one setting for every tuning seed, appending each finished run to the checkpoint CSV.

    Runs already present in the checkpoint are skipped, so an interrupted search resumes where it stopped.
    """
    finished = pd.read_csv(checkpoint_path) if checkpoint_path.exists() else pd.DataFrame(columns=RUN_KEY_COLUMNS)
    windows = None
    for seed in config["tuning"]["tuning_seeds"]:
        run = {**run_settings, "seed": seed}
        if _already_run(finished, run):
            continue
        windows = windows or prepare_data(config, run["window_length_cycles"]).windows
        model, history = fit_network(
            windows,
            run["architecture"],
            architecture_settings(config, run["architecture"], run["hidden_size"]),
            training_settings(config, seed, run["learning_rate"]),
        )
        row = {
            **run,
            "epochs_trained": len(history),
            "validation_rmse_cycles": validation_rmse_cycles(model, windows["validation"]),
        }
        pd.DataFrame([row])[RESULT_COLUMNS].to_csv(
            checkpoint_path, mode="a", header=not checkpoint_path.exists(), index=False
        )


def _best_value(results: pd.DataFrame, stage: str, architecture: str, parameter: str) -> Any:
    """Return the parameter value with the lowest mean validation RMSE for one stage."""
    stage_rows = results.loc[(results["stage"] == stage) & (results["architecture"] == architecture)]
    return stage_rows.groupby(parameter)["validation_rmse_cycles"].mean().idxmin()


def selected_from_results(results: pd.DataFrame, architecture: str) -> dict[str, Any]:
    """Recover the chosen hyperparameters of an architecture from saved tuning rows (used to resume)."""
    return {
        "learning_rate": float(_best_value(results, "1_learning_rate", architecture, "learning_rate")),
        "window_length_cycles": int(_best_value(results, "2_window_length", architecture, "window_length_cycles")),
        "hidden_size": int(_best_value(results, "3_hidden_size", architecture, "hidden_size")),
    }


def tune_architecture(config: dict[str, Any], architecture: str, checkpoint_path: Path) -> dict[str, Any]:
    """Tune learning rate, then window length, then hidden size for one architecture.

    Every run is appended to ``checkpoint_path`` as soon as it finishes.

    Returns:
        The selected hyperparameters.
    """
    tuning_config = config["tuning"]
    default_window = config["windowing"]["window_length_cycles"]
    default_hidden = config["architectures"][architecture]["hidden_size"]

    def run_stage(stage: str, settings: list[tuple[float, int, int]]) -> pd.DataFrame:
        for learning_rate, window_length, hidden_size in settings:
            run_settings = {
                "stage": stage,
                "architecture": architecture,
                "learning_rate": learning_rate,
                "window_length_cycles": window_length,
                "hidden_size": hidden_size,
            }
            _evaluate_setting(config, run_settings, checkpoint_path)
        return pd.read_csv(checkpoint_path)

    results = run_stage(
        "1_learning_rate", [(rate, default_window, default_hidden) for rate in tuning_config["learning_rates"]]
    )
    best_rate = float(_best_value(results, "1_learning_rate", architecture, "learning_rate"))
    results = run_stage(
        "2_window_length", [(best_rate, window, default_hidden) for window in tuning_config["window_lengths_cycles"]]
    )
    best_window = int(_best_value(results, "2_window_length", architecture, "window_length_cycles"))
    run_stage("3_hidden_size", [(best_rate, best_window, hidden) for hidden in tuning_config["hidden_sizes"]])
    return selected_from_results(pd.read_csv(checkpoint_path), architecture)
