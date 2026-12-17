"""Final training of baselines, tuned networks and robustness variants, with repeated seeds."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from turbofan_rul.config import ARTIFACTS_DIRECTORY
from turbofan_rul.data.pipeline import PreparedData, prepare_data
from turbofan_rul.data.preprocessing import apply_sensor_scaler
from turbofan_rul.data.windowing import WindowedData, build_windows
from turbofan_rul.evaluation.metrics import summarize_predictions
from turbofan_rul.experiments.common import architecture_settings, fit_network, save_weights, training_settings
from turbofan_rul.models.baselines import FleetAverageLifeBaseline, build_classical_models, summarize_windows
from turbofan_rul.robustness.defenses import (
    causal_moving_average,
    make_noise_augmenter,
    make_sensor_dropout_augmenter,
)
from turbofan_rul.training.trainer import BatchAugmenter, predict_with_torch

WEIGHTS_DIRECTORY = ARTIFACTS_DIRECTORY / "weights"


def evaluation_rows(
    model_name: str, seed: int, windows: dict[str, WindowedData], predictions_by_split: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    """Score predictions on validation (all windows), test (all windows) and test (last window per engine)."""
    test_last = windows["test"].is_last_window
    cases = {
        "validation_all_windows": (windows["validation"].targets_cycles, predictions_by_split["validation"]),
        "test_all_windows": (windows["test"].targets_cycles, predictions_by_split["test"]),
        "test_last_window": (windows["test"].targets_cycles[test_last], predictions_by_split["test"][test_last]),
    }
    return [
        {
            "model": model_name,
            "seed": seed,
            "evaluation": case_name,
            **summarize_predictions(true_values, predicted_values),
        }
        for case_name, (true_values, predicted_values) in cases.items()
    ]


def run_baselines(config: dict[str, Any], prepared: PreparedData) -> list[dict[str, Any]]:
    """Evaluate the non-ML rule and the classical regressors on engineered window summaries."""
    windows = prepared.windows
    engine_life_cycles = (
        prepared.train_table.loc[prepared.train_table["engine_id"].isin(prepared.split.train_engine_ids)]
        .groupby("engine_id")["cycle"]
        .max()
    )
    fleet_rule = FleetAverageLifeBaseline(config["data"]["rul_cap_cycles"]).fit(engine_life_cycles.to_numpy())
    rows = evaluation_rows(
        "fleet_average_rule",
        0,
        windows,
        {split: fleet_rule.predict(windows[split].end_cycles) for split in ("validation", "test")},
    )
    summaries = {split: summarize_windows(windows[split].windows) for split in ("train", "validation", "test")}
    for seed in config["training"]["seeds"]:
        for model_name, regressor in build_classical_models(seed).items():
            if model_name == "ridge" and seed != config["training"]["seeds"][0]:
                continue  # ridge is deterministic, one fit is enough
            regressor.fit(summaries["train"], windows["train"].targets_cycles)
            predictions = {
                split: np.clip(regressor.predict(summaries[split]), 0, None) for split in ("validation", "test")
            }
            rows += evaluation_rows(model_name, seed, windows, predictions)
    return rows


def run_networks(config: dict[str, Any], tuned: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Train every tuned architecture for every seed, saving weights and learning curves."""
    rows: list[dict[str, Any]] = []
    histories = []
    for architecture, selected in tuned.items():
        windows = prepare_data(config, selected["window_length_cycles"]).windows
        for seed in config["training"]["seeds"]:
            model, history = fit_network(
                windows,
                architecture,
                architecture_settings(config, architecture, selected["hidden_size"]),
                training_settings(config, seed, selected["learning_rate"]),
            )
            save_weights(model, WEIGHTS_DIRECTORY / f"{architecture}_seed{seed}.safetensors")
            histories.append(history.assign(model=architecture, seed=seed))
            rows += evaluation_rows(
                architecture,
                seed,
                windows,
                {split: predict_with_torch(model, windows[split].windows) for split in ("validation", "test")},
            )
    return rows, pd.concat(histories, ignore_index=True)


def filtered_windows(
    config: dict[str, Any], prepared: PreparedData, window_length_cycles: int
) -> dict[str, WindowedData]:
    """Rebuild every split after passing the scaled sensor streams through the causal filter."""
    filter_cycles = config["robustness"]["filter_window_cycles"]
    scaled_train = apply_sensor_scaler(prepared.train_table, prepared.scaler, prepared.sensor_columns)
    scaled_test = apply_sensor_scaler(prepared.test_table, prepared.scaler, prepared.sensor_columns)
    smoothed_train = causal_moving_average(scaled_train, prepared.sensor_columns, filter_cycles)
    smoothed_test = causal_moving_average(scaled_test, prepared.sensor_columns, filter_cycles)
    engine_groups = {
        "train": prepared.split.train_engine_ids,
        "validation": prepared.split.validation_engine_ids,
        "backtest": prepared.split.backtest_engine_ids,
    }
    windows = {
        name: build_windows(
            smoothed_train.loc[smoothed_train["engine_id"].isin(engine_ids)],
            prepared.sensor_columns,
            window_length_cycles,
        )
        for name, engine_ids in engine_groups.items()
    }
    windows["test"] = build_windows(smoothed_test, prepared.sensor_columns, window_length_cycles)
    return windows


def run_robust_variants(
    config: dict[str, Any], architecture: str, selected: dict[str, Any]
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Train the defended variants of the chosen architecture (augmentation and filtered inputs)."""
    window_length = selected["window_length_cycles"]
    prepared = prepare_data(config, window_length)
    snr_range = tuple(config["robustness"]["augmentation_snr_range_db"])
    variants: dict[str, tuple[dict[str, WindowedData], BatchAugmenter | None]] = {
        "noise_augmented": (prepared.windows, make_noise_augmenter((float(snr_range[0]), float(snr_range[1])))),
        "sensor_dropout": (prepared.windows, make_sensor_dropout_augmenter()),
        "filtered_input": (filtered_windows(config, prepared, window_length), None),
    }
    rows: list[dict[str, Any]] = []
    histories = []
    for variant_name, (variant_windows, augmenter) in variants.items():
        for seed in config["training"]["seeds"]:
            model, history = fit_network(
                variant_windows,
                architecture,
                architecture_settings(config, architecture, selected["hidden_size"]),
                training_settings(config, seed, selected["learning_rate"]),
                augmenter,
            )
            save_weights(model, WEIGHTS_DIRECTORY / f"{architecture}_{variant_name}_seed{seed}.safetensors")
            histories.append(history.assign(model=f"{architecture}_{variant_name}", seed=seed))
            rows += evaluation_rows(
                f"{architecture}_{variant_name}",
                seed,
                variant_windows,
                {split: predict_with_torch(model, variant_windows[split].windows) for split in ("validation", "test")},
            )
    return rows, pd.concat(histories, ignore_index=True)


def select_architecture(comparison: pd.DataFrame, architectures: list[str]) -> str:
    """Choose the architecture with the lowest mean *validation* RMSE (the test set is never used to choose)."""
    validation_rows = comparison.loc[
        (comparison["evaluation"] == "validation_all_windows") & comparison["model"].isin(architectures)
    ]
    return str(validation_rows.groupby("model")["rmse_cycles"].mean().idxmin())
