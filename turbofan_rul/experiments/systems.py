"""Loading trained models as comparable 'systems' that map sensor windows to RUL predictions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from torch import nn

from turbofan_rul.data.pipeline import PreparedData
from turbofan_rul.data.windowing import WindowedData
from turbofan_rul.experiments.common import architecture_settings, load_weights
from turbofan_rul.experiments.final_training import WEIGHTS_DIRECTORY
from turbofan_rul.models.baselines import build_classical_models, summarize_windows
from turbofan_rul.models.networks import build_model
from turbofan_rul.robustness.health_monitor import SensorHealthMonitor
from turbofan_rul.training.trainer import predict_with_torch

WindowPredictor = Callable[[WindowedData, WindowedData], np.ndarray]


@dataclass
class EvaluatedSystem:
    """A named predictor evaluated on corrupted test data.

    ``predict`` receives the raw windows and the causally filtered windows and uses whichever it needs.
    Abstaining systems return NaN for windows the health monitor distrusts, so their coverage is below 100 %.
    """

    name: str
    seed: int
    predict: WindowPredictor


def _load_network(config: dict[str, Any], selection: dict[str, Any], sensor_count: int, weights_name: str) -> nn.Module:
    """Rebuild a network from the selected hyperparameters and load its saved weights."""
    architecture = selection["architecture"]
    model = build_model(
        architecture,
        selection["window_length_cycles"],
        sensor_count,
        architecture_settings(config, architecture, selection["hidden_size"]),
    )
    return load_weights(model, WEIGHTS_DIRECTORY / f"{weights_name}.safetensors")


def build_systems(
    config: dict[str, Any],
    selection: dict[str, Any],
    prepared: PreparedData,
    monitor: SensorHealthMonitor,
    seeds: list[int],
) -> list[EvaluatedSystem]:
    """Create every system compared in the robustness study, one entry per seed."""
    architecture = selection["architecture"]
    sensor_count = len(prepared.sensor_columns)
    systems: list[EvaluatedSystem] = []
    for seed in seeds:
        plain = _load_network(config, selection, sensor_count, f"{architecture}_seed{seed}")
        augmented = _load_network(config, selection, sensor_count, f"{architecture}_noise_augmented_seed{seed}")
        filtered = _load_network(config, selection, sensor_count, f"{architecture}_filtered_input_seed{seed}")
        dropout = _load_network(config, selection, sensor_count, f"{architecture}_sensor_dropout_seed{seed}")

        systems += [
            EvaluatedSystem(architecture, seed, _network_predictor(plain)),
            EvaluatedSystem(f"{architecture}_noise_augmented", seed, _network_predictor(augmented)),
            EvaluatedSystem(f"{architecture}_filtered_input", seed, _network_predictor(filtered, use_filtered=True)),
            EvaluatedSystem(f"{architecture}_sensor_dropout", seed, _network_predictor(dropout)),
            EvaluatedSystem(f"{architecture}_monitor_mask", seed, _network_predictor(dropout, monitor, "mask")),
            EvaluatedSystem(f"{architecture}_monitor_abstain", seed, _network_predictor(plain, monitor, "abstain")),
        ]
        systems += _classical_systems(prepared, seed)
    return systems


def _classical_systems(prepared: PreparedData, seed: int) -> list[EvaluatedSystem]:
    """Fit Ridge (first seed only) and Random Forest on window summaries of the training split."""
    train_summaries = summarize_windows(prepared.windows["train"].windows)
    systems = []
    for model_name, regressor in build_classical_models(seed).items():
        if model_name == "ridge" and seed != 0:
            continue
        regressor.fit(train_summaries, prepared.windows["train"].targets_cycles)
        systems.append(EvaluatedSystem(model_name, seed, _classical_predictor(regressor)))
    return systems


def _network_predictor(
    model: nn.Module,
    monitor: SensorHealthMonitor | None = None,
    monitor_action: str = "",
    use_filtered: bool = False,
) -> WindowPredictor:
    """Wrap a network as a ``WindowPredictor``, optionally behind the health monitor.

    ``monitor_action="mask"`` zeroes the most suspect sensor in flagged windows; ``"abstain"`` returns
    NaN for flagged windows; ``use_filtered`` feeds the causally filtered windows instead of raw ones.
    """

    def predict(windows: WindowedData, filtered_windows: WindowedData) -> np.ndarray:
        inputs = filtered_windows.windows if use_filtered else windows.windows
        if monitor is not None and monitor_action == "mask":
            inputs = monitor.mask_most_suspect_sensor(inputs)
        predictions = predict_with_torch(model, inputs)
        if monitor is not None and monitor_action == "abstain":
            predictions = np.where(monitor.flag_windows(inputs), np.nan, predictions)
        return predictions

    return predict


def _classical_predictor(regressor: Ridge | RandomForestRegressor) -> WindowPredictor:
    """Wrap a fitted scikit-learn regressor so it reads windows through the engineered summaries."""

    def predict(windows: WindowedData, _: WindowedData) -> np.ndarray:
        return np.clip(regressor.predict(summarize_windows(windows.windows)), 0, None)

    return predict
