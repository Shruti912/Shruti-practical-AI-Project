"""Helpers shared by experiment stages: building settings, training one model, saving weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from turbofan_rul.data.windowing import WindowedData
from turbofan_rul.models.networks import build_model
from turbofan_rul.training.trainer import BatchAugmenter, TrainingSettings, predict_with_torch, train_model


def training_settings(config: dict[str, Any], seed: int, learning_rate: float | None = None) -> TrainingSettings:
    """Build ``TrainingSettings`` from the config, optionally overriding the learning rate."""
    training_config = config["training"]
    return TrainingSettings(
        learning_rate=learning_rate if learning_rate is not None else training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
        batch_size=training_config["batch_size"],
        max_epochs=training_config["max_epochs"],
        early_stopping_patience_epochs=training_config["early_stopping_patience_epochs"],
        seed=seed,
    )


def architecture_settings(config: dict[str, Any], architecture: str, hidden_size: int | None = None) -> dict[str, Any]:
    """Copy one architecture's config block, optionally overriding its hidden size."""
    settings = dict(config["architectures"][architecture])
    if hidden_size is not None:
        settings["hidden_size"] = hidden_size
    return settings


def fit_network(
    windows: dict[str, WindowedData],
    architecture: str,
    architecture_config: dict[str, Any],
    settings: TrainingSettings,
    augmenter: BatchAugmenter | None = None,
) -> tuple[nn.Module, pd.DataFrame]:
    """Build and train one network; returns ``(model, history)`` from ``train_model``."""
    torch.manual_seed(settings.seed)
    train_windows = windows["train"]
    model = build_model(
        architecture, train_windows.windows.shape[1], train_windows.windows.shape[2], architecture_config
    )
    return train_model(model, train_windows, windows["validation"], settings, augmenter)


def validation_rmse_cycles(model: nn.Module, validation_windows: WindowedData) -> float:
    """Root mean squared error in cycles on the validation split (capped targets)."""
    predictions = predict_with_torch(model, validation_windows.windows)
    return float(np.sqrt(np.mean((predictions - validation_windows.targets_cycles) ** 2)))


def save_weights(model: nn.Module, weights_path: Path) -> None:
    """Save weights with safetensors, which (unlike pickle) cannot execute code on load."""
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: tensor.contiguous() for name, tensor in model.state_dict().items()}, str(weights_path))


def load_weights(model: nn.Module, weights_path: Path) -> nn.Module:
    """Load safetensors weights into an already constructed model and switch to eval mode."""
    model.load_state_dict(load_file(str(weights_path)))
    model.eval()
    return model
