"""Training loop with early stopping on validation loss. Training code only; no inference here."""

from __future__ import annotations

import copy
import random
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from turbofan_rul.data.windowing import TurbofanWindowDataset, WindowedData

BatchAugmenter = Callable[[torch.Tensor, torch.Generator], torch.Tensor]


@dataclass(frozen=True)
class TrainingSettings:
    """Hyperparameters for one training run."""

    learning_rate: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    early_stopping_patience_epochs: int
    seed: int


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so a run can be replicated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    augmenter: BatchAugmenter | None,
    generator: torch.Generator,
) -> float:
    """Train for one epoch and return the mean training loss."""
    model.train()
    batch_losses = []
    for windows, targets in loader:
        if augmenter is not None:
            windows = augmenter(windows, generator)
        optimizer.zero_grad()
        loss = loss_function(model(windows), targets)
        loss.backward()
        optimizer.step()
        batch_losses.append(loss.item())
    return float(np.mean(batch_losses))


def evaluate_loss(model: nn.Module, windowed_data: WindowedData, loss_function: nn.Module) -> float:
    """Mean loss of ``model`` on a full split without gradient tracking."""
    model.eval()
    with torch.no_grad():
        dataset = TurbofanWindowDataset(windowed_data)
        return float(loss_function(model(dataset.windows), dataset.targets).item())


def train_model(
    model: nn.Module,
    train_data: WindowedData,
    validation_data: WindowedData,
    settings: TrainingSettings,
    augmenter: BatchAugmenter | None = None,
) -> tuple[nn.Module, pd.DataFrame]:
    """Train with Adam and mean squared error, keeping the weights with the best validation loss.

    Args:
        model: Untrained PyTorch module.
        train_data: Training windows.
        validation_data: Validation windows used only for early stopping and model selection.
        settings: Hyperparameters and seed.
        augmenter: Optional function that corrupts each training batch (noise augmentation).

    Returns:
        The best model and a per-epoch history with training and validation loss.
    """
    set_global_seeds(settings.seed)
    generator = torch.Generator().manual_seed(settings.seed)
    loader = DataLoader(
        TurbofanWindowDataset(train_data), batch_size=settings.batch_size, shuffle=True, generator=generator
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    loss_function = nn.MSELoss()
    best_state, best_validation_loss, epochs_without_improvement = copy.deepcopy(model.state_dict()), np.inf, 0
    history_rows = []
    for epoch in range(1, settings.max_epochs + 1):
        train_loss = _run_epoch(model, loader, loss_function, optimizer, augmenter, generator)
        validation_loss = evaluate_loss(model, validation_data, loss_function)
        history_rows.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss})
        if validation_loss < best_validation_loss:
            best_state, best_validation_loss, epochs_without_improvement = (
                copy.deepcopy(model.state_dict()),
                validation_loss,
                0,
            )
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= settings.early_stopping_patience_epochs:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(history_rows)


def predict_with_torch(model: nn.Module, windows: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    """Predict RUL in cycles for many windows (used during experiments before ONNX export)."""
    model.eval()
    window_tensor = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
    with torch.no_grad():
        predictions = [model(batch) for batch in torch.split(window_tensor, batch_size)]
    return torch.cat(predictions).numpy()
