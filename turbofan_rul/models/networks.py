"""PyTorch RUL regressors. Every model maps (batch, window_length, sensors) to RUL in cycles."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class WindowMLP(nn.Module):
    """Fully connected network on the flattened window. Ignores temporal ordering by design."""

    def __init__(
        self, window_length_cycles: int, sensor_count: int, hidden_size: int = 64, dropout: float = 0.2
    ) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(window_length_cycles * sensor_count, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """Predict RUL in cycles for a batch of windows."""
        return self.layers(windows).squeeze(-1)


class TemporalCNN(nn.Module):
    """Two 1D convolution blocks over time followed by global average pooling."""

    def __init__(
        self,
        window_length_cycles: int,
        sensor_count: int,
        hidden_size: int = 64,
        kernel_size: int = 5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.features = nn.Sequential(
            nn.Conv1d(sensor_count, hidden_size, kernel_size, padding=padding),
            nn.ReLU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size, padding=padding),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """Predict RUL in cycles. Convolutions expect (batch, channels=sensors, time)."""
        return self.head(self.features(windows.transpose(1, 2))).squeeze(-1)


class RecurrentLSTM(nn.Module):
    """LSTM over the window; the final hidden state feeds a linear regression head."""

    def __init__(
        self,
        window_length_cycles: int,
        sensor_count: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(sensor_count, hidden_size, num_layers=num_layers, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """Predict RUL in cycles from the last time step's hidden state."""
        sequence_output, _ = self.lstm(windows)
        return self.head(sequence_output[:, -1, :]).squeeze(-1)


ARCHITECTURES: dict[str, type[nn.Module]] = {
    "mlp": WindowMLP,
    "cnn": TemporalCNN,
    "lstm": RecurrentLSTM,
}


def build_model(
    architecture: str, window_length_cycles: int, sensor_count: int, architecture_config: dict[str, Any]
) -> nn.Module:
    """Instantiate a registered architecture with keyword arguments taken from the config."""
    return ARCHITECTURES[architecture](window_length_cycles, sensor_count, **architecture_config)
