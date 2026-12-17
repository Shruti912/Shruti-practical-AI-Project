"""Sliding-window construction and the PyTorch Dataset used for training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import Dataset


@dataclass
class WindowedData:
    """Sensor windows plus the metadata needed to evaluate them per engine and per cycle."""

    windows: np.ndarray  # shape (window_count, window_length, sensor_count)
    targets_cycles: np.ndarray  # capped RUL used as the regression target
    true_rul_cycles: np.ndarray  # uncapped RUL used for maintenance simulation
    engine_ids: np.ndarray
    end_cycles: np.ndarray
    is_last_window: np.ndarray
    is_ambiguous: np.ndarray

    def subset(self, mask: np.ndarray) -> WindowedData:
        """Return a new ``WindowedData`` containing only the windows selected by ``mask``."""
        return WindowedData(*(field_values[mask] for field_values in self.__dict__.values()))


def _windows_for_engine(
    engine_table: pd.DataFrame, sensor_columns: list[str], window_length_cycles: int
) -> dict[str, np.ndarray]:
    """Cut one engine's history into windows ending at every cycle, left-padding short histories."""
    sensor_values = engine_table[sensor_columns].to_numpy(dtype=np.float32)
    pad_length = max(0, window_length_cycles - len(sensor_values))
    padded_values = np.concatenate([np.repeat(sensor_values[:1], pad_length, axis=0), sensor_values])
    windows = sliding_window_view(padded_values, window_length_cycles, axis=0).transpose(0, 2, 1)
    row_positions = np.arange(len(sensor_values))[-len(windows) :]
    is_last = np.zeros(len(windows), dtype=bool)
    is_last[-1] = True
    return {
        "windows": windows,
        "targets_cycles": engine_table["rul_target_cycles"].to_numpy(np.float32)[row_positions],
        "true_rul_cycles": engine_table["rul_cycles"].to_numpy(np.float32)[row_positions],
        "engine_ids": engine_table["engine_id"].to_numpy()[row_positions],
        "end_cycles": engine_table["cycle"].to_numpy()[row_positions],
        "is_last_window": is_last,
        "is_ambiguous": engine_table["is_ambiguous"].to_numpy()[row_positions],
    }


def build_windows(table: pd.DataFrame, sensor_columns: list[str], window_length_cycles: int) -> WindowedData:
    """Build sliding windows for every engine in ``table``.

    Args:
        table: Scaled table with ``rul_target_cycles``, ``rul_cycles`` and ``is_ambiguous`` columns.
        sensor_columns: Sensor columns used as model inputs.
        window_length_cycles: Number of consecutive cycles in each window.

    Returns:
        A ``WindowedData`` bundle with one window per cycle (from cycle ``window_length`` onward).
    """
    per_engine = [
        _windows_for_engine(engine_table, sensor_columns, window_length_cycles)
        for _, engine_table in table.groupby("engine_id", sort=True)
    ]
    return WindowedData(
        **{field_name: np.concatenate([engine[field_name] for engine in per_engine]) for field_name in per_engine[0]}
    )


class TurbofanWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch dataset that serves (window, capped RUL) pairs from a ``WindowedData`` bundle."""

    def __init__(self, windowed_data: WindowedData) -> None:
        self.windows = torch.from_numpy(np.ascontiguousarray(windowed_data.windows, dtype=np.float32))
        self.targets = torch.from_numpy(windowed_data.targets_cycles.astype(np.float32))

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.windows[index], self.targets[index]
