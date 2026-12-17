"""Defenses against degraded sensors: causal filtering and training-time augmentation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from scipy import signal


def causal_moving_average(table: pd.DataFrame, sensor_columns: list[str], window_cycles: int) -> pd.DataFrame:
    """Smooth each engine's sensors with a trailing moving average using ``scipy.signal.lfilter``.

    Only past and current cycles are used, so the filter can run in real time on the aircraft.
    The filter state is initialised at the first reading to avoid a start-up transient.
    """
    filter_taps = np.full(window_cycles, 1.0 / window_cycles)
    initial_state_unit = signal.lfilter_zi(filter_taps, 1.0)

    def _filter_engine(engine_values: pd.DataFrame) -> pd.DataFrame:
        values = engine_values.to_numpy()
        filtered, _ = signal.lfilter(filter_taps, 1.0, values, axis=0, zi=initial_state_unit[:, None] * values[:1, :])
        return pd.DataFrame(filtered, index=engine_values.index, columns=engine_values.columns)

    smoothed = table.copy()
    smoothed[sensor_columns] = table.groupby("engine_id", group_keys=False)[sensor_columns].apply(_filter_engine)
    return smoothed


def make_noise_augmenter(
    snr_range_db: tuple[float, float], clean_fraction: float = 0.5
) -> Callable[[torch.Tensor, torch.Generator], torch.Tensor]:
    """Return a batch augmenter that adds noise at a random SNR to a random subset of sensors.

    Half of each batch (by default) stays clean so accuracy on healthy sensors is preserved.
    Standardised sensors have mean-square power near one, so noise std is $10^{-\\mathrm{SNR}/20}$.
    """

    def augment(windows: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        sample_count, _, sensor_count = windows.shape
        snr_db = torch.empty(sample_count, 1, 1).uniform_(*snr_range_db, generator=generator)
        sensor_selected = torch.rand(sample_count, 1, sensor_count, generator=generator) < 0.5
        sample_corrupted = torch.rand(sample_count, 1, 1, generator=generator) >= clean_fraction
        noise = torch.randn(windows.shape, generator=generator) * 10.0 ** (-snr_db / 20.0)
        return windows + noise * sensor_selected * sample_corrupted

    return augment


def make_sensor_dropout_augmenter(
    dropout_probability: float = 0.5,
) -> Callable[[torch.Tensor, torch.Generator], torch.Tensor]:
    """Return a batch augmenter that replaces one random sensor with its training mean (zero).

    A model trained this way still works when the health monitor masks a sensor it distrusts.
    """

    def augment(windows: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        sample_count, _, sensor_count = windows.shape
        dropped_sensor = torch.randint(sensor_count, (sample_count,), generator=generator)
        apply_dropout = torch.rand(sample_count, generator=generator) < dropout_probability
        keep_mask = torch.ones(sample_count, 1, sensor_count)
        keep_mask[torch.arange(sample_count)[apply_dropout], 0, dropped_sensor[apply_dropout]] = 0.0
        return windows * keep_mask

    return augment
