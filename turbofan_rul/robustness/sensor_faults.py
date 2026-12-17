"""Simulated sensor degradation applied to the standardised sensor time series.

Faults are applied to each engine's time series before windowing, as a real degraded sensor
would corrupt the stream the model reads, rather than to windows independently.

Signal-to-noise ratio follows the class definition
$\\mathrm{SNR}_{\\mathrm{dB}} = 10 \\log_{10}(\\overline{s^2} / \\overline{n^2})$, where $\\overline{s^2}$ is the
mean-square value of the standardised sensor signal (about one after z-scoring) and
$\\overline{n^2}$ is the mean-square value of the added noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def noise_std_for_snr(mean_square_signal: np.ndarray, snr_db: float) -> np.ndarray:
    """Noise standard deviation that yields ``snr_db`` for signals of the given mean-square power."""
    return np.sqrt(mean_square_signal / 10.0 ** (snr_db / 10.0))


def measured_snr_db(clean_values: np.ndarray, corrupted_values: np.ndarray) -> float:
    """Measure the realised SNR in dB between a clean and a corrupted array (class formula)."""
    mean_square_noise = np.mean((corrupted_values - clean_values) ** 2)
    return float(10.0 * np.log10(np.mean(clean_values**2) / max(mean_square_noise, 1e-12)))


def add_gaussian_noise(
    table: pd.DataFrame, sensor_columns: list[str], snr_db: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Add white Gaussian noise to the chosen sensors so each one sits at ``snr_db``."""
    corrupted = table.copy()
    clean_values = table[sensor_columns].to_numpy()
    noise_std = noise_std_for_snr(np.mean(clean_values**2, axis=0), snr_db)
    corrupted[sensor_columns] = clean_values + rng.normal(size=clean_values.shape) * noise_std
    return corrupted


def _fraction_of_record(table: pd.DataFrame) -> np.ndarray:
    """Position of each row within its engine record, from 0 at the first cycle to 1 at the last."""
    first_cycle = table.groupby("engine_id")["cycle"].transform("min")
    last_cycle = table.groupby("engine_id")["cycle"].transform("max")
    return ((table["cycle"] - first_cycle) / (last_cycle - first_cycle).clip(lower=1)).to_numpy()


def add_calibration_drift(
    table: pd.DataFrame, sensor_columns: list[str], drift_magnitude_std: float, drift_direction: float = 1.0
) -> pd.DataFrame:
    """Add a bias that grows linearly from zero to ``drift_magnitude_std`` over each engine record.

    This mimics a thermocouple or pressure transducer slowly losing calibration. The magnitude is
    in units of the sensor's training standard deviation.
    """
    corrupted = table.copy()
    bias = drift_direction * drift_magnitude_std * _fraction_of_record(table)
    corrupted[sensor_columns] = table[sensor_columns].to_numpy() + bias[:, None]
    return corrupted


def add_stuck_sensor(table: pd.DataFrame, sensor_columns: list[str], stuck_from_fraction: float = 0.5) -> pd.DataFrame:
    """Freeze the chosen sensors at the value they had when ``stuck_from_fraction`` of the record had passed."""
    corrupted = table.copy()
    is_stuck = _fraction_of_record(table) >= stuck_from_fraction
    frozen_values = (
        table[sensor_columns]
        .where(pd.Series(is_stuck, index=table.index), np.nan)
        .groupby(table["engine_id"])
        .transform("first")
    )
    corrupted[sensor_columns] = np.where(is_stuck[:, None], frozen_values.to_numpy(), table[sensor_columns].to_numpy())
    return corrupted


def drift_raw_sensor(
    raw_table: pd.DataFrame,
    sensor: str,
    sensor_mean: float,
    sensor_scale: float,
    drift_magnitude_std: float,
    drift_direction: float,
) -> pd.DataFrame:
    """Apply a calibration drift to one sensor of an unscaled table, in units of that sensor's training std.

    Used to feed the deployed predictor raw readings from a drifting probe.
    """
    standardised = (raw_table[[sensor]] - sensor_mean) / sensor_scale
    drifted = add_calibration_drift(
        pd.concat([raw_table[["engine_id", "cycle"]], standardised], axis=1),
        [sensor],
        drift_magnitude_std,
        drift_direction,
    )
    return raw_table.assign(**{sensor: drifted[sensor].to_numpy() * sensor_scale + sensor_mean})
