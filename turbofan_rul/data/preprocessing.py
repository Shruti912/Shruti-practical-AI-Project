"""Cleaning, engine-level splitting, label capping and feature scaling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from turbofan_rul.data.loading import SENSOR_COLUMNS

ROBUST_Z_SCORE_LIMIT = 6.0
MAD_TO_STD_FACTOR = 1.4826


@dataclass(frozen=True)
class EngineSplit:
    """Engine identifiers assigned to each split. Splitting by engine prevents leakage."""

    train_engine_ids: list[int]
    validation_engine_ids: list[int]
    backtest_engine_ids: list[int]


def select_informative_sensors(dropped_sensors: list[str]) -> list[str]:
    """Return the sensor columns kept for modelling after removing constant sensors."""
    return [sensor for sensor in SENSOR_COLUMNS if sensor not in dropped_sensors]


def _robust_z_scores(values: pd.DataFrame) -> pd.DataFrame:
    """Absolute median/MAD z-scores per column (insensitive to the outliers being searched for)."""
    medians = values.median()
    robust_std = (values - medians).abs().median() * MAD_TO_STD_FACTOR
    return (values - medians).abs() / robust_std.replace(0.0, np.nan)


def flag_global_outliers(table: pd.DataFrame, sensor_columns: list[str]) -> pd.Series:
    """Flag rows far from the fleet-wide median. Kept only to show why this rule is wrong here.

    In run-to-failure data the most extreme readings are the final cycles before failure, so a
    global outlier rule would delete exactly the degradation signal the model must learn.
    """
    return (_robust_z_scores(table[sensor_columns]) > ROBUST_Z_SCORE_LIMIT).any(axis=1)


def flag_exceptional_rows(table: pd.DataFrame, sensor_columns: list[str]) -> pd.Series:
    """Flag isolated spikes: readings that disagree with both neighbouring cycles of the same engine.

    The residual is the reading minus the mean of the previous and next cycles. Slow or even
    accelerating degradation keeps this residual small, while a one-cycle glitch makes it large.
    Residuals beyond six robust standard deviations are flagged, and non-finite values always are.
    The first and last cycle of each engine have only one neighbour and are never flagged by the
    spike rule, so failure-time readings are never discarded.
    """
    engine_groups = table.groupby("engine_id")[sensor_columns]
    neighbour_mean = (engine_groups.shift(1) + engine_groups.shift(-1)) / 2.0
    residuals = table[sensor_columns] - neighbour_mean
    is_spike = (_robust_z_scores(residuals) > ROBUST_Z_SCORE_LIMIT).any(axis=1)
    is_non_finite = ~np.isfinite(table[sensor_columns].to_numpy()).all(axis=1)
    return is_spike | is_non_finite


def split_engines(
    engine_ids: np.ndarray, validation_fraction: float, backtest_fraction: float, split_seed: int
) -> EngineSplit:
    """Randomly assign whole engines to train, validation and backtest groups."""
    shuffled_ids = np.random.default_rng(split_seed).permutation(np.unique(engine_ids))
    validation_count = round(validation_fraction * len(shuffled_ids))
    backtest_count = round(backtest_fraction * len(shuffled_ids))
    return EngineSplit(
        train_engine_ids=sorted(shuffled_ids[validation_count + backtest_count :].tolist()),
        validation_engine_ids=sorted(shuffled_ids[:validation_count].tolist()),
        backtest_engine_ids=sorted(shuffled_ids[validation_count : validation_count + backtest_count].tolist()),
    )


def add_target_columns(table: pd.DataFrame, rul_cap_cycles: int, ambiguous_rul_cycles: int) -> pd.DataFrame:
    """Add the capped regression target and an ambiguity flag.

    Early in life an engine is healthy and its sensors carry no information about how far away
    failure is, so the target is capped (piecewise-linear RUL). Rows with more remaining life than
    the health-index knee are annotated as ambiguous so they can be analysed separately rather than
    silently trusted.
    """
    return table.assign(
        rul_target_cycles=table["rul_cycles"].clip(upper=rul_cap_cycles).astype(np.float32),
        is_ambiguous=table["rul_cycles"] > ambiguous_rul_cycles,
    )


def fit_sensor_scaler(train_table: pd.DataFrame, sensor_columns: list[str]) -> StandardScaler:
    """Fit a z-score scaler on training engines only (never on validation or test data)."""
    return StandardScaler().fit(train_table[sensor_columns].to_numpy())


def apply_sensor_scaler(table: pd.DataFrame, scaler: StandardScaler, sensor_columns: list[str]) -> pd.DataFrame:
    """Return a copy of ``table`` with sensor columns standardised by a fitted scaler."""
    scaled = table.copy()
    scaled[sensor_columns] = scaler.transform(table[sensor_columns].to_numpy()).astype(np.float32)
    return scaled
