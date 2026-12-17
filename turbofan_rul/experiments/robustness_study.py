"""Robustness experiments: accuracy versus SNR, single-sensor vulnerability and monitor detection."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from turbofan_rul.data.windowing import WindowedData, build_windows
from turbofan_rul.evaluation.metrics import alarm_confusion, nasa_score, root_mean_squared_error_cycles
from turbofan_rul.experiments.systems import EvaluatedSystem
from turbofan_rul.robustness.defenses import causal_moving_average
from turbofan_rul.robustness.health_monitor import SensorHealthMonitor
from turbofan_rul.robustness.sensor_faults import add_gaussian_noise, noise_std_for_snr

RUL_BIN_EDGES_CYCLES = [0, 25, 50, 75, 100, 125, np.inf]


def score_system(windows: WindowedData, predictions: np.ndarray, alarm_threshold_cycles: float) -> dict[str, float]:
    """Accuracy, NASA score, alarm rates and coverage for one system on one corrupted test set."""
    answered = np.isfinite(predictions)
    if not answered.any():
        not_scored = float("nan")
        return {
            "rmse_cycles": not_scored,
            "nasa_score_last_window": not_scored,
            "false_alarm_rate": not_scored,
            "miss_rate": not_scored,
            "coverage": 0.0,
        }
    targets, answered_predictions = windows.targets_cycles[answered], predictions[answered]
    last_answered = windows.is_last_window[answered]
    confusion = alarm_confusion(windows.true_rul_cycles[answered], answered_predictions, alarm_threshold_cycles)
    return {
        "rmse_cycles": root_mean_squared_error_cycles(targets, answered_predictions),
        "nasa_score_last_window": nasa_score(targets[last_answered], answered_predictions[last_answered]),
        "false_alarm_rate": confusion["false_alarms"] / max(confusion["false_alarms"] + confusion["true_negatives"], 1),
        "miss_rate": confusion["misses"] / max(confusion["misses"] + confusion["true_positives"], 1),
        "coverage": float(answered.mean()),
    }


def rmse_by_rul_bin(windows: WindowedData, predictions: np.ndarray) -> dict[str, float]:
    """RMSE inside bins of true RUL, showing how error depends on the distance to failure."""
    bins = pd.cut(windows.true_rul_cycles, RUL_BIN_EDGES_CYCLES, right=False)
    errors = pd.Series((predictions - windows.targets_cycles) ** 2).groupby(pd.Series(bins), observed=True).mean()
    return {str(interval): float(np.sqrt(value)) for interval, value in errors.items()}


def evaluate_corruption(
    systems: list[EvaluatedSystem],
    corrupted_table: pd.DataFrame,
    sensor_columns: list[str],
    window_length_cycles: int,
    filter_window_cycles: int,
    monitor: SensorHealthMonitor,
    alarm_threshold_cycles: float,
    labels: dict[str, Any],
    include_bins: bool = False,
) -> list[dict[str, Any]]:
    """Window the corrupted table once (raw and filtered) and score every system on it."""
    windows = build_windows(corrupted_table, sensor_columns, window_length_cycles)
    filtered = build_windows(
        causal_moving_average(corrupted_table, sensor_columns, filter_window_cycles),
        sensor_columns,
        window_length_cycles,
    )
    monitor_flag_rate = float(monitor.flag_windows(windows.windows).mean())
    rows = []
    for system in systems:
        predictions = system.predict(windows, filtered)
        row = {
            **labels,
            "system": system.name,
            "seed": system.seed,
            "monitor_flag_rate": monitor_flag_rate,
            **score_system(windows, predictions, alarm_threshold_cycles),
        }
        if include_bins:
            row.update({f"rmse_rul_{name}": value for name, value in rmse_by_rul_bin(windows, predictions).items()})
        rows.append(row)
    return rows


def add_noise_to_random_sensor_per_engine(
    table: pd.DataFrame, sensor_columns: list[str], snr_db: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Corrupt one randomly chosen sensor per engine, the realistic case of a single failing probe."""
    corrupted = table.copy()
    engine_ids = table["engine_id"].unique()
    failing_sensor_index = pd.Series(rng.integers(len(sensor_columns), size=len(engine_ids)), index=engine_ids)
    sensor_values = table[sensor_columns].to_numpy()
    noise_std = noise_std_for_snr(np.mean(sensor_values**2, axis=0), snr_db)
    row_sensor = table["engine_id"].map(failing_sensor_index).to_numpy()
    is_failing = np.arange(len(sensor_columns))[None, :] == row_sensor[:, None]
    corrupted[sensor_columns] = sensor_values + rng.normal(size=sensor_values.shape) * noise_std * is_failing
    return corrupted


def snr_sweep(
    systems: list[EvaluatedSystem],
    clean_table: pd.DataFrame,
    sensor_columns: list[str],
    config: dict[str, Any],
    window_length_cycles: int,
    monitor: SensorHealthMonitor,
    scenario: str,
) -> pd.DataFrame:
    """Repeat the corruption at every SNR level several times and score every system.

    ``scenario`` is ``"all_sensors"`` (every sensor equally noisy) or ``"one_random_sensor"``.
    """
    robustness_config = config["robustness"]
    rows: list[dict[str, Any]] = []
    rows += evaluate_corruption(
        systems,
        clean_table,
        sensor_columns,
        window_length_cycles,
        robustness_config["filter_window_cycles"],
        monitor,
        robustness_config["alarm_threshold_cycles"],
        {"scenario": scenario, "snr_db": np.inf, "repeat": 0},
        include_bins=True,
    )
    for snr_db in robustness_config["snr_levels_db"]:
        for repeat in range(robustness_config["noise_repeats"]):
            rng = np.random.default_rng(1000 * repeat + int(snr_db) + 50)
            corrupted = (
                add_gaussian_noise(clean_table, sensor_columns, snr_db, rng)
                if scenario == "all_sensors"
                else add_noise_to_random_sensor_per_engine(clean_table, sensor_columns, snr_db, rng)
            )
            rows += evaluate_corruption(
                systems,
                corrupted,
                sensor_columns,
                window_length_cycles,
                robustness_config["filter_window_cycles"],
                monitor,
                robustness_config["alarm_threshold_cycles"],
                {"scenario": scenario, "snr_db": snr_db, "repeat": repeat},
                include_bins=snr_db in (20, 10, 0),
            )
    return pd.DataFrame(rows)


def single_sensor_vulnerability(
    systems: list[EvaluatedSystem],
    clean_table: pd.DataFrame,
    sensor_columns: list[str],
    config: dict[str, Any],
    window_length_cycles: int,
    monitor: SensorHealthMonitor,
    corruptions: dict[str, Callable[[pd.DataFrame, str, np.random.Generator], pd.DataFrame]],
) -> pd.DataFrame:
    """Degrade one sensor at a time with each named fault and score the systems.

    Also records how often the monitor names the right sensor as the most suspect one.
    """
    robustness_config = config["robustness"]
    rows: list[dict[str, Any]] = []
    for fault_name, corrupt in corruptions.items():
        repeats = robustness_config["noise_repeats"] if fault_name == "noise" else 1
        for sensor_index, sensor in enumerate(sensor_columns):
            for repeat in range(repeats):
                corrupted = corrupt(clean_table, sensor, np.random.default_rng(7000 + 31 * sensor_index + repeat))
                windows = build_windows(corrupted, sensor_columns, window_length_cycles)
                ratios = monitor.exceedance_ratios(windows.windows)
                flagged = (ratios > 1.0).any(axis=1)
                localisation = float((ratios.argmax(axis=1)[flagged] == sensor_index).mean()) if flagged.any() else 0.0
                rows += [
                    {**row, "monitor_localisation": localisation}
                    for row in evaluate_corruption(
                        systems,
                        corrupted,
                        sensor_columns,
                        window_length_cycles,
                        robustness_config["filter_window_cycles"],
                        monitor,
                        robustness_config["alarm_threshold_cycles"],
                        {"fault": fault_name, "sensor": sensor, "repeat": repeat},
                    )
                ]
    return pd.DataFrame(rows)
