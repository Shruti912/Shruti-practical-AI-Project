"""End-to-end data preparation shared by training scripts and the report notebook."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.preprocessing import StandardScaler

from turbofan_rul.config import resolve_path
from turbofan_rul.data.loading import load_subset
from turbofan_rul.data.preprocessing import (
    EngineSplit,
    add_target_columns,
    apply_sensor_scaler,
    fit_sensor_scaler,
    flag_exceptional_rows,
    select_informative_sensors,
    split_engines,
)
from turbofan_rul.data.windowing import WindowedData, build_windows


@dataclass
class PreparedData:
    """Everything downstream code needs: tables, split, scaler and windowed arrays."""

    train_table: pd.DataFrame
    test_table: pd.DataFrame
    sensor_columns: list[str]
    split: EngineSplit
    scaler: StandardScaler
    exceptional_row_count: int
    windows: dict[str, WindowedData]


def prepare_data(config: dict[str, Any], window_length_cycles: int | None = None) -> PreparedData:
    """Load, clean, split, scale and window the configured CMAPSS subset.

    Args:
        config: Parsed experiment configuration.
        window_length_cycles: Optional override of the configured window length (used in tuning).

    Returns:
        A ``PreparedData`` bundle whose ``windows`` dictionary has keys
        ``train``, ``validation``, ``backtest`` and ``test``.
    """
    data_config = config["data"]
    window_length = window_length_cycles or config["windowing"]["window_length_cycles"]
    train_table, test_table = load_subset(resolve_path(data_config["raw_directory"]), data_config["subset"])
    sensor_columns = select_informative_sensors(data_config["dropped_sensors"])

    exceptional_mask = flag_exceptional_rows(train_table, sensor_columns)
    train_table = train_table.loc[~exceptional_mask]
    train_table = add_target_columns(train_table, data_config["rul_cap_cycles"], data_config["ambiguous_rul_cycles"])
    test_table = add_target_columns(test_table, data_config["rul_cap_cycles"], data_config["ambiguous_rul_cycles"])

    split = split_engines(
        train_table["engine_id"].to_numpy(),
        data_config["validation_fraction"],
        data_config["backtest_fraction"],
        data_config["split_seed"],
    )
    fitting_rows = train_table["engine_id"].isin(split.train_engine_ids)
    scaler = fit_sensor_scaler(train_table.loc[fitting_rows], sensor_columns)
    scaled_train = apply_sensor_scaler(train_table, scaler, sensor_columns)
    scaled_test = apply_sensor_scaler(test_table, scaler, sensor_columns)

    engine_groups = {
        "train": split.train_engine_ids,
        "validation": split.validation_engine_ids,
        "backtest": split.backtest_engine_ids,
    }
    windows = {
        name: build_windows(scaled_train.loc[scaled_train["engine_id"].isin(engine_ids)], sensor_columns, window_length)
        for name, engine_ids in engine_groups.items()
    }
    windows["test"] = build_windows(scaled_test, sensor_columns, window_length)
    return PreparedData(train_table, test_table, sensor_columns, split, scaler, int(exceptional_mask.sum()), windows)
