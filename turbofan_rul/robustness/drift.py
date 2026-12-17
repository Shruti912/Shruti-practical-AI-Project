"""Fleet-level data-drift detection used to decide when to retrain.

Engines are compared at the same life stage (their first cycles, when every engine is healthy),
because comparing a young fleet with run-to-failure training data would show 'drift' that is
really just a difference in engine age.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def early_life_readings(table: pd.DataFrame, sensor_columns: list[str], early_cycles: int = 30) -> pd.DataFrame:
    """Each engine's mean reading over its first ``early_cycles`` cycles (healthy reference period).

    Averaging per engine gives one independent observation per engine. Rows from the same engine are
    strongly correlated, so testing them individually would overstate the evidence for drift.
    """
    early_rows = table.loc[table["cycle"] <= early_cycles]
    return early_rows.groupby("engine_id")[sensor_columns].mean()


def fleet_drift_test(
    reference: pd.DataFrame, incoming: pd.DataFrame, sensor_columns: list[str], family_alpha: float = 0.01
) -> pd.DataFrame:
    """Two-sample Kolmogorov-Smirnov test per sensor with a Bonferroni correction.

    Returns:
        One row per sensor with the KS statistic, p-value and whether drift is declared.
    """
    per_sensor_alpha = family_alpha / len(sensor_columns)
    results = [stats.ks_2samp(reference[sensor].to_numpy(), incoming[sensor].to_numpy()) for sensor in sensor_columns]
    return pd.DataFrame(
        {
            "sensor": sensor_columns,
            "ks_statistic": [float(result.statistic) for result in results],
            "p_value": [float(result.pvalue) for result in results],
            "drift_detected": [bool(result.pvalue < per_sensor_alpha) for result in results],
        }
    )


def add_constant_bias(table: pd.DataFrame, sensor_columns: list[str], bias_std: float) -> pd.DataFrame:
    """Shift sensors by a constant number of training standard deviations (e.g. a recalibrated probe)."""
    shifted = table.copy()
    shifted[sensor_columns] = table[sensor_columns].to_numpy() + bias_std
    return shifted


def minimum_detectable_bias(
    reference: pd.DataFrame,
    incoming: pd.DataFrame,
    sensor: str,
    sensor_columns: list[str],
    candidate_biases_std: np.ndarray,
) -> float:
    """Smallest constant bias on one sensor that the full fleet drift test (all sensors, Bonferroni) flags.

    Returns NaN when none of the candidate biases is detected.
    """
    detected = [
        fleet_drift_test(reference, add_constant_bias(incoming, [sensor], bias), sensor_columns)
        .set_index("sensor")
        .loc[sensor, "drift_detected"]
        for bias in candidate_biases_std
    ]
    flagged = np.asarray(candidate_biases_std)[np.asarray(detected, dtype=bool)]
    return float(flagged.min()) if flagged.size else float("nan")
