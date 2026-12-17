"""Explainability experiments: which sensors drive predictions, false alarms, and does that predict vulnerability."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from torch import nn

from turbofan_rul.data.windowing import WindowedData
from turbofan_rul.explain.attributions import (
    feature_ablation_by_sensor,
    gini_importance_by_sensor,
    integrated_gradients_by_sensor,
    mean_absolute_by_sensor,
    permutation_importance_by_sensor,
)
from turbofan_rul.models.baselines import summarize_windows
from turbofan_rul.training.trainer import predict_with_torch


def sample_window_indices(windowed: WindowedData, sample_count: int, seed: int) -> np.ndarray:
    """Pick a reproducible subset of windows (always including every engine's last window)."""
    rng = np.random.default_rng(seed)
    last_indices = np.flatnonzero(windowed.is_last_window)
    other_indices = np.flatnonzero(~windowed.is_last_window)
    sampled = rng.choice(other_indices, size=min(sample_count, len(other_indices)), replace=False)
    return np.sort(np.concatenate([last_indices, sampled]))


def network_importance_table(
    models_by_name: dict[str, nn.Module], windows: WindowedData, sensor_columns: list[str]
) -> pd.DataFrame:
    """Per-sensor importance from Integrated Gradients and Feature Ablation, normalised to sum to one.

    Columns: ``method``, ``model``, ``sensor``, ``importance``.
    """
    rows = []
    for model_name, model in models_by_name.items():
        method_values = {
            "integrated_gradients": mean_absolute_by_sensor(integrated_gradients_by_sensor(model, windows.windows)),
            "feature_ablation": mean_absolute_by_sensor(feature_ablation_by_sensor(model, windows.windows)),
        }
        rows += [
            {"method": method, "model": model_name, "sensor": sensor, "importance": value / values.sum()}
            for method, values in method_values.items()
            for sensor, value in zip(sensor_columns, values, strict=True)
        ]
    return pd.DataFrame(rows)


def forest_importance_table(
    forest: RandomForestRegressor, windows: WindowedData, sensor_columns: list[str], seed: int
) -> pd.DataFrame:
    """Per-sensor permutation and impurity (Gini) importance of the random forest, normalised to sum to one."""
    summaries = summarize_windows(windows.windows)
    forest_values = {
        "permutation": permutation_importance_by_sensor(
            forest, summaries, windows.targets_cycles, len(sensor_columns), seed
        ),
        "gini": gini_importance_by_sensor(forest.feature_importances_, len(sensor_columns)),
    }
    return pd.DataFrame(
        [
            {"method": method, "model": "random_forest", "sensor": sensor, "importance": value / values.sum()}
            for method, values in forest_values.items()
            for sensor, value in zip(sensor_columns, values, strict=True)
        ]
    )


def ranking_agreement(importance: pd.DataFrame) -> pd.DataFrame:
    """Spearman rank correlation between every pair of (method, model) importance rankings.

    High agreement means the 'multiplicity of good models' tell one consistent story about which
    sensors matter; low agreement means explanations depend on the particular model chosen.
    """
    wide = importance.pivot_table(index="sensor", columns=["method", "model"], values="importance")
    correlation = wide.rank().corr(method="pearson")
    correlation.index = [f"{method} / {model}" for method, model in correlation.index]
    correlation.columns = list(correlation.index)
    return correlation


def alarm_attribution_profiles(
    model: nn.Module,
    windows: WindowedData,
    sensor_columns: list[str],
    alarm_threshold_cycles: float,
    false_alarm_margin_cycles: float,
) -> pd.DataFrame:
    """Mean signed Integrated Gradients per sensor for false alarms, true alarms and correct non-alarms.

    A false alarm is an alarm (prediction at or below the threshold) on an engine whose true RUL
    is more than ``false_alarm_margin_cycles`` above the threshold, i.e. a clearly premature call.
    Negative attribution means the sensor pushed the prediction towards an alarm.
    """
    predictions = predict_with_torch(model, windows.windows)
    raised = predictions <= alarm_threshold_cycles
    groups = {
        "false_alarm": raised & (windows.true_rul_cycles > alarm_threshold_cycles + false_alarm_margin_cycles),
        "true_alarm": raised & (windows.true_rul_cycles <= alarm_threshold_cycles),
        "correct_no_alarm": ~raised & (windows.true_rul_cycles > alarm_threshold_cycles),
    }
    rows = []
    for group_name, mask in groups.items():
        if not mask.any():
            continue
        attributions = integrated_gradients_by_sensor(model, windows.windows[mask])
        rows += [
            {
                "group": group_name,
                "window_count": int(mask.sum()),
                "sensor": sensor,
                "mean_signed_attribution_cycles": float(value),
            }
            for sensor, value in zip(sensor_columns, attributions.mean(axis=0), strict=True)
        ]
    return pd.DataFrame(rows)


def attribution_versus_vulnerability(
    importance: pd.DataFrame, vulnerability: pd.DataFrame, model_name: str, method: str = "integrated_gradients"
) -> tuple[pd.DataFrame, float, float]:
    """Join each sensor's attribution importance with the damage done when that sensor is degraded.

    Returns:
        The joined table, the Spearman correlation and its p-value.
    """
    attribution = importance.loc[
        (importance["method"] == method) & (importance["model"] == model_name), ["sensor", "importance"]
    ]
    joined = attribution.merge(vulnerability, on="sensor")
    spearman = stats.spearmanr(joined["importance"], joined["rmse_increase_cycles"])
    return joined, float(spearman.statistic), float(spearman.pvalue)


def false_alarm_drivers_under_noise(
    vulnerability_rows: pd.DataFrame, system_name: str, clean_false_alarm_rate: float
) -> pd.DataFrame:
    """Increase in false-alarm rate when each single sensor is degraded, averaged over seeds and repeats."""
    rows = vulnerability_rows.loc[vulnerability_rows["system"] == system_name]
    summary = rows.groupby(["fault", "sensor"])[["false_alarm_rate", "miss_rate", "rmse_cycles"]].mean().reset_index()
    summary["false_alarm_increase"] = summary["false_alarm_rate"] - clean_false_alarm_rate
    return summary


def describe_importance(importance: pd.DataFrame) -> dict[str, Any]:
    """Small dictionary of the top sensors per method, handy for printing in the notebook."""
    ordered = importance.sort_values("importance", ascending=False)
    return {
        f"{method} / {model}": group["sensor"].head(3).tolist()
        for (method, model), group in ordered.groupby(["method", "model"])
    }
