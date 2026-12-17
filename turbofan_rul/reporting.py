"""Helpers that load saved results and summarise them as tables for the report notebook.

Every expensive computation happens in ``scripts/``. The notebook only reads the saved CSV and JSON
files through these functions, so it runs in seconds and never retrains a model.
"""

from __future__ import annotations

import itertools
import json
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from turbofan_rul.config import RESULTS_DIRECTORY, resolve_path

DISPLAY_NAMES = {
    "fleet_average_rule": "Fleet-average rule (no ML)",
    "ridge": "Ridge regression",
    "random_forest": "Random forest",
    "mlp_filtered_input": "MLP + causal filter",
    "mlp_noise_augmented": "MLP + noise augmentation",
    "mlp_sensor_dropout": "MLP + sensor dropout",
    "mlp_monitor_mask": "MLP + monitor (mask)",
    "mlp_monitor_abstain": "MLP + monitor (abstain)",
    "mlp_noisy_sensor_monitor_mask": "MLP, noisy sensor, monitor mask",
    "mlp_noisy_sensor_retuned_threshold": "MLP, noisy sensor, threshold retuned",
    "mlp_noisy_sensor": "MLP, noisy sensor",
    "mlp": "MLP",
    "cnn": "1D-CNN",
    "lstm": "LSTM",
}
FAULT_NAMES = {
    "noise": "Noise at 0 dB",
    "drift_with_wear": "Drift with wear",
    "drift_against_wear": "Drift against wear",
    "stuck": "Stuck sensor",
}


def load_table(name: str) -> pd.DataFrame:
    """Read ``results/<name>.csv``."""
    return pd.read_csv(RESULTS_DIRECTORY / f"{name}.csv")


def load_json(name: str) -> dict[str, Any]:
    """Read ``results/<name>.json``."""
    loaded: dict[str, Any] = json.loads((RESULTS_DIRECTORY / f"{name}.json").read_text(encoding="utf-8"))
    return loaded


def load_yaml_config(relative_path: str) -> dict[str, Any]:
    """Read a YAML file from the repository, for example ``configs/selected_model.yaml``."""
    loaded: dict[str, Any] = yaml.safe_load(resolve_path(relative_path).read_text(encoding="utf-8"))
    return loaded


def display_name(system: str) -> str:
    """Readable name for a model or system identifier used in the result files."""
    return DISPLAY_NAMES.get(system, system.replace("_", " "))


def model_comparison_table(comparison: pd.DataFrame, model_order: list[str]) -> pd.DataFrame:
    """Test RMSE, NASA score and validation RMSE per model as ``mean ± std`` over seeds."""
    columns = {
        ("test_last_window", "rmse_cycles"): "Test RMSE, last window (cycles)",
        ("test_last_window", "nasa_score"): "Test NASA score",
        ("validation_all_windows", "rmse_cycles"): "Validation RMSE (cycles)",
    }
    table = pd.DataFrame(index=model_order)
    for (evaluation, metric), label in columns.items():
        summary = comparison.loc[comparison["evaluation"] == evaluation].groupby("model")[metric].agg(["mean", "std"])
        summary = summary.reindex(model_order)
        decimals = 0 if metric == "nasa_score" else 2
        table[label] = [
            f"{mean_value:.{decimals}f} ± {std_value:.{decimals}f}"
            if np.isfinite(std_value)
            else f"{mean_value:.{decimals}f}"
            for mean_value, std_value in zip(summary["mean"], summary["std"], strict=True)
        ]
    table.index = [display_name(model) for model in model_order]
    return table


def clean_rmse_cycles(sweep: pd.DataFrame, system: str) -> float:
    """Mean RMSE of one system on the clean test data, averaged over seeds."""
    clean_rows = sweep.loc[np.isinf(sweep["snr_db"]) & (sweep["system"] == system)]
    return float(clean_rows["rmse_cycles"].mean())


def snr_table(sweep: pd.DataFrame, systems: list[str], metric: str, snr_levels: list[float]) -> pd.DataFrame:
    """Mean of ``metric`` per system (rows) and SNR level (columns), with clean data as the last column."""
    table = sweep.groupby(["system", "snr_db"])[metric].mean().unstack().reindex(systems)[snr_levels]
    table.index = [display_name(system) for system in systems]
    table.columns = ["Clean" if np.isinf(level) else f"{level:.0f} dB" for level in snr_levels]
    return table


def vulnerability_summary(vulnerability_rows: pd.DataFrame, system: str, clean_rmse: float) -> pd.DataFrame:
    """RMSE increase, alarm rates and monitor statistics per (fault, sensor) for one system."""
    rows = vulnerability_rows.loc[vulnerability_rows["system"] == system]
    grouped = rows.groupby(["fault", "sensor"])
    summary = grouped[["rmse_cycles", "false_alarm_rate", "miss_rate", "monitor_flag_rate"]].mean()
    summary["rmse_increase_cycles"] = summary["rmse_cycles"] - clean_rmse
    summary["rmse_increase_cycles_std"] = grouped["rmse_cycles"].std().fillna(0.0)
    return summary.reset_index()


def worst_sensors(summary: pd.DataFrame, count: int = 3) -> pd.DataFrame:
    """The ``count`` most damaging sensors for every fault type, with their RMSE increase and miss rate."""
    ordered = summary.sort_values("rmse_increase_cycles", ascending=False)
    worst = ordered.groupby("fault").head(count)[["fault", "sensor", "rmse_increase_cycles", "miss_rate"]]
    return worst.assign(fault=worst["fault"].map(FAULT_NAMES)).round(3).reset_index(drop=True)


def importance_by_architecture(importance: pd.DataFrame) -> pd.DataFrame:
    """Per-sensor importance averaged over seeds, one row per (method, architecture)."""
    labelled = importance.assign(architecture=importance["model"].str.replace(r"_seed\d+$", "", regex=True))
    return labelled.groupby(["method", "architecture", "sensor"])["importance"].mean().reset_index()


def explanation_agreement(rank_agreement: pd.DataFrame) -> pd.DataFrame:
    """Mean rank correlation of Integrated Gradients rankings between seeds of one architecture and across them."""
    labels = rank_agreement.index.to_series()
    methods = labels.str.split(" / ").str[0].to_numpy()
    architectures = labels.str.extract(r"/ ([a-z_]+?)(?:_seed\d+)?$")[0].to_numpy()
    pairs = [
        (architectures[first], architectures[second], rank_agreement.iloc[first, second])
        for first, second in itertools.combinations(range(len(labels)), 2)
        if methods[first] == methods[second] == "integrated_gradients"
    ]
    pair_table = pd.DataFrame(pairs, columns=["first", "second", "rank_correlation"])
    same = pair_table.loc[pair_table["first"] == pair_table["second"]].groupby("first")["rank_correlation"].mean()
    rows = {f"Between seeds of the {display_name(str(name))}": value for name, value in same.items()}
    rows["Between different architectures"] = pair_table.loc[
        pair_table["first"] != pair_table["second"], "rank_correlation"
    ].mean()
    return pd.DataFrame({"Mean Spearman rank correlation": pd.Series(rows)}).round(2)


def explanation_predicts_damage(
    importance: pd.DataFrame,
    vulnerability_rows: pd.DataFrame,
    sweep: pd.DataFrame,
    pairs: dict[str, tuple[str, str, str]],
) -> pd.DataFrame:
    """Spearman correlation between a model's sensor importance and the damage each sensor fault causes it.

    ``pairs`` maps a label to ``(importance method, architecture, robustness system)``.
    """
    averaged = importance_by_architecture(importance)
    rows = []
    for label, (method, architecture, system) in pairs.items():
        sensor_importance = averaged.loc[
            (averaged["method"] == method) & (averaged["architecture"] == architecture)
        ].set_index("sensor")["importance"]
        summary = vulnerability_summary(vulnerability_rows, system, clean_rmse_cycles(sweep, system))
        for fault, fault_rows in summary.groupby("fault"):
            damage = fault_rows.set_index("sensor")["rmse_increase_cycles"]
            result = stats.spearmanr(sensor_importance[damage.index], damage)
            rows.append(
                {
                    "explanation": label,
                    "fault": FAULT_NAMES[str(fault)],
                    "spearman": float(result.statistic),
                    "p_value": float(result.pvalue),
                }
            )
    return pd.DataFrame(rows).round(3)


def backtest_summary(backtest: pd.DataFrame, failure_cost_units: float, policy_order: list[str]) -> pd.DataFrame:
    """Backtest outcome per policy at one failure-cost ratio, as ``mean ± std`` over seeds."""
    rows = backtest.loc[backtest["failure_cost_units"] == failure_cost_units]
    metrics = {
        "alarm_threshold_cycles": "Alarm threshold (cycles)",
        "mean_cost_units": "Cost per engine (planned removals)",
        "unscheduled_failures": "Unscheduled failures (of 15)",
        "mean_wasted_life_cycles": "Wasted life per removal (cycles)",
    }
    summary = rows.groupby("policy")[list(metrics)].agg(["mean", "std"]).reindex(policy_order)
    table = pd.DataFrame(index=[display_name(policy) for policy in policy_order])
    for metric, label in metrics.items():
        table[label] = [
            f"{mean_value:.2f} ± {std_value:.2f}" if np.isfinite(std_value) else f"{mean_value:.2f}"
            for mean_value, std_value in zip(summary[(metric, "mean")], summary[(metric, "std")], strict=True)
        ]
    return table


def explanation_damage_panels(
    averaged_importance: pd.DataFrame,
    damage_by_label: dict[str, tuple[str, str, pd.DataFrame]],
    correlations: pd.DataFrame,
    fault: str = "drift_with_wear",
) -> list[tuple[pd.DataFrame, str, str]]:
    """Build ``(joined table, title, annotation)`` panels for ``plot_explanation_vs_damage``.

    ``damage_by_label`` maps a label to ``(importance method, architecture, vulnerability summary)``.
    """
    panels = []
    for label, (method, architecture, damage) in damage_by_label.items():
        sensor_importance = averaged_importance.loc[
            (averaged_importance["method"] == method) & (averaged_importance["architecture"] == architecture)
        ]
        joined = sensor_importance.merge(damage.loc[damage["fault"] == fault], on="sensor")
        row = correlations.loc[(correlations["explanation"] == label) & (correlations["fault"] == FAULT_NAMES[fault])]
        annotation = f"Spearman ρ = {row['spearman'].iloc[0]:.2f} (p = {row['p_value'].iloc[0]:.3f})"
        panels.append((joined, label, annotation))
    return panels


def fleet_drift_demonstration(
    guarded_predictor: Any,
    unguarded_predictor: Any,
    raw_fleet: pd.DataFrame,
    drifted_fleet: pd.DataFrame,
    drifting_sensor: str,
    rul_cap_cycles: float,
) -> pd.DataFrame:
    """Compare the deployed predictor with and without its guardrail on a fleet whose sensor drifts.

    Both predictors are ``OnnxRulPredictor`` instances; one masks distrusted sensors and one does not.
    """
    true_final_rul = raw_fleet.groupby("engine_id")["rul_cycles"].min().clip(upper=rul_cap_cycles)
    runs = {
        "Clean sensors, guarded": guarded_predictor.predict_fleet(raw_fleet),
        f"{drifting_sensor} drifting, no guardrail": unguarded_predictor.predict_fleet(drifted_fleet),
        f"{drifting_sensor} drifting, guarded": guarded_predictor.predict_fleet(drifted_fleet),
    }
    summary = {
        name: {
            "RMSE on final cycle (cycles)": float(
                np.sqrt(np.mean((run.set_index("engine_id")["predicted_rul_cycles"] - true_final_rul) ** 2))
            ),
            "Engines in alarm": int(run["alarm"].sum()),
            f"Engines with {drifting_sensor} distrusted": int(
                run["distrusted_sensors"].str.contains(drifting_sensor).sum()
            ),
        }
        for name, run in runs.items()
    }
    return pd.DataFrame(summary).round(1)
