"""Result figures: tuning, learning curves, model comparison, robustness, explanations and costs."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter

from turbofan_rul.data.loading import sensor_label
from turbofan_rul.reporting import FAULT_NAMES, display_name
from turbofan_rul.visualization.style import MUTED_COLOR, SERIES_COLORS, TEXT_COLOR, line_with_band

MINIMUM_PLOTTED_COVERAGE = 0.05
LABELLED_POINTS = 6
TUNING_PLOT_CEILING_CYCLES = 24.0
SHORT_NAMES = {
    "fleet_average_rule": "Fleet rule\n(no ML)",
    "ridge": "Ridge",
    "random_forest": "Random\nforest",
    "mlp": "MLP",
    "cnn": "1D-CNN",
    "lstm": "LSTM",
    "mlp_noise_augmented": "MLP +\nnoise aug.",
    "mlp_sensor_dropout": "MLP +\ndropout",
    "mlp_filtered_input": "MLP +\nfilter",
}


def plot_tuning(tuning_results: pd.DataFrame) -> Figure:
    """Validation RMSE for each one-at-a-time tuning stage, mean ± std over tuning seeds."""
    stages = [
        ("1_learning_rate", "learning_rate", "Learning rate", "Step 1: learning rate"),
        ("2_window_length", "window_length_cycles", "Window length (cycles)", "Step 2: window length"),
        ("3_hidden_size", "hidden_size", "Hidden units", "Step 3: model capacity"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for axis, (stage, parameter, label, title) in zip(axes, stages, strict=True):
        stage_rows = tuning_results.loc[tuning_results["stage"] == stage]
        for color, (architecture, rows) in zip(SERIES_COLORS, stage_rows.groupby("architecture"), strict=False):
            summary = rows.groupby(parameter)["validation_rmse_cycles"].agg(["mean", "std"])
            line_with_band(
                axis,
                summary.index.to_numpy(dtype=float),
                summary["mean"].to_numpy(),
                summary["std"].to_numpy(),
                display_name(str(architecture)),
                color,
            )
        axis.set(xlabel=label, title=title, ylim=(8, TUNING_PLOT_CEILING_CYCLES))
        if parameter == "learning_rate":
            axis.set_xscale("log")
            off_scale = stage_rows.groupby(["architecture", parameter], as_index=False)["validation_rmse_cycles"].mean()
            off_scale = off_scale.loc[off_scale["validation_rmse_cycles"] > TUNING_PLOT_CEILING_CYCLES]
            if not off_scale.empty:
                note = "\n".join(
                    f"{display_name(str(row['architecture']))} at {float(row[parameter]):g}: "
                    f"{row['validation_rmse_cycles']:.0f} (off scale)"
                    for _, row in off_scale.iterrows()
                )
                axis.text(0.03, 0.03, note, transform=axis.transAxes, fontsize=9, color=MUTED_COLOR)
        if parameter == "window_length_cycles":
            axis.set_xticks([20, 30, 40])
        if parameter == "hidden_size":
            axis.set_xscale("log", base=2)
            axis.set_xticks([32, 64, 128], ["32", "64", "128"])
    axes[0].set_ylabel("Validation RMSE (cycles)")
    axes[0].legend()
    figure.suptitle(
        "Tuning one parameter at a time on validation engines (band: ±1 std over 3 seeds)", fontweight="bold"
    )
    figure.tight_layout()
    return figure


def plot_learning_curves(histories: pd.DataFrame, models: Sequence[str]) -> Figure:
    """Training and validation RMSE per epoch, mean ± std across seeds, one panel per model."""
    figure, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 3.8), sharey=True)
    for axis, model in zip(np.atleast_1d(axes), models, strict=True):
        rows = histories.loc[histories["model"] == model]
        for color, column, label in (
            (SERIES_COLORS[0], "train_loss", "Training"),
            (SERIES_COLORS[1], "validation_loss", "Validation"),
        ):
            per_seed = rows.pivot_table(index="epoch", columns="seed", values=column).pow(0.5)
            line_with_band(
                axis,
                per_seed.index.to_numpy(dtype=float),
                per_seed.mean(axis=1).to_numpy(),
                per_seed.std(axis=1).fillna(0).to_numpy(),
                label,
                color,
                marker="",
            )
        axis.set(title=display_name(model), xlabel="Epoch", ylim=(0, 40))
    np.atleast_1d(axes)[0].set_ylabel("RMSE (cycles)")
    np.atleast_1d(axes)[0].legend()
    figure.suptitle("Learning curves (band: ±1 std over 5 seeds; each run stops early)", fontweight="bold")
    figure.tight_layout()
    return figure


def plot_model_comparison(comparison: pd.DataFrame, model_order: Sequence[str]) -> Figure:
    """Test RMSE (last window per engine) for every model with ±1 std error bars over seeds."""
    rows = comparison.loc[comparison["evaluation"] == "test_last_window"]
    summary = rows.groupby("model")["rmse_cycles"].agg(["mean", "std"]).reindex(list(model_order))
    figure, axis = plt.subplots(figsize=(11, 4.2))
    colors = [
        MUTED_COLOR if name in ("fleet_average_rule", "ridge", "random_forest") else SERIES_COLORS[0]
        for name in summary.index
    ]
    positions = np.arange(len(summary))
    axis.bar(positions, summary["mean"], yerr=summary["std"].fillna(0), color=colors, capsize=4, edgecolor="white")
    for position, value in zip(positions, summary["mean"], strict=True):
        axis.text(float(position), value + 1.0, f"{value:.1f}", ha="center", va="bottom", fontsize=10)
    axis.axhline(15, color=TEXT_COLOR, linestyle="--", linewidth=1, label="Goal set before training (15 cycles)")
    axis.set_xticks(positions, [SHORT_NAMES.get(name, display_name(name)) for name in summary.index])
    axis.set(
        title="Test error on NASA's 100 test engines (grey: baselines, blue: neural networks)",
        ylabel="RMSE, last window (cycles)",
    )
    axis.legend(loc="upper right")
    figure.tight_layout()
    return figure


def plot_alarm_confusion(confusion: dict[str, int], alarm_threshold_cycles: float) -> Figure:
    """Confusion matrix of the alarm decision 'RUL at or below the threshold' for the production model."""
    matrix = np.array(
        [[confusion["true_negatives"], confusion["false_alarms"]], [confusion["misses"], confusion["true_positives"]]]
    )
    figure, axis = plt.subplots(figsize=(5.2, 4.2))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=axis,
        xticklabels=["No alarm", "Alarm"],
        yticklabels=["Healthy", "Inside zone"],
        annot_kws={"fontsize": 13},
    )
    axis.set(
        title=f"Alarm decisions on all test windows (zone: RUL ≤ {alarm_threshold_cycles:.0f})",
        xlabel="Model decision",
        ylabel="True state",
    )
    figure.tight_layout()
    return figure


def plot_prediction_trajectories(
    end_cycles: np.ndarray,
    capped_true_rul: np.ndarray,
    predictions: np.ndarray,
    engine_ids: np.ndarray,
    chosen_engines: Sequence[int],
) -> Figure:
    """Predicted versus true (capped) RUL over the observed life of a few test engines."""
    figure, axes = plt.subplots(1, len(chosen_engines), figsize=(4.2 * len(chosen_engines), 3.6), sharey=True)
    for axis, engine_id in zip(np.atleast_1d(axes), chosen_engines, strict=True):
        mask = engine_ids == engine_id
        axis.plot(end_cycles[mask], capped_true_rul[mask], color=TEXT_COLOR, linewidth=2, label="True (capped)")
        axis.plot(end_cycles[mask], predictions[mask], color=SERIES_COLORS[0], linewidth=2, label="Predicted")
        axis.set(title=f"Test engine {engine_id}", xlabel="Engine age (cycles)")
    np.atleast_1d(axes)[0].set_ylabel("RUL (cycles)")
    np.atleast_1d(axes)[0].legend()
    figure.suptitle("Production model predictions along the life of four test engines", fontweight="bold")
    figure.tight_layout()
    return figure


def plot_snr_curves(sweep: pd.DataFrame, metric: str, metric_label: str, systems: Sequence[str], title: str) -> Figure:
    """Metric versus added-noise SNR (dB), mean ± std over seeds and noise repeats; clean data at the right."""
    noisy = sweep.loc[np.isfinite(sweep["snr_db"])]
    clean = sweep.loc[~np.isfinite(sweep["snr_db"])]
    snr_levels = sorted(noisy["snr_db"].unique())
    clean_position = max(snr_levels) + 10
    figure, axis = plt.subplots(figsize=(9.5, 4.6))
    for color, system in zip(SERIES_COLORS, systems, strict=False):
        summary = noisy.loc[noisy["system"] == system].groupby("snr_db")[metric].agg(["mean", "std"])
        clean_values = clean.loc[clean["system"] == system, metric]
        x_values = np.append(summary.index.to_numpy(dtype=float), clean_position)
        means = np.append(summary["mean"].to_numpy(), clean_values.mean())
        stds = np.append(summary["std"].fillna(0).to_numpy(), clean_values.std() if len(clean_values) > 1 else 0.0)
        line_with_band(axis, x_values, means, stds, display_name(system), color)
    axis.set_xticks([*snr_levels, clean_position], [f"{level:.0f}" for level in snr_levels] + ["Clean"])
    axis.set(title=title, xlabel="Added-noise SNR (dB)", ylabel=metric_label)
    axis.legend(fontsize=9, loc="upper right")
    figure.tight_layout()
    return figure


def plot_rmse_by_rul_bin(sweep: pd.DataFrame, system: str, snr_levels: Sequence[float]) -> Figure:
    """RMSE inside bins of true RUL (distance to failure) at several SNR levels for one system."""
    bin_columns = [column for column in sweep.columns if column.startswith("rmse_rul_")]
    figure, axis = plt.subplots(figsize=(9, 4))
    for color, snr_db in zip(SERIES_COLORS, snr_levels, strict=False):
        rows = sweep.loc[(sweep["system"] == system) & (sweep["snr_db"] == snr_db), bin_columns]
        label = "Clean" if not np.isfinite(snr_db) else f"{snr_db:.0f} dB"
        line_with_band(
            axis,
            np.arange(len(bin_columns), dtype=float),
            rows.mean().to_numpy(),
            rows.std().fillna(0).to_numpy(),
            label,
            color,
        )
    bin_labels = [
        column.replace("rmse_rul_[", "").replace(")", "").replace(".0", "").replace(", ", " to ").replace("inf", "∞")
        for column in bin_columns
    ]
    axis.set_xticks(range(len(bin_columns)), bin_labels)
    axis.set(
        title=f"{display_name(system)} error by distance to failure, all sensors noisy",
        xlabel="True remaining useful life (cycles)",
        ylabel="RMSE (cycles)",
    )
    axis.legend(title="Added noise")
    figure.tight_layout()
    return figure


def plot_sensor_vulnerability(summary: pd.DataFrame, title: str) -> Figure:
    """Grouped bars: RMSE increase from each fault type on each single sensor (error bars: std over runs)."""
    faults = list(FAULT_NAMES)
    order = summary.groupby("sensor")["rmse_increase_cycles"].max().sort_values().index.tolist()
    figure, axis = plt.subplots(figsize=(10, 0.5 * len(order) + 1.6))
    bar_height = 0.8 / len(faults)
    for offset, (color, fault) in enumerate(zip(SERIES_COLORS, faults, strict=False)):
        rows = summary.loc[summary["fault"] == fault].set_index("sensor").reindex(order)
        axis.barh(
            np.arange(len(order)) + offset * bar_height,
            rows["rmse_increase_cycles"],
            xerr=rows["rmse_increase_cycles_std"],
            height=bar_height,
            color=color,
            label=FAULT_NAMES[fault],
            capsize=2,
        )
    axis.set_yticks(np.arange(len(order)) + 0.4 - bar_height / 2, [sensor_label(sensor) for sensor in order])
    axis.axvline(0, color=TEXT_COLOR, linewidth=0.8)
    axis.set(title=title, xlabel="RMSE increase over clean data (cycles); error bars: ±1 std over seeds and repeats")
    axis.legend(title="Fault on one sensor", loc="lower right")
    figure.tight_layout()
    return figure


def plot_importance_heatmap(averaged_importance: pd.DataFrame, sensor_order: Sequence[str]) -> Figure:
    """Heatmap of per-sensor importance share for every (method, architecture), averaged over seeds."""
    wide = averaged_importance.pivot_table(index=["method", "architecture"], columns="sensor", values="importance")
    wide = wide[list(sensor_order)]
    figure, axis = plt.subplots(figsize=(13, 0.5 * len(wide) + 2))
    sns.heatmap(
        wide,
        ax=axis,
        cmap="Blues",
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 8},
        xticklabels=[sensor_label(sensor) for sensor in sensor_order],
        yticklabels=[f"{method.replace('_', ' ')}, {display_name(model)}" for method, model in wide.index],
        cbar_kws={"label": "Share of total importance"},
    )
    axis.set(title="Which sensors each model relies on, by explanation method", xlabel="Sensor", ylabel="")
    figure.tight_layout()
    return figure


def plot_explanation_vs_damage(panels: Sequence[tuple[pd.DataFrame, str, str]]) -> Figure:
    """Side-by-side scatter plots of sensor importance against damage, one panel per model.

    Each panel is ``(joined table with 'importance' and 'rmse_increase_cycles', title, annotation)``.
    """
    figure, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.8))
    for axis, (joined, title, annotation) in zip(np.atleast_1d(axes), panels, strict=True):
        axis.scatter(
            100 * joined["importance"], joined["rmse_increase_cycles"], s=60, color=SERIES_COLORS[0], edgecolor="white"
        )
        labelled = set(joined.nlargest(LABELLED_POINTS, "rmse_increase_cycles")["sensor"]) | set(
            joined.nlargest(3, "importance")["sensor"]
        )
        for _, row in joined.loc[joined["sensor"].isin(labelled)].iterrows():
            axis.annotate(
                sensor_label(str(row["sensor"])),
                (100 * row["importance"], row["rmse_increase_cycles"]),
                textcoords="offset points",
                xytext=(5, 3),
                fontsize=8,
            )
        axis.set(
            title=f"{title}\n{annotation}",
            xlabel="Importance (% of total)",
            ylabel="RMSE increase, 2σ drift with wear (cycles)",
        )
    figure.suptitle("Does 'important to the model' mean 'dangerous when the sensor drifts'?", fontweight="bold")
    figure.tight_layout()
    return figure


def plot_alarm_attribution(profiles: pd.DataFrame, sensor_order: Sequence[str]) -> Figure:
    """Mean signed Integrated Gradients per sensor for each alarm-outcome group."""
    groups = list(profiles["group"].unique())
    figure, axis = plt.subplots(figsize=(11, 4.5))
    bar_width = 0.8 / len(groups)
    for offset, (color, group) in enumerate(zip(SERIES_COLORS, groups, strict=False)):
        rows = profiles.loc[profiles["group"] == group].set_index("sensor").reindex(list(sensor_order))
        count = int(rows["window_count"].iloc[0])
        axis.bar(
            np.arange(len(sensor_order)) + offset * bar_width,
            rows["mean_signed_attribution_cycles"],
            width=bar_width,
            color=color,
            label=f"{group.replace('_', ' ').capitalize()} (n = {count})",
        )
    axis.axhline(0, color=TEXT_COLOR, linewidth=0.8)
    axis.set_xticks(
        np.arange(len(sensor_order)) + 0.4 - bar_width / 2,
        [sensor_label(sensor) for sensor in sensor_order],
        rotation=45,
        ha="right",
    )
    axis.set(
        title="What drives an alarm: negative bars pull the predicted RUL down",
        ylabel="Mean signed IG attribution (cycles)",
    )
    axis.legend()
    figure.tight_layout()
    return figure


def plot_monitor_detection(vulnerability_rows: pd.DataFrame, clean_flag_rate: float) -> Figure:
    """Share of windows the sensor-health monitor flags per fault, and how often it names the right sensor."""
    per_sensor = vulnerability_rows.groupby(["fault", "sensor"])[["monitor_flag_rate", "monitor_localisation"]].mean()
    summary = per_sensor.groupby("fault").agg(["mean", "std"]).reindex(list(FAULT_NAMES))
    figure, axis = plt.subplots(figsize=(8.5, 4.2))
    positions = np.arange(len(summary))
    width = 0.38
    axis.bar(
        positions - width / 2,
        summary[("monitor_flag_rate", "mean")],
        width,
        yerr=summary[("monitor_flag_rate", "std")],
        color=SERIES_COLORS[0],
        capsize=4,
        label="Windows flagged",
    )
    axis.bar(
        positions + width / 2,
        summary[("monitor_localisation", "mean")],
        width,
        yerr=summary[("monitor_localisation", "std")],
        color=SERIES_COLORS[1],
        capsize=4,
        label="Flagged windows naming the right sensor",
    )
    axis.axhline(
        clean_flag_rate,
        color=TEXT_COLOR,
        linestyle="--",
        linewidth=1,
        label=f"False flags on clean test data ({clean_flag_rate:.1%})",
    )
    axis.set_xticks(positions, [FAULT_NAMES[fault] for fault in summary.index])
    axis.set(
        title="Sensor-health monitor on single-sensor faults (±1 std over sensors)",
        ylabel="Fraction of windows",
        ylim=(0, 1.4),
    )
    axis.legend(fontsize=9, loc="upper center", ncol=2)
    figure.tight_layout()
    return figure


def plot_coverage_accuracy(sweep: pd.DataFrame, systems: Sequence[str]) -> Figure:
    """RMSE and coverage against SNR for systems that answer every window and one that abstains."""
    noisy = sweep.loc[np.isfinite(sweep["snr_db"])]
    figure, (left_axis, right_axis) = plt.subplots(1, 2, figsize=(13, 4.2))
    for color, system in zip(SERIES_COLORS, systems, strict=False):
        summary = (
            noisy.loc[noisy["system"] == system].groupby("snr_db")[["rmse_cycles", "coverage"]].agg(["mean", "std"])
        )
        snr_values = summary.index.to_numpy(dtype=float)
        meaningful = summary[("coverage", "mean")].to_numpy() >= MINIMUM_PLOTTED_COVERAGE
        line_with_band(
            left_axis,
            snr_values[meaningful],
            summary[("rmse_cycles", "mean")].to_numpy()[meaningful],
            summary[("rmse_cycles", "std")].fillna(0).to_numpy()[meaningful],
            display_name(system),
            color,
        )
        line_with_band(
            right_axis,
            snr_values,
            100 * summary[("coverage", "mean")].to_numpy(),
            100 * summary[("coverage", "std")].fillna(0).to_numpy(),
            display_name(system),
            color,
        )
    left_axis.set(
        title="Error on the windows answered (hidden when under 5 % answered)",
        xlabel="Added-noise SNR (dB)",
        ylabel="RMSE (cycles)",
    )
    right_axis.set(
        title="Coverage: share of windows answered",
        xlabel="Added-noise SNR (dB)",
        ylabel="Coverage (%)",
        ylim=(-5, 105),
    )
    left_axis.legend(fontsize=9)
    figure.suptitle("One random sensor per engine is noisy: masking versus abstaining", fontweight="bold")
    figure.tight_layout()
    return figure


def plot_cost_sensitivity(backtest: pd.DataFrame, policies: Sequence[str]) -> Figure:
    """Backtest cost per engine against the failure-to-planned cost ratio, mean ± std over seeds."""
    figure, axis = plt.subplots(figsize=(9.5, 4.6))
    for color, policy in zip(SERIES_COLORS, policies, strict=False):
        summary = backtest.loc[backtest["policy"] == policy].groupby("failure_cost_units")["mean_cost_units"]
        summary_table = summary.agg(["mean", "std"])
        line_with_band(
            axis,
            summary_table.index.to_numpy(dtype=float),
            summary_table["mean"].to_numpy(),
            summary_table["std"].fillna(0).to_numpy(),
            display_name(policy),
            color,
        )
    axis.set_xscale("log")
    axis.set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.set(
        title="Maintenance cost on 15 unseen engines (band: ±1 std over 5 seeds)",
        xlabel="Cost of an unscheduled failure (× a planned removal)",
        ylabel="Mean cost per engine (planned removals)",
    )
    axis.legend(fontsize=9)
    figure.tight_layout()
    return figure


def plot_detectable_bias(detectable_bias: pd.DataFrame) -> Figure:
    """Smallest constant calibration bias per sensor that the fleet drift test detects."""
    ordered = detectable_bias.sort_values("minimum_detectable_bias_std")
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.barh(
        [sensor_label(sensor) for sensor in ordered["sensor"]],
        ordered["minimum_detectable_bias_std"],
        color=SERIES_COLORS[0],
    )
    axis.set(
        title="Fleet drift test: smallest bias detected with 15 new engines",
        xlabel="Constant calibration bias (training σ)",
    )
    figure.tight_layout()
    return figure
