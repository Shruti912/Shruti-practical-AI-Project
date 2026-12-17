"""Exploratory data figures: lifetimes, sensor trends, labels, correlations, SNR and embeddings."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from turbofan_rul.data.loading import sensor_label
from turbofan_rul.visualization.style import MUTED_COLOR, SERIES_COLORS, TEXT_COLOR


def plot_engine_lifetimes(train_table: pd.DataFrame) -> Figure:
    """Histogram of run-to-failure lifetimes of the training engines."""
    lifetimes = train_table.groupby("engine_id")["cycle"].max()
    figure, axis = plt.subplots(figsize=(7, 3.6))
    axis.hist(lifetimes, bins=20, color=SERIES_COLORS[0], edgecolor="white")
    axis.axvline(
        lifetimes.mean(), color=TEXT_COLOR, linestyle="--", linewidth=1.5, label=f"Mean {lifetimes.mean():.0f} cycles"
    )
    axis.set(
        title="Training engines live 128 to 362 cycles before failure",
        xlabel="Engine life (cycles)",
        ylabel="Number of engines",
    )
    axis.legend()
    figure.tight_layout()
    return figure


def plot_sensor_trajectories(
    scaled_table: pd.DataFrame, sensors: Sequence[str], rul_window_cycles: int = 250
) -> Figure:
    """Standardised sensor readings against true RUL for all training engines, with the fleet median trend."""
    column_count = 4
    row_count = int(np.ceil(len(sensors) / column_count))
    figure, axes = plt.subplots(row_count, column_count, figsize=(14, 2.8 * row_count), sharex=True)
    close_to_failure = scaled_table.loc[scaled_table["rul_cycles"] <= rul_window_cycles]
    for axis, sensor in zip(axes.flat, sensors, strict=False):
        axis.scatter(close_to_failure["rul_cycles"], close_to_failure[sensor], s=1, alpha=0.08, color=MUTED_COLOR)
        trend = close_to_failure.groupby((close_to_failure["rul_cycles"] // 5) * 5)[sensor].median()
        axis.plot(trend.index, trend.to_numpy(), color=SERIES_COLORS[0], linewidth=2)
        axis.set_title(sensor_label(sensor), fontsize=11)
    axes.flat[0].invert_xaxis()  # axes share x, so one call flips them all: failure is at the right
    for axis in axes.flat[len(sensors) :]:
        axis.set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("Remaining useful life (cycles)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Standardised value (σ)")
    figure.suptitle(
        "Sensor readings drift as engines approach failure (grey: readings, blue: fleet median)", fontweight="bold"
    )
    figure.tight_layout()
    return figure


def plot_label_check(
    train_table: pd.DataFrame, engine_ids: Sequence[int], rul_cap_cycles: float, knee_cycles: float
) -> Figure:
    """True RUL and the capped training target for a few engines, with the fitted knee marked."""
    figure, axis = plt.subplots(figsize=(8, 4))
    for color, engine_id in zip(SERIES_COLORS, engine_ids, strict=False):
        engine = train_table.loc[train_table["engine_id"] == engine_id]
        axis.plot(engine["cycle"], engine["rul_cycles"], color=color, linestyle=":", linewidth=1.5)
        axis.plot(engine["cycle"], engine["rul_target_cycles"], color=color, linewidth=2, label=f"Engine {engine_id}")
    axis.axhline(
        knee_cycles, color=MUTED_COLOR, linestyle="--", linewidth=1, label=f"Wear visible (knee ≈ {knee_cycles:.0f})"
    )
    axis.set(
        title=f"Training labels: true RUL (dotted) capped at {rul_cap_cycles:.0f} cycles (solid)",
        xlabel="Engine age (cycles)",
        ylabel="Remaining useful life (cycles)",
    )
    axis.legend(ncol=2)
    figure.tight_layout()
    return figure


def plot_correlation_and_information(correlation: pd.DataFrame, mutual_information: pd.Series) -> Figure:
    """Sensor correlation matrix beside each sensor's mutual information with the RUL target."""
    figure, (left_axis, right_axis) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.25, 1]})
    labels = [sensor_label(sensor) for sensor in correlation.columns]
    sns.heatmap(
        correlation,
        ax=left_axis,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Pearson correlation"},
    )
    left_axis.set_title("Most sensors move together, while core speeds (Nc, NRc) form their own pair")
    ordered = mutual_information.sort_values()
    right_axis.barh([sensor_label(sensor) for sensor in ordered.index], ordered.to_numpy(), color=SERIES_COLORS[0])
    right_axis.set(title="Mutual information with capped RUL", xlabel="Mutual information (nats)")
    figure.tight_layout()
    return figure


def plot_health_index_knee(
    rul_cycles: np.ndarray,
    health_values: np.ndarray,
    fitted_curve: np.ndarray,
    knee_cycles: float,
    knee_std_cycles: float,
) -> Figure:
    """Health index (first principal component) against RUL with the fitted hinge model."""
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.hexbin(rul_cycles, health_values, gridsize=60, cmap="Blues", mincnt=1, bins="log")
    order = np.argsort(rul_cycles)
    axis.plot(rul_cycles[order], fitted_curve[order], color=SERIES_COLORS[1], linewidth=2.5, label="Hinge fit")
    axis.axvline(
        knee_cycles,
        color=TEXT_COLOR,
        linestyle="--",
        linewidth=1.2,
        label=f"Knee {knee_cycles:.0f} ± {knee_std_cycles:.1f} cycles",
    )
    axis.invert_xaxis()
    axis.set(
        title="Wear becomes visible in the sensors about 95 cycles before failure",
        xlabel="Remaining useful life (cycles)",
        ylabel="Health index (PC1, σ)",
    )
    axis.legend(loc="upper left")
    figure.tight_layout()
    return figure


def plot_embeddings(embeddings: dict[str, np.ndarray], rul_cycles: np.ndarray) -> Figure:
    """Two-dimensional PCA and t-SNE views of windows coloured by capped RUL."""
    figure, axes = plt.subplots(1, len(embeddings), figsize=(6.5 * len(embeddings), 4.8))
    for axis, (name, points) in zip(np.atleast_1d(axes), embeddings.items(), strict=True):
        scatter = axis.scatter(points[:, 0], points[:, 1], c=rul_cycles, cmap="viridis", s=4, alpha=0.7)
        axis.set(title=f"{name} of latest sensor readings", xlabel=f"{name} component 1", ylabel=f"{name} component 2")
        figure.colorbar(scatter, ax=axis, label="Capped RUL (cycles)")
    figure.tight_layout()
    return figure


def plot_inherent_snr(snr_table: pd.DataFrame) -> Figure:
    """Native SNR of each sensor in dB, estimated from trend and residual power."""
    ordered = snr_table.sort_values("inherent_snr_db")
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.barh(
        [sensor_label(sensor) for sensor in ordered["sensor"]], ordered["inherent_snr_db"], color=SERIES_COLORS[0]
    )
    axis.set(title="The simulator's sensors are already noisy (native SNR 2 to 16 dB)", xlabel="Native SNR (dB)")
    figure.tight_layout()
    return figure
