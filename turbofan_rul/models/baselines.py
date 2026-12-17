"""Non-ML and classical ML baselines that every neural model must beat."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge


class FleetAverageLifeBaseline:
    """Time-based maintenance rule: assume every engine lives as long as the fleet average.

    This mirrors fixed-interval maintenance, which uses no sensor data at all.
    """

    def __init__(self, rul_cap_cycles: float) -> None:
        self.rul_cap_cycles = rul_cap_cycles
        self.mean_life_cycles = 0.0

    def fit(self, engine_life_cycles: np.ndarray) -> FleetAverageLifeBaseline:
        """Store the mean run-to-failure life of the training engines."""
        self.mean_life_cycles = float(np.mean(engine_life_cycles))
        return self

    def predict(self, current_cycles: np.ndarray) -> np.ndarray:
        """Predict RUL as mean life minus current age, clipped to [0, cap]."""
        return np.clip(self.mean_life_cycles - current_cycles, 0.0, self.rul_cap_cycles)


def summarize_windows(windows: np.ndarray) -> np.ndarray:
    """Engineer per-sensor summary features: last value, window mean and linear slope per cycle.

    The slope is the least-squares trend ``cov(t, x) / var(t)`` computed for all windows and
    sensors at once, so degradation rate is visible to models that cannot read sequences.
    """
    time_index = np.arange(windows.shape[1], dtype=np.float32)
    centred_time = time_index - time_index.mean()
    window_means = windows.mean(axis=1)
    slopes_per_cycle = np.einsum("t,nts->ns", centred_time, windows - window_means[:, None, :]) / np.sum(
        centred_time**2
    )
    return np.concatenate([windows[:, -1, :], window_means, slopes_per_cycle], axis=1)


def build_classical_models(seed: int) -> dict[str, Ridge | RandomForestRegressor]:
    """Return the classical regressors compared against the neural networks."""
    return {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed),
    }
