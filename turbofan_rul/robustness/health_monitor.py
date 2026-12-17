"""Sensor health monitor: a pre-guardrail that decides which sensors can be trusted.

Two classical fault-detection statistics are computed per window and per sensor:

* **Roughness**: $\\tfrac{1}{2}\\overline{(\\Delta x)^2}$, the mean-square first difference. Degradation
  changes a sensor slowly, so first differences are dominated by measurement noise; extra noise
  raises this statistic.
* **Analytical-redundancy residual**: each sensor is predicted from the others with a linear model
  fitted on healthy data (physically coupled quantities such as Nc and NRc move together). A
  drifting or stuck sensor breaks that agreement and its residual grows.

Each statistic is first divided by its per-sensor 99th percentile on clean training windows. Because
28 statistics are checked at once, a single global multiplier is then calibrated so that only
``target_false_flag_rate`` of clean windows have *any* sensor flagged (family-wise control).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge


@dataclass
class SensorHealthMonitor:
    """Fitted statistics and thresholds. Stored as plain arrays so it serialises to JSON."""

    redundancy_coefficients: np.ndarray  # (sensors, sensors); column j predicts sensor j
    redundancy_intercepts: np.ndarray  # (sensors,)
    roughness_thresholds: np.ndarray  # (sensors,)
    residual_thresholds: np.ndarray  # (sensors,)
    alarm_ratio: float  # global multiplier for family-wise control

    @classmethod
    def fit(
        cls, clean_windows: np.ndarray, per_sensor_percentile: float = 99.0, target_false_flag_rate: float = 0.01
    ) -> SensorHealthMonitor:
        """Fit redundancy models, per-sensor thresholds and the global alarm ratio on clean windows."""
        sensor_count = clean_windows.shape[2]
        rows = clean_windows[:, -1, :]
        coefficients = np.zeros((sensor_count, sensor_count))
        intercepts = np.zeros(sensor_count)
        for target_sensor in range(sensor_count):
            input_sensors = np.delete(np.arange(sensor_count), target_sensor)
            regression = Ridge(alpha=1.0).fit(rows[:, input_sensors], rows[:, target_sensor])
            coefficients[input_sensors, target_sensor] = regression.coef_
            intercepts[target_sensor] = regression.intercept_
        monitor = cls(coefficients, intercepts, np.ones(sensor_count), np.ones(sensor_count), 1.0)
        roughness, residual = monitor.statistics(clean_windows)
        monitor.roughness_thresholds = np.percentile(roughness, per_sensor_percentile, axis=0)
        monitor.residual_thresholds = np.percentile(residual, per_sensor_percentile, axis=0)
        worst_ratio_per_window = monitor.exceedance_ratios(clean_windows).max(axis=1)
        monitor.alarm_ratio = float(np.percentile(worst_ratio_per_window, 100.0 * (1.0 - target_false_flag_rate)))
        return monitor

    def statistics(self, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (roughness, redundancy residual) arrays of shape (windows, sensors)."""
        roughness = 0.5 * np.mean(np.diff(windows, axis=1) ** 2, axis=1)
        predicted = windows @ self.redundancy_coefficients + self.redundancy_intercepts
        residual = np.mean(np.abs(windows - predicted), axis=1)
        return roughness, residual

    def exceedance_ratios(self, windows: np.ndarray) -> np.ndarray:
        """Largest statistic-to-threshold ratio per window and sensor, divided by the global alarm ratio.

        Values above one are flagged.
        """
        roughness, residual = self.statistics(windows)
        ratios = np.maximum(roughness / self.roughness_thresholds, residual / self.residual_thresholds)
        return np.asarray(ratios / self.alarm_ratio)

    def flag_windows(self, windows: np.ndarray) -> np.ndarray:
        """Boolean array (windows,) that is True when any sensor in the window is distrusted."""
        return np.asarray((self.exceedance_ratios(windows) > 1.0).any(axis=1))

    def mask_most_suspect_sensor(self, windows: np.ndarray) -> np.ndarray:
        """Replace the most suspect sensor with its training mean (zero) in every flagged window."""
        ratios = self.exceedance_ratios(windows)
        flagged = (ratios > 1.0).any(axis=1)
        suspect_sensor = ratios.argmax(axis=1)
        masked = windows.copy()
        masked[np.flatnonzero(flagged), :, suspect_sensor[flagged]] = 0.0
        return masked

    def to_dict(self) -> dict[str, Any]:
        """Serialise to JSON-compatible lists for the inference package."""
        return {
            name: value.tolist() if isinstance(value, np.ndarray) else value for name, value in self.__dict__.items()
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> SensorHealthMonitor:
        """Rebuild a monitor from ``to_dict`` output."""
        return cls(
            redundancy_coefficients=np.asarray(values["redundancy_coefficients"]),
            redundancy_intercepts=np.asarray(values["redundancy_intercepts"]),
            roughness_thresholds=np.asarray(values["roughness_thresholds"]),
            residual_thresholds=np.asarray(values["residual_thresholds"]),
            alarm_ratio=float(values["alarm_ratio"]),
        )
