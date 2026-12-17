"""Regression and alarm metrics for RUL predictions."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix

NASA_EARLY_DIVISOR_CYCLES = 13.0
NASA_LATE_DIVISOR_CYCLES = 10.0


def root_mean_squared_error_cycles(true_rul_cycles: np.ndarray, predicted_rul_cycles: np.ndarray) -> float:
    """Root mean squared error in cycles."""
    return float(np.sqrt(np.mean((predicted_rul_cycles - true_rul_cycles) ** 2)))


def nasa_score(true_rul_cycles: np.ndarray, predicted_rul_cycles: np.ndarray) -> float:
    """PHM08 asymmetric score (Saxena et al., 2008). Lower is better.

    With error $d = \\hat{y} - y$, each engine contributes $e^{-d/13} - 1$ when the prediction is
    early ($d < 0$) and $e^{d/10} - 1$ when late, so late predictions (missed failures) cost more.
    """
    errors_cycles = predicted_rul_cycles - true_rul_cycles
    penalties = np.where(
        errors_cycles < 0,
        np.exp(-errors_cycles / NASA_EARLY_DIVISOR_CYCLES) - 1.0,
        np.exp(errors_cycles / NASA_LATE_DIVISOR_CYCLES) - 1.0,
    )
    return float(np.sum(penalties))


def alarm_confusion(
    true_rul_cycles: np.ndarray, predicted_rul_cycles: np.ndarray, alarm_threshold_cycles: float
) -> dict[str, int]:
    """Confusion counts for the decision 'RUL is at or below the alarm threshold'.

    A false alarm is an alarm raised while the engine still has more life than the threshold;
    a miss is no alarm although the engine is inside the threshold.
    """
    true_alarm = true_rul_cycles <= alarm_threshold_cycles
    raised_alarm = predicted_rul_cycles <= alarm_threshold_cycles
    true_negatives, false_alarms, misses, true_positives = confusion_matrix(
        true_alarm, raised_alarm, labels=[False, True]
    ).ravel()
    return {
        "true_negatives": int(true_negatives),
        "false_alarms": int(false_alarms),
        "misses": int(misses),
        "true_positives": int(true_positives),
    }


def summarize_predictions(true_rul_cycles: np.ndarray, predicted_rul_cycles: np.ndarray) -> dict[str, float]:
    """Return RMSE, mean absolute error and the NASA score in one dictionary."""
    return {
        "rmse_cycles": root_mean_squared_error_cycles(true_rul_cycles, predicted_rul_cycles),
        "mae_cycles": float(np.mean(np.abs(predicted_rul_cycles - true_rul_cycles))),
        "nasa_score": nasa_score(true_rul_cycles, predicted_rul_cycles),
    }
