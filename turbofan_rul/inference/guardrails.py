"""Pre- and post-guardrails around the RUL model (input and output validation)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from turbofan_rul.robustness.health_monitor import SensorHealthMonitor


@dataclass
class GuardrailReport:
    """Outcome of the guardrail checks for one window."""

    accepted: bool
    reasons: list[str] = field(default_factory=list)
    distrusted_sensors: list[str] = field(default_factory=list)


def check_input_window(
    window: np.ndarray,
    sensor_columns: list[str],
    window_length_cycles: int,
    input_limit_std: float,
    monitor: SensorHealthMonitor,
) -> GuardrailReport:
    """Pre-guardrail: shape, finiteness, physical range and sensor health of a standardised window.

    A window is rejected outright if its shape is wrong, it contains NaN or infinite values, or any
    reading lies more than ``input_limit_std`` training standard deviations from the training mean.
    Sensors flagged by the health monitor are reported so the caller can mask them or abstain.
    """
    expected_shape = (window_length_cycles, len(sensor_columns))
    if window.shape != expected_shape:
        return GuardrailReport(False, [f"window shape {window.shape} != expected {expected_shape}"])
    if not np.isfinite(window).all():
        return GuardrailReport(False, ["window contains NaN or infinite values"])
    out_of_range = np.abs(window).max(axis=0) > input_limit_std
    if out_of_range.any():
        names = [sensor for sensor, bad in zip(sensor_columns, out_of_range, strict=True) if bad]
        return GuardrailReport(False, [f"readings outside ±{input_limit_std} std: {names}"], names)
    ratios = monitor.exceedance_ratios(window[None, :, :])[0]
    distrusted = [sensor for sensor, ratio in zip(sensor_columns, ratios, strict=True) if ratio > 1.0]
    reasons = [f"sensor health monitor distrusts {distrusted}"] if distrusted else []
    return GuardrailReport(True, reasons, distrusted)


def check_output(predicted_rul_cycles: float, rul_cap_cycles: float) -> tuple[float, list[str]]:
    """Post-guardrail: reject non-finite outputs and clip predictions to the physical range [0, cap]."""
    if not np.isfinite(predicted_rul_cycles):
        return float("nan"), ["model output is not finite"]
    clipped = float(np.clip(predicted_rul_cycles, 0.0, rul_cap_cycles))
    reasons = (
        [f"prediction {predicted_rul_cycles:.1f} clipped to {clipped:.1f}"] if clipped != predicted_rul_cycles else []
    )
    return clipped, reasons
