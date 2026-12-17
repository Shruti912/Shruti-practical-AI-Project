"""Conformance test: the exported ONNX model must reproduce the trained PyTorch model.

Three levels, following the class checklist:
1. every real test window,
2. interval analysis: random windows drawn across (and beyond) the training range, and
3. optimisation towards failure: ``scipy.optimize`` searches for the input that maximises the
   PyTorch/ONNX disagreement, starting from the worst random window.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import optimize

WindowModel = Callable[[np.ndarray], np.ndarray]


def max_absolute_difference(reference_model: WindowModel, exported_model: WindowModel, windows: np.ndarray) -> float:
    """Largest absolute prediction difference in cycles between the two models on ``windows``."""
    return float(np.max(np.abs(reference_model(windows) - exported_model(windows))))


def interval_analysis(
    reference_model: WindowModel,
    exported_model: WindowModel,
    window_shape: tuple[int, int],
    limit_std: float,
    sample_count: int,
    seed: int,
) -> tuple[float, np.ndarray]:
    """Sample windows uniformly inside ``±limit_std`` and return the worst difference and its window."""
    windows = (
        np.random.default_rng(seed)
        .uniform(-limit_std, limit_std, size=(sample_count, *window_shape))
        .astype(np.float32)
    )
    differences = np.abs(reference_model(windows) - exported_model(windows))
    return float(differences.max()), windows[int(differences.argmax())]


def search_towards_failure(
    reference_model: WindowModel,
    exported_model: WindowModel,
    start_window: np.ndarray,
    limit_std: float,
    iterations: int,
    seed: int,
) -> float:
    """Maximise disagreement with ``scipy.optimize.minimize`` (Powell) over a low-dimensional input space.

    The search varies a per-sensor offset and gain applied to the start window (2 x sensors values),
    which keeps the problem small enough for a derivative-free optimiser.
    """
    sensor_count = start_window.shape[1]

    def disagreement(parameters: np.ndarray) -> float:
        offsets, gains = parameters[:sensor_count], parameters[sensor_count:]
        window = np.clip(start_window * gains + offsets, -limit_std, limit_std).astype(np.float32)[None, :, :]
        return -float(np.abs(reference_model(window) - exported_model(window))[0])

    initial = np.concatenate([np.zeros(sensor_count), np.ones(sensor_count)])
    initial += np.random.default_rng(seed).normal(scale=0.1, size=initial.shape)
    result = optimize.minimize(disagreement, initial, method="Powell", options={"maxfev": iterations})
    return -float(result.fun)
