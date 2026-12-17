"""Per-sensor explanations: Captum Integrated Gradients and Feature Ablation, and permutation importance."""

from __future__ import annotations

import numpy as np
import torch
from captum.attr import FeatureAblation, IntegratedGradients
from sklearn.base import RegressorMixin
from sklearn.inspection import permutation_importance
from torch import nn

SUMMARY_FEATURES_PER_SENSOR = 3  # last value, mean, slope (see ``summarize_windows``)


def integrated_gradients_by_sensor(
    model: nn.Module, windows: np.ndarray, integration_steps: int = 32, batch_size: int = 256
) -> np.ndarray:
    """Signed Integrated Gradients summed over time, shape (windows, sensors), in cycles of RUL.

    The baseline is the all-zeros window, i.e. every sensor at its training mean (a healthy,
    average engine). By the completeness property the attributions of a window add up to the
    difference between its prediction and the baseline prediction, so a negative value means the
    sensor pulled the predicted remaining life *down* (towards an alarm).
    """
    model.eval()
    explainer = IntegratedGradients(model)
    window_tensor = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
    batches = [
        explainer.attribute(batch, baselines=torch.zeros_like(batch), n_steps=integration_steps)
        for batch in torch.split(window_tensor, batch_size)
    ]
    return torch.cat(batches).sum(dim=1).detach().numpy()


def feature_ablation_by_sensor(model: nn.Module, windows: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Change in predicted RUL when each whole sensor channel is replaced by its mean, shape (windows, sensors).

    Feature Ablation is a perturbation method that needs no gradients, so it gives an independent
    check on Integrated Gradients.
    """
    model.eval()
    sensor_count = windows.shape[2]
    sensor_mask = torch.arange(sensor_count).repeat(windows.shape[1], 1).unsqueeze(0)
    explainer = FeatureAblation(model)
    window_tensor = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
    with torch.no_grad():
        batches = [
            explainer.attribute(batch, baselines=0.0, feature_mask=sensor_mask)[:, 0, :]
            for batch in torch.split(window_tensor, batch_size)
        ]
    return torch.cat(batches).numpy()


def mean_absolute_by_sensor(attributions: np.ndarray) -> np.ndarray:
    """Global importance: mean absolute attribution per sensor across windows."""
    return np.asarray(np.mean(np.abs(attributions), axis=0))


def permutation_importance_by_sensor(
    model: RegressorMixin,
    summary_features: np.ndarray,
    targets: np.ndarray,
    sensor_count: int,
    seed: int,
    repeats: int = 5,
) -> np.ndarray:
    """Permutation importance (increase in squared error) summed over each sensor's summary features."""
    result = permutation_importance(
        model,
        summary_features,
        targets,
        scoring="neg_mean_squared_error",
        n_repeats=repeats,
        random_state=seed,
        n_jobs=1,
    )
    feature_importance = np.asarray(result.importances_mean)
    return np.asarray(feature_importance.reshape(SUMMARY_FEATURES_PER_SENSOR, sensor_count).sum(axis=0))


def gini_importance_by_sensor(feature_importances: np.ndarray, sensor_count: int) -> np.ndarray:
    """Random-forest impurity (Gini/variance) importance summed per sensor, for comparison only."""
    return np.asarray(feature_importances.reshape(SUMMARY_FEATURES_PER_SENSOR, sensor_count).sum(axis=0))
