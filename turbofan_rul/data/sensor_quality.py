"""Know-your-sensor analysis: inherent SNR, noise whiteness and the health-index knee point."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize
from sklearn.decomposition import PCA


def split_trend_and_noise(
    table: pd.DataFrame, sensor_columns: list[str], smoothing_window_cycles: int = 15
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate each engine's sensors into a slow trend (centred rolling mean) and a fast residual.

    This is an offline analysis, so a centred (non-causal) smoother is acceptable here.
    """
    trend = table.groupby("engine_id")[sensor_columns].transform(
        lambda column: column.rolling(smoothing_window_cycles, center=True, min_periods=1).mean()
    )
    return trend, table[sensor_columns] - trend


def inherent_snr_db(table: pd.DataFrame, sensor_columns: list[str]) -> pd.DataFrame:
    """Estimate each sensor's native SNR in dB from standardised data.

    The signal is the fleet-centred slow trend (engine-to-engine variation plus degradation) and the
    noise is the fast residual: $\\mathrm{SNR}_{\\mathrm{dB}} = 10\\log_{10}(\\overline{s^2}/\\overline{n^2})$.
    The lag-one autocorrelation of the residual checks whether the noise is white.
    """
    trend, residual = split_trend_and_noise(table, sensor_columns)
    centred_trend = trend - trend.mean()
    lag_one = residual.groupby(table["engine_id"]).shift(1)
    return pd.DataFrame(
        {
            "sensor": sensor_columns,
            "inherent_snr_db": 10 * np.log10(((centred_trend**2).mean() / (residual**2).mean()).to_numpy()),
            "residual_lag1_autocorrelation": [residual[sensor].corr(lag_one[sensor]) for sensor in sensor_columns],
        }
    )


def residual_correlation(table: pd.DataFrame, sensor_columns: list[str]) -> pd.DataFrame:
    """Correlation between sensors' noise residuals; off-diagonal structure reveals shared noise sources."""
    _, residual = split_trend_and_noise(table, sensor_columns)
    return residual.corr()


def health_index(table: pd.DataFrame, sensor_columns: list[str]) -> np.ndarray:
    """First principal component of the standardised sensors, oriented to rise with wear."""
    component = PCA(n_components=1).fit_transform(table[sensor_columns].to_numpy())[:, 0]
    direction = np.sign(np.corrcoef(component, -table["rul_cycles"].to_numpy())[0, 1])
    return np.asarray(component * direction)


def _hinge(rul_cycles: np.ndarray, plateau: float, slope: float, knee_cycles: float) -> np.ndarray:
    """Flat until ``knee_cycles`` of life remain, then rising linearly towards failure."""
    return np.asarray(plateau + slope * np.clip(knee_cycles - rul_cycles, 0.0, None))


def fit_degradation_knee(rul_cycles: np.ndarray, health_values: np.ndarray) -> dict[str, float]:
    """Fit a hinge model to the health index with ``scipy.optimize.curve_fit`` to locate the knee.

    The knee is the RUL at which sensors start to show wear. Its location justifies the RUL cap: before
    the knee the label cannot be inferred from sensors (an ambiguous region).
    """
    parameters, covariance = optimize.curve_fit(
        _hinge, rul_cycles, health_values, p0=[0.0, 0.03, 120.0], bounds=([-10.0, 0.0, 20.0], [10.0, 1.0, 300.0])
    )
    return {
        "plateau": float(parameters[0]),
        "slope_per_cycle": float(parameters[1]),
        "knee_cycles": float(parameters[2]),
        "knee_std_cycles": float(np.sqrt(covariance[2, 2])),
    }


def hinge_curve(rul_cycles: np.ndarray, fitted: dict[str, float]) -> np.ndarray:
    """Evaluate the fitted hinge model (for plotting)."""
    return _hinge(rul_cycles, fitted["plateau"], fitted["slope_per_cycle"], fitted["knee_cycles"])


def strongest_noise_correlations(table: pd.DataFrame, sensor_columns: list[str], pair_count: int = 3) -> pd.DataFrame:
    """The sensor pairs whose noise residuals are most correlated (shared noise sources show up here)."""
    correlation = residual_correlation(table, sensor_columns).to_numpy()
    first_index, second_index = np.triu_indices(len(sensor_columns), k=1)
    pairs = pd.DataFrame(
        {
            "sensor_a": np.asarray(sensor_columns)[first_index],
            "sensor_b": np.asarray(sensor_columns)[second_index],
            "residual_correlation": correlation[first_index, second_index],
        }
    )
    return pairs.reindex(pairs["residual_correlation"].abs().sort_values(ascending=False).index).head(pair_count)
