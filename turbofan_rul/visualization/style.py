"""Shared figure style. Every report figure has a title, labelled axes with units, a legend when needed
and uncertainty (standard deviation across seeds or noise repeats) wherever results are repeated."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_COLOR = "#333333"
MUTED_COLOR = "#8c8c8c"


def apply_report_style() -> None:
    """Set one consistent, readable style for every figure in the report."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "text.color": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "axes.prop_cycle": plt.cycler(color=SERIES_COLORS),
        }
    )


def line_with_band(
    axis: Axes, x_values: np.ndarray, means: np.ndarray, stds: np.ndarray, label: str, color: str, marker: str = "o"
) -> None:
    """Draw a mean line with a shaded ±1 standard deviation band."""
    axis.plot(x_values, means, marker=marker, markersize=5, linewidth=2, color=color, label=label)
    axis.fill_between(x_values, means - stds, means + stds, color=color, alpha=0.18, linewidth=0)
