"""Maintenance-cost backtest: alarm thresholds tuned on validation engines, scored on unseen backtest engines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from turbofan_rul.data.windowing import WindowedData
from turbofan_rul.evaluation.maintenance import MaintenanceCosts, optimize_alarm_threshold, simulate_alarm_policy


def costs_from_config(config: dict[str, Any], failure_cost_units: float | None = None) -> MaintenanceCosts:
    """Build the cost model, optionally overriding the unscheduled-failure cost for sensitivity analysis."""
    maintenance = config["maintenance"]
    return MaintenanceCosts(
        planned_removal_cost_units=maintenance["planned_removal_cost_units"],
        unscheduled_failure_cost_units=failure_cost_units or maintenance["unscheduled_failure_cost_units"],
        wasted_life_cost_units_per_cycle=maintenance["wasted_life_cost_units_per_cycle"],
        minimum_lead_time_cycles=maintenance["minimum_lead_time_cycles"],
    )


def backtest_policy(
    policy_name: str,
    validation: WindowedData,
    backtest: WindowedData,
    validation_predictions: np.ndarray,
    backtest_predictions: np.ndarray,
    costs: MaintenanceCosts,
    search_range_cycles: tuple[float, float],
) -> dict[str, Any]:
    """Optimise the alarm threshold on validation engines, then replay the backtest engines with it."""
    threshold = optimize_alarm_threshold(
        validation.engine_ids,
        validation.end_cycles,
        validation.true_rul_cycles,
        validation_predictions,
        costs,
        search_range_cycles,
    )
    outcome = simulate_alarm_policy(
        backtest.engine_ids, backtest.end_cycles, backtest.true_rul_cycles, backtest_predictions, threshold, costs
    )
    return {
        "policy": policy_name,
        "alarm_threshold_cycles": threshold,
        "mean_cost_units": float(outcome["cost_units"].mean()),
        "unscheduled_failures": int(outcome["unscheduled_failure"].sum()),
        "mean_wasted_life_cycles": float(outcome.loc[~outcome["unscheduled_failure"], "wasted_life_cycles"].mean()),
        "engines": len(outcome),
    }


def cost_sensitivity(
    policy_predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    validation: WindowedData,
    backtest: WindowedData,
    config: dict[str, Any],
    failure_costs_units: list[float],
) -> pd.DataFrame:
    """Repeat the backtest for several failure-to-planned cost ratios."""
    search_range = tuple(config["maintenance"]["alarm_threshold_search_cycles"])
    rows = [
        backtest_policy(
            policy_name,
            validation,
            backtest,
            validation_predictions,
            backtest_predictions,
            costs_from_config(config, failure_cost),
            (float(search_range[0]), float(search_range[1])),
        )
        | {"failure_cost_units": failure_cost}
        for failure_cost in failure_costs_units
        for policy_name, (validation_predictions, backtest_predictions) in policy_predictions.items()
    ]
    return pd.DataFrame(rows)
