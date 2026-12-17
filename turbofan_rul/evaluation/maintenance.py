"""Maintenance-cost backtest: what an airline would actually pay for a given alarm policy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize


@dataclass(frozen=True)
class MaintenanceCosts:
    """Relative cost assumptions, in units of one planned engine removal."""

    planned_removal_cost_units: float
    unscheduled_failure_cost_units: float
    wasted_life_cost_units_per_cycle: float
    minimum_lead_time_cycles: float


def simulate_alarm_policy(
    engine_ids: np.ndarray,
    end_cycles: np.ndarray,
    true_rul_cycles: np.ndarray,
    predicted_rul_cycles: np.ndarray,
    alarm_threshold_cycles: float,
    costs: MaintenanceCosts,
) -> pd.DataFrame:
    """Replay each run-to-failure engine cycle by cycle and remove it at the first alarm.

    An engine whose first alarm comes with less than ``minimum_lead_time_cycles`` of true life left
    (or never comes) is counted as an unscheduled failure. Otherwise it is a planned removal that
    also wastes the remaining useful life it still had.

    Returns:
        One row per engine with the removal outcome, wasted cycles and cost.
    """
    history = pd.DataFrame(
        {
            "engine_id": engine_ids,
            "cycle": end_cycles,
            "true_rul": true_rul_cycles,
            "alarm": predicted_rul_cycles <= alarm_threshold_cycles,
        }
    ).sort_values(["engine_id", "cycle"])
    first_alarm = history.loc[history["alarm"]].groupby("engine_id")["true_rul"].first()
    outcome = pd.DataFrame(index=pd.Index(np.unique(engine_ids), name="engine_id"))
    outcome["rul_at_alarm_cycles"] = first_alarm.reindex(outcome.index)
    outcome["unscheduled_failure"] = ~(outcome["rul_at_alarm_cycles"] >= costs.minimum_lead_time_cycles)
    outcome["wasted_life_cycles"] = outcome["rul_at_alarm_cycles"].where(~outcome["unscheduled_failure"], 0.0)
    outcome["cost_units"] = np.where(
        outcome["unscheduled_failure"],
        costs.unscheduled_failure_cost_units,
        costs.planned_removal_cost_units + costs.wasted_life_cost_units_per_cycle * outcome["wasted_life_cycles"],
    )
    return outcome


def mean_cost_units(
    alarm_threshold_cycles: float,
    engine_ids: np.ndarray,
    end_cycles: np.ndarray,
    true_rul_cycles: np.ndarray,
    predicted_rul_cycles: np.ndarray,
    costs: MaintenanceCosts,
) -> float:
    """Average maintenance cost per engine for one alarm threshold."""
    outcome = simulate_alarm_policy(
        engine_ids,
        end_cycles,
        true_rul_cycles,
        predicted_rul_cycles,
        float(np.atleast_1d(alarm_threshold_cycles)[0]),
        costs,
    )
    return float(outcome["cost_units"].mean())


def optimize_alarm_threshold(
    engine_ids: np.ndarray,
    end_cycles: np.ndarray,
    true_rul_cycles: np.ndarray,
    predicted_rul_cycles: np.ndarray,
    costs: MaintenanceCosts,
    search_range_cycles: tuple[float, float],
) -> float:
    """Find the alarm threshold minimising mean cost with ``scipy.optimize.brute``.

    Cost is a step function of the threshold (engines switch outcome at discrete cycles), so a
    gradient-based optimiser would stall. A one-cycle grid search is exact for integer cycles.
    """
    grid_step_cycles = 1.0
    best_threshold = optimize.brute(
        mean_cost_units,
        ranges=(slice(search_range_cycles[0], search_range_cycles[1] + grid_step_cycles, grid_step_cycles),),
        args=(engine_ids, end_cycles, true_rul_cycles, predicted_rul_cycles, costs),
        finish=None,
    )
    return float(np.atleast_1d(best_threshold)[0])
