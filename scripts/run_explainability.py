"""Stage 4: explanations (Captum IG, Feature Ablation, permutation and Gini importance) and their link to
sensor vulnerability and false alarms.

Usage (from the repository root, after ``scripts/run_robustness.py``):
    uv run python scripts/run_explainability.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yaml

from turbofan_rul.config import RESULTS_DIRECTORY, load_config, resolve_path
from turbofan_rul.data.pipeline import prepare_data
from turbofan_rul.data.preprocessing import select_informative_sensors
from turbofan_rul.experiments.common import architecture_settings, load_weights
from turbofan_rul.experiments.explain_study import (
    alarm_attribution_profiles,
    attribution_versus_vulnerability,
    forest_importance_table,
    network_importance_table,
    ranking_agreement,
    sample_window_indices,
)
from turbofan_rul.experiments.final_training import WEIGHTS_DIRECTORY
from turbofan_rul.models.baselines import build_classical_models, summarize_windows
from turbofan_rul.models.networks import build_model

EXPLANATION_SAMPLE_WINDOWS = 1500
FALSE_ALARM_MARGIN_CYCLES = 20.0


def main() -> None:
    """Compute global importances, ranking agreement, alarm profiles and attribution-vulnerability correlation."""
    config = load_config()
    selection = yaml.safe_load(resolve_path("configs/selected_model.yaml").read_text(encoding="utf-8"))
    tuned = yaml.safe_load(resolve_path("configs/tuned_hyperparameters.yaml").read_text(encoding="utf-8"))
    architecture, production_seed = selection["architecture"], selection["production_seed"]
    sensor_columns = select_informative_sensors(config["data"]["dropped_sensors"])

    importance_parts, production_models = [], {}
    for candidate, settings in tuned.items():
        test_windows = prepare_data(config, settings["window_length_cycles"]).windows["test"]
        explained = test_windows.subset(sample_window_indices(test_windows, EXPLANATION_SAMPLE_WINDOWS, seed=0))
        models = {
            f"{candidate}_seed{seed}": load_weights(
                build_model(
                    candidate,
                    settings["window_length_cycles"],
                    test_windows.windows.shape[2],
                    architecture_settings(config, candidate, settings["hidden_size"]),
                ),
                WEIGHTS_DIRECTORY / f"{candidate}_seed{seed}.safetensors",
            )
            for seed in config["training"]["seeds"]
        }
        importance_parts.append(network_importance_table(models, explained, sensor_columns))
        if candidate == architecture:
            production_models = models

    prepared = prepare_data(config, selection["window_length_cycles"])
    test_windows = prepared.windows["test"]
    explained = test_windows.subset(sample_window_indices(test_windows, EXPLANATION_SAMPLE_WINDOWS, seed=0))
    forest = build_classical_models(seed=0)["random_forest"].fit(
        summarize_windows(prepared.windows["train"].windows), prepared.windows["train"].targets_cycles
    )
    importance_parts.append(forest_importance_table(forest, explained, prepared.sensor_columns, seed=0))
    importance = pd.concat(importance_parts, ignore_index=True)
    importance.to_csv(RESULTS_DIRECTORY / "sensor_importance.csv", index=False)
    ranking_agreement(importance).to_csv(RESULTS_DIRECTORY / "importance_rank_agreement.csv")

    profiles = alarm_attribution_profiles(
        production_models[f"{architecture}_seed{production_seed}"],
        test_windows,
        prepared.sensor_columns,
        config["robustness"]["alarm_threshold_cycles"],
        FALSE_ALARM_MARGIN_CYCLES,
    )
    profiles.to_csv(RESULTS_DIRECTORY / "alarm_attribution_profiles.csv", index=False)

    vulnerability_rows = pd.read_csv(RESULTS_DIRECTORY / "single_sensor_vulnerability.csv")
    sweep = pd.read_csv(RESULTS_DIRECTORY / "snr_sweep_all_sensors.csv")
    is_production = (sweep["system"] == architecture) & (sweep["seed"] == production_seed)
    clean_rmse_cycles = sweep.loc[is_production & np.isinf(sweep["snr_db"]), "rmse_cycles"].iloc[0]
    is_production_noise = (
        (vulnerability_rows["fault"] == "noise")
        & (vulnerability_rows["system"] == architecture)
        & (vulnerability_rows["seed"] == production_seed)
    )
    noise_damage = (
        vulnerability_rows.loc[is_production_noise]
        .groupby("sensor")["rmse_cycles"]
        .mean()
        .sub(clean_rmse_cycles)
        .rename("rmse_increase_cycles")
        .reset_index()
    )
    joined, spearman, p_value = attribution_versus_vulnerability(
        importance, noise_damage, f"{architecture}_seed{production_seed}"
    )
    joined.to_csv(RESULTS_DIRECTORY / "attribution_vs_vulnerability.csv", index=False)
    (RESULTS_DIRECTORY / "attribution_vs_vulnerability.json").write_text(
        json.dumps({"spearman": spearman, "p_value": p_value}), encoding="utf-8"
    )
    print("spearman", round(spearman, 3), "p", round(p_value, 4), flush=True)


if __name__ == "__main__":
    main()
