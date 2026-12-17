"""Stage 5: maintenance-cost backtest, fleet drift test, ONNX export and conformance test.

Usage (from the repository root, after ``scripts/run_training.py``):
    uv run python scripts/run_maintenance_and_export.py
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from turbofan_rul.config import ARTIFACTS_DIRECTORY, RESULTS_DIRECTORY, load_config, resolve_path
from turbofan_rul.data.pipeline import PreparedData, prepare_data
from turbofan_rul.data.preprocessing import apply_sensor_scaler
from turbofan_rul.data.windowing import WindowedData, build_windows
from turbofan_rul.evaluation.conformance import interval_analysis, max_absolute_difference, search_towards_failure
from turbofan_rul.experiments.common import architecture_settings, load_weights
from turbofan_rul.experiments.final_training import WEIGHTS_DIRECTORY
from turbofan_rul.experiments.maintenance_study import cost_sensitivity
from turbofan_rul.experiments.robustness_study import add_noise_to_random_sensor_per_engine
from turbofan_rul.inference.predictor import OnnxRulPredictor
from turbofan_rul.models.baselines import FleetAverageLifeBaseline, build_classical_models, summarize_windows
from turbofan_rul.models.networks import build_model
from turbofan_rul.robustness.drift import early_life_readings, fleet_drift_test, minimum_detectable_bias
from turbofan_rul.robustness.health_monitor import SensorHealthMonitor
from turbofan_rul.training.export import export_onnx, save_inference_contract
from turbofan_rul.training.trainer import predict_with_torch

FAILURE_COSTS_UNITS = [2.0, 5.0, 10.0, 20.0, 50.0]
DROPOUT_VARIANT_TOLERANCE_CYCLES = 1.0
BACKTEST_NOISE_SNR_DB = 5.0
DRIFT_BIASES_STD = np.round(np.arange(0.1, 3.01, 0.1), 2)


def _noisy_split(prepared: PreparedData, engine_ids: list[int], window_length: int, seed: int) -> WindowedData:
    """Windows for some training-set engines after one random sensor per engine is made noisy."""
    scaled = apply_sensor_scaler(prepared.train_table, prepared.scaler, prepared.sensor_columns)
    engines = scaled.loc[scaled["engine_id"].isin(engine_ids)]
    noisy = add_noise_to_random_sensor_per_engine(
        engines, prepared.sensor_columns, BACKTEST_NOISE_SNR_DB, np.random.default_rng(seed)
    )
    return build_windows(noisy, prepared.sensor_columns, window_length)


def run_backtest(
    config: dict[str, Any], selection: dict[str, Any], prepared: PreparedData, monitor: SensorHealthMonitor
) -> pd.DataFrame:
    """Backtest every alarm policy over seeds and failure-cost ratios."""
    validation, backtest = prepared.windows["validation"], prepared.windows["backtest"]
    noisy_validation = _noisy_split(prepared, prepared.split.validation_engine_ids, validation.windows.shape[1], 11)
    noisy_backtest = _noisy_split(prepared, prepared.split.backtest_engine_ids, backtest.windows.shape[1], 12)
    life = prepared.train_table.loc[prepared.train_table["engine_id"].isin(prepared.split.train_engine_ids)]
    fleet_rule = FleetAverageLifeBaseline(config["data"]["rul_cap_cycles"]).fit(
        life.groupby("engine_id")["cycle"].max().to_numpy()
    )
    architecture = selection["architecture"]
    results = [
        cost_sensitivity(
            {
                "fleet_average_rule": (
                    fleet_rule.predict(validation.end_cycles),
                    fleet_rule.predict(backtest.end_cycles),
                )
            },
            validation,
            backtest,
            config,
            FAILURE_COSTS_UNITS,
        ).assign(seed=0)
    ]
    for seed in config["training"]["seeds"]:
        forest = build_classical_models(seed)["random_forest"].fit(
            summarize_windows(prepared.windows["train"].windows), prepared.windows["train"].targets_cycles
        )
        plain = _load(config, selection, len(prepared.sensor_columns), f"{architecture}_seed{seed}")
        dropout = _load(config, selection, len(prepared.sensor_columns), f"{architecture}_sensor_dropout_seed{seed}")
        policies = {
            "random_forest": (
                forest.predict(summarize_windows(validation.windows)),
                forest.predict(summarize_windows(backtest.windows)),
            ),
            architecture: (predict_with_torch(plain, validation.windows), predict_with_torch(plain, backtest.windows)),
            f"{architecture}_noisy_sensor": (
                predict_with_torch(plain, validation.windows),
                predict_with_torch(plain, noisy_backtest.windows),
            ),
            f"{architecture}_noisy_sensor_monitor_mask": (
                predict_with_torch(dropout, monitor.mask_most_suspect_sensor(validation.windows)),
                predict_with_torch(dropout, monitor.mask_most_suspect_sensor(noisy_backtest.windows)),
            ),
            f"{architecture}_noisy_sensor_retuned_threshold": (
                predict_with_torch(plain, noisy_validation.windows),
                predict_with_torch(plain, noisy_backtest.windows),
            ),
        }
        results.append(cost_sensitivity(policies, validation, backtest, config, FAILURE_COSTS_UNITS).assign(seed=seed))
    return pd.concat(results, ignore_index=True)


def _load(config: dict[str, Any], selection: dict[str, Any], sensor_count: int, weights_name: str) -> torch.nn.Module:
    """Load one saved network with the selected hyperparameters."""
    return load_weights(
        build_model(
            selection["architecture"],
            selection["window_length_cycles"],
            sensor_count,
            architecture_settings(config, selection["architecture"], selection["hidden_size"]),
        ),
        WEIGHTS_DIRECTORY / f"{weights_name}.safetensors",
    )


def run_drift_test(prepared: PreparedData) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean fleet drift check on unseen backtest engines, then the smallest detectable bias per sensor."""
    scaled = apply_sensor_scaler(prepared.train_table, prepared.scaler, prepared.sensor_columns)
    reference = early_life_readings(
        scaled.loc[scaled["engine_id"].isin(prepared.split.train_engine_ids)], prepared.sensor_columns
    )
    incoming = early_life_readings(
        scaled.loc[scaled["engine_id"].isin(prepared.split.backtest_engine_ids)], prepared.sensor_columns
    )
    clean_result = fleet_drift_test(reference, incoming, prepared.sensor_columns)
    detectable = pd.DataFrame(
        {
            "sensor": prepared.sensor_columns,
            "minimum_detectable_bias_std": [
                minimum_detectable_bias(reference, incoming, sensor, prepared.sensor_columns, DRIFT_BIASES_STD)
                for sensor in prepared.sensor_columns
            ],
        }
    )
    return clean_result, detectable


def choose_production_weights(selection: dict[str, Any]) -> str:
    """Pick the weights to deploy, using validation RMSE only.

    The sensor-dropout variant is preferred because inference masks distrusted sensors and this variant
    was trained to cope with a missing sensor. It is chosen when its mean validation RMSE is within
    ``DROPOUT_VARIANT_TOLERANCE_CYCLES`` of the plain model; its best validation seed is then deployed.
    """
    architecture = selection["architecture"]
    comparison = pd.read_csv(RESULTS_DIRECTORY / "model_comparison.csv")
    validation = comparison.loc[comparison["evaluation"] == "validation_all_windows"]
    dropout_name = f"{architecture}_sensor_dropout"
    mean_rmse = validation.groupby("model")["rmse_cycles"].mean()
    if mean_rmse[dropout_name] <= mean_rmse[architecture] + DROPOUT_VARIANT_TOLERANCE_CYCLES:
        best_seed = int(validation.loc[validation["model"] == dropout_name].sort_values("rmse_cycles")["seed"].iloc[0])
        return f"{dropout_name}_seed{best_seed}"
    return f"{architecture}_seed{selection['production_seed']}"


def run_export_and_conformance(
    config: dict[str, Any], selection: dict[str, Any], prepared: PreparedData, monitor: SensorHealthMonitor
) -> dict[str, Any]:
    """Export the production model to ONNX and test that ONNX Runtime reproduces PyTorch."""
    weights_name = choose_production_weights(selection)
    model = _load(config, selection, len(prepared.sensor_columns), weights_name)
    onnx_path = ARTIFACTS_DIRECTORY / "turbofan_rul.onnx"
    contract_path = ARTIFACTS_DIRECTORY / "inference_contract.json"
    export_onnx(model, selection["window_length_cycles"], len(prepared.sensor_columns), onnx_path)
    save_inference_contract(
        contract_path,
        prepared.sensor_columns,
        prepared.scaler,
        selection["window_length_cycles"],
        config["data"]["rul_cap_cycles"],
        config["robustness"]["alarm_threshold_cycles"],
        monitor,
    )
    predictor = OnnxRulPredictor(onnx_path, contract_path)

    def reference(windows: np.ndarray) -> np.ndarray:
        return predict_with_torch(model, windows)

    window_shape = (selection["window_length_cycles"], len(prepared.sensor_columns))
    interval_difference, worst_window = interval_analysis(
        reference, predictor.run_model, window_shape, limit_std=8.0, sample_count=5000, seed=0
    )
    return {
        "test_windows_max_abs_difference_cycles": max_absolute_difference(
            reference, predictor.run_model, prepared.windows["test"].windows
        ),
        "interval_analysis_max_abs_difference_cycles": interval_difference,
        "optimised_max_abs_difference_cycles": search_towards_failure(
            reference, predictor.run_model, worst_window, limit_std=8.0, iterations=3000, seed=0
        ),
        "tolerance_cycles": 1e-3,
        "production_weights": weights_name,
    }


def main() -> None:
    """Run the backtest, drift test, export and conformance test and save their results."""
    config = load_config()
    selection = yaml.safe_load(resolve_path("configs/selected_model.yaml").read_text(encoding="utf-8"))
    prepared = prepare_data(config, selection["window_length_cycles"])
    monitor = SensorHealthMonitor.fit(prepared.windows["train"].windows)

    run_backtest(config, selection, prepared, monitor).to_csv(
        RESULTS_DIRECTORY / "maintenance_backtest.csv", index=False
    )
    clean_drift, detectable_bias = run_drift_test(prepared)
    clean_drift.to_csv(RESULTS_DIRECTORY / "fleet_drift_clean.csv", index=False)
    detectable_bias.to_csv(RESULTS_DIRECTORY / "fleet_drift_detectable_bias.csv", index=False)
    conformance = run_export_and_conformance(config, selection, prepared, monitor)
    (RESULTS_DIRECTORY / "conformance.json").write_text(json.dumps(conformance, indent=2), encoding="utf-8")
    print(conformance, flush=True)


if __name__ == "__main__":
    main()
