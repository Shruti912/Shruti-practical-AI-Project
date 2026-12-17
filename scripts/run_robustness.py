"""Stage 3: sensor-noise, drift and stuck-sensor experiments on the official test engines.

Usage (from the repository root, after ``scripts/run_training.py``):
    uv run python scripts/run_robustness.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yaml

from turbofan_rul.config import RESULTS_DIRECTORY, load_config, resolve_path
from turbofan_rul.data.pipeline import prepare_data
from turbofan_rul.data.preprocessing import apply_sensor_scaler
from turbofan_rul.experiments.robustness_study import single_sensor_vulnerability, snr_sweep
from turbofan_rul.experiments.systems import build_systems
from turbofan_rul.robustness.health_monitor import SensorHealthMonitor
from turbofan_rul.robustness.sensor_faults import add_calibration_drift, add_gaussian_noise, add_stuck_sensor


def main() -> None:
    """Run the SNR sweeps and the single-sensor fault study, saving tidy CSV results."""
    config = load_config()
    selection = yaml.safe_load(resolve_path("configs/selected_model.yaml").read_text(encoding="utf-8"))
    window_length = selection["window_length_cycles"]
    prepared = prepare_data(config, window_length)
    monitor = SensorHealthMonitor.fit(prepared.windows["train"].windows)
    clean_test = apply_sensor_scaler(prepared.test_table, prepared.scaler, prepared.sensor_columns)
    systems = build_systems(config, selection, prepared, monitor, config["training"]["seeds"])

    clean_flag_rate = float(monitor.flag_windows(prepared.windows["test"].windows).mean())
    (RESULTS_DIRECTORY / "monitor_clean_flag_rate.json").write_text(
        json.dumps({"test_clean_flag_rate": clean_flag_rate}), encoding="utf-8"
    )

    for scenario in ("all_sensors", "one_random_sensor"):
        sweep = snr_sweep(systems, clean_test, prepared.sensor_columns, config, window_length, monitor, scenario)
        sweep.to_csv(RESULTS_DIRECTORY / f"snr_sweep_{scenario}.csv", index=False)
        print("finished sweep", scenario, flush=True)

    architecture = selection["architecture"]
    focus_systems = [
        system for system in systems if system.name in (architecture, f"{architecture}_monitor_mask", "random_forest")
    ]
    single_sensor_snr = config["robustness"]["single_sensor_snr_db"]
    drift_magnitude = 2.0
    scaled_train = apply_sensor_scaler(prepared.train_table, prepared.scaler, prepared.sensor_columns)
    wear_direction = {
        sensor: float(np.sign(scaled_train[sensor].corr(-scaled_train["rul_cycles"])))
        for sensor in prepared.sensor_columns
    }
    corruptions = {
        "noise": lambda table, sensor, rng: add_gaussian_noise(table, [sensor], single_sensor_snr, rng),
        "drift_with_wear": lambda table, sensor, rng: add_calibration_drift(
            table, [sensor], drift_magnitude, wear_direction[sensor]
        ),
        "drift_against_wear": lambda table, sensor, rng: add_calibration_drift(
            table, [sensor], drift_magnitude, -wear_direction[sensor]
        ),
        "stuck": lambda table, sensor, rng: add_stuck_sensor(table, [sensor]),
    }
    vulnerability = single_sensor_vulnerability(
        focus_systems, clean_test, prepared.sensor_columns, config, window_length, monitor, corruptions
    )
    vulnerability.to_csv(RESULTS_DIRECTORY / "single_sensor_vulnerability.csv", index=False)
    print("finished vulnerability study", np.round(clean_flag_rate, 3), flush=True)
    pd.DataFrame(
        {"setting": ["single_sensor_snr_db", "drift_magnitude_std"], "value": [single_sensor_snr, drift_magnitude]}
    ).to_csv(RESULTS_DIRECTORY / "single_sensor_settings.csv", index=False)


if __name__ == "__main__":
    main()
