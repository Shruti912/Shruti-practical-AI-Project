"""Production-style inference: ONNX Runtime plus guardrails. Imports nothing from training code or PyTorch."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime
import pandas as pd

from turbofan_rul.inference.guardrails import GuardrailReport, check_input_window, check_output
from turbofan_rul.robustness.health_monitor import SensorHealthMonitor


@dataclass
class RulPrediction:
    """One engine's prediction together with everything the maintenance planner should know."""

    engine_id: int
    rul_cycles: float
    alarm: bool
    guardrail: GuardrailReport


class OnnxRulPredictor:
    """Loads the exported ONNX model and its JSON contract and predicts RUL for raw sensor histories."""

    def __init__(self, onnx_path: Path, contract_path: Path, mask_distrusted_sensors: bool = True) -> None:
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        self.sensor_columns: list[str] = contract["sensor_columns"]
        self.scaler_mean = np.asarray(contract["scaler_mean"], dtype=np.float32)
        self.scaler_scale = np.asarray(contract["scaler_scale"], dtype=np.float32)
        self.window_length_cycles = int(contract["window_length_cycles"])
        self.rul_cap_cycles = float(contract["rul_cap_cycles"])
        self.alarm_threshold_cycles = float(contract["alarm_threshold_cycles"])
        self.input_limit_std = float(contract["input_limit_std"])
        self.monitor = SensorHealthMonitor.from_dict(contract["health_monitor"])
        self.mask_distrusted_sensors = mask_distrusted_sensors
        self.session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def run_model(self, standardized_windows: np.ndarray) -> np.ndarray:
        """Raw ONNX forward pass on already standardised windows (used by the conformance test)."""
        outputs = self.session.run(None, {self.input_name: standardized_windows.astype(np.float32)})
        return np.asarray(outputs[0])

    def _latest_window(self, engine_history: pd.DataFrame) -> np.ndarray:
        """Standardise an engine's raw readings and take the most recent window, left-padding short histories."""
        raw_values = engine_history.sort_values("cycle")[self.sensor_columns].to_numpy(dtype=np.float32)
        standardized = (raw_values - self.scaler_mean) / self.scaler_scale
        pad_length = max(0, self.window_length_cycles - len(standardized))
        padded = np.concatenate([np.repeat(standardized[:1], pad_length, axis=0), standardized])
        return np.asarray(padded[-self.window_length_cycles :])

    def predict_engine(self, engine_id: int, engine_history: pd.DataFrame) -> RulPrediction:
        """Predict RUL for one engine from its raw sensor history, applying both guardrails."""
        window = self._latest_window(engine_history)
        report = check_input_window(
            window, self.sensor_columns, self.window_length_cycles, self.input_limit_std, self.monitor
        )
        if not report.accepted:
            return RulPrediction(engine_id, float("nan"), False, report)
        if report.distrusted_sensors and self.mask_distrusted_sensors:
            window = self.monitor.mask_most_suspect_sensor(window[None, :, :])[0]
        rul_cycles, output_reasons = check_output(float(self.run_model(window[None, :, :])[0]), self.rul_cap_cycles)
        report.reasons += output_reasons
        return RulPrediction(engine_id, rul_cycles, rul_cycles <= self.alarm_threshold_cycles, report)

    def predict_fleet(self, fleet_history: pd.DataFrame) -> pd.DataFrame:
        """Predict every engine in a raw CMAPSS-style table and return a planner-friendly summary table."""
        predictions = [
            self.predict_engine(int(engine_id), fleet_history.loc[fleet_history["engine_id"] == engine_id])
            for engine_id in fleet_history["engine_id"].unique()
        ]
        return pd.DataFrame(
            {
                "engine_id": [prediction.engine_id for prediction in predictions],
                "predicted_rul_cycles": [prediction.rul_cycles for prediction in predictions],
                "alarm": [prediction.alarm for prediction in predictions],
                "accepted": [prediction.guardrail.accepted for prediction in predictions],
                "distrusted_sensors": [
                    ", ".join(prediction.guardrail.distrusted_sensors) for prediction in predictions
                ],
                "guardrail_notes": ["; ".join(prediction.guardrail.reasons) for prediction in predictions],
            }
        )
