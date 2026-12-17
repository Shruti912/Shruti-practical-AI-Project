"""Export of the trained model and its preprocessing contract for the separate inference code."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from turbofan_rul.robustness.health_monitor import SensorHealthMonitor

ONNX_INPUT_NAME = "sensor_windows"
ONNX_OUTPUT_NAME = "rul_cycles"


def export_onnx(model: nn.Module, window_length_cycles: int, sensor_count: int, onnx_path: Path) -> None:
    """Serialise a trained model to ONNX with a dynamic batch dimension."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    example_windows = torch.zeros(1, window_length_cycles, sensor_count)
    torch.onnx.export(
        model,
        (example_windows,),
        str(onnx_path),
        input_names=[ONNX_INPUT_NAME],
        output_names=[ONNX_OUTPUT_NAME],
        dynamic_axes={ONNX_INPUT_NAME: {0: "batch"}, ONNX_OUTPUT_NAME: {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def save_inference_contract(
    contract_path: Path,
    sensor_columns: list[str],
    scaler: StandardScaler,
    window_length_cycles: int,
    rul_cap_cycles: float,
    alarm_threshold_cycles: float,
    monitor: SensorHealthMonitor,
    input_limit_std: float = 8.0,
) -> None:
    """Write everything inference needs (scaling, window size, guardrail limits) to JSON, never pickle."""
    contract: dict[str, Any] = {
        "sensor_columns": sensor_columns,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "window_length_cycles": window_length_cycles,
        "rul_cap_cycles": rul_cap_cycles,
        "alarm_threshold_cycles": alarm_threshold_cycles,
        "input_limit_std": input_limit_std,
        "health_monitor": monitor.to_dict(),
    }
    contract_path.parent.mkdir(parents=True, exist_ok=True)
    contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
