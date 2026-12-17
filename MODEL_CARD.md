# Model Card: Turbofan RUL MLP with Sensor-Health Guardrail

## Model details

* **Task:** supervised regression of remaining useful life (RUL), in flight cycles, for a turbofan engine.
* **Input:** the 40 most recent cycles of 14 z-scored sensors (FD001 sensors s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21).
* **Output:** RUL in cycles, clipped to [0, 125]. An alarm is raised when predicted RUL ≤ 30 cycles.
* **Architecture:** multilayer perceptron on the flattened window (560 → 128 → 128 → 1, ReLU, dropout 0.2), class `WindowMLP` in `turbofan_rul/models/networks.py`.
* **Deployed weights:** `mlp_sensor_dropout_seed2`, the MLP trained with sensor-dropout augmentation so it tolerates one masked sensor.
* **Format:** ONNX (`artifacts/turbofan_rul.onnx`, opset 17) plus a JSON contract (`artifacts/inference_contract.json`) holding the scaler, window length and guardrail thresholds. Training weights are stored as safetensors. No pickle files are used.
* **Guardrails:** the pre-guardrail rejects wrong shapes, non-finite values and readings beyond ±8 training standard deviations, and an analytical-redundancy health monitor masks the most suspect sensor. The post-guardrail clips output to [0, 125].
* **Author:** Shruti Patel, Practical AI Fall 2026 final project.

## Training and evaluation

* **Data:** NASA C-MAPSS FD001 (see `DATA_CARD.md`). The 100 training engines were split by engine into 70 train, 15 validation and 15 backtest engines (seed 7). NASA's 100 test engines were used only for final scoring.
* **Target:** piecewise-linear RUL capped at 125 cycles. A hinge fit places the onset of visible wear at about 95 cycles.
* **Training:** Adam, mean squared error, batch size 256, weight decay 1e-4, early stopping with 10 epochs patience on validation loss, and at most 100 epochs. Sensor-dropout augmentation hides one random sensor in half of the training windows.
* **Tuning:** one parameter at a time on validation engines with 3 seeds per setting. Learning rate was tuned first (best 0.01), then window length (40 cycles), then hidden size (128).
* **Selection:** the MLP had the lowest mean validation RMSE among MLP, 1D-CNN and LSTM. The dropout variant was deployed under a pre-set rule (within 1 cycle of the plain MLP on validation).
* **Repeats:** every model was trained with 5 seeds. Values below are mean ± standard deviation over seeds.

## Final metrics (official FD001 test engines, last window per engine)

| Model | RMSE (cycles) | NASA PHM08 score |
|---|---|---|
| MLP (selected architecture) | 14.33 ± 0.59 | 353 ± 33 |
| MLP + sensor dropout (deployed variant) | 14.21 ± 0.33 | 365 ± 26 |
| Random forest | 12.28 ± 0.05 | 273 ± 8 |
| LSTM | 13.86 ± 0.25 | 392 ± 55 |
| 1D-CNN | 17.59 ± 0.64 | 717 ± 152 |
| Ridge regression | 14.62 | 327 |
| Fleet-average rule (no ML) | 36.89 | 22,026 |

The pre-set goal of RMSE ≤ 15 cycles was met.

## Domain-specific metrics

* **Maintenance cost** (15 unseen backtest engines, unscheduled failure = 10 planned removals, alarm threshold tuned on validation): MLP 1.64 ± 0.50 planned removals per engine vs. 2.93 for the fixed-schedule rule (44 % lower). The MLP had 0.8 unscheduled failures (of 15) vs. 2, and wasted 17 cycles of life per removal vs. 84.
* **Robustness to a single faulty sensor** (worst case over 14 sensors, RMSE increase over clean data):

| Fault | Plain MLP | MLP + monitor (mask) |
|---|---|---|
| Noise at 0 dB | +1.0 | +0.3 |
| Drift 2σ with wear | +13.0 | +0.8 |
| Drift 2σ against wear | +14.6 | +0.3 |
| Stuck sensor | +3.1 | +0.6 |

* **Health monitor:** flags 99 % of windows with a 0 dB noisy sensor and 84 to 86 % with a drifting sensor, naming the right sensor in about 99 % of flagged windows. It flags 19 % of stuck-sensor windows and 3.7 % of clean test windows.
* **Conformance:** the largest ONNX vs. PyTorch difference was 0.00015 cycles, across real windows, interval analysis and optimisation towards failure (tolerance 0.001).

## Explainability

Captum Integrated Gradients and Feature Ablation were computed for all networks, and permutation and Gini importance for the random forest. The MLP's attributions do **not** predict which sensor faults damage it (Spearman ρ between Integrated Gradients importance and drift damage = -0.36, not significant), unlike the random forest's permutation importance (ρ = 0.93). Fault injection, not attribution, should be used to decide which sensors need protection.

## Known limitations

* Trained and tested on simulated data only (C-MAPSS FD001: one operating condition, one fault mode). Not validated on real engines.
* Not suitable for FD002 to FD004 or other engines without retraining and re-calibrating the health monitor.
* Accuracy degrades quickly when all sensors are very noisy (RMSE 22.6 cycles at 0 dB). Below about 10 dB the random forest and MLP should be compared again.
* Calibration drift that hides wear can cause missed failures if the guardrail is disabled.
* The monitor rarely detects stuck sensors.
* The random forest was more accurate on the test set. The MLP was selected on a 15-engine validation set that could not separate the two.
* Advisory use only: the model must not replace mandated inspections.
