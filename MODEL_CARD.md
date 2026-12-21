# Model Card: Turbofan RUL MLP with Sensor-Health Guardrail

## Model details

* **Task:** supervised regression of remaining useful life (RUL), in flight cycles, for a turbofan engine.
* **Input:** the 40 most recent cycles of 14 z-scored FD001 sensors (s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21).
* **Output:** RUL in cycles, clipped to [0, 125]. An alarm is raised when predicted RUL ≤ 30 cycles.
* **Architecture:** multilayer perceptron on the flattened window (560 → 128 → 128 → 1, ReLU, dropout 0.2).
* **Deployed weights:** `mlp_sensor_dropout_seed2`, an MLP trained with sensor dropout so it tolerates one masked sensor.
* **Format:** ONNX (`artifacts/turbofan_rul.onnx`) plus a JSON contract holding the scaler, window length and guardrail thresholds. Training weights are stored as safetensors, and no pickle files are used.
* **Guardrails:** inputs with the wrong shape, missing values or readings beyond ±8 standard deviations are rejected, a health monitor masks the most suspect sensor, and outputs are clipped to [0, 125].
* **Author:** Shruti Patel, Practical AI Fall 2026 final project.

## Training and evaluation

* **Data:** NASA C-MAPSS FD001 (see `DATA_CARD.md`), split by engine into 70 train, 15 validation and 15 backtest engines. NASA's 100 test engines were used only for final scoring.
* **Training:** Adam, mean squared error, batch size 256, early stopping after 10 epochs without validation improvement (maximum 100 epochs).
* **Tuning:** one parameter at a time on validation engines with 3 seeds per setting, learning rate first (0.01), then window length (40 cycles), then hidden size (128).
* **Selection:** the MLP had the lowest validation RMSE among MLP, 1D-CNN and LSTM. The dropout variant was deployed under a rule set in advance (within 1 cycle of the plain MLP).
* **Repeats:** every model was trained with 5 seeds, and values below are mean ± standard deviation.

## Final metrics (FD001 test engines, last window per engine)

| Model | RMSE (cycles) | NASA PHM08 score |
|---|---|---|
| MLP (selected architecture) | 14.33 ± 0.59 | 353 ± 33 |
| MLP + sensor dropout (deployed) | 14.21 ± 0.33 | 365 ± 26 |
| Random forest | 12.28 ± 0.05 | 273 ± 8 |
| LSTM | 13.86 ± 0.25 | 392 ± 55 |
| 1D-CNN | 17.59 ± 0.64 | 717 ± 152 |
| Ridge regression | 14.62 | 327 |
| Fleet-average rule (no ML) | 36.89 | 22,026 |

The goal of RMSE ≤ 15 cycles, set before training, was met. As an alarm system on all 9,215 test windows, the deployed model caught 83 % of windows inside the 30-cycle zone and raised false alarms on 0.8 % of healthy windows.

## Domain-specific metrics

* **Maintenance cost** (15 unseen backtest engines, unscheduled failure = 10 planned removals): MLP 1.64 ± 0.50 planned removals per engine against 2.93 for the fixed-schedule rule (44 % lower), with 0.8 failures instead of 2 and 17 wasted cycles per removal instead of 84.
* **Robustness to one faulty sensor** (worst case over 14 sensors, RMSE increase in cycles):

| Fault | Plain MLP | MLP + monitor (mask) |
|---|---|---|
| Noise at 0 dB | +1.0 | +0.3 |
| Drift 2σ with wear | +13.0 | +0.8 |
| Drift 2σ against wear | +14.6 | +0.3 |
| Stuck sensor | +3.1 | +0.6 |

* **Health monitor:** flags 99 % of windows with a noisy sensor and 84 to 86 % with a drifting sensor, naming the right sensor about 99 % of the time. It flags 19 % of stuck-sensor windows and 3.7 % of clean windows.
* **Conformance:** the largest ONNX versus PyTorch difference was 0.00015 cycles (tolerance 0.001).

## Explainability

Captum Integrated Gradients and Feature Ablation were computed for all networks, and permutation and Gini importance for the random forest. The random forest's permutation importance predicts which sensor faults damage it (Spearman ρ = 0.93), but the MLP's Integrated Gradients importance does not (ρ = -0.36). Per-sensor fault injection should therefore decide which sensors need protection for this model.

## Known limitations

* Trained and tested on simulated data only (FD001: one operating condition, one fault mode), and not validated on real engines.
* Needs retraining and a recalibrated health monitor before use on FD002 to FD004 or other engines.
* Accuracy degrades quickly when all sensors are very noisy (RMSE 22.6 cycles at 0 dB).
* Calibration drift that hides wear can cause missed failures if the guardrail is disabled.
* The monitor rarely detects stuck sensors.
* The random forest was more accurate on the test set, and the 15-engine validation set could not separate it from the MLP.
* Advisory use only: the model must not replace mandated inspections.