# Turbofan RUL Under Sensor Degradation

**Author:** Shruti Patel ([@Shruti912](https://github.com/Shruti912))
**Course:** Practical AI, Fall 2026, Final Project (Option 2: Individual Research)

## Purpose

Airlines want to replace jet-engine parts just before they fail: not too late (an in-service failure) and not too early (wasted engine life). Predictive maintenance does this by estimating an engine's **remaining useful life (RUL)**, the number of flight cycles it has left, from its sensor readings.

Most RUL models are built and tested on perfectly recorded sensor data. Real sensors become noisy, drift out of calibration or get stuck. This project asks what that does to RUL predictions and to the maintenance decisions built on them, and how to detect and contain the damage.

Using NASA's C-MAPSS FD001 turbofan simulation data, the project:

* trains and compares a no-ML fleet-average rule, ridge regression, a random forest, an MLP, a 1D-CNN and an LSTM, with one-parameter-at-a-time tuning and five seeds per model;
* injects controlled sensor faults (noise at a chosen SNR in dB, calibration drift, stuck sensors) one sensor at a time and across the fleet;
* explains the models with Captum (Integrated Gradients, Feature Ablation) and permutation importance, and tests whether the explanations predict which sensor faults hurt;
* adds a sensor-health monitor (an analytical-redundancy guardrail) and other defenses;
* scores every approach with a maintenance-cost backtest and exports the production model to ONNX with a conformance test.

The full write-up is the report notebook, [`notebooks/turbofan_rul_report.ipynb`](notebooks/turbofan_rul_report.ipynb). Headline results:

| Result | Value |
|---|---|
| Test RMSE, selected MLP (5 seeds) | 14.3 ± 0.6 cycles (goal ≤ 15) |
| Test RMSE, random forest / no-ML rule | 12.3 / 36.9 cycles |
| Maintenance cost vs. fixed-schedule rule | 44 % lower |
| Worst single-sensor drift damage, MLP | +14.6 cycles (99 % of alarm-zone engines missed) |
| Same, with health monitor and masking | +0.8 cycles |
| Does attribution predict drift damage? | Random forest ρ = 0.93; MLP (Integrated Gradients) ρ = -0.36 |

## Usage Instructions

### Clone

```bash
git clone https://github.com/Shruti912/Shruti-practical-AI-Project.git
cd Shruti-practical-AI-Project
```

### Install

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.13. Install all runtime and development dependencies into a local `.venv`:

```bash
uv sync
```

The NASA FD001 files are already included in `data/raw/`, so nothing needs to be downloaded.

### Read the results

All results, trained weights and the exported ONNX model are committed, so the report notebook opens with its outputs. To re-run it (it takes about a minute and does not retrain anything), open `notebooks/turbofan_rul_report.ipynb` in VS Code or Jupyter, select the `.venv` kernel and choose **Run All**.

### Reproduce every experiment

Run the five stages in order from the repository root. Each stage saves CSV/JSON results to `results/` and models to `artifacts/`. On a laptop CPU the whole pipeline takes about two hours.

```bash
uv run python scripts/run_tuning.py                  # 1. one-at-a-time tuning on validation engines
uv run python scripts/run_training.py                # 2. final training of all models over 5 seeds
uv run python scripts/run_robustness.py              # 3. noise, drift and stuck-sensor experiments
uv run python scripts/run_explainability.py          # 4. Captum and permutation explanations
uv run python scripts/run_maintenance_and_export.py  # 5. cost backtest, drift test, ONNX export, conformance
```

All settings (seeds, splits, SNR levels, cost assumptions) live in `configs/experiment.yaml`.

### Use the deployed model

The inference code is separate from training and needs only ONNX Runtime and the JSON contract:

```python
from pathlib import Path

from turbofan_rul.config import resolve_path
from turbofan_rul.data.loading import read_cmapss_table
from turbofan_rul.inference.predictor import OnnxRulPredictor

predictor = OnnxRulPredictor(Path("artifacts/turbofan_rul.onnx"), Path("artifacts/inference_contract.json"))
fleet = read_cmapss_table(resolve_path("data/raw/test_FD001.txt"))
summary = predictor.predict_fleet(fleet)  # RUL, alarm flag and guardrail notes per engine
print(summary.head())
```

### Check code quality

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy turbofan_rul scripts tests
uv run pytest
```

### Repository layout

```text
configs/         experiment settings (YAML) and the tuned / selected model choices
data/raw/        NASA C-MAPSS FD001 files (unchanged)
turbofan_rul/    the Python package
  data/            loading, cleaning, splitting, windowing, sensor-quality analysis
  models/          baselines (rule, ridge, random forest) and PyTorch networks
  training/        training loop and ONNX export
  evaluation/      metrics, maintenance-cost backtest, conformance test
  experiments/     tuning, final training, robustness, explainability and cost studies
  robustness/      sensor faults, defenses, health monitor, fleet drift test
  explain/         Captum and permutation attributions
  inference/       ONNX predictor with pre- and post-guardrails
  visualization/   report figures
scripts/         the five pipeline stages
results/         saved result tables (CSV/JSON)
artifacts/       trained weights (safetensors), ONNX model, inference contract
notebooks/       the report notebook
tests/           unit tests
```

## Known Issues

* The data are simulated (C-MAPSS). Results have not been validated on real engines or real sensor faults.
* Only subset FD001 (one operating condition, one fault mode) is studied. Operating-condition changes in FD002 to FD004 could trigger the health monitor's drift checks.
* Several of the MLP's tuned hyperparameters lie at the edge of the search grid.
* The health monitor detects only about 19 % of windows with a stuck sensor.
* On clean test data the monitor flags 3.7 % of windows, above the 1 % it was calibrated for on training data.
* Masking with the monitor slightly increased maintenance cost under mild single-sensor noise in the 15-engine backtest.
* Validation uses only 15 engines, which could not separate the MLP from the random forest.

## Feature Roadmap

1. Repeat the study on FD002 to FD004 with operating-condition normalisation.
2. Widen the hyperparameter grid and add a gradient-boosted tree baseline.
3. Run the maintenance backtest under calibration drift, not only noise.
4. Replace the linear redundancy model with a physics-informed one to catch stuck sensors.
5. Add prediction intervals (for example conformal prediction) to the alarm rule.
6. Validate on real fleet data with confirmed sensor faults.

## Contributing

Contributions are welcome. Please:

1. Open an issue describing the bug or feature.
2. Create a branch, keep functions typed and documented, and put configuration in `configs/experiment.yaml`, never in code.
3. Run `uv run ruff check .`, `uv run ruff format .`, `uv run mypy turbofan_rul scripts tests` and `uv run pytest` before opening a pull request.
4. Write commit messages that complete the sentence "When applied, this commit will...".

## License

The code is distributed under the MIT License. See [`LICENSE`](LICENSE). The NASA C-MAPSS data in `data/raw/` is a U.S. Government work published by NASA's Prognostics Center of Excellence. See [`DATA_CARD.md`](DATA_CARD.md) for its source, citation and terms.

## Contact

Shruti Patel, GitHub [@Shruti912](https://github.com/Shruti912), email: sp2865@scarletmail.rutgers.edu
