"""Stage 2: train baselines and tuned networks over five seeds, pick the architecture on validation,
and train its defended variants. Export happens in ``scripts/run_maintenance_and_export.py``.

Usage (from the repository root, after ``scripts/run_tuning.py``):
    uv run python scripts/run_training.py
"""

from __future__ import annotations

import pandas as pd
import yaml

from turbofan_rul.config import RESULTS_DIRECTORY, ensure_output_directories, load_config, resolve_path
from turbofan_rul.data.pipeline import prepare_data
from turbofan_rul.experiments.final_training import (
    run_baselines,
    run_networks,
    run_robust_variants,
    select_architecture,
)


def main() -> None:
    """Run all final training and save the comparison table, learning curves and selected model."""
    config = load_config()
    ensure_output_directories()
    tuned = yaml.safe_load(resolve_path("configs/tuned_hyperparameters.yaml").read_text(encoding="utf-8"))

    network_rows, histories = run_networks(config, tuned)
    chosen_architecture = select_architecture(pd.DataFrame(network_rows), list(tuned))
    selected = tuned[chosen_architecture]
    print("selected architecture:", chosen_architecture, selected, flush=True)
    baseline_rows = run_baselines(config, prepare_data(config, selected["window_length_cycles"]))
    comparison = pd.DataFrame(baseline_rows + network_rows)

    variant_rows, variant_histories = run_robust_variants(config, chosen_architecture, selected)
    comparison = pd.concat([comparison, pd.DataFrame(variant_rows)], ignore_index=True)
    comparison.to_csv(RESULTS_DIRECTORY / "model_comparison.csv", index=False)
    pd.concat([histories, variant_histories]).to_csv(RESULTS_DIRECTORY / "training_histories.csv", index=False)

    validation_rmse = comparison.loc[
        (comparison["model"] == chosen_architecture) & (comparison["evaluation"] == "validation_all_windows")
    ]
    production_seed = int(validation_rmse.sort_values("rmse_cycles")["seed"].iloc[0])
    selection = {"architecture": chosen_architecture, "production_seed": production_seed, **selected}
    resolve_path("configs/selected_model.yaml").write_text(yaml.safe_dump(selection), encoding="utf-8")


if __name__ == "__main__":
    main()
