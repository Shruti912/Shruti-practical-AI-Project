"""Unit tests for the parts of the pipeline where a silent bug would corrupt every result."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from turbofan_rul.data.loading import add_test_rul, add_training_rul
from turbofan_rul.data.windowing import build_windows
from turbofan_rul.evaluation.metrics import alarm_confusion, nasa_score
from turbofan_rul.inference.guardrails import check_output
from turbofan_rul.robustness.sensor_faults import add_gaussian_noise, add_stuck_sensor, measured_snr_db


def _toy_table(cycles_per_engine: tuple[int, ...] = (12, 5)) -> pd.DataFrame:
    """Two small engines with two sensors and labelled RUL."""
    frames = [
        pd.DataFrame(
            {
                "engine_id": engine_id,
                "cycle": np.arange(1, cycle_count + 1),
                "s2": np.linspace(0, 1, cycle_count),
                "s3": np.linspace(1, 0, cycle_count),
            }
        )
        for engine_id, cycle_count in enumerate(cycles_per_engine, start=1)
    ]
    table = add_training_rul(pd.concat(frames, ignore_index=True))
    return table.assign(rul_target_cycles=table["rul_cycles"].astype(np.float32), is_ambiguous=False)


def test_training_rul_reaches_zero_at_failure() -> None:
    table = _toy_table()
    assert table.groupby("engine_id")["rul_cycles"].min().eq(0).all()


def test_test_rul_counts_back_from_official_final_value() -> None:
    table = add_test_rul(_toy_table().drop(columns="rul_cycles"), np.array([7, 3]))
    first_engine = table.loc[table["engine_id"] == 1, "rul_cycles"].to_numpy()
    assert first_engine[-1] == 7
    assert first_engine[0] == 7 + 11


def test_windows_cover_each_cycle_and_pad_short_engines() -> None:
    windowed = build_windows(_toy_table(), ["s2", "s3"], window_length_cycles=8)
    assert windowed.windows.shape == (12 - 8 + 1 + 1, 8, 2)
    assert windowed.is_last_window.sum() == 2
    short_engine_window = windowed.windows[windowed.engine_ids == 2][0]
    assert np.allclose(short_engine_window[:4], short_engine_window[0])


def test_injected_noise_matches_requested_snr() -> None:
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"engine_id": 1, "cycle": np.arange(20000), "s2": rng.normal(size=20000)})
    noisy = add_gaussian_noise(table, ["s2"], snr_db=10.0, rng=rng)
    assert measured_snr_db(table[["s2"]].to_numpy(), noisy[["s2"]].to_numpy()) == pytest.approx(10.0, abs=0.2)


def test_stuck_sensor_freezes_second_half() -> None:
    stuck = add_stuck_sensor(_toy_table((11,)), ["s2"], stuck_from_fraction=0.5)
    assert stuck["s2"].iloc[5:].nunique() == 1


def test_nasa_score_penalises_late_more_than_early() -> None:
    truth = np.array([50.0])
    assert nasa_score(truth, truth + 10) > nasa_score(truth, truth - 10) > 0


def test_alarm_confusion_counts() -> None:
    counts = alarm_confusion(np.array([10.0, 50.0, 20.0, 80.0]), np.array([15.0, 20.0, 60.0, 90.0]), 30.0)
    assert counts == {"true_negatives": 1, "false_alarms": 1, "misses": 1, "true_positives": 1}


def test_output_guardrail_clips_and_rejects() -> None:
    assert check_output(-4.0, 125.0)[0] == 0.0
    assert np.isnan(check_output(float("nan"), 125.0)[0])
