"""Loading NASA CMAPSS files and attaching remaining-useful-life labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OPERATING_SETTING_COLUMNS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLUMNS = [f"s{sensor_number}" for sensor_number in range(1, 22)]
RAW_COLUMNS = ["engine_id", "cycle", *OPERATING_SETTING_COLUMNS, *SENSOR_COLUMNS]

# Physical meaning of each sensor, from Saxena et al. (2008), Table 2.
SENSOR_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "s1": ("T2 fan inlet temperature", "°R"),
    "s2": ("T24 LPC outlet temperature", "°R"),
    "s3": ("T30 HPC outlet temperature", "°R"),
    "s4": ("T50 LPT outlet temperature", "°R"),
    "s5": ("P2 fan inlet pressure", "psia"),
    "s6": ("P15 bypass-duct pressure", "psia"),
    "s7": ("P30 HPC outlet pressure", "psia"),
    "s8": ("Nf physical fan speed", "rpm"),
    "s9": ("Nc physical core speed", "rpm"),
    "s10": ("EPR engine pressure ratio", "ratio"),
    "s11": ("Ps30 HPC outlet static pressure", "psia"),
    "s12": ("phi fuel flow to Ps30 ratio", "pps/psi"),
    "s13": ("NRf corrected fan speed", "rpm"),
    "s14": ("NRc corrected core speed", "rpm"),
    "s15": ("BPR bypass ratio", "ratio"),
    "s16": ("farB burner fuel-air ratio", "ratio"),
    "s17": ("htBleed bleed enthalpy", "units"),
    "s18": ("Nf_dmd demanded fan speed", "rpm"),
    "s19": ("PCNfR_dmd demanded corrected fan speed", "rpm"),
    "s20": ("W31 HPT coolant bleed", "lbm/s"),
    "s21": ("W32 LPT coolant bleed", "lbm/s"),
}


def sensor_label(sensor_column: str) -> str:
    """Return a short human-readable label such as ``'T50 (s4)'`` for plots."""
    description = SENSOR_DESCRIPTIONS[sensor_column][0]
    return f"{description.split(' ')[0]} ({sensor_column})"


def read_cmapss_table(file_path: Path) -> pd.DataFrame:
    """Read one whitespace-delimited CMAPSS text file into a typed DataFrame."""
    table = pd.read_csv(file_path, sep=r"\s+", header=None, names=RAW_COLUMNS)
    return table.astype({"engine_id": int, "cycle": int})


def add_training_rul(train_table: pd.DataFrame) -> pd.DataFrame:
    """Label run-to-failure training rows with true RUL in cycles (last cycle has RUL 0)."""
    last_cycle = train_table.groupby("engine_id")["cycle"].transform("max")
    return train_table.assign(rul_cycles=last_cycle - train_table["cycle"])


def add_test_rul(test_table: pd.DataFrame, final_rul_cycles: np.ndarray) -> pd.DataFrame:
    """Label every truncated test row using the official RUL at the final observed cycle.

    The official file gives RUL only at each engine's last row. Because one cycle elapses per
    row, the true RUL at earlier rows is that final value plus the cycles remaining in the record.
    """
    final_rul_by_engine = pd.Series(final_rul_cycles, index=np.arange(1, len(final_rul_cycles) + 1))
    last_cycle = test_table.groupby("engine_id")["cycle"].transform("max")
    engine_final_rul = test_table["engine_id"].map(final_rul_by_engine)
    return test_table.assign(rul_cycles=engine_final_rul + last_cycle - test_table["cycle"])


def load_subset(raw_directory: Path, subset: str = "FD001") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and label the training and test tables for one CMAPSS subset.

    Args:
        raw_directory: Folder containing ``train_FD00x.txt``, ``test_FD00x.txt`` and ``RUL_FD00x.txt``.
        subset: Subset identifier such as ``"FD001"``.

    Returns:
        Tuple of (training table, test table), each with a ``rul_cycles`` column.
    """
    train_table = read_cmapss_table(raw_directory / f"train_{subset}.txt")
    test_table = read_cmapss_table(raw_directory / f"test_{subset}.txt")
    final_rul_cycles = np.loadtxt(raw_directory / f"RUL_{subset}.txt", dtype=int)
    return add_training_rul(train_table), add_test_rul(test_table, final_rul_cycles)
