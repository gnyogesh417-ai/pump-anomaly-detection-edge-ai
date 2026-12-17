"""Dataset loading, file-level train/val/test splitting, and data summary utilities."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def load_csv(path: Path, is_anomaly_free: bool = False) -> pd.DataFrame:
    """Load a single SKAB semicolon-separated CSV and normalize its label column."""
    df = pd.read_csv(path, sep=";")
    if is_anomaly_free or "anomaly" not in df.columns:
        df["anomaly"] = 0
    df["anomaly"] = df["anomaly"].fillna(0).astype(int)
    return df


def load_anomaly_free() -> pd.DataFrame:
    """Load the anomaly-free SKAB baseline recording."""
    return load_csv(config.ANOMALY_FREE_FILE, is_anomaly_free=True)


def list_labeled_file_keys() -> list[str]:
    """Return sorted relative POSIX keys (e.g. 'valve1/0.csv') for the 20 labeled files."""
    keys: list[str] = []
    for subdir in config.LABELED_SUBDIRS:
        folder = config.DATA_RAW_DIR / subdir
        for csv_path in sorted(folder.glob("*.csv"), key=lambda p: p.name):
            keys.append(csv_path.relative_to(config.DATA_RAW_DIR).as_posix())
    return sorted(keys)


def load_labeled_files() -> dict[str, pd.DataFrame]:
    """Load all 20 labeled SKAB CSV files keyed by relative path under data/raw/SKAB."""
    files: dict[str, pd.DataFrame] = {}
    for key in list_labeled_file_keys():
        files[key] = load_csv(config.DATA_RAW_DIR / key, is_anomaly_free=False)
    return files


def create_file_split(
    file_keys: list[str],
    seed: int = config.SEED,
    n_train: int = config.N_TRAIN_FILES,
    n_val: int = config.N_VAL_FILES,
    n_test: int = config.N_TEST_FILES,
) -> dict[str, list[str]]:
    """Split labeled file keys into train, val, and test lists with a fixed seed."""
    total_expected = n_train + n_val + n_test
    if len(file_keys) != total_expected:
        raise ValueError(
            f"Expected {total_expected} labeled files, got {len(file_keys)}."
        )
    rng = np.random.default_rng(seed)
    shuffled = list(np.array(sorted(file_keys))[rng.permutation(len(file_keys))])
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def save_split(split: dict[str, list[str]], path: Path) -> None:
    """Save the train/val/test file split dictionary to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)


def load_split(path: Path) -> dict[str, list[str]]:
    """Load a previously saved train/val/test file split from JSON."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def print_data_summary() -> None:
    """Print row counts, column list, and anomaly ratios for all SKAB files."""
    af_df = load_anomaly_free()
    print(f"Columns ({len(af_df.columns)}): {list(af_df.columns)}")
    print(
        f"{'File':<28} {'Rows':>7} {'Anomalies':>10} {'Anomaly Ratio':>14}"
    )
    print("-" * 63)
    print(
        f"{'anomaly-free/anomaly-free.csv':<28} {len(af_df):>7} "
        f"{int(af_df['anomaly'].sum()):>10} {af_df['anomaly'].mean():>13.2%}"
    )

    labeled = load_labeled_files()
    total_rows = 0
    total_anom = 0
    for key, df in labeled.items():
        n_rows = len(df)
        n_anom = int(df["anomaly"].sum())
        ratio = df["anomaly"].mean() if n_rows > 0 else 0.0
        total_rows += n_rows
        total_anom += n_anom
        print(f"{key:<28} {n_rows:>7} {n_anom:>10} {ratio:>13.2%}")

    print("-" * 63)
    overall_ratio = total_anom / total_rows if total_rows > 0 else 0.0
    print(
        f"{'Labeled total (' + str(len(labeled)) + ' files)':<28} "
        f"{total_rows:>7} {total_anom:>10} {overall_ratio:>13.2%}"
    )


if __name__ == "__main__":
    print_data_summary()
