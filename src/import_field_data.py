"""Import, validate, resample, and score ESP32 field CSV logs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.make_test_data import generate_scenario_df, load_test_files_for_generation
from src.preprocessing import clean
from src.run_holdout import load_production_pipeline, plot_replay, replay_dataframe

EXAMPLE_FIELD_LOG_PATH: Path = Path("data") / "test" / "example_field_log.csv"

REQUIRED_FIELD_COLUMNS: tuple[str, ...] = (
    "timestamp_ms",
    "current_A",
    "temp_C",
    "vibration_rms",
)

BASE_SKAB_SENSOR_COLUMNS: tuple[str, ...] = (
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Import ESP32 field CSV, resample to 1 Hz, and score with production model."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(EXAMPLE_FIELD_LOG_PATH),
        help="Path to field log CSV (default: %(default)s).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=config.PROFILE,
        choices=sorted(config.PROFILES),
        help="Feature profile to run (default: %(default)s).",
    )
    parser.add_argument(
        "--generate-example",
        action="store_true",
        help="Generate the 300-row simulated example_field_log.csv before scoring.",
    )
    return parser.parse_args()


def map_field_columns(df_raw: pd.DataFrame, profile: str) -> pd.DataFrame:
    """Map ESP32 field CSV columns to SKAB names and validate profile requirements."""
    missing_raw = [c for c in REQUIRED_FIELD_COLUMNS if c not in df_raw.columns]
    if missing_raw:
        raise ValueError(
            f"Field CSV is missing required columns: {missing_raw}. "
            f"Expected at least: {list(REQUIRED_FIELD_COLUMNS)}"
        )

    mapped = pd.DataFrame(index=df_raw.index)
    mapped["timestamp_ms"] = pd.to_numeric(df_raw["timestamp_ms"], errors="coerce")
    mapped["Accelerometer1RMS"] = pd.to_numeric(df_raw["vibration_rms"], errors="coerce")
    mapped["Current"] = pd.to_numeric(df_raw["current_A"], errors="coerce")
    mapped["Temperature"] = pd.to_numeric(df_raw["temp_C"], errors="coerce")

    for col in BASE_SKAB_SENSOR_COLUMNS:
        if col not in mapped.columns:
            mapped[col] = np.nan

    if "label" in df_raw.columns:
        mapped["anomaly"] = pd.to_numeric(df_raw["label"], errors="coerce").fillna(0).astype(int)

    required_features = config.get_features(profile)
    missing_for_profile = [
        feat
        for feat in required_features
        if feat not in mapped.columns or mapped[feat].isna().all()
    ]
    if missing_for_profile:
        raise ValueError(
            f"Profile '{profile}' cannot run on this ESP32 field log because required "
            f"sensor column(s) are missing (all NaN): {missing_for_profile}. "
            f"ESP32 field logs only provide Current, Temperature, and Accelerometer1RMS."
        )

    return mapped


def resample_to_1hz(df_mapped: pd.DataFrame) -> pd.DataFrame:
    """Resample mapped sensor readings to 1 reading per second by averaging."""
    df_sorted = (
        df_mapped.dropna(subset=["timestamp_ms"])
        .sort_values("timestamp_ms")
        .reset_index(drop=True)
    )
    if df_sorted.empty:
        raise ValueError("No valid rows with numeric timestamp_ms found.")

    t0 = float(df_sorted["timestamp_ms"].iloc[0])
    buckets = np.floor((df_sorted["timestamp_ms"].to_numpy(dtype=np.float64) - t0) / 1000.0).astype(int)
    df_sorted = df_sorted.copy()
    df_sorted["_sec"] = buckets

    agg_dict: dict[str, str] = {}
    for col in BASE_SKAB_SENSOR_COLUMNS:
        if col in df_sorted.columns:
            agg_dict[col] = "mean"
    if "anomaly" in df_sorted.columns:
        agg_dict["anomaly"] = "max"

    resampled = df_sorted.groupby("_sec", as_index=False).agg(agg_dict)
    resampled = resampled.rename(columns={"_sec": "second"})
    if "anomaly" in resampled.columns:
        resampled["anomaly"] = resampled["anomaly"].fillna(0).astype(int)
    return resampled


def generate_example_field_log(
    out_path: Path = EXAMPLE_FIELD_LOG_PATH,
    n_rows: int = 300,
) -> Path:
    """Write a 300-row SIMULATED ESP32-format CSV using the scenario generator."""
    test_files = load_test_files_for_generation(profile=config.PROFILE)
    sim_df, _, _, _ = generate_scenario_df(
        scenario="excess_vibration",
        severity="severe",
        seed=0,
        test_files=test_files,
    )
    # Slice [200 : 500] so first 100s are normal and remaining 200s include the fault ramp+hold
    window = sim_df.iloc[200 : 200 + n_rows].reset_index(drop=True)
    field_df = pd.DataFrame(
        {
            "timestamp_ms": np.arange(len(window), dtype=int) * 1000,
            "current_A": np.round(window["Current"].to_numpy(dtype=np.float64), 6),
            "temp_C": np.round(window["Temperature"].to_numpy(dtype=np.float64), 6),
            "vibration_rms": np.round(
                window["Accelerometer1RMS"].to_numpy(dtype=np.float64), 6
            ),
            "label": window["anomaly"].to_numpy(dtype=int),
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    field_df.to_csv(out_path, index=False)
    print(
        f"Generated SIMULATED example field log ({len(field_df)} rows): {out_path.as_posix()}"
    )
    return out_path


def run_import(input_path: Path, profile: str) -> pd.DataFrame:
    """Load, validate, resample, score, and save CSV + PNG for a field log."""
    df_raw = pd.read_csv(input_path)
    mapped = map_field_columns(df_raw, profile=profile)
    resampled = resample_to_1hz(mapped)

    pipeline = load_production_pipeline(profile)
    cols_to_clean = list(pipeline.features) + (
        ["anomaly"] if "anomaly" in resampled.columns else []
    )
    # Clean on measured features + Current bounds (exclude unmeasured all-NaN Voltage)
    cleaned, n_removed = clean(resampled[cols_to_clean], features=pipeline.features)

    scored_full = replay_dataframe(cleaned, pipeline, apply_clean=False)
    scored_out = scored_full[["index", "score", "band", "alert"]].copy()

    out_dir = config.get_results_dir(profile) / "field"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem
    csv_out = out_dir / f"{stem}_scored.csv"
    png_out = out_dir / f"{stem}_scored.png"

    scored_out.to_csv(csv_out, index=False)
    true_labels = (
        scored_full["true_label"].to_numpy(dtype=int)
        if "anomaly" in cleaned.columns
        else None
    )
    plot_replay(
        title=f"Field Log Replay ({profile}): {input_path.name}",
        scores=scored_full["score"].to_numpy(dtype=np.float64),
        alerts=scored_full["alert"].to_numpy(dtype=bool),
        true_labels=true_labels,
        out_path=png_out,
    )

    band_counts = scored_out["band"].value_counts().to_dict()
    print(
        f"=== Field Import | profile={profile} | input={input_path.as_posix()} | "
        f"raw={len(df_raw)} -> 1Hz={len(resampled)} -> clean={len(cleaned)} (removed={n_removed}) ==="
    )
    print(f"Band counts: {band_counts} | Alerts active rows: {int(scored_out['alert'].sum())}")
    print(f"Saved: {csv_out.as_posix()} and {png_out.as_posix()}")
    return scored_out


def main() -> None:
    """CLI entry point for field log importer."""
    args = parse_args()
    input_path = Path(args.input)
    if args.generate_example or (
        input_path == EXAMPLE_FIELD_LOG_PATH and not input_path.exists()
    ):
        generate_example_field_log(EXAMPLE_FIELD_LOG_PATH)
    run_import(input_path, profile=args.profile)


if __name__ == "__main__":
    main()
