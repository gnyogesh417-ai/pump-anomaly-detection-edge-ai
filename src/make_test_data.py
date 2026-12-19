"""Generate deterministic SKAB-format fault-injection and control scenario CSVs."""

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.data_loader import load_csv, load_split

# Output locations (relative to project root)
TEST_DATA_DIR: Path = Path("data") / "test"
SCENARIOS_DIR: Path = TEST_DATA_DIR / "scenarios"
MANIFEST_PATH: Path = TEST_DATA_DIR / "manifest.csv"

# Exact SKAB semicolon-separated column order
SKAB_COLUMNS: list[str] = [
    "datetime",
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
    "anomaly",
    "changepoint",
]

# Window geometry & seeded count
WINDOW_LEN: int = 900
FAULT_START: int = 300
FAULT_END: int = 700
RAMP_LEN: int = 60
N_SEEDS: int = 20
NOISE_STD_FRAC: float = 0.02  # 2% of each signal's own normal std

# ---------------------------------------------------------------------------
# ASSUMED fault magnitudes (synthetic approximations, NOT real pump hardware)
# ---------------------------------------------------------------------------

# Mechanical / electrical overload: higher current, mild vibration & temp rise, lower flow
OVERLOAD_MAGNITUDES: dict[str, dict[str, float]] = {
    "mild": {"Current_pct": 0.10, "Acc1_pct": 0.05, "Temp_add_C": 1.0, "Flow_pct": -0.03},
    "moderate": {"Current_pct": 0.20, "Acc1_pct": 0.10, "Temp_add_C": 2.0, "Flow_pct": -0.06},
    "severe": {"Current_pct": 0.35, "Acc1_pct": 0.20, "Temp_add_C": 4.0, "Flow_pct": -0.10},
}

# Dry-run / cavitation: sharp current & flow drop, strong vibration & thermal rise
DRY_RUN_MAGNITUDES: dict[str, dict[str, float]] = {
    "mild": {"Current_pct": -0.10, "Acc1_pct": 0.10, "Temp_add_C": 2.0, "Flow_pct": -0.20},
    "moderate": {"Current_pct": -0.20, "Acc1_pct": 0.25, "Temp_add_C": 5.0, "Flow_pct": -0.40},
    "severe": {"Current_pct": -0.30, "Acc1_pct": 0.50, "Temp_add_C": 8.0, "Flow_pct": -0.60},
}

# Motor overheating: strong temperature increase, slight current increase
OVERHEATING_MAGNITUDES: dict[str, dict[str, float]] = {
    "mild": {"Temp_add_C": 3.0, "Current_pct": 0.03},
    "moderate": {"Temp_add_C": 7.0, "Current_pct": 0.06},
    "severe": {"Temp_add_C": 12.0, "Current_pct": 0.10},
}

# Excess mechanical vibration: multiplicative scaling on both accelerometers
EXCESS_VIBRATION_MAGNITUDES: dict[str, float] = {
    "mild": 1.3,
    "moderate": 1.8,
    "severe": 2.5,
}

# Non-fault control scenario constants
GLITCH_COUNT: int = 5
GLITCH_MULT: float = 3.0
GLITCH_MIN_GAP: int = 10  # Ensure spikes stay isolated (never consecutive)
SLOW_DRIFT_TEMP_C: float = 6.0  # +0 -> +6 C across full 900-reading window

FAULT_SCENARIOS: tuple[str, ...] = (
    "overload",
    "dry_run",
    "overheating",
    "excess_vibration",
)
SEVERITIES: tuple[str, ...] = ("mild", "moderate", "severe")
CONTROL_SCENARIOS: tuple[str, ...] = (
    "sensor_glitch",
    "slow_drift",
    "normal_baseline",
)


def load_test_files_for_generation(profile: str = config.PROFILE) -> list[tuple[str, pd.DataFrame]]:
    """Load the 4 held-out SKAB test files listed in models/<profile>/split.json."""
    split = load_split(config.get_models_dir(profile) / "split.json")
    return [
        (key, load_csv(config.DATA_RAW_DIR / key, is_anomaly_free=False))
        for key in split["test"]
    ]


def _longest_contiguous_normal_segment(df: pd.DataFrame) -> pd.DataFrame:
    """Return the longest contiguous slice where anomaly == 0."""
    is_norm = (df["anomaly"].to_numpy(dtype=int) == 0)
    best_start, best_len = 0, 0
    cur_start, cur_len = 0, 0
    for idx, flag in enumerate(is_norm):
        if flag:
            if cur_len == 0:
                cur_start = idx
            cur_len += 1
            if cur_len > best_len:
                best_start, best_len = cur_start, cur_len
        else:
            cur_len = 0
    return df.iloc[best_start : best_start + best_len].reset_index(drop=True)


def extract_normal_window(
    test_files: list[tuple[str, pd.DataFrame]],
    seed: int,
    length: int = WINDOW_LEN,
) -> pd.DataFrame:
    """Build a 900-reading contiguous normal baseline from one of the 4 test files."""
    _, src_df = test_files[seed % len(test_files)]
    seg = _longest_contiguous_normal_segment(src_df)
    if len(seg) >= length:
        window = seg.iloc[:length].copy().reset_index(drop=True)
    else:
        # Each SKAB test file has ~560-578 contiguous normal rows before the fault;
        # extend smoothly to 900 rows via symmetric tail reflection so there is no step jump.
        needed = length - len(seg)
        rev_pool = seg.iloc[-2::-1]
        reps = (needed // len(rev_pool)) + 1
        ext = pd.concat([rev_pool] * reps, ignore_index=True).iloc[:needed]
        window = pd.concat([seg, ext], ignore_index=True)

    start_ts = pd.to_datetime(window["datetime"].iloc[0])
    timestamps = start_ts + pd.to_timedelta(np.arange(length), unit="s")
    window["datetime"] = timestamps.strftime("%Y-%m-%d %H:%M:%S")
    window["anomaly"] = 0
    window["changepoint"] = 0
    return window[SKAB_COLUMNS].copy()


def _scenario_rng(scenario: str, severity: str, seed: int) -> np.random.Generator:
    """Create a deterministic per-(scenario, severity, seed) random generator."""
    tag = f"{scenario}:{severity}:{seed}".encode("utf-8")
    combined_seed = (zlib.crc32(tag) ^ (seed * 2654435761)) & 0xFFFFFFFF
    return np.random.default_rng(combined_seed)


def _fault_ramp() -> np.ndarray:
    """Return 400-element ramp vector for [FAULT_START, FAULT_END): 60-step linear then 1.0."""
    n_fault = FAULT_END - FAULT_START
    ramp = np.ones(n_fault, dtype=np.float64)
    ramp[:RAMP_LEN] = np.arange(1, RAMP_LEN + 1, dtype=np.float64) / float(RAMP_LEN)
    return ramp


def _add_fault_noise(
    values: np.ndarray,
    normal_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add 2%-normal-std Gaussian noise only over the fault slice."""
    if normal_std <= 0.0:
        return values
    noise = rng.normal(0.0, NOISE_STD_FRAC * normal_std, size=len(values))
    return values + noise


def generate_scenario_df(
    scenario: str,
    severity: str,
    seed: int,
    test_files: list[tuple[str, pd.DataFrame]],
) -> tuple[pd.DataFrame, int, int, str]:
    """Generate one 900-reading SKAB-format scenario DataFrame and metadata."""
    df = extract_normal_window(test_files, seed=seed, length=WINDOW_LEN)
    rng = _scenario_rng(scenario, severity, seed)

    normal_stds = {
        col: float(df[col].std(ddof=0))
        for col in (
            "Accelerometer1RMS",
            "Accelerometer2RMS",
            "Current",
            "Temperature",
            "Volume Flow RateRMS",
        )
    }

    if scenario in FAULT_SCENARIOS:
        f_slice = slice(FAULT_START, FAULT_END - 1)
        ramp = _fault_ramp()
        df.loc[FAULT_START : FAULT_END - 1, "anomaly"] = 1
        df.loc[FAULT_START, "changepoint"] = 1

        if scenario == "overload":
            m = OVERLOAD_MAGNITUDES[severity]
            df.loc[f_slice, "Current"] = _add_fault_noise(
                df.loc[f_slice, "Current"].to_numpy() * (1.0 + ramp * m["Current_pct"]),
                normal_stds["Current"],
                rng,
            )
            df.loc[f_slice, "Accelerometer1RMS"] = _add_fault_noise(
                df.loc[f_slice, "Accelerometer1RMS"].to_numpy() * (1.0 + ramp * m["Acc1_pct"]),
                normal_stds["Accelerometer1RMS"],
                rng,
            )
            df.loc[f_slice, "Temperature"] = _add_fault_noise(
                df.loc[f_slice, "Temperature"].to_numpy() + ramp * m["Temp_add_C"],
                normal_stds["Temperature"],
                rng,
            )
            df.loc[f_slice, "Volume Flow RateRMS"] = _add_fault_noise(
                df.loc[f_slice, "Volume Flow RateRMS"].to_numpy() * (1.0 + ramp * m["Flow_pct"]),
                normal_stds["Volume Flow RateRMS"],
                rng,
            )
            desc = (
                f"Overload ({severity}): Current {m['Current_pct']:+.0%}, "
                f"Acc1 {m['Acc1_pct']:+.0%}, Temp {m['Temp_add_C']:+.1f}C, "
                f"Flow {m['Flow_pct']:+.0%}"
            )
        elif scenario == "dry_run":
            m = DRY_RUN_MAGNITUDES[severity]
            df.loc[f_slice, "Current"] = _add_fault_noise(
                df.loc[f_slice, "Current"].to_numpy() * (1.0 + ramp * m["Current_pct"]),
                normal_stds["Current"],
                rng,
            )
            df.loc[f_slice, "Accelerometer1RMS"] = _add_fault_noise(
                df.loc[f_slice, "Accelerometer1RMS"].to_numpy() * (1.0 + ramp * m["Acc1_pct"]),
                normal_stds["Accelerometer1RMS"],
                rng,
            )
            df.loc[f_slice, "Temperature"] = _add_fault_noise(
                df.loc[f_slice, "Temperature"].to_numpy() + ramp * m["Temp_add_C"],
                normal_stds["Temperature"],
                rng,
            )
            df.loc[f_slice, "Volume Flow RateRMS"] = _add_fault_noise(
                df.loc[f_slice, "Volume Flow RateRMS"].to_numpy() * (1.0 + ramp * m["Flow_pct"]),
                normal_stds["Volume Flow RateRMS"],
                rng,
            )
            desc = (
                f"Dry run ({severity}): Current {m['Current_pct']:+.0%}, "
                f"Acc1 {m['Acc1_pct']:+.0%}, Temp {m['Temp_add_C']:+.1f}C, "
                f"Flow {m['Flow_pct']:+.0%}"
            )
        elif scenario == "overheating":
            m = OVERHEATING_MAGNITUDES[severity]
            df.loc[f_slice, "Temperature"] = _add_fault_noise(
                df.loc[f_slice, "Temperature"].to_numpy() + ramp * m["Temp_add_C"],
                normal_stds["Temperature"],
                rng,
            )
            df.loc[f_slice, "Current"] = _add_fault_noise(
                df.loc[f_slice, "Current"].to_numpy() * (1.0 + ramp * m["Current_pct"]),
                normal_stds["Current"],
                rng,
            )
            desc = (
                f"Overheating ({severity}): Temp {m['Temp_add_C']:+.1f}C, "
                f"Current {m['Current_pct']:+.0%}"
            )
        elif scenario == "excess_vibration":
            mult = EXCESS_VIBRATION_MAGNITUDES[severity]
            scale_vec = 1.0 + ramp * (mult - 1.0)
            df.loc[f_slice, "Accelerometer1RMS"] = _add_fault_noise(
                df.loc[f_slice, "Accelerometer1RMS"].to_numpy() * scale_vec,
                normal_stds["Accelerometer1RMS"],
                rng,
            )
            df.loc[f_slice, "Accelerometer2RMS"] = _add_fault_noise(
                df.loc[f_slice, "Accelerometer2RMS"].to_numpy() * scale_vec,
                normal_stds["Accelerometer2RMS"],
                rng,
            )
            desc = f"Excess vibration ({severity}): Acc1 & Acc2 x{mult:.1f}"
        else:
            raise ValueError(f"Unknown fault scenario: {scenario}")

        return df, FAULT_START, FAULT_END, desc

    if scenario == "sensor_glitch":
        positions: list[int] = []
        candidates = np.arange(10, WINDOW_LEN - 10)
        rng.shuffle(candidates)
        for pos in candidates:
            if all(abs(int(pos) - p) >= GLITCH_MIN_GAP for p in positions):
                positions.append(int(pos))
            if len(positions) == GLITCH_COUNT:
                break
        for pos in sorted(positions):
            col = "Current" if int(rng.integers(0, 2)) == 0 else "Accelerometer1RMS"
            df.loc[pos, col] = float(df.loc[pos, col]) * GLITCH_MULT
        return (
            df,
            -1,
            -1,
            f"Control: {GLITCH_COUNT} isolated single-reading x{GLITCH_MULT:.0f} glitches (label=0)",
        )

    if scenario == "slow_drift":
        drift = np.linspace(0.0, SLOW_DRIFT_TEMP_C, WINDOW_LEN)
        df["Temperature"] = df["Temperature"].to_numpy() + drift
        return (
            df,
            -1,
            -1,
            f"Control: linear Temperature drift +0 -> +{SLOW_DRIFT_TEMP_C:.1f}C over 900s (label=0)",
        )

    if scenario == "normal_baseline":
        return (
            df,
            -1,
            -1,
            "Control: untouched real normal window from holdout test files (label=0)",
        )

    raise ValueError(f"Unknown scenario: {scenario}")


def generate_all(profile: str = config.PROFILE) -> pd.DataFrame:
    """Generate all scenario CSVs and write data/test/manifest.csv."""
    SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)
    test_files = load_test_files_for_generation(profile=profile)

    manifest_rows = []
    specs: list[tuple[str, str]] = [
        (sc, sev) for sc in FAULT_SCENARIOS for sev in SEVERITIES
    ] + [(sc, "control") for sc in CONTROL_SCENARIOS]

    for scenario, severity in specs:
        for seed in range(N_SEEDS):
            df, f_start, f_end, desc = generate_scenario_df(
                scenario=scenario,
                severity=severity,
                seed=seed,
                test_files=test_files,
            )
            fname = f"{scenario}_{severity}_seed{seed:02d}.csv"
            out_path = SCENARIOS_DIR / fname
            df.to_csv(out_path, sep=";", index=False)
            manifest_rows.append(
                {
                    "scenario": scenario,
                    "severity": severity,
                    "seed": seed,
                    "file": out_path.as_posix(),
                    "fault_start": f_start,
                    "fault_end": f_end,
                    "description": desc,
                }
            )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(MANIFEST_PATH, index=False)
    print(
        f"Generated {len(manifest_df)} scenario files in {SCENARIOS_DIR.as_posix()} "
        f"and wrote {MANIFEST_PATH.as_posix()}"
    )
    return manifest_df


if __name__ == "__main__":
    generate_all()
