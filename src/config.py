"""Central configuration for feature profiles, cleaning bounds, splits, training, and scoring."""

from pathlib import Path

# Default feature profile (overridden via --profile CLI flag)
PROFILE: str = "deck"

PROFILES: dict[str, list[str]] = {
    "full": [
        "Accelerometer1RMS",
        "Accelerometer2RMS",
        "Current",
        "Temperature",
        "Volume Flow RateRMS",
    ],
    "deck": [
        "Accelerometer1RMS",
        "Current",
        "Temperature",
    ],
}

# Relative paths from project root
DATA_RAW_DIR: Path = Path("data") / "raw" / "SKAB"
ANOMALY_FREE_FILE: Path = DATA_RAW_DIR / "anomaly-free" / "anomaly-free.csv"
LABELED_SUBDIRS: tuple[str, ...] = ("valve1", "valve2")
MODELS_ROOT: Path = Path("models")
RESULTS_ROOT: Path = Path("results")
FIRMWARE_DIR: Path = Path("firmware") / "esp32"

# Physical plausibility bounds for sensor cleaning
CURRENT_MIN: float = 0.1
CURRENT_MAX: float = 20.0
VOLTAGE_MIN: float = 100.0
VOLTAGE_MAX: float = 300.0

# Dataset split configuration (by whole file)
SEED: int = 42
N_TRAIN_FILES: int = 12
N_VAL_FILES: int = 4
N_TEST_FILES: int = 4
EARLY_STOPPING_VAL_FRAC: float = 0.10

# Autoencoder ensemble & training hyperparameters
N_MODELS: int = 6
EPOCHS: int = 100
BATCH_SIZE: int = 64
PATIENCE: int = 10
LEARNING_RATE: float = 1e-3

# Scoring & alarm calibration constants
P_LOW: float = 95.0
P_HIGH: float = 99.5
MAX_MULT: float = 3.0
K_CONSECUTIVE: int = 5
SAMPLE_RATE_HZ: int = 1

# Baseline model settings
IF_N_ESTIMATORS: int = 200


def get_features(profile: str) -> list[str]:
    """Return the ordered list of feature column names for a profile."""
    if profile not in PROFILES:
        valid = ", ".join(sorted(PROFILES))
        raise ValueError(f"Unknown profile '{profile}'. Expected one of: {valid}")
    return list(PROFILES[profile])


def get_models_dir(profile: str) -> Path:
    """Return the models output directory for the given profile."""
    return MODELS_ROOT / profile


def get_results_dir(profile: str) -> Path:
    """Return the results output directory for the given profile."""
    return RESULTS_ROOT / profile


def get_figures_dir(profile: str) -> Path:
    """Return the figures output directory for the given profile."""
    return RESULTS_ROOT / profile / "figures"
