"""Anomaly score calibration, mapping, banding, and consecutive-alarm state."""

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from src import config


def calibrate(
    normal_errors: np.ndarray,
    save_path: Path | None = None,
) -> dict[str, float]:
    """Compute percentile-based scoring thresholds from normal validation errors."""
    errors = np.asarray(normal_errors, dtype=np.float64)
    if errors.size == 0:
        raise ValueError("normal_errors must not be empty.")
    t_low = float(np.percentile(errors, config.P_LOW))
    t_high = float(np.percentile(errors, config.P_HIGH))
    t_max = float(t_high * config.MAX_MULT)
    thresholds = {"t_low": t_low, "t_high": t_high, "t_max": t_max}

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("w", encoding="utf-8") as f:
            json.dump(thresholds, f, indent=2)

    return thresholds


def load_thresholds(path: Path) -> dict[str, float]:
    """Load calibrated thresholds from a thresholds.json file."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def error_to_score(
    error: float | np.ndarray,
    t_low: float,
    t_high: float,
    t_max: float,
) -> float | np.ndarray:
    """Map reconstruction error to a 0-100 anomaly score via piecewise interpolation."""
    xp = [0.0, float(t_low), float(t_high), float(t_max)]
    fp = [0.0, 30.0, 70.0, 100.0]
    score = np.interp(error, xp, fp, left=0.0, right=100.0)
    score = np.clip(score, 0.0, 100.0)
    if np.ndim(error) == 0:
        return float(score)
    return np.asarray(score, dtype=np.float64)


def score_to_band(score: float) -> str:
    """Classify a 0-100 score into 'Normal', 'Warning', or 'Anomaly'."""
    if score <= 30.0:
        return "Normal"
    if score <= 70.0:
        return "Warning"
    return "Anomaly"


def alarm_state(
    flags: Sequence[bool] | np.ndarray,
    k: int = config.K_CONSECUTIVE,
) -> np.ndarray:
    """Return a boolean array True where the last k flags are all True."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    arr = np.asarray(flags, dtype=bool)
    out = np.zeros(len(arr), dtype=bool)
    streak = 0
    for idx, flag in enumerate(arr):
        streak = streak + 1 if flag else 0
        if streak >= k:
            out[idx] = True
    return out


class StreamingDetector:
    """Stateful single-reading anomaly scorer with consecutive-reading alarm logic."""

    def __init__(
        self,
        t_low: float,
        t_high: float,
        t_max: float,
        k_consecutive: int = config.K_CONSECUTIVE,
    ) -> None:
        """Initialize the detector with calibrated thresholds and alarm persistence."""
        if k_consecutive < 1:
            raise ValueError(f"k_consecutive must be >= 1, got {k_consecutive}.")
        self.t_low = float(t_low)
        self.t_high = float(t_high)
        self.t_max = float(t_max)
        self.k_consecutive = int(k_consecutive)
        self.consecutive_anomalies = 0

    def reset(self) -> None:
        """Reset consecutive anomaly counter."""
        self.consecutive_anomalies = 0

    def update(self, error: float) -> tuple[float, str, bool]:
        """Process one reconstruction error and return (score, band, alert)."""
        score = float(error_to_score(error, self.t_low, self.t_high, self.t_max))
        band = score_to_band(score)
        if band == "Anomaly":
            self.consecutive_anomalies += 1
        else:
            self.consecutive_anomalies = 0
        alert = self.consecutive_anomalies >= self.k_consecutive
        return score, band, alert
