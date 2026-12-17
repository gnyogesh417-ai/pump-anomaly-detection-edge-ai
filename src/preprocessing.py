"""Data cleaning and standard-score feature scaling using plain NumPy."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def clean(
    df: pd.DataFrame,
    features: list[str] | None = None,
) -> tuple[pd.DataFrame, int]:
    """Drop rows with NaNs in features or physically implausible Current/Voltage.

    Returns (cleaned_dataframe, number_of_removed_rows).
    """
    check_cols = list(features) if features is not None else config.get_features("full")
    mask = pd.Series(True, index=df.index)

    for col in check_cols:
        if col in df.columns:
            mask &= df[col].notna()

    if "Current" in df.columns:
        mask &= df["Current"].notna()
        mask &= (df["Current"] >= config.CURRENT_MIN) & (
            df["Current"] <= config.CURRENT_MAX
        )

    if "Voltage" in df.columns:
        mask &= df["Voltage"].notna()
        mask &= (df["Voltage"] >= config.VOLTAGE_MIN) & (
            df["Voltage"] <= config.VOLTAGE_MAX
        )

    cleaned = df.loc[mask].reset_index(drop=True)
    n_removed = int(len(df) - len(cleaned))
    return cleaned, n_removed


class Preprocessor:
    """Zero-mean, unit-variance feature scaler backed by plain NumPy arrays."""

    def __init__(
        self,
        features: list[str] | None = None,
        mean: np.ndarray | None = None,
        scale: np.ndarray | None = None,
    ) -> None:
        """Initialize the preprocessor with optional precomputed statistics."""
        self.features: list[str] = list(features) if features is not None else []
        self.mean: np.ndarray | None = (
            np.asarray(mean, dtype=np.float64) if mean is not None else None
        )
        self.scale: np.ndarray | None = (
            np.asarray(scale, dtype=np.float64) if scale is not None else None
        )

    def fit(
        self,
        data: pd.DataFrame | np.ndarray,
        features: list[str] | None = None,
    ) -> "Preprocessor":
        """Compute per-feature mean and standard deviation on normal training rows."""
        if isinstance(data, pd.DataFrame):
            if features is not None:
                self.features = list(features)
            elif not self.features:
                raise ValueError("Feature list must be provided when fitting a DataFrame.")
            arr = data[self.features].to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(data, dtype=np.float64)
            if features is not None:
                self.features = list(features)

        self.mean = np.mean(arr, axis=0)
        raw_std = np.std(arr, axis=0)
        self.scale = np.where(raw_std == 0.0, 1.0, raw_std)
        return self

    def transform(self, data: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Standardize input rows using fitted mean and scale as float32."""
        if self.mean is None or self.scale is None:
            raise RuntimeError("Preprocessor must be fitted or loaded before transform().")
        if isinstance(data, pd.DataFrame):
            arr = data[self.features].to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(data, dtype=np.float64)
        scaled = (arr - self.mean) / self.scale
        return scaled.astype(np.float32)

    def fit_transform(
        self,
        data: pd.DataFrame | np.ndarray,
        features: list[str] | None = None,
    ) -> np.ndarray:
        """Fit on data and return standardized float32 array."""
        return self.fit(data, features=features).transform(data)

    def save(self, path: Path) -> None:
        """Save feature names, mean, and scale to JSON."""
        if self.mean is None or self.scale is None:
            raise RuntimeError("Cannot save an unfitted Preprocessor.")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "features": self.features,
            "mean": [float(v) for v in self.mean],
            "scale": [float(v) for v in self.scale],
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "Preprocessor":
        """Load a Preprocessor from a preproc.json file."""
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            features=payload["features"],
            mean=np.array(payload["mean"], dtype=np.float64),
            scale=np.array(payload["scale"], dtype=np.float64),
        )
