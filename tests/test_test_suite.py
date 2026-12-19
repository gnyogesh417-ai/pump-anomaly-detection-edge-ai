"""Unit tests for fault-injection test data, manifest integrity, and field importer."""

import numpy as np
import pandas as pd
import pytest

from src import make_test_data
from src.import_field_data import map_field_columns, resample_to_1hz


def test_make_test_data_deterministic() -> None:
    """Verify generate_scenario_df is bit-for-bit identical for a fixed seed."""
    test_files = make_test_data.load_test_files_for_generation()
    df_a, fs_a, fe_a, _ = make_test_data.generate_scenario_df(
        scenario="overload",
        severity="moderate",
        seed=3,
        test_files=test_files,
    )
    df_b, fs_b, fe_b, _ = make_test_data.generate_scenario_df(
        scenario="overload",
        severity="moderate",
        seed=3,
        test_files=test_files,
    )
    assert (fs_a, fe_a) == (fs_b, fe_b)
    pd.testing.assert_frame_equal(df_a, df_b)


def test_controls_have_zero_labels_everywhere() -> None:
    """Verify sensor_glitch, slow_drift, and normal_baseline keep anomaly==0 everywhere."""
    test_files = make_test_data.load_test_files_for_generation()
    for scenario in ("sensor_glitch", "slow_drift", "normal_baseline"):
        df, fault_start, fault_end, _ = make_test_data.generate_scenario_df(
            scenario=scenario,
            severity="control",
            seed=1,
            test_files=test_files,
        )
        assert fault_start == -1
        assert fault_end == -1
        assert (df["anomaly"] == 0).all()
        assert (df["changepoint"] == 0).all()


def test_fault_ramp_starts_at_fault_start_and_preserves_prefix() -> None:
    """Verify readings before fault_start are untouched and ramp begins at fault_start."""
    test_files = make_test_data.load_test_files_for_generation()
    seed = 2
    base_df, _, _, _ = make_test_data.generate_scenario_df(
        scenario="normal_baseline",
        severity="control",
        seed=seed,
        test_files=test_files,
    )

    for scenario in ("overload", "dry_run", "overheating", "excess_vibration"):
        fault_df, f_start, f_end, _ = make_test_data.generate_scenario_df(
            scenario=scenario,
            severity="severe",
            seed=seed,
            test_files=test_files,
        )
        assert f_start == make_test_data.FAULT_START
        assert f_end == make_test_data.FAULT_END

        # Readings strictly before fault_start must be completely unaltered
        pd.testing.assert_frame_equal(
            fault_df.iloc[:f_start],
            base_df.iloc[:f_start],
        )

        # Label and changepoint flags at fault_start and recovery
        assert int(fault_df.loc[f_start, "changepoint"]) == 1
        assert (fault_df.loc[: f_start - 1, "changepoint"] == 0).all()
        assert (fault_df.loc[f_start + 1 :, "changepoint"] == 0).all()
        assert (fault_df.loc[f_start : f_end - 1, "anomaly"] == 1).all()
        assert (fault_df.loc[f_end:, "anomaly"] == 0).all()


def test_manifest_matches_files_on_disk(tmp_path, monkeypatch) -> None:
    """Verify manifest.csv entries match generated scenario CSV files on disk."""
    scenarios_dir = tmp_path / "scenarios"
    manifest_path = tmp_path / "manifest.csv"
    monkeypatch.setattr(make_test_data, "SCENARIOS_DIR", scenarios_dir)
    monkeypatch.setattr(make_test_data, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(make_test_data, "N_SEEDS", 2)

    manifest_df = make_test_data.generate_all()
    assert manifest_path.exists()

    disk_files = {p.as_posix() for p in scenarios_dir.glob("*.csv")}
    manifest_files = set(manifest_df["file"].tolist())
    assert disk_files == manifest_files
    assert len(manifest_df) == 2 * (4 * 3 + 3)


def test_field_importer_resampling_and_profile_validation() -> None:
    """Verify 1 Hz averaging resample and failure when profile needs missing columns."""
    raw = pd.DataFrame(
        {
            "timestamp_ms": [0, 250, 500, 1000, 1500, 2000],
            "current_A": [1.0, 2.0, 3.0, 4.0, 6.0, 5.0],
            "temp_C": [70.0, 70.0, 70.0, 72.0, 74.0, 71.0],
            "vibration_rms": [0.02, 0.04, 0.06, 0.10, 0.20, 0.03],
            "label": [0, 0, 0, 0, 1, 0],
        }
    )

    mapped_deck = map_field_columns(raw, profile="deck")
    resampled = resample_to_1hz(mapped_deck)

    assert len(resampled) == 3
    assert resampled["Current"].to_numpy() == pytest.approx([2.0, 5.0, 5.0])
    assert resampled["Temperature"].to_numpy() == pytest.approx([70.0, 73.0, 71.0])
    assert resampled["Accelerometer1RMS"].to_numpy() == pytest.approx([0.04, 0.15, 0.03])
    assert resampled["anomaly"].tolist() == [0, 1, 0]
    assert resampled["Volume Flow RateRMS"].isna().all()

    with pytest.raises(ValueError, match="missing"):
        map_field_columns(raw, profile="full")
