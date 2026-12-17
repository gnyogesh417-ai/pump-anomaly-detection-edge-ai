"""Unit tests for anomaly scoring, banding, and alarm persistence logic."""

import numpy as np
import pytest

from src.scoring import StreamingDetector, alarm_state, error_to_score, score_to_band


def test_error_to_score_anchors() -> None:
    """Verify exact piecewise-linear anchor points at 0, t_low, t_high, and t_max."""
    t_low, t_high, t_max = 0.2, 0.8, 2.4
    assert error_to_score(0.0, t_low, t_high, t_max) == pytest.approx(0.0)
    assert error_to_score(t_low, t_low, t_high, t_max) == pytest.approx(30.0)
    assert error_to_score(t_high, t_low, t_high, t_max) == pytest.approx(70.0)
    assert error_to_score(t_max, t_low, t_high, t_max) == pytest.approx(100.0)


def test_error_to_score_clamping() -> None:
    """Verify scores clamp at 0 below zero and at 100 above t_max."""
    t_low, t_high, t_max = 0.2, 0.8, 2.4
    assert error_to_score(-0.5, t_low, t_high, t_max) == pytest.approx(0.0)
    assert error_to_score(5.0, t_low, t_high, t_max) == pytest.approx(100.0)
    arr = error_to_score(np.array([0.0, 2.4, 10.0]), t_low, t_high, t_max)
    assert np.allclose(arr, [0.0, 100.0, 100.0])


def test_score_to_band_boundaries() -> None:
    """Verify exact boundary classification for Normal, Warning, and Anomaly bands."""
    assert score_to_band(30.0) == "Normal"
    assert score_to_band(30.1) == "Warning"
    assert score_to_band(70.0) == "Warning"
    assert score_to_band(70.1) == "Anomaly"


def test_alarm_state_k3() -> None:
    """Verify alarm_state triggers only after k=3 consecutive True flags."""
    flags = [False, True, True, False, True, True, True, True, False]
    expected = np.array([False, False, False, False, False, False, True, True, False])
    actual = alarm_state(flags, k=3)
    assert np.array_equal(actual, expected)


def test_streaming_detector_alert_after_3_anomalies() -> None:
    """Verify StreamingDetector raises alert on the 3rd consecutive Anomaly reading."""
    detector = StreamingDetector(t_low=0.2, t_high=0.8, t_max=2.4, k_consecutive=3)

    # Normal reading
    score, band, alert = detector.update(0.1)
    assert band == "Normal"
    assert alert is False

    # Two consecutive anomalies -> not yet alerting
    _, band, alert = detector.update(1.5)
    assert band == "Anomaly"
    assert alert is False

    _, band, alert = detector.update(1.5)
    assert band == "Anomaly"
    assert alert is False

    # Third consecutive anomaly -> alert triggers
    score, band, alert = detector.update(1.5)
    assert score > 70.0
    assert band == "Anomaly"
    assert alert is True

    # Non-anomaly resets streak
    _, band, alert = detector.update(0.5)
    assert band == "Warning"
    assert alert is False
