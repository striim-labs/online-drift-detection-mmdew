"""Tests for the MMDEW detector (direct port of reference implementation)."""

import numpy as np
import pytest

from mmdew import MMDEW


def test_stationary_no_false_positives():
    """200 obs from N(0, I_3) with fixed threshold should not trigger drift."""
    rng = np.random.default_rng(42)
    detector = MMDEW(gamma=0.005, threshold=0.5)
    for _ in range(200):
        detector.update(rng.standard_normal(3))
        assert detector.drift_detected is False


def test_obvious_drift_detected():
    """100 from N(0,I_3) then 100 from N(5,I_3) must detect drift."""
    rng = np.random.default_rng(42)
    detector = MMDEW(gamma=0.005, threshold=0.2)

    for _ in range(100):
        detector.update(rng.standard_normal(3))
        assert detector.drift_detected is False, "False positive during pre-drift"

    detected = False
    for _ in range(100):
        detector.update(rng.standard_normal(3) + 5.0)
        if detector.drift_detected:
            detected = True
            break

    assert detected, "Drift should be detected after a mean shift of 5"


def test_reset_clears_state():
    """After reset, detector state is clean and stationary data is safe."""
    rng = np.random.default_rng(42)
    detector = MMDEW(gamma=0.005, threshold=0.5)

    for _ in range(50):
        detector.update(rng.standard_normal(3))

    detector.reset()
    assert detector.drift_detected is False
    assert len(detector.windows) == 0
    assert len(detector.stats) == 0
    assert detector.total_insertions == 0

    # Feed stationary data after reset — should not drift
    for _ in range(100):
        detector.update(rng.standard_normal(3))
        assert detector.drift_detected is False


def test_scalar_observations():
    """Detector handles scalar (univariate) inputs without error."""
    rng = np.random.default_rng(42)
    detector = MMDEW(gamma=1.0, threshold=None)
    for _ in range(50):
        detector.update(float(rng.standard_normal()))
    assert isinstance(detector.drift_detected, bool)


def test_buffered_bandwidth():
    """With gamma=None, bandwidth is set via median heuristic after buffer fills."""
    rng = np.random.default_rng(42)
    detector = MMDEW(gamma=None, threshold=None)
    assert detector.gamma is None

    for _ in range(100):
        detector.update(rng.standard_normal(3))

    assert detector.gamma is not None
    assert detector.gamma > 0.0


def test_stats_recording():
    """With threshold=None, stats collects max MMD² per step, no detection."""
    rng = np.random.default_rng(42)
    detector = MMDEW(gamma=0.1, threshold=None)

    n_obs = 100
    for _ in range(n_obs):
        detector.update(rng.standard_normal(3))

    assert len(detector.stats) == n_obs
    assert all(isinstance(s, float) for s in detector.stats)
    assert detector.drift_detected is False
