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


# ── Confirmation window tests ────────────────────────────────────────────


def test_confirmation_window_1_preserves_behavior():
    """confirmation_window=1 (default) gives identical results to legacy."""
    rng = np.random.default_rng(42)
    detector = MMDEW(gamma=0.005, threshold=0.2, confirmation_window=1)

    for _ in range(100):
        detector.update(rng.standard_normal(3))
        assert detector.drift_detected is False

    detected = False
    for _ in range(100):
        detector.update(rng.standard_normal(3) + 5.0)
        if detector.drift_detected:
            detected = True
            break

    assert detected, "confirmation_window=1 should detect drift same as default"


def test_confirmation_window_delays_detection():
    """confirmation_window=5 delays detection by ~5 steps on permanent shift."""
    rng1 = np.random.default_rng(42)
    rng5 = np.random.default_rng(42)

    det1 = MMDEW(gamma=0.005, threshold=0.2, confirmation_window=1)
    det5 = MMDEW(gamma=0.005, threshold=0.2, confirmation_window=5)

    # Feed identical data to both detectors
    data_pre = rng1.standard_normal((100, 3))
    data_post = rng1.standard_normal((100, 3)) + 5.0
    all_data = np.concatenate([data_pre, data_post])

    detect_step_1 = None
    detect_step_5 = None

    for i, x in enumerate(all_data):
        det1.update(x)
        det5.update(x)
        if detect_step_1 is None and det1.drift_detected:
            detect_step_1 = i
        if detect_step_5 is None and det5.drift_detected:
            detect_step_5 = i

    assert detect_step_1 is not None, "confirmation_window=1 must detect"
    assert detect_step_5 is not None, "confirmation_window=5 must detect"
    assert detect_step_5 > detect_step_1, (
        f"confirmation_window=5 should detect later "
        f"(step {detect_step_5}) than =1 (step {detect_step_1})"
    )


def test_confirmation_window_filters_transient_spike():
    """A transient spike (few shifted obs then revert) must NOT trigger with
    confirmation_window=10."""
    rng = np.random.default_rng(42)
    detector = MMDEW(gamma=0.005, threshold=0.2, confirmation_window=10)

    # 100 stationary observations to build reference
    for _ in range(100):
        detector.update(rng.standard_normal(3))

    # 3 shifted observations (transient spike)
    for _ in range(3):
        detector.update(rng.standard_normal(3) + 5.0)
        assert detector.drift_detected is False, "Transient spike should not trigger"

    # 200 stationary observations — confirm count should have reset
    for _ in range(200):
        detector.update(rng.standard_normal(3))
        assert detector.drift_detected is False, (
            "After transient spike reverts, no drift should be detected"
        )
