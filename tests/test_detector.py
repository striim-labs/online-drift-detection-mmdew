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


def test_confirmation_window_high_still_detects_permanent_shift():
    """Even with confirmation_window=50, a permanent shift must be detected.

    Regression test: without merge-boundary protection, the merge cascade
    mixes pre-change and post-change windows during the confirmation period,
    diluting the MMD² signal below threshold before 50 confirmations accumulate.
    """
    rng = np.random.default_rng(42)
    detector = MMDEW(gamma=0.005, threshold=0.2, confirmation_window=50)

    for _ in range(100):
        detector.update(rng.standard_normal(3))

    detected = False
    for _ in range(500):
        detector.update(rng.standard_normal(3) + 5.0)
        if detector.drift_detected:
            detected = True
            break

    assert detected, (
        "Permanent shift must be detected even with confirmation_window=50"
    )


def test_confirmation_window_no_stranded_windows():
    """Window count must stay O(log t) after detection with a high
    confirmation window.

    Regression test: without boundary cleanup, stranded equal-size window
    pairs accumulate at old boundary positions, inflating the window count.
    After detection (and the post-detection monitoring period), the window
    count should return to a normal logarithmic level.
    """
    rng = np.random.default_rng(42)
    # Strong signal that will be detected even with confirmation_window=50
    detector = MMDEW(gamma=0.005, threshold=0.2, confirmation_window=50)

    for _ in range(100):
        detector.update(rng.standard_normal(3))

    detected = False
    for _ in range(500):
        detector.update(rng.standard_normal(3) + 5.0)
        if detector.drift_detected:
            detected = True
            break

    assert detected, "Should detect drift before checking window count"

    # Feed more data after detection — windows should be clean
    for _ in range(200):
        detector.update(rng.standard_normal(3) + 5.0)

    import math
    max_expected = 3 * math.ceil(math.log2(detector.total_insertions + 1))
    assert len(detector.windows) <= max_expected, (
        f"Window count {len(detector.windows)} exceeds 3·log₂(t) = {max_expected}; "
        f"stranded windows are not being cleaned up"
    )


def test_cooldown_prevents_redetection():
    """Cooldown suppresses false re-detections after a confirmed drift.

    Without cooldown, a sharp gamma on post-detection data produces noisy
    MMD² estimates that exceed the pre-change-calibrated threshold, causing
    repeated false detections.
    """
    # High gamma produces noisy post-detection estimates that cause
    # false re-detections (the user's newest-2.png scenario).
    rng = np.random.default_rng(42)
    det_no_cd = MMDEW(gamma=1.0, threshold=0.3, confirmation_window=1, cooldown=0,
                      recalibrate_after_detection=False)
    for _ in range(100):
        det_no_cd.update(rng.standard_normal(1))
    rng_post = np.random.default_rng(99)
    detections_no_cd = 0
    for _ in range(500):
        det_no_cd.update(rng_post.standard_normal(1) * 3.0)
        if det_no_cd.drift_detected:
            detections_no_cd += 1

    # With cooldown — should have fewer detections
    rng2 = np.random.default_rng(42)
    det_cd = MMDEW(gamma=1.0, threshold=0.3, confirmation_window=1, cooldown=300,
                   recalibrate_after_detection=False)
    for _ in range(100):
        det_cd.update(rng2.standard_normal(1))
    rng_post2 = np.random.default_rng(99)
    detections_cd = 0
    for _ in range(500):
        det_cd.update(rng_post2.standard_normal(1) * 3.0)
        if det_cd.drift_detected:
            detections_cd += 1

    assert detections_cd < detections_no_cd, (
        f"Cooldown should reduce re-detections: "
        f"got {detections_cd} with cooldown vs {detections_no_cd} without"
    )


# ── Threshold recalibration tests ────────────────────────────────────────


def test_recalibration_updates_threshold():
    """After detection + two cooldowns (gamma then threshold), threshold
    is recalibrated from cooldown stats."""
    rng = np.random.default_rng(42)
    original_threshold = 0.3
    det = MMDEW(gamma=1.0, threshold=original_threshold,
                cooldown=100, recalibrate_after_detection=True)

    for _ in range(100):
        det.update(rng.standard_normal(1))
    # Need enough data for: detection + cooldown1 (gamma) + cooldown2 (threshold)
    for _ in range(400):
        det.update(rng.standard_normal(1) * 3.0)

    assert det.threshold != original_threshold, (
        "Threshold should be recalibrated after cooldown"
    )
    assert det.threshold > 0, "Recalibrated threshold must be positive"


def test_recalibration_updates_gamma_and_threshold():
    """Recalibration should update both gamma and threshold for the new distribution."""
    rng = np.random.default_rng(42)
    original_gamma = 1.0
    original_threshold = 0.3
    det = MMDEW(gamma=original_gamma, threshold=original_threshold,
                cooldown=100, recalibrate_after_detection=True)

    for _ in range(100):
        det.update(rng.standard_normal(1))
    for _ in range(300):
        det.update(rng.standard_normal(1) * 3.0)

    # Both should have been updated after detection + cooldown
    assert det.gamma != original_gamma, (
        "Gamma should be recalibrated for the post-change distribution"
    )
    assert det.threshold != original_threshold, (
        "Threshold should be recalibrated for the post-change distribution"
    )
    # Gamma should decrease (post-change data has wider spread)
    assert det.gamma < original_gamma, (
        f"Gamma should decrease for wider distribution: {det.gamma} vs {original_gamma}"
    )


def test_recalibration_skipped_with_short_cooldown():
    """Recalibration is skipped when cooldown < _MIN_RECALIBRATION_OBS."""
    rng = np.random.default_rng(42)
    original_threshold = 0.3
    det = MMDEW(gamma=1.0, threshold=original_threshold,
                cooldown=10, recalibrate_after_detection=True)

    for _ in range(100):
        det.update(rng.standard_normal(1))
    for _ in range(200):
        det.update(rng.standard_normal(1) * 3.0)

    assert det.threshold == original_threshold, (
        "Threshold should not change when cooldown is too short for recalibration"
    )


def test_no_false_redetections_after_distribution_change():
    """Normal→Uniform must produce exactly one detection, not repeated
    false re-detections after recalibration.

    Regression test: with p95 recalibration threshold and the high
    autocorrelation of MMD² stats, stationary Uniform data could produce
    runs of 20+ consecutive exceedances, triggering false re-detections.
    The fix uses p99 for post-detection recalibration.
    """
    rng = np.random.default_rng(42)
    n_pre = 2500
    n_post = 2500
    pre_data = rng.standard_normal((n_pre, 1))
    post_data = rng.uniform(-4, 4, size=(n_post, 1))
    data = np.concatenate([pre_data, post_data])

    # Calibrate threshold from stationary pre-change data (p95)
    cal = MMDEW(gamma=None, threshold=None, seed=99)
    for x in pre_data:
        cal.update(x)
    nonzero = [s for s in cal.stats if s > 0]
    threshold = float(np.percentile(nonzero, 95))

    det = MMDEW(
        gamma=None, threshold=threshold,
        confirmation_window=20, cooldown=500,
        recalibrate_after_detection=True, seed=42,
    )
    detections = []
    for x in data:
        det.update(x)
        if det.drift_detected:
            detections.append(det.total_insertions)

    assert len(detections) == 1, (
        f"Expected exactly 1 detection (the real drift), got {len(detections)} "
        f"at {detections}. False re-detections indicate recalibration threshold "
        f"is too aggressive for the post-change noise floor."
    )
    assert detections[0] > n_pre, (
        f"Detection at {detections[0]} is before the change point {n_pre}"
    )


def test_recal_buffer_does_not_redetect():
    """During gamma recalibration (50-obs buffer phase), the detector
    must not report drift — the stale gamma makes detection unreliable
    and the windows will be reset anyway.
    """
    rng = np.random.default_rng(42)
    det = MMDEW(gamma=0.005, threshold=0.2,
                confirmation_window=1, cooldown=500,
                recalibrate_after_detection=True)

    for _ in range(100):
        det.update(rng.standard_normal(3))

    # Trigger detection with a large shift
    detected = False
    for _ in range(100):
        det.update(rng.standard_normal(3) + 5.0)
        if det.drift_detected:
            detected = True
            break

    assert detected, "Should detect the shift"

    # During the next 50 observations (recal buffer phase), no detection
    for i in range(50):
        det.update(rng.standard_normal(3) + 5.0)
        assert det.drift_detected is False, (
            f"Detection at step {i} during gamma recal buffer phase"
        )
