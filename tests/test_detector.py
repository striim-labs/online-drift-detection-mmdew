"""Smoke tests for MMDEW detector stub."""

import pytest

from mmdew import MMDEW


def test_mmdew_instantiation():
    detector = MMDEW(alpha=0.05)
    assert detector.alpha == 0.05
    assert detector.drift_detected is False


def test_mmdew_update_not_implemented():
    detector = MMDEW()
    with pytest.raises(NotImplementedError):
        detector.update(0.5)
