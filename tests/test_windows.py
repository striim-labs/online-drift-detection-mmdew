"""Tests for exponential window data structure (windows.py)."""

import math

import numpy as np
import pytest

from mmdew.kernel import kernel_sum
from mmdew.windows import (
    Window,
    compute_xy_sum,
    create_window,
    merge_windows,
    mmd_at_split,
    threshold,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_xy_sums(windows, gamma):
    """Compute the full pairwise cross-kernel sum matrix for *windows*."""
    L = len(windows)
    xy = [[0.0] * L for _ in range(L)]
    for i in range(L):
        for j in range(i + 1, L):
            val = compute_xy_sum(windows[i], windows[j], gamma)
            xy[i][j] = val
            xy[j][i] = val
    return xy


def _build_window(level, gamma, rng):
    """Recursively build a window at *level* by merging singletons."""
    if level == 0:
        return create_window(rng.standard_normal(3), gamma)
    w1 = _build_window(level - 1, gamma, rng)
    w2 = _build_window(level - 1, gamma, rng)
    return merge_windows(w1, w2, gamma, seed=int(rng.integers(100_000)))


# ---------------------------------------------------------------------------
# Merge correctness
# ---------------------------------------------------------------------------

def test_merge_singleton_windows_xx_sum():
    """Merging two singletons produces consistent xx_sum (hand-computed)."""
    gamma = 1.0
    w1 = create_window(np.array([0.0, 0.0]), gamma)
    w2 = create_window(np.array([1.0, 0.0]), gamma)

    merged = merge_windows(w1, w2, gamma, seed=42)

    assert merged.count == 2
    assert merged.level == 1

    # After subsampling to ceil(log2(2))=1 sample, xx_sum = k(x,x) = 1
    expected_xx = kernel_sum(merged.samples, merged.samples, gamma)
    assert merged.xx_sum == pytest.approx(expected_xx)
    assert len(merged.samples) == 1


def test_merge_level_mismatch_raises():
    """Merging windows at different levels raises ValueError."""
    gamma = 1.0
    w0 = create_window(np.array([0.0]), gamma)
    w1 = merge_windows(
        create_window(np.array([0.0]), gamma),
        create_window(np.array([1.0]), gamma),
        gamma,
    )
    with pytest.raises(ValueError):
        merge_windows(w0, w1, gamma)


# ---------------------------------------------------------------------------
# Cross-kernel sum
# ---------------------------------------------------------------------------

def test_compute_xy_sum_brute_force():
    """compute_xy_sum matches a brute-force loop on singletons."""
    gamma = 1.0
    w1 = create_window(np.array([0.0, 0.0]), gamma)
    w2 = create_window(np.array([1.0, 0.0]), gamma)

    xy = compute_xy_sum(w1, w2, gamma)

    expected = 0.0
    for x in w1.samples:
        for y in w2.samples:
            expected += np.exp(-gamma * np.sum((x - y) ** 2))

    assert xy == pytest.approx(expected)


# ---------------------------------------------------------------------------
# MMD at split
# ---------------------------------------------------------------------------

def test_mmd_identical_distributions_below_threshold():
    """Identical observations across all windows give MMD^2 = 0."""
    gamma = 1.0
    x = np.array([1.0, 2.0, 3.0])
    windows = [create_window(x, gamma) for _ in range(8)]

    xy_sums = _build_xy_sums(windows, gamma)
    split = 4
    mmd_sq = mmd_at_split(windows, split, xy_sums, gamma)

    n_left = sum(len(windows[i].samples) for i in range(split))
    n_right = sum(len(windows[i].samples) for i in range(split, len(windows)))
    thresh = threshold(n_left, n_right, 0.01, len(windows) - 1)

    assert mmd_sq == pytest.approx(0.0, abs=1e-10)
    assert mmd_sq < thresh


def test_mmd_different_distributions_above_threshold():
    """Well-separated clusters produce MMD^2 above the threshold."""
    gamma = 1.0
    n_per_side = 50

    windows = []
    for i in range(n_per_side):
        windows.append(create_window(np.array([0.01 * i]), gamma))
    for i in range(n_per_side):
        windows.append(create_window(np.array([100.0 + 0.01 * i]), gamma))

    xy_sums = _build_xy_sums(windows, gamma)
    split = n_per_side
    mmd_sq = mmd_at_split(windows, split, xy_sums, gamma)

    n_left = n_per_side
    n_right = n_per_side
    thresh = threshold(n_left, n_right, 0.01, len(windows) - 1)

    assert mmd_sq > thresh


# ---------------------------------------------------------------------------
# Threshold monotonicity
# ---------------------------------------------------------------------------

def test_threshold_decreases_with_sample_size():
    """Threshold should decrease as sample sizes grow."""
    alpha = 0.01
    num_splits = 5

    prev = threshold(10, 10, alpha, num_splits)
    for n in [50, 100, 500, 1000]:
        curr = threshold(n, n, alpha, num_splits)
        assert curr < prev
        prev = curr


# ---------------------------------------------------------------------------
# Subsampling
# ---------------------------------------------------------------------------

def test_subsampling_preserves_count_reduces_samples():
    """After several merges, count >> len(samples)."""
    gamma = 1.0
    rng = np.random.default_rng(42)

    w = _build_window(5, gamma, rng)

    assert w.count == 32
    assert w.level == 5
    assert len(w.samples) == math.ceil(math.log2(32))  # 5
    assert len(w.samples) < w.count
