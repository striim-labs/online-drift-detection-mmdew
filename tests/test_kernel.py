"""Tests for Gaussian kernel and median heuristic (kernel.py)."""

import numpy as np
import pytest

from mmdew.kernel import gaussian_kernel, kernel_sum, median_heuristic


def test_kernel_sum_matches_brute_force():
    """kernel_sum on a 2×2 example matches a brute-force double loop."""
    X = np.array([[0.0, 0.0], [1.0, 0.0]])
    Y = np.array([[0.0, 1.0], [1.0, 1.0]])
    gamma = 1.0

    expected = 0.0
    for x in X:
        for y in Y:
            expected += np.exp(-gamma * np.sum((x - y) ** 2))

    result = kernel_sum(X, Y, gamma)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_median_heuristic_positive_and_order_invariant():
    """median_heuristic returns a positive scalar, invariant to row order."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((50, 3))

    gamma1 = median_heuristic(X)
    assert gamma1 > 0

    perm = rng.permutation(len(X))
    gamma2 = median_heuristic(X[perm])
    np.testing.assert_allclose(gamma1, gamma2)


def test_gaussian_kernel_gamma_zero():
    """With gamma=0 the kernel degenerates to 1 for any pair."""
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([4.0, 5.0, 6.0])
    result = gaussian_kernel(x, y, gamma=0.0)
    np.testing.assert_allclose(result, 1.0)

    # Also works on 2-D arrays
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    Y = np.array([[5.0, 6.0]])
    gram = gaussian_kernel(X, Y, gamma=0.0)
    np.testing.assert_allclose(gram, np.ones((2, 1)))
