"""Gaussian RBF kernel with median heuristic bandwidth selection."""

from __future__ import annotations

import numpy as np


def gaussian_kernel(
    x: np.ndarray, y: np.ndarray, gamma: float
) -> np.ndarray:
    """Compute the Gaussian RBF kernel k(x, y) = exp(-gamma * ||x - y||^2).

    Handles single observations (returns scalar) and arrays of observations
    (returns an (m, n) Gram matrix).

    Reference: Section 3.1 of Kalinke et al. (2025).

    Parameters
    ----------
    x : array-like
        Observation(s). Shape ``(d,)`` for a single point or ``(m, d)``.
    y : array-like
        Observation(s). Shape ``(d,)`` for a single point or ``(n, d)``.
    gamma : float
        Bandwidth parameter (must be >= 0).

    Returns
    -------
    np.ndarray
        Scalar or ``(m, n)`` matrix of kernel values.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    if x.ndim <= 1 and y.ndim <= 1:
        sq_dist = np.sum((x - y) ** 2)
        return np.exp(-gamma * sq_dist)

    if x.ndim < 2:
        x = x[np.newaxis, :]
    if y.ndim < 2:
        y = y[np.newaxis, :]

    # ||x_i - y_j||^2 = ||x_i||^2 + ||y_j||^2 - 2 * x_i . y_j
    xx = np.sum(x**2, axis=1)[:, np.newaxis]
    yy = np.sum(y**2, axis=1)[np.newaxis, :]
    sq_dists = xx + yy - 2.0 * (x @ y.T)
    np.maximum(sq_dists, 0.0, out=sq_dists)  # numerical safety
    return np.exp(-gamma * sq_dists)


def kernel_sum(X: np.ndarray, Y: np.ndarray, gamma: float) -> float:
    """Sum of kernel values over all observation pairs.

    Computes ``sum_{i,j} k(x_i, y_j)``.  Window samples are small
    (O(log n)), so materialising the Gram matrix is acceptable.

    Reference: Cached XX and XY sums in Lemma 2 of Kalinke et al. (2025).

    Parameters
    ----------
    X : np.ndarray
        Observations, shape ``(m, d)`` or ``(d,)`` for a single point.
    Y : np.ndarray
        Observations, shape ``(n, d)`` or ``(d,)`` for a single point.
    gamma : float
        Kernel bandwidth parameter.

    Returns
    -------
    float
        Scalar sum of all pairwise kernel values.
    """
    return float(np.sum(gaussian_kernel(X, Y, gamma)))


def median_heuristic(X: np.ndarray, max_samples: int = 1000) -> float:
    """Estimate kernel bandwidth via the median heuristic.

    Sets ``gamma = 1 / median(||x_i - x_j||^2)`` over a capped subsample.

    Reference: Section 3.1 of Kalinke et al. (2025).

    Parameters
    ----------
    X : np.ndarray
        Observations, shape ``(N, d)`` or ``(N,)`` for univariate data.
    max_samples : int
        Maximum observations to use (subsampled for efficiency).

    Returns
    -------
    float
        Bandwidth parameter ``gamma > 0``.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, np.newaxis]

    n = len(X)
    if n < 2:
        return 1.0

    if n > max_samples:
        rng = np.random.default_rng(seed=1234)
        idx = rng.choice(n, size=max_samples, replace=False)
        X = X[idx]

    xx = np.sum(X**2, axis=1)
    sq_dists = xx[:, np.newaxis] + xx[np.newaxis, :] - 2.0 * (X @ X.T)
    np.maximum(sq_dists, 0.0, out=sq_dists)

    # Upper triangle (exclude diagonal / zero self-distances)
    med = float(np.median(sq_dists[np.triu_indices(len(X), k=1)]))
    if med <= 0.0:
        return 1.0

    return 1.0 / med
