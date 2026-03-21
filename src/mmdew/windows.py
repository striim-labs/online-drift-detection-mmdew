"""Exponential window data structure for streaming MMD computation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mmdew.kernel import kernel_sum


@dataclass
class Window:
    """A single exponential window with cached within-window kernel sum.

    Attributes
    ----------
    samples : np.ndarray
        Subsampled observations, shape ``(s, d)``.
    xx_sum : float
        Within-window kernel sum ``sum_{i,j} k(x_i, x_j)`` over *samples*.
    count : int
        Logical number of observations (>= ``len(samples)`` after merges).
    level : int
        Level in the binary representation (0 for singletons).
    """

    samples: np.ndarray
    xx_sum: float
    count: int
    level: int


def create_window(x: np.ndarray, gamma: float) -> Window:
    """Create a singleton window B_0 from a single observation.

    For a Gaussian kernel, ``k(x, x) = 1``, so ``xx_sum = 1``.

    Reference: Algorithm 1, line 3 of Kalinke et al. (2025).

    Parameters
    ----------
    x : array-like
        A single observation (scalar or vector).
    gamma : float
        Kernel bandwidth parameter.

    Returns
    -------
    Window
        Singleton window at level 0.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 0:
        x = x.reshape(1)
    samples = x.reshape(1, -1)
    xx = kernel_sum(samples, samples, gamma)
    return Window(samples=samples, xx_sum=xx, count=1, level=0)


def merge_windows(
    w1: Window,
    w2: Window,
    gamma: float,
    seed: int | None = None,
) -> Window:
    """Merge two equal-level windows into a higher-level window.

    Combines samples, subsamples to ``ceil(log2(new_count))``, and
    recomputes ``xx_sum`` on the merged samples.

    Reference: Lemma 2 and Proposition 3 of Kalinke et al. (2025).

    Parameters
    ----------
    w1, w2 : Window
        Windows at the same level.
    gamma : float
        Kernel bandwidth parameter.
    seed : int or None
        Random seed for reproducible subsampling.

    Returns
    -------
    Window
        Merged window at ``level + 1``.

    Raises
    ------
    ValueError
        If *w1* and *w2* have different levels.
    """
    if w1.level != w2.level:
        raise ValueError(
            f"Cannot merge windows at different levels: {w1.level} vs {w2.level}"
        )

    new_count = w1.count + w2.count
    new_level = w1.level + 1
    combined = np.vstack([w1.samples, w2.samples])

    target_size = max(1, math.ceil(math.log2(new_count)))
    if len(combined) > target_size:
        rng = np.random.default_rng(seed=seed)
        idx = rng.choice(len(combined), size=target_size, replace=False)
        samples = combined[idx]
    else:
        samples = combined

    xx = kernel_sum(samples, samples, gamma)
    return Window(samples=samples, xx_sum=xx, count=new_count, level=new_level)


def compute_xy_sum(w1: Window, w2: Window, gamma: float) -> float:
    """Cross-kernel sum between two windows' samples.

    Returns ``sum_{i,j} k(x_i, y_j)`` for ``x_i`` in *w1* and ``y_j`` in *w2*.

    Reference: Proposition 2 of Kalinke et al. (2025).

    Parameters
    ----------
    w1, w2 : Window
        Two windows.
    gamma : float
        Kernel bandwidth parameter.

    Returns
    -------
    float
        Sum of kernel values across all sample pairs.
    """
    return kernel_sum(w1.samples, w2.samples, gamma)


def mmd_at_split(
    windows: list[Window],
    split_idx: int,
    xy_sums: list[list[float]],
    gamma: float,
) -> float:
    """Compute the MMD^2 statistic at a given split position.

    Splits the window list into left ``windows[:split_idx]`` and right
    ``windows[split_idx:]`` and computes::

        MMD^2 = XX_total / m^2  +  YY_total / n^2  -  2 * XY_total / (m * n)

    using cached within-window XX sums and precomputed cross-window XY sums.

    Reference: Proposition 2 of Kalinke et al. (2025).

    Parameters
    ----------
    windows : list[Window]
        Active windows ordered oldest-to-newest.
    split_idx : int
        Split position (1 <= split_idx <= len(windows) - 1).
    xy_sums : list[list[float]]
        ``xy_sums[i][j]`` is the kernel sum between ``windows[i]`` and
        ``windows[j]`` samples (symmetric; diagonal unused).
    gamma : float
        Kernel bandwidth (unused when *xy_sums* are precomputed; kept for
        API consistency with the detector).

    Returns
    -------
    float
        The biased MMD^2 statistic at the split.
    """
    L = len(windows)
    s = split_idx

    m = sum(len(windows[i].samples) for i in range(s))
    n = sum(len(windows[i].samples) for i in range(s, L))

    if m == 0 or n == 0:
        return 0.0

    # Within-left kernel total
    xx_total = sum(windows[i].xx_sum for i in range(s))
    for i in range(s):
        for j in range(i + 1, s):
            xx_total += 2.0 * xy_sums[i][j]

    # Within-right kernel total
    yy_total = sum(windows[i].xx_sum for i in range(s, L))
    for i in range(s, L):
        for j in range(i + 1, L):
            yy_total += 2.0 * xy_sums[i][j]

    # Cross kernel total
    xy_total = 0.0
    for i in range(s):
        for j in range(s, L):
            xy_total += xy_sums[i][j]

    return float(xx_total / (m * m) + yy_total / (n * n) - 2.0 * xy_total / (m * n))


def threshold(
    n_left: int,
    n_right: int,
    alpha: float,
    num_splits: int,
) -> float:
    """Distribution-free threshold for the MMD^2 test.

    Returns the squared threshold ``epsilon_alpha^2`` derived from
    McDiarmid's inequality with Bonferroni correction::

        epsilon_alpha = sqrt(K/m + K/n) + sqrt(2K(m+n) ln(num_splits/alpha) / (mn))

    where ``K = 1`` (Gaussian kernel is bounded by 1).

    Reference: Proposition 1 of Kalinke et al. (2025).

    Parameters
    ----------
    n_left : int
        Number of samples on the left side of the split.
    n_right : int
        Number of samples on the right side of the split.
    alpha : float
        Significance level (before Bonferroni correction).
    num_splits : int
        Number of simultaneous split tests (Bonferroni divisor).

    Returns
    -------
    float
        Squared threshold.  Drift is detected when ``MMD^2 >= threshold``.
    """
    K = 1.0  # Gaussian kernel is bounded by 1
    m = max(n_left, 1)
    n = max(n_right, 1)

    alpha_corrected = alpha / max(num_splits, 1)

    eps = math.sqrt(K / m + K / n) + math.sqrt(
        2.0 * K * (m + n) * math.log(1.0 / alpha_corrected) / (m * n)
    )
    return eps * eps
