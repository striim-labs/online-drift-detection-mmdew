"""MMDEW drift detector — direct port of the reference implementation.

The core data structures and algorithms (Window, insert, mmd_at_position,
merge, has_change) are ported verbatim from reference/mmdew-original.
Additions: gamma=None median heuristic, threshold parameter for online
detection vs stats-recording mode, and update/drift_detected/reset API.
"""

from __future__ import annotations

import numpy as np

from mmdew.kernel import kernel_sum, median_heuristic

_DEFAULT_BUFFER_SIZE = 50


class _Window:
    """Internal window matching the reference MMDEW Window class.

    Attributes match the reference exactly: elements, length, XX, XY, n_XX,
    n_XY.  XY and n_XY are lists ordered by *reversed* window index (XY[0]
    is the cross-sum with the immediately preceding window).
    """

    def __init__(self, elements, length, XX, XY, n_XX, n_XY):
        self.elements = elements  # shape (s, d) — subsampled observations
        self.length = length      # logical count (doubles on merge)
        self.XX = XX              # accumulated within-window kernel sum
        self.XY = XY              # cross-sums with preceding windows (list)
        self.n_XX = n_XX          # accumulated within-window pair count
        self.n_XY = n_XY          # cross pair counts (list)


class MMDEW:
    """Maximum Mean Discrepancy with Exponential Windows.

    Parameters
    ----------
    gamma : float or None
        Kernel bandwidth.  If *None*, estimated via the median heuristic
        from the first 50 observations.
    threshold : float or None
        Fixed MMD² threshold for online drift detection.  If *None*, the
        detector records ``max(MMD²)`` per step in ``self.stats`` for
        external calibration (no online detection).
    confirmation_window : int
        Number of consecutive threshold exceedances required before
        declaring drift.  Default is 1 (immediate detection, preserving
        legacy behavior).  Higher values require the MMD² signal to stay
        above threshold for multiple steps, filtering out transient spikes.
        Pre-change windows are kept intact during the confirmation period.
    min_elements_per_window : int
        Minimum window size before subsampling during merges.
    seed : int
        Random seed for reproducible subsampling.
    """

    def __init__(
        self,
        gamma: float | None = None,
        threshold: float | None = None,
        confirmation_window: int = 1,
        min_elements_per_window: int = 1,
        seed: int = 1234,
    ) -> None:
        self.gamma = gamma
        self.threshold = threshold
        self.confirmation_window = max(1, confirmation_window)
        self.min_elements_per_window = min_elements_per_window
        self.rng = np.random.default_rng(seed)
        self.windows: list[_Window] = []
        self.stats: list[float] = []
        self._drift_detected: bool = False
        self._confirm_count: int = 0
        self._candidate_split: int = 0
        self.total_insertions: int = 0
        self._init_buffer: list[np.ndarray] | None = (
            [] if gamma is None else None
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, x) -> "MMDEW":
        """Process a single observation."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 0:
            x = x.reshape(1)

        if self._init_buffer is not None:
            self._init_buffer.append(x)
            if len(self._init_buffer) < _DEFAULT_BUFFER_SIZE:
                return self
            buf = np.array(self._init_buffer)
            self.gamma = median_heuristic(buf)
            self._init_buffer = None
            for obs in buf:
                self._insert(obs)
            return self

        self._insert(x)
        return self

    @property
    def drift_detected(self) -> bool:
        """Whether drift was detected at the most recent update."""
        return self._drift_detected

    def reset(self) -> None:
        """Clear all state, preserving gamma, threshold, and confirmation_window."""
        self.windows = []
        self.stats = []
        self._drift_detected = False
        self._confirm_count = 0
        self._candidate_split = 0
        self.total_insertions = 0

    # ------------------------------------------------------------------
    # Internals — direct port of reference MMDEW
    # ------------------------------------------------------------------

    def _k(self, x, y):
        """Kernel sum — replaces reference ``fast_rbf.sum_k``."""
        return kernel_sum(x, y, self.gamma)

    def _insert(self, x: np.ndarray) -> None:
        """Direct port of reference ``insert()``."""
        self.total_insertions += 1
        x0 = np.array(x).reshape(1, -1)

        XY = [self._k(x0, w.elements) for w in reversed(self.windows)]
        X0 = _Window(
            elements=x0,
            length=1,
            XX=self._k(x0, x0),
            XY=XY,
            n_XX=1,
            n_XY=[len(w.elements) for w in reversed(self.windows)],
        )
        self.windows.append(X0)

        self._drift_detected = False
        split = self._has_change()
        if split > 0:
            self._confirm_count += 1
            self._candidate_split = split
            if self._confirm_count >= self.confirmation_window:
                self._drift_detected = True
                self.windows = self.windows[split:]
                for w in self.windows:
                    w.XY = w.XY[:-split]
                    w.n_XY = w.n_XY[:-split]
                self._confirm_count = 0
                self._candidate_split = 0
        else:
            self._confirm_count = 0
            self._candidate_split = 0

        self._merge()

    def _mmd_at_position(self, split: int):
        """Direct port of reference ``mmd_at_position()``."""
        XX = sum(w.XX for w in self.windows[:split])
        XX += sum(2 * xy for w in self.windows[:split] for xy in w.XY[:split])
        n_XX = sum(w.n_XX for w in self.windows[:split])
        n_XX += sum(
            2 * n_xy for w in self.windows[:split] for n_xy in w.n_XY[:split]
        )

        YY = sum(w.XX for w in self.windows[split:])
        YY += sum(
            2 * xy for w in self.windows[split:] for xy in w.XY[:-split]
        )
        n_YY = sum(w.n_XX for w in self.windows[split:])
        n_YY += sum(
            2 * n_xy
            for w in self.windows[split:]
            for n_xy in w.n_XY[:-split]
        )

        XY_val = sum(
            xy for w in self.windows[split:] for xy in w.XY[-split:]
        )
        n_XY = sum(
            n_xy for w in self.windows[split:] for n_xy in w.n_XY[-split:]
        )

        if n_XX == 0 or n_YY == 0 or n_XY == 0:
            return 0.0, 0, 0, 0

        mmd = XX / n_XX + YY / n_YY - 2 * XY_val / n_XY
        return mmd, int(np.sqrt(n_XX)), int(np.sqrt(n_YY)), int(np.sqrt(n_XY))

    def _has_change(self) -> int:
        """Port of reference ``has_change()``, extended with threshold mode.

        Like the reference, computes ``max(MMD²)`` across all splits and
        records it in ``self.stats``.  In threshold mode, returns the split
        position if the max exceeds the threshold; otherwise returns 0.
        """
        if len(self.windows) < 2:
            self.stats.append(0.0)
            return 0

        max_mmd = 0.0
        best_split = 0
        for split in range(1, len(self.windows)):
            stat, _, _, _ = self._mmd_at_position(split)
            if stat > max_mmd:
                max_mmd = stat
                best_split = split

        self.stats.append(max_mmd)

        if self.threshold is not None and max_mmd >= self.threshold:
            return best_split
        return 0

    def _merge(self) -> None:
        """Direct port of reference ``merge()``."""
        if len(self.windows) < 2:
            return
        X0 = self.windows[-1]
        X1 = self.windows[-2]
        if X1.length == X0.length:
            X1.length *= 2
            sample_size = int(np.log2(X1.length))
            if X1.length <= self.min_elements_per_window:
                X1.elements = np.concatenate((X1.elements, X0.elements))
            else:
                X1.elements = self.rng.choice(
                    np.concatenate((X1.elements, X0.elements)),
                    size=sample_size,
                    replace=False,
                )
            X1.XX += X0.XX + 2 * X0.XY[0]
            X1.n_XX += X0.n_XX + 2 * X0.n_XY[0]
            X1.XY = [xy + X0.XY[i + 1] for i, xy in enumerate(X1.XY)]
            X1.n_XY = [
                n_xy + X0.n_XY[i + 1] for i, n_xy in enumerate(X1.n_XY)
            ]
            self.windows = self.windows[:-1]
            self._merge()
