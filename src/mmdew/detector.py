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
    cooldown : int
        Number of observations to skip detection checks after a confirmed
        drift.  After detection, the pre-change windows are discarded and
        the detector needs time to build a stable reference from the new
        distribution.  Without a cooldown, the noise from small post-
        detection windows can cause false re-detections.  Default is 0
        (no cooldown).  A good value is the number of observations used
        for threshold calibration.
    recalibrate_after_detection : bool
        If *True* (default), automatically recalibrate the threshold at
        the end of each cooldown period using the MMD² stats collected
        during cooldown.  This adapts the threshold to the post-change
        distribution's noise floor, preventing false re-detections.
        Requires ``cooldown`` >= 20 to have enough stats; otherwise
        recalibration is silently skipped.
    min_elements_per_window : int
        Minimum window size before subsampling during merges.
    seed : int
        Random seed for reproducible subsampling.
    """

    _MIN_RECALIBRATION_OBS = 20

    def __init__(
        self,
        gamma: float | None = None,
        threshold: float | None = None,
        confirmation_window: int = 1,
        cooldown: int = 0,
        recalibrate_after_detection: bool = True,
        min_elements_per_window: int = 1,
        seed: int = 1234,
    ) -> None:
        self.gamma = gamma
        self.threshold = threshold
        self.confirmation_window = max(1, confirmation_window)
        self.cooldown = max(0, cooldown)
        self.recalibrate_after_detection = recalibrate_after_detection
        self.min_elements_per_window = min_elements_per_window
        self.rng = np.random.default_rng(seed)
        self.windows: list[_Window] = []
        self.stats: list[float] = []
        self._drift_detected: bool = False
        self._confirm_count: int = 0
        self._candidate_split: int = 0
        self._cooldown_remaining: int = 0
        self._cooldown_stats: list[float] = []
        self._needs_gamma_recal: bool = False
        self._recal_buffer: list[np.ndarray] | None = None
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

        if self._recal_buffer is not None:
            self._recal_buffer.append(x)
            # Do not call _insert() here — windows will be reset when the
            # buffer is full, so any insertions during this phase are
            # discarded.  Worse, _insert() runs change detection with the
            # stale gamma, which can trigger false re-detections that
            # reset the buffer and delay gamma recalibration.
            self._drift_detected = False
            self.stats.append(0.0)
            self.total_insertions += 1
            if len(self._recal_buffer) >= _DEFAULT_BUFFER_SIZE:
                buf = np.array(self._recal_buffer)
                self.gamma = median_heuristic(buf)
                self._recal_buffer = None
                self._needs_gamma_recal = False
                # Reset windows and start threshold-calibration cooldown
                self.windows = []
                self._confirm_count = 0
                self._candidate_split = 0
                self._cooldown_remaining = self.cooldown
                self._cooldown_stats = []
                # Replay buffered observations with the new gamma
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
        """Clear all state, preserving gamma, threshold, confirmation_window, and cooldown."""
        self.windows = []
        self.stats = []
        self._drift_detected = False
        self._confirm_count = 0
        self._candidate_split = 0
        self._cooldown_remaining = 0
        self._cooldown_stats = []
        self._needs_gamma_recal = False
        self._recal_buffer = None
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

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            if self.recalibrate_after_detection:
                self._has_change()  # record real stats, ignore result
                self._cooldown_stats.append(self.stats[-1])
            else:
                self.stats.append(0.0)
            if self._cooldown_remaining == 0 and self.recalibrate_after_detection:
                self._recalibrate()
        else:
            split = self._has_change()
            if split > 0:
                self._confirm_count += 1
                if self._confirm_count == 1:
                    self._candidate_split = split
                if self._confirm_count >= self.confirmation_window:
                    self._drift_detected = True
                    self.windows = self.windows[split:]
                    for w in self.windows:
                        w.XY = w.XY[:-split]
                        w.n_XY = w.n_XY[:-split]
                    self._confirm_count = 0
                    self._candidate_split = 0
                    if self.recalibrate_after_detection:
                        self._needs_gamma_recal = True
                        self._recal_buffer = []
                    else:
                        self._cooldown_remaining = self.cooldown
            else:
                if self._confirm_count > 0:
                    self._confirm_count = 0
                    self._candidate_split = 0
                    self._cleanup_windows()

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

    _MIN_SPLIT_OBS = 10

    def _has_change(self) -> int:
        """Port of reference ``has_change()``, extended with threshold mode.

        Like the reference, computes ``max(MMD²)`` across all splits and
        records it in ``self.stats``.  In threshold mode, returns the split
        position if the max exceeds the threshold; otherwise returns 0.

        Splits where either side has fewer than ``_MIN_SPLIT_OBS`` logical
        observations are skipped.  Singleton and near-singleton splits have
        extremely high variance (MMD² ≈ 1 regardless of the distribution
        when gamma is large) and would inflate the statistic with noise.
        """
        if len(self.windows) < 2:
            self.stats.append(0.0)
            return 0

        max_mmd = 0.0
        best_split = 0
        cum_left = 0
        total = sum(w.length for w in self.windows)
        for split in range(1, len(self.windows)):
            cum_left += self.windows[split - 1].length
            cum_right = total - cum_left
            if cum_left < self._MIN_SPLIT_OBS or cum_right < self._MIN_SPLIT_OBS:
                continue
            stat, _, _, _ = self._mmd_at_position(split)
            if stat > max_mmd:
                max_mmd = stat
                best_split = split

        self.stats.append(max_mmd)

        if self.threshold is not None and max_mmd >= self.threshold:
            return best_split
        return 0

    def _recalibrate(self) -> None:
        """Recalibrate threshold from stats collected during cooldown.

        Uses the 99th percentile of non-zero cooldown stats.  The 99th
        percentile (rather than 95th) is needed because consecutive MMD²
        values are highly autocorrelated — exceedances cluster into runs,
        and a p95 threshold can produce runs exceeding the confirmation
        window on stationary data, causing false re-detections.  Requires
        at least ``_MIN_RECALIBRATION_OBS`` non-zero stats; otherwise the
        existing threshold is kept.
        """
        if self.threshold is None:
            self._cooldown_stats = []
            return
        nonzero = [s for s in self._cooldown_stats if s > 0]
        if len(nonzero) >= self._MIN_RECALIBRATION_OBS:
            self.threshold = round(
                float(np.percentile(nonzero, 99)), 4
            )
        self._cooldown_stats = []

    def _merge(self) -> None:
        """Direct port of reference ``merge()``.

        During confirmation (``_confirm_count > 0``), merges that would
        combine windows from opposite sides of the candidate split are
        blocked.  This prevents the merge cascade from mixing pre-change
        and post-change data, which would dilute the MMD² signal before
        confirmation completes.
        """
        if len(self.windows) < 2:
            return
        X0 = self.windows[-1]
        X1 = self.windows[-2]
        if X1.length != X0.length:
            return
        # Block merges across the candidate split boundary
        if self._confirm_count > 0 and self._candidate_split > 0:
            merge_pos = len(self.windows) - 2
            if merge_pos < self._candidate_split:
                return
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

    def _merge_at(self, pos: int) -> None:
        """Merge windows[pos] into windows[pos-1] at an arbitrary position.

        Unlike ``_merge()`` which only operates on the last two windows,
        this merges at a specific position and updates the XY/n_XY lists
        of all subsequent windows.  Used to clean up stranded equal-size
        pairs left at the confirmation boundary when confirmation resets.
        """
        if pos < 1 or pos >= len(self.windows):
            return
        X0 = self.windows[pos]
        X1 = self.windows[pos - 1]
        if X1.length != X0.length:
            return

        # Standard merge accumulation (same as _merge)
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

        # Update XY/n_XY lists of all windows after the merged position.
        # Each such window had separate entries for X0 and X1; combine them
        # into a single entry for the merged window and remove the extra.
        for idx in range(pos + 1, len(self.windows)):
            w = self.windows[idx]
            k = idx - 1 - pos  # index of X0's entry in w.XY
            w.XY[k + 1] += w.XY[k]
            w.n_XY[k + 1] += w.n_XY[k]
            del w.XY[k]
            del w.n_XY[k]

        self.windows.pop(pos)

        # Cascade: the merged result might match its left neighbor
        if pos >= 2 and self.windows[pos - 2].length == self.windows[pos - 1].length:
            self._merge_at(pos - 1)

    def _cleanup_windows(self) -> None:
        """Merge all consecutive equal-size window pairs.

        Restores the binary invariant (no two adjacent windows with the
        same length) after confirmation boundary protection is lifted.
        Scans right-to-left, restarting after each merge since the merge
        may create new equal-size pairs.
        """
        changed = True
        while changed:
            changed = False
            for i in range(len(self.windows) - 1, 0, -1):
                if self.windows[i].length == self.windows[i - 1].length:
                    self._merge_at(i)
                    changed = True
                    break
