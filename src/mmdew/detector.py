"""MMDEW drift detector with River-compatible interface."""

import numpy as np


class MMDEW:
    """Maximum Mean Discrepancy with Exponential Windows.

    A non-parametric, distribution-free change detector for multivariate
    streaming data. Compatible with River's DriftDetector interface.

    Parameters
    ----------
    alpha : float
        Significance level for the hypothesis test. Lower values reduce
        false positives but increase detection delay.
    """

    def __init__(self, alpha: float = 0.01) -> None:
        self.alpha = alpha
        self._drift_detected = False

    def update(self, x) -> "MMDEW":
        """Process a single observation.

        Parameters
        ----------
        x : array-like
            A single observation (scalar or vector).

        Returns
        -------
        self
        """
        raise NotImplementedError

    @property
    def drift_detected(self) -> bool:
        """Whether drift has been detected at the current time step."""
        return self._drift_detected
