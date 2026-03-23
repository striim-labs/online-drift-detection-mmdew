"""Session state management for the MMDEW Streamlit demo."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import streamlit as st
from sklearn.decomposition import PCA

from mmdew import MMDEW
from mmdew.demo.data_generators import StreamData


@dataclass
class DemoState:
    """All mutable state for one demo session."""

    detector: MMDEW
    stream: StreamData
    cursor: int = 0
    drift_events: list[int] = field(default_factory=list)
    is_running: bool = False
    pca_1d: np.ndarray | None = None

    @property
    def n_total(self) -> int:
        return len(self.stream.data)

    @property
    def finished(self) -> bool:
        return self.cursor >= self.n_total


def _compute_pca(data: np.ndarray) -> np.ndarray:
    """Project multivariate data to 1D via PCA."""
    if data.shape[1] == 1:
        return data[:, 0]
    pca = PCA(n_components=1)
    return pca.fit_transform(data).ravel()


def init_state(
    stream: StreamData,
    gamma: float | None,
    threshold: float,
    confirmation_window: int = 1,
    cooldown: int = 0,
    recalibrate_after_detection: bool = True,
    seed: int = 42,
) -> DemoState:
    """Create a fresh DemoState and store it in session_state."""
    detector = MMDEW(
        gamma=gamma, threshold=threshold,
        confirmation_window=confirmation_window, cooldown=cooldown,
        recalibrate_after_detection=recalibrate_after_detection,
        seed=seed,
    )
    pca_1d = _compute_pca(stream.data)
    state = DemoState(
        detector=detector,
        stream=stream,
        pca_1d=pca_1d,
    )
    st.session_state["demo"] = state
    return state


def get_state() -> DemoState | None:
    """Retrieve the current DemoState, or None if not initialized."""
    return st.session_state.get("demo")


def advance(state: DemoState, n_steps: int) -> None:
    """Advance the stream by n_steps, feeding each observation to the detector."""
    for _ in range(n_steps):
        if state.cursor >= state.n_total:
            state.is_running = False
            break
        x = state.stream.data[state.cursor]
        state.detector.update(x)
        state.cursor += 1
        if state.detector.drift_detected:
            state.drift_events.append(state.cursor)
