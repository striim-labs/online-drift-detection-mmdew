"""MMDEW Interactive Drift Detection Demo — Streamlit entry point.

Run with:  uv run streamlit run src/mmdew/demo/app.py
"""

from __future__ import annotations

import time

import numpy as np
import streamlit as st

from mmdew import MMDEW
from mmdew.demo.data_generators import (
    DISTRIBUTIONS,
    DRIFT_TYPES,
    generate_synthetic,
    load_har,
)
from mmdew.demo.state import DemoState, advance, get_state, init_state
from mmdew.demo.charts import build_mmd_figure, build_metrics, build_timeseries_figure

st.set_page_config(
    page_title="MMDEW Drift Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _calibrate_threshold(
    data: np.ndarray, gamma: float | None, n_obs: int = 2500, seed: int = 99,
) -> float:
    """Run the detector on stationary data and return a safe threshold.

    Uses the 99th percentile of observed MMD² on stationary data, scaled
    by 1.5x for margin.  Percentile-based calibration is robust to the
    singleton-split outliers that inflate the max (with high gamma, a
    singleton split gives MMD² ≈ 1.0 regardless of the distribution).
    """
    det = MMDEW(gamma=gamma, threshold=None, seed=seed)
    use = min(n_obs, len(data))
    for i in range(use):
        det.update(data[i])
    nonzero = [s for s in det.stats if s > 0]
    if not nonzero:
        return 0.20
    return round(float(np.percentile(nonzero, 95)) * 1.0, 4)


# ── Sidebar ───────────────────────────────────────────────────────────────

st.sidebar.title("MMDEW Drift Detection")

data_source = st.sidebar.radio("Data Source", ["Synthetic", "HAR Dataset"], horizontal=True)

# --- Synthetic settings ---
if data_source == "Synthetic":
    st.sidebar.subheader("Stream Settings")
    dims = st.sidebar.slider("Dimensions", 1, 20, 1)
    pre_dist = st.sidebar.selectbox("Pre-change distribution", DISTRIBUTIONS, index=0)
    n_total = st.sidebar.slider("Total observations", 200, 10000, 5000, step=100)
    change_at = st.sidebar.slider("Change point at", 50, n_total - 50, 2500, step=10)

    st.sidebar.subheader("Drift Injection")
    drift_type = st.sidebar.selectbox("Drift type", DRIFT_TYPES, index=1)

    delta = 3.0
    variance_factor = 3.0
    target_dist = "Uniform"
    freq = 0.1
    gradual = False

    if drift_type == "Mean Shift":
        delta = st.sidebar.slider("Shift delta", -10.0, 10.0, 3.0, step=0.5)
    elif drift_type == "Variance Change":
        variance_factor = st.sidebar.slider("Variance factor", 0.1, 10.0, 3.0, step=0.1)
    elif drift_type == "Distribution Change":
        target_dist = st.sidebar.selectbox("Target distribution", DISTRIBUTIONS, index=1)
    elif drift_type == "Periodicity":
        freq = st.sidebar.slider("Frequency", 0.01, 0.5, 0.1, step=0.01)

    revert_after = 0
    if drift_type != "None":
        gradual = st.sidebar.toggle("Gradual drift", value=False)
        transient = st.sidebar.toggle("Transient drift (revert)", value=False)
        if transient:
            revert_after = st.sidebar.slider(
                "Revert after N obs", 5, 200, 30, step=5,
                help="Distribution reverts to pre-change after this many observations",
            )

    st.sidebar.subheader("Paper Presets")
    preset_col1, preset_col2 = st.sidebar.columns(2)
    preset_normal_unif = preset_col1.button("N\u2192Unif \u03ba=513", use_container_width=True)
    preset_normal_lap = preset_col2.button("N\u2192Lap \u03ba=1025", use_container_width=True)
    preset_normal_mix = preset_col1.button("N\u2192Mix \u03ba=513", use_container_width=True)
else:
    # Defaults for HAR (not used in sidebar, but needed for variable scope)
    dims = 1
    pre_dist = "Normal"
    n_total = 1000
    change_at = 500
    drift_type = "None"
    delta = 3.0
    variance_factor = 3.0
    target_dist = "Uniform"
    freq = 0.1
    gradual = False
    revert_after = 0
    preset_normal_unif = False
    preset_normal_lap = False
    preset_normal_mix = False

# --- Detector settings ---
st.sidebar.subheader("Detector")
gamma_mode = st.sidebar.selectbox("Gamma (\u03b3)", ["Auto (median heuristic)", "Manual"])
if gamma_mode == "Manual":
    gamma_val: float | None = st.sidebar.number_input(
        "Gamma value", 0.001, 10.0, 0.01, step=0.005, format="%.4f",
    )
else:
    gamma_val = None

confirmation_window = st.sidebar.slider("Confirmation window", 1, 50, 20)
cooldown = st.sidebar.slider("Cooldown after detection", 0, 500, 500, step=10,
                             help="Steps to skip detection after a confirmed drift")
recalibrate = st.sidebar.toggle(
    "Recalibrate threshold after detection", value=True,
    help="Automatically adjust threshold from post-detection data after cooldown",
)

# Threshold with auto-calibrate
thresh_col, calib_col = st.sidebar.columns([3, 1])
threshold = thresh_col.number_input(
    "Threshold", 0.001, 5.0, st.session_state.get("threshold", 0.20), step=0.01, format="%.4f",
)
calibrate_btn = calib_col.button("\u2699 Auto", help="Auto-calibrate threshold from stationary data")

# --- Playback ---
st.sidebar.subheader("Playback")
speed = st.sidebar.slider("Observations per step", 1, 100, 50)
ctrl_cols = st.sidebar.columns(3)
step_btn = ctrl_cols[0].button("Step", use_container_width=True)
run_btn = ctrl_cols[1].button("Run", use_container_width=True)
reset_btn = ctrl_cols[2].button("Reset", use_container_width=True)

# ── Data generation / state init ──────────────────────────────────────────

def _build_config_key() -> str:
    """Create a hashable key from the current sidebar configuration."""
    if data_source == "Synthetic":
        return (
            f"syn|{dims}|{pre_dist}|{n_total}|{change_at}|{drift_type}|"
            f"{delta}|{variance_factor}|{target_dist}|{freq}|{gradual}|{revert_after}|"
            f"{gamma_mode}|{gamma_val}|{threshold}|{confirmation_window}|{cooldown}|{recalibrate}"
        )
    return f"har|{gamma_mode}|{gamma_val}|{threshold}|{confirmation_window}|{cooldown}|{recalibrate}"


def _make_synthetic_stream():
    return generate_synthetic(
        n_total=n_total, dims=dims, pre_dist=pre_dist,
        drift_type=drift_type, change_at=change_at,
        delta=delta, variance_factor=variance_factor,
        target_dist=target_dist, freq=freq, gradual=gradual,
        revert_after=revert_after,
    )


def _apply_preset(total: int, cp: int, dist: str):
    """Apply a paper-preset configuration by rebuilding state."""
    stream = generate_synthetic(
        n_total=total, dims=5, pre_dist="Normal",
        drift_type="Distribution Change", change_at=cp,
        target_dist=dist, seed=42,
    )
    return init_state(stream, gamma=gamma_val, threshold=threshold,
                      confirmation_window=confirmation_window, cooldown=cooldown,
                      recalibrate_after_detection=recalibrate)


# Handle auto-calibration (on button click or first load)
_needs_calibration = calibrate_btn or "threshold" not in st.session_state
if _needs_calibration:
    if data_source == "Synthetic":
        cal_stream = generate_synthetic(
            n_total=change_at, dims=dims, pre_dist=pre_dist,
            drift_type="None",
        )
    else:
        cal_stream = load_har()
        if cal_stream is None:
            st.sidebar.error("HAR data not found")
            st.stop()
    suggested = _calibrate_threshold(cal_stream.data, gamma_val)
    st.session_state["threshold"] = suggested
    threshold = suggested
    if calibrate_btn:
        st.sidebar.success(f"Threshold calibrated to {suggested:.4f}")
    st.rerun()

# Handle presets
if data_source == "Synthetic":
    if preset_normal_unif:
        state = _apply_preset(1026, 513, "Uniform")
    elif preset_normal_lap:
        state = _apply_preset(2050, 1025, "Laplace")
    elif preset_normal_mix:
        state = _apply_preset(1026, 513, "Mixed")
    else:
        state = get_state()
else:
    state = get_state()

# Check if config changed or first load
config_key = _build_config_key()
if state is None or st.session_state.get("config_key") != config_key:
    if data_source == "Synthetic":
        stream = _make_synthetic_stream()
    else:
        stream = load_har()
        if stream is None:
            st.error(
                "HAR dataset not found. Run:\n\n"
                "```\nuv run python scripts/download_har.py\n```"
            )
            st.stop()
    state = init_state(stream, gamma=gamma_val, threshold=threshold,
                       confirmation_window=confirmation_window, cooldown=cooldown,
                      recalibrate_after_detection=recalibrate)
    st.session_state["config_key"] = config_key

# Handle reset
if reset_btn:
    if data_source == "Synthetic":
        stream = _make_synthetic_stream()
    else:
        stream = load_har()
        if stream is None:
            st.stop()
    state = init_state(stream, gamma=gamma_val, threshold=threshold,
                       confirmation_window=confirmation_window, cooldown=cooldown,
                      recalibrate_after_detection=recalibrate)
    st.session_state["config_key"] = config_key

# Handle run/pause
if run_btn:
    state.is_running = not state.is_running

# Handle step
if step_btn and not state.finished:
    advance(state, speed)

# Auto-play advance
if state.is_running and not state.finished:
    advance(state, speed)

# ── Main area ─────────────────────────────────────────────────────────────

# Dimension selector for multivariate data
d = state.stream.data.shape[1]
if d > 1:
    view_options = ["PCA-1"] + [f"Dim {i}" for i in range(min(d, 10))]
    view_choice = st.selectbox("View", view_options, index=0, label_visibility="collapsed")
    if view_choice == "PCA-1":
        display_data = state.pca_1d
    else:
        dim_idx = int(view_choice.split(" ")[1])
        display_data = state.stream.data[:, dim_idx]
else:
    display_data = state.stream.data[:, 0]

# Find injection points and revert points from stream metadata
injection_points = list(np.where(state.stream.change_points)[0])
revert_points = (
    list(np.where(state.stream.revert_points)[0])
    if state.stream.revert_points is not None else None
)

# Time series chart
ts_fig = build_timeseries_figure(
    display_data, state.cursor, injection_points, state.drift_events,
    revert_points=revert_points,
)
st.plotly_chart(ts_fig, width="stretch", key="ts_chart")

# MMD^2 chart + metrics
col_mmd, col_metrics = st.columns([3, 2])

with col_mmd:
    mmd_fig = build_mmd_figure(
        state.detector.stats, state.detector.threshold, state.drift_events, state.cursor,
    )
    st.plotly_chart(mmd_fig, width="stretch", key="mmd_chart")

with col_metrics:
    # Alert banner
    if state.detector.drift_detected:
        st.error("DRIFT DETECTED")
    elif state.detector._cooldown_remaining > 0:
        st.info(f"Cooldown ({state.detector._cooldown_remaining} steps remaining)")
    elif state.detector._confirm_count > 0:
        cw = state.detector.confirmation_window
        cc = state.detector._confirm_count
        st.warning(f"Candidate drift ({cc}/{cw} confirmations)")
    elif state.cursor > 0 and state.detector.stats:
        ratio = state.detector.stats[-1] / threshold if threshold > 0 else 0
        if ratio > 0.7:
            st.warning(f"MMD\u00b2 at {ratio:.0%} of threshold")
        else:
            st.success("Normal")
    else:
        st.info("Waiting for data...")

    metrics = build_metrics(
        cursor=state.cursor,
        stats=state.detector.stats,
        n_windows=len(state.detector.windows),
        gamma=state.detector.gamma,
        drift_events=state.drift_events,
        injection_point=injection_points[0] if injection_points else None,
    )
    for label, value in metrics.items():
        st.metric(label, value)

# Progress bar
if state.n_total > 0:
    st.progress(state.cursor / state.n_total, text=f"{state.cursor}/{state.n_total} observations")

# Auto-play rerun
if state.is_running and not state.finished:
    time.sleep(0.05)
    st.rerun()
