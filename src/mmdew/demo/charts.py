"""Plotly figure builders for the MMDEW demo."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

# Shared layout settings
_LAYOUT = dict(
    template="plotly_white",
    margin=dict(l=50, r=20, t=40, b=40),
    hovermode="x unified",
)


def build_timeseries_figure(
    data_1d: np.ndarray,
    cursor: int,
    injection_points: list[int],
    drift_events: list[int],
    revert_points: list[int] | None = None,
    view_window: int = 600,
) -> go.Figure:
    """Time-series chart of the data stream."""
    fig = go.Figure()

    visible = data_1d[:cursor]
    fig.add_trace(go.Scatter(
        y=visible,
        mode="lines",
        line=dict(color="#4A90D9", width=1.5),
        name="Data",
    ))

    for cp in injection_points:
        if cp <= cursor:
            fig.add_vline(
                x=cp, line_dash="dash", line_color="#E74C3C", line_width=2,
                annotation_text="Drift injected",
                annotation_position="top left",
                annotation_font_size=10,
                annotation_font_color="#E74C3C",
            )

    for rp in (revert_points or []):
        if rp <= cursor:
            fig.add_vline(
                x=rp, line_dash="dash", line_color="#2ECC71", line_width=2,
                annotation_text="Reverted",
                annotation_position="top left",
                annotation_font_size=10,
                annotation_font_color="#2ECC71",
            )

    for det in drift_events:
        fig.add_vline(
            x=det, line_dash="dot", line_color="#F39C12", line_width=1.5,
            annotation_text="Detected",
            annotation_position="top right",
            annotation_font_size=9,
            annotation_font_color="#F39C12",
        )

    x_min = max(0, cursor - view_window)
    x_max = cursor + 10
    fig.update_layout(
        **_LAYOUT,
        height=280,
        title=dict(text="Data Stream", font_size=14),
        xaxis=dict(title="Observation", range=[x_min, x_max]),
        yaxis=dict(title="Value"),
        showlegend=False,
    )
    return fig


def build_mmd_figure(
    stats: list[float],
    threshold: float,
    drift_events: list[int],
    cursor: int,
    buffer_size: int = 50,
    view_window: int = 600,
) -> go.Figure:
    """MMD^2 statistic chart with threshold line and alert markers."""
    fig = go.Figure()

    if stats:
        # stats may lag behind cursor due to the initial buffer
        x_offset = cursor - len(stats)
        x_vals = list(range(x_offset, cursor))

        # Fill below — green below threshold, red above
        y_arr = np.array(stats)
        below = np.minimum(y_arr, threshold)
        above = np.where(y_arr > threshold, y_arr, threshold)

        fig.add_trace(go.Scatter(
            x=x_vals, y=below,
            fill="tozeroy",
            fillcolor="rgba(46, 204, 113, 0.15)",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=x_vals, y=above,
            fill="tozeroy",
            fillcolor="rgba(231, 76, 60, 0.15)",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ))

        fig.add_trace(go.Scatter(
            x=x_vals, y=stats,
            mode="lines",
            line=dict(color="#2C3E50", width=2),
            name="max MMD\u00b2",
        ))

    fig.add_hline(
        y=threshold, line_dash="dash", line_color="#E74C3C", line_width=2,
        annotation_text=f"Threshold = {threshold:.3f}",
        annotation_position="top right",
        annotation_font_size=10,
        annotation_font_color="#E74C3C",
    )

    for det in drift_events:
        fig.add_vline(
            x=det, line_dash="dot", line_color="#E74C3C", line_width=1.5,
        )

    x_min = max(0, cursor - view_window)
    x_max = cursor + 10
    fig.update_layout(
        **_LAYOUT,
        height=260,
        title=dict(text="MMD\u00b2 Statistic", font_size=14),
        xaxis=dict(title="Observation", range=[x_min, x_max]),
        yaxis=dict(title="max MMD\u00b2", rangemode="tozero"),
        showlegend=False,
    )
    return fig


def build_metrics(
    cursor: int,
    stats: list[float],
    n_windows: int,
    gamma: float | None,
    drift_events: list[int],
    injection_point: int | None,
) -> dict[str, str]:
    """Compute display metrics. Returns {label: value} dict."""
    current_mmd = f"{stats[-1]:.4f}" if stats else "---"
    gamma_str = f"{gamma:.4f}" if gamma is not None else "calibrating..."
    detection_count = str(len(drift_events))

    delay = "---"
    if injection_point is not None and drift_events:
        first_after = [d for d in drift_events if d >= injection_point]
        if first_after:
            delay = str(first_after[0] - injection_point)

    return {
        "Timestep": str(cursor),
        "Current MMD\u00b2": current_mmd,
        "Active Windows": str(n_windows),
        "Gamma (\u03b3)": gamma_str,
        "Detections": detection_count,
        "Detection Delay": delay,
    }
