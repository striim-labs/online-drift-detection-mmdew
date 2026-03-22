"""Data generators for the MMDEW interactive demo.

Synthetic generators match the distributions from the reference paper
(Kalinke et al., 2025) Sections 5.1 and 5.2.  The HAR loader follows
the exact preprocessing from reference/mmdew-original/src/experiments/data.py.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Distribution samplers (matching reference notebooks/data.py)
# ---------------------------------------------------------------------------

def _sample_normal(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    return rng.normal(size=(n, d))


def _sample_uniform(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    return rng.uniform(-1, 1, size=(n, d)) * 4


def _sample_laplace(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    return rng.laplace(scale=2, size=(n, d))


def _sample_mixed(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    """30% N(0,I) + 70% N(0, 4I) — matching reference MixedNormal(prob=0.3, scale=2)."""
    alpha = rng.uniform(size=n)
    base = rng.normal(scale=2, size=(n, d))
    narrow = rng.normal(size=(n, d))
    base[alpha < 0.3] = narrow[alpha < 0.3]
    return base


_DIST_SAMPLERS = {
    "Normal": _sample_normal,
    "Uniform": _sample_uniform,
    "Laplace": _sample_laplace,
    "Mixed": _sample_mixed,
}

DISTRIBUTIONS = list(_DIST_SAMPLERS.keys())


# ---------------------------------------------------------------------------
# Drift injection
# ---------------------------------------------------------------------------

DRIFT_TYPES = ["None", "Mean Shift", "Variance Change", "Distribution Change", "Periodicity"]


def _apply_mean_shift(
    data: np.ndarray, change_at: int, delta: float, gradual: bool,
    revert_after: int = 0,
) -> np.ndarray:
    out = data.copy()
    end = change_at + revert_after if revert_after > 0 else len(data)
    end = min(end, len(data))
    if gradual:
        ramp_len = min(100, end - change_at)
        for i in range(ramp_len):
            frac = (i + 1) / ramp_len
            out[change_at + i] += delta * frac
        out[change_at + ramp_len:end] += delta
    else:
        out[change_at:end] += delta
    return out


def _apply_variance_change(
    data: np.ndarray, change_at: int, factor: float, gradual: bool,
    revert_after: int = 0,
) -> np.ndarray:
    out = data.copy()
    end = change_at + revert_after if revert_after > 0 else len(data)
    end = min(end, len(data))
    if gradual:
        ramp_len = min(100, end - change_at)
        for i in range(ramp_len):
            frac = (i + 1) / ramp_len
            scale = 1.0 + (factor - 1.0) * frac
            out[change_at + i] *= scale
        out[change_at + ramp_len:end] *= factor
    else:
        out[change_at:end] *= factor
    return out


def _apply_distribution_change(
    rng: np.random.Generator,
    data: np.ndarray,
    change_at: int,
    target_dist: str,
    dims: int,
    revert_after: int = 0,
) -> np.ndarray:
    out = data.copy()
    end = change_at + revert_after if revert_after > 0 else len(data)
    end = min(end, len(data))
    n_post = end - change_at
    sampler = _DIST_SAMPLERS[target_dist]
    out[change_at:end] = sampler(rng, n_post, dims)
    return out


def _apply_periodicity(
    data: np.ndarray, change_at: int, freq: float, gradual: bool,
    revert_after: int = 0,
) -> np.ndarray:
    out = data.copy()
    n = len(data)
    end = change_at + revert_after if revert_after > 0 else n
    end = min(end, n)
    t = np.arange(n)
    signal = np.sin(2 * np.pi * freq * t)
    if gradual:
        ramp_len = min(100, end - change_at)
        envelope = np.zeros(n)
        for i in range(ramp_len):
            envelope[change_at + i] = (i + 1) / ramp_len
        envelope[change_at + ramp_len:end] = 1.0
    else:
        envelope = np.zeros(n)
        envelope[change_at:end] = 1.0
    out[:, 0] += signal * envelope * 3.0  # amplitude = 3 for visibility
    return out


# ---------------------------------------------------------------------------
# Synthetic stream generator
# ---------------------------------------------------------------------------

@dataclass
class StreamData:
    """Pre-generated stream with metadata."""

    data: np.ndarray           # shape (n, d)
    change_points: np.ndarray  # boolean array, True at change positions
    revert_points: np.ndarray | None  # boolean array, True at revert positions
    labels: list[str] | None   # activity labels (HAR) or None


def generate_synthetic(
    n_total: int = 1000,
    dims: int = 5,
    pre_dist: str = "Normal",
    drift_type: str = "None",
    change_at: int = 500,
    delta: float = 3.0,
    variance_factor: float = 3.0,
    target_dist: str = "Uniform",
    freq: float = 0.1,
    gradual: bool = False,
    revert_after: int = 0,
    seed: int = 42,
) -> StreamData:
    """Generate a synthetic data stream with optional drift injection.

    Parameters
    ----------
    revert_after : int
        If > 0, the drift is transient: the distribution reverts to the
        pre-change distribution after this many observations past
        ``change_at``.  If 0 (default), the drift is permanent.
    """
    rng = np.random.default_rng(seed)
    sampler = _DIST_SAMPLERS[pre_dist]
    data = sampler(rng, n_total, dims)

    change_points = np.zeros(n_total, dtype=bool)
    revert_points = np.zeros(n_total, dtype=bool)

    if drift_type == "None" or change_at >= n_total:
        return StreamData(data=data, change_points=change_points,
                          revert_points=None, labels=None)

    change_points[change_at] = True
    if revert_after > 0:
        revert_at = min(change_at + revert_after, n_total - 1)
        revert_points[revert_at] = True

    if drift_type == "Mean Shift":
        data = _apply_mean_shift(data, change_at, delta, gradual, revert_after)
    elif drift_type == "Variance Change":
        data = _apply_variance_change(data, change_at, variance_factor, gradual, revert_after)
    elif drift_type == "Distribution Change":
        data = _apply_distribution_change(rng, data, change_at, target_dist, dims, revert_after)
    elif drift_type == "Periodicity":
        data = _apply_periodicity(data, change_at, freq, gradual, revert_after)

    rp = revert_points if revert_after > 0 else None
    return StreamData(data=data, change_points=change_points,
                      revert_points=rp, labels=None)


# ---------------------------------------------------------------------------
# HAR dataset loader
# ---------------------------------------------------------------------------

def _get_perm_for_cd(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Random class permutation — matching reference get_perm_for_cd()."""
    from itertools import permutations as _perms

    classes = sorted(df["Class"].unique())
    all_perms = list(_perms(classes, len(classes)))
    idx = rng.integers(len(all_perms))
    mapping = dict(zip(classes, list(all_perms[idx])))
    df = df.sort_values(
        "Class", key=lambda s: s.apply(lambda x: mapping[x])
    ).reset_index(drop=True)
    return df


def load_har(data_dir: str = "data/har", seed: int = 42) -> StreamData | None:
    """Load the UCI HAR dataset. Returns None if data not found."""
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        return None

    rng = np.random.default_rng(seed)
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    x = pd.concat([train, test])
    x = x.sort_values(by="Activity")

    from sklearn.preprocessing import LabelEncoder, MinMaxScaler

    y = LabelEncoder().fit_transform(x["Activity"])
    activity_names = x["Activity"].values
    x = x.drop(["Activity", "subject"], axis=1, errors="ignore")

    df = pd.DataFrame(x)
    df["Class"] = y
    df = _get_perm_for_cd(df, rng)

    data = df.drop("Class", axis=1).to_numpy()
    y_perm = df["Class"].to_numpy()

    scaler = MinMaxScaler()
    data = scaler.fit_transform(data)

    change_points = np.diff(y_perm, prepend=y_perm[0]).astype(bool)

    # Map permuted class IDs back to activity names
    le = LabelEncoder()
    le.fit(sorted(set(activity_names)))
    labels = [le.classes_[c] for c in y_perm]

    return StreamData(data=data, change_points=change_points,
                      revert_points=None, labels=labels)
