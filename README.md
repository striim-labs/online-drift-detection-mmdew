# MMDEW -- Production-Grade Streaming Drift Detection

A single, non-parametric detector that handles mean shifts, variance changes, distribution family changes, gradual drift, and transient spikes. This is designed to be out of the box, with one configuration, and zero human intervention after deployment. This is an extention of Kalinke et al. (2025) with automatic recalibration, confirmation windows, and adaptive thresholding. Part of the Striim Labs AI Blueprint series.

---

## Table of Contents

- [Quick Start](#quick-start)
- [The Problem -- Why Drift Detection Is Hard](#the-problem----why-drift-detection-is-hard)
- [How It Works](#how-it-works)
  - [MMD -- A Universal Distance Between Distributions](#mmd----a-universal-distance-between-distributions)
  - [Exponential Windows -- Streaming Without Storing Everything](#exponential-windows----streaming-without-storing-everything)
  - [Auto-Calibration](#auto-calibration)
- [Production Extensions -- What Broke and How We Fixed It](#production-extensions----what-broke-and-how-we-fixed-it)
  - [Min-Split Filter](#min-split-filter)
  - [Confirmation Window](#confirmation-window)
  - [Cooldown](#cooldown)
  - [Two-Phase Recalibration](#two-phase-recalibration)
  - [One Configuration](#one-configuration)
- [Drift Scenarios -- A Visual Tour](#drift-scenarios----a-visual-tour)
  - [Mean Shift](#mean-shift-delta--30)
  - [Variance Change](#variance-change-factor--30)
  - [Normal to Uniform](#distribution-change----normal-to-uniform)
  - [Normal to Laplace](#distribution-change----normal-to-laplace)
  - [Normal to Mixed](#distribution-change----normal-to-mixed)
  - [Gradual Drift](#gradual-drift)
  - [Transient Drift](#transient-drift-revert)
  - [Periodicity](#periodicity)
  - [Signal-to-Noise Summary](#signal-to-noise-summary)
- [Interactive Demo](#interactive-demo)
- [API Reference](#api-reference)
- [Running Tests](#running-tests)
- [References](#references)

---

## Quick Start

```bash
uv sync --extra demo
uv run streamlit run src/mmdew/demo/app.py
```

> **macOS + Python 3.13**: If imports fail after install, run:
> ```bash
> chflags nohidden .venv/lib/python3.13/site-packages/_mmdew.pth
> ```

> Want to skip the technical details and see the detector in action? Jump to [Drift Scenarios -- A Visual Tour](#drift-scenarios----a-visual-tour).

---

## The Problem -- Why Drift Detection Is Hard

Machine learning models in production face distributional shift, which is the concept where the data they receive gradually (or suddenly) stops resembling the data they were trained on. Predictions degrade silently. By the time accuracy metrics catch up, the damage is done.

The standard approach is to deploy a drift detector alongside the model. But existing detectors force you into narrow tradeoffs. ADWIN tracks the mean of a univariate stream and it will catch a mean shift but is blind to changes in variance, shape, or higher-order structure. DDM and CUSUM assume the stream follows a known parametric family. Page-Hinkley detects sequential mean changes but nothing else. None of them handle multivariate data natively. And critically, none of them recalibrate after detection. Once the alarm fires, a human has to step in to reset parameters for the new distribution.

In practice, this means teams end up deploying one detector per failure mode, manually tuning each one, and wiring up human-in-the-loop intervention after every alarm. MMDEW replaces all of that with a single detector that works on arbitrary distributions in arbitrary dimensions, detects any distributional change (not just mean or variance), and recalibrates itself after every detection.

| Capability | MMDEW | ADWIN | DDM | Page-Hinkley | CUSUM |
|---|---|---|---|---|---|
| Multivariate (arbitrary dimensions) | Yes | No | No | No | No |
| Non-parametric (any distribution) | Yes | Partial (mean only) | No | No | No |
| Detects all distributional changes | Yes | Mean shifts only | Error rate only | Mean changes only | Mean/variance only |
| Auto-recalibrates after detection | Yes | No | No | No | No |
| Streaming complexity | O(log^2 t) | O(1) amortized | O(1) | O(1) | O(1) |

---

## How It Works

### MMD -- A Universal Distance Between Distributions

The Maximum Mean Discrepancy (MMD) measures how different two probability distributions are by comparing pairwise distances within each group to distances across groups. Given samples from distribution P and distribution Q:

```
MMD²(P, Q) = E[k(x,x')] + E[k(y,y')] - 2·E[k(x,y)]
```

where k is the Gaussian RBF kernel: `k(x, y) = exp(-gamma * ||x - y||²)`.

The first term measures how similar P-samples are to each other. The second measures how similar Q-samples are to each other. The third measures how similar P-samples are to Q-samples. When P = Q, these three quantities balance out and MMD² = 0. When the distributions differ, the cross-group similarity drops and MMD² becomes positive.

The key property: for the Gaussian RBF kernel, MMD² = 0 **if and only if** P = Q. This makes it a universal detector -- it responds to any distributional difference, whether that is a shift in the mean, a change in variance, a change in shape, or any other structural difference. No parametric assumptions required.

### Exponential Windows -- Streaming Without Storing Everything

Computing MMD² naively requires storing all past observations and comparing every pair -- O(t²) per step. MMDEW solves this with exponential windows: a logarithmic number of summary windows whose sizes follow powers of 2.

After t observations, the number of active windows equals the number of 1-bits in the binary representation of t. After 13 observations (binary 1101), the windows have lengths [8, 4, 1]. Each window stores accumulated kernel statistics (not raw data), and only log₂(length) representative samples are kept per window.

At every step, the detector computes max(MMD²) across all possible left/right partitions of the window structure. This asks: "Is there any split point where the data before the split looks statistically different from the data after it?" When the maximum exceeds the threshold, drift is declared.

The result is O(log² t) time and space per observation -- the detector can run indefinitely on a stream without growing memory or slowing down. There are no batch windows to configure and no sliding window size to tune.

### Auto-Calibration

MMDEW calibrates both of its parameters automatically:

**Gamma (kernel bandwidth)** is set via the median heuristic: gamma = 1 / median(||x_i - x_j||²), computed from the first 50 observations. This places the kernel sensitivity at the natural distance scale of the data.

**Threshold** is set from a stationary calibration run. The detector processes the pre-change data in stats-recording mode (no detection), then sets the threshold at the 95th percentile of the observed max(MMD²) values. This empirically calibrates the noise floor for the specific data distribution and gamma.

---

## Production Extensions -- What Broke and How We Fixed It

The core MMDEW algorithm from Kalinke et al. (2025) is mathematically elegant but not production-ready out of the box. We discovered five distinct failure modes through systematic testing across distribution types, shift magnitudes, and temporal patterns. Each extension below addresses a specific breakdown that occurred without it.

### Min-Split Filter

**Problem**: With the gamma values produced by the median heuristic, splits where one side has only 1-2 observations produce MMD² values near 1.0 regardless of whether any drift occurred. This happens because k(x, x) = 1 always, and when gamma is large, k(x, y) drops to near 0 for any x not equal to y. These artificial spikes inflate the max statistic and force the threshold so high that real drift signals are masked beneath the noise.

**Solution**: Skip any split where either side has fewer than 10 logical observations (`_MIN_SPLIT_OBS = 10`).

**Result**: The stationary noise floor drops dramatically. The threshold can now be set close to the real drift signal, giving the detector both low false positive rates and high detection power. This does however imply that the minimum time to a detection is forced to be 10 observations, which is not a problem in most streaming scenarios any way

### Confirmation Window

**Problem**: A single above-threshold spike triggers immediate detection. The detector irreversibly discards all pre-change reference windows. If the spike was a transient anomaly -- a sensor glitch, a temporary outlier, a brief network hiccup -- the detector has destroyed its own memory and cannot recover.

**Solution**: Require N consecutive threshold exceedances before confirming drift (default N=20). During the confirmation period, a merge-boundary protection mechanism prevents the exponential window cascade from combining pre-change and post-change windows. Without this protection, the merge cascade would mix data from both sides of the candidate split, diluting the MMD² signal below threshold before confirmation completes.

**Result**: Transient spikes shorter than N steps are perfectly filtered -- the candidate detection is silently cancelled when the signal drops. Real drift, which produces a sustained above-threshold signal, accumulates the required confirmations and is declared. The merge-boundary protection ensures the signal stays clean throughout.

### Cooldown

**Problem**: Immediately after detection, the detector has discarded its pre-change windows and has very few windows from the new distribution. These small, immature windows produce high-variance MMD² estimates. The estimates frequently exceed the old threshold (which was calibrated for a mature window structure on the old distribution), causing a cascade of false re-detections.

**Solution**: Suppress detection checks for N observations after a confirmed detection (default N=500). Observations are still inserted and windows merge normally -- only the threshold comparison is paused.

**Result**: The detector builds a stable reference from the new distribution before resuming. By the time the cooldown ends, the window structure has matured and the MMD² estimates have stabilized.

### Two-Phase Recalibration

**Problem**: After the distribution changes, both gamma and threshold are calibrated for the wrong distribution. The gamma may be too sharp (producing noisy estimates) or too flat (missing structure) for the new data's pairwise distance scale. The threshold reflects the old distribution's noise floor, not the new one's. Without recalibration, the detector either fires repeatedly on the new stationary data or becomes blind to subsequent changes.

**Solution**: A two-phase recalibration sequence that runs automatically after every detection:

```
Detection confirmed
  |
  v
Phase 1: Gamma Recalibration (50 observations)
  - Buffer raw observations (detection suspended)
  - Recompute gamma via median heuristic
  - Reset all windows (old kernel sums are invalid)
  - Replay buffered observations with new gamma
  |
  v
Phase 2: Threshold Recalibration (500 observations)
  - Cooldown period with new gamma active
  - Collect MMD² statistics on the new distribution
  - Set threshold = 99th percentile of non-zero stats
  |
  v
Detection resumes with adapted parameters
```

The total blind period is 550 observations (50 for gamma + 500 for threshold).

**Why the 99th percentile and not the 95th?** Consecutive MMD² values are highly autocorrelated (lag-1 correlation approximately 0.87). Exceedances do not occur independently -- they cluster into long runs. At a 95th percentile threshold, stationary Uniform data produces runs of 21+ consecutive exceedances, which exceeds the confirmation window of 20 and triggers false re-detections. At the 99th percentile, the maximum run length drops to about 12, well below the confirmation window. This was the root cause of false re-detections on Normal-to-Uniform transitions.

**Result**: The detector adapts to the new distribution's bandwidth scale and noise floor with zero human intervention. After recalibration, it monitors the post-change distribution with correctly tuned parameters, ready to detect the next shift.

### One Configuration

These extensions work together as a system. The recommended production configuration:

```python
detector = MMDEW(
    gamma=None,                         # median heuristic from first 50 obs
    threshold=None,                     # calibrate from stationary data
    confirmation_window=20,             # filter transient spikes
    cooldown=500,                       # stabilization after detection
    recalibrate_after_detection=True,   # auto-adapt to post-change distribution
)
```

This single configuration detects mean shifts, variance changes, and distribution family changes (Normal to Uniform, Normal to Laplace, Normal to Mixed) in 1D and multivariate settings, with both abrupt and gradual onset, without any manual tuning. The only drift type that challenges this configuration is periodicity, where oscillatory signals average out within the window structure.

---

## Drift Scenarios -- A Visual Tour

The following sections walk through each drift type using the interactive demo. For each scenario, we explain the distributional shift, how the kernel detects it, and what the detector's response looks like. All results use the default configuration: auto gamma, auto threshold, confirmation window of 20, cooldown of 500, with 5000 total observations and the change point at observation 2500.

### Mean Shift (delta = 3.0)

Every observation after the change point shifts by a constant delta in all dimensions. This is the strongest possible signal for a kernel-based detector: all pairwise distances between pre-change and post-change observations increase uniformly. The cross-group kernel values k(x, y) drop sharply because the squared distance ||x - y||² increases by delta² in expectation, while within-group kernel values remain unchanged.

The MMD² response is immediate and sustained. The statistic rises sharply at the change point and stays elevated, easily exceeding the threshold for the required 20 consecutive confirmations. Detection typically occurs within 25 steps of the change point.

After detection, the two-phase recalibration adapts gamma to the shifted distribution's pairwise distance scale and recalibrates the threshold. The detector then monitors the post-change distribution stably.

![Mean Shift Detection](src/mmdew/demo/mean-shift.png)

### Variance Change (factor = 3.0)

Post-change observations have 3x the standard deviation. This is a subtler signal than a mean shift because it is a second-order effect: both within-group and cross-group pairwise distances increase. The MMD² depends on the *difference* between the rate of increase for within-group distances versus cross-group distances. Because the post-change group has wider spread, its within-group distances increase more than the cross-group distances, creating a positive MMD² signal.

Empirically, a variance factor of 3x produces a weaker signal than a comparable mean shift. The screenshot below shows a detection delay of 265 steps -- roughly 10x longer than a mean shift of delta=3 -- reflecting the subtlety of this second-order effect. After detection, gamma recalibrates from the initial value down to 0.13, adapting to the wider pairwise distance scale of the high-variance data.

![Variance Change Detection](src/mmdew/demo/variance-shift.png)

### Distribution Change -- Normal to Uniform

This is the flagship scenario. The pre-change distribution is standard Normal; the post-change is Uniform on [-4, 4]. These distributions have completely different pairwise distance profiles. Normal data concentrates pairs near the origin with a Gaussian tail, while Uniform data spreads pairs evenly across all distances. The kernel detects this structural difference in the pairwise distance distribution.

Detection occurs with a delay of 105 steps after the change point. After detection, the two-phase recalibration kicks in: gamma adapts from approximately 1.86 (calibrated for the tight Normal distances) down to 0.18 (appropriate for the wider Uniform distances). The threshold recalibrates to the Uniform noise floor using the 99th percentile. As shown in the screenshot, the detector settles into stable monitoring with 1 detection and no false re-alarms.

This scenario was the key test case for the p99 recalibration fix. With 95th percentile recalibration, the autocorrelated MMD² statistics on stationary Uniform data produced runs of 21 consecutive exceedances -- just enough to breach the confirmation window of 20 and trigger false re-detections. The 99th percentile accounts for this clustering and eliminates the false alarms.

![Normal to Uniform Detection](src/mmdew/demo/normal-to-uniform.png)

### Distribution Change -- Normal to Laplace

Laplace distributions have heavier tails than Normal. The pairwise distance profile shifts: more very-close pairs (due to the concentrated center) and more very-far pairs (due to the heavy tails). The kernel picks up this bimodal shift in the distance distribution.

The signal is weaker than Normal-to-Uniform because the Laplace distribution's central region overlaps more with Normal. The screenshot shows a detection delay of 633 steps -- the heavy-tailed nature of Laplace makes the shift harder to distinguish. Despite the longer delay, the detector still catches it reliably with a single clean detection. After recalibration, gamma settles at 0.22 and the detector monitors the Laplace stream stably.

![Normal to Laplace Detection](src/mmdew/demo/normal-to-laplace.png)

### Gradual Drift

Instead of an abrupt change, the shift magnitude increases linearly from 0 to delta over approximately 100 observations. No special "gradual drift mode" is needed -- the exponential window structure handles this naturally. As the windows accumulate more and more shifted data, the aggregate MMD² gradually rises. Once enough shifted data has entered the window structure, the statistic crosses the threshold and stays above it for the required confirmation period.

The screenshot below shows a gradual mean shift detected with a delay of just 57 steps. The detector waits for the signal to stabilize rather than triggering on the early, weak part of the ramp. The confirmation window naturally handles this -- the MMD² statistic must stay above threshold for 20 consecutive steps, which only happens once the ramp has progressed far enough.

![Gradual Drift Detection](src/mmdew/demo/gradual-mean.png)

### Transient Drift (Revert)

A burst of shifted data (for example, 30 observations from a shifted distribution) is followed by a revert to the original distribution. This tests the confirmation window's filtering capability.

If the burst duration is shorter than the confirmation window (less than 20 observations), the candidate detection is cancelled. The MMD² statistic rises during the burst, incrementing the confirmation counter, but when the distribution reverts, the statistic drops back below threshold and the counter resets. The detector never fires. No reference data is destroyed.

If the burst is longer than the confirmation window, it is correctly detected as real drift. The detector fires, enters the recalibration sequence, and adapts to the new (transient) distribution. When the data reverts, a second detection fires, and the detector recalibrates back.

This binary behavior -- perfect filtering of short transients, correct detection of sustained ones -- is exactly what is needed in production, where brief anomalies should be ignored but persistent shifts demand attention.

The screenshot below demonstrates this perfectly: a mean shift of delta=3.0 is injected for only 10 observations, then reverts. The detector shows 0 detections -- the transient was completely filtered by the confirmation window. The MMD² statistic briefly spikes near the change point but never sustains long enough to accumulate 20 confirmations.

![Transient Drift Filtering](src/mmdew/demo/revert-mean-after-10-obs.png)

### Signal-to-Noise Summary

The Gaussian RBF kernel's sensitivity varies by drift type because different changes affect pairwise distances in different ways:

| Drift Type | Signal Mechanism | Relative Strength |
|---|---|---|
| Mean shift | All pairwise distances increase uniformly | Strongest |
| Distribution change | Depends on distance profile differences | Varies (Uniform > Laplace > Mixed) |
| Variance change | Second-order effect on distance distributions | Moderate |
| Periodicity | Oscillations average out within windows | Weakest |

---

## Interactive Demo

The Streamlit demo provides a real-time view of the detector in action.


**Data stream chart**: Shows the raw observations (blue) with vertical markers for the injected change point (red), revert point (green), and detection events (orange). The view tracks the cursor with a 600-observation sliding window.

**MMD² chart**: Displays the max(MMD²) statistic over time. The area below the threshold is filled green (stationary); the area above is filled red (potential drift). Detection events are marked with vertical orange lines.

**Status banners**: The detector's current state is displayed prominently:
- **Normal** (green): Stationary, no signal
- **Candidate drift** (yellow): Confirmation in progress (shows N/20 confirmations)
- **Cooldown** (blue): Post-detection stabilization period (shows steps remaining)
- **Drift Detected** (red): Confirmed detection at the current step

**Metrics panel**: Live readout of timestep, current MMD², active window count, gamma, total detections, and detection delay (steps from injection to first detection).

**Sidebar controls**: Full configuration of the data stream (distribution, dimensions, change point, drift type and parameters, gradual/transient toggles), detector parameters (gamma, threshold, confirmation window, cooldown, recalibration toggle), and playback (step, run, reset, speed).

**Paper presets**: One-click buttons to reproduce the reference paper's experimental configurations (Normal to Uniform at kappa=513, Normal to Laplace at kappa=1025, Normal to Mixed at kappa=513).

**HAR dataset**: Real-world drift detection on the UCI Human Activity Recognition dataset -- 561 sensor features from smartphone accelerometers and gyroscopes, with natural distribution changes at activity boundaries. Supports PCA projection for visualization of high-dimensional data.

---

## API Reference

### Constructor

| Parameter | Type | Default | Description |
|---|---|---|---|
| `gamma` | `float` or `None` | `None` | Kernel bandwidth. `None` = auto via median heuristic from first 50 observations. |
| `threshold` | `float` or `None` | `None` | MMD² detection threshold. `None` = stats-recording mode (no detection). |
| `confirmation_window` | `int` | `1` | Consecutive threshold exceedances required to confirm drift. |
| `cooldown` | `int` | `0` | Observations to skip detection after confirmed drift. |
| `recalibrate_after_detection` | `bool` | `True` | Auto-recalibrate gamma and threshold after each detection. |
| `min_elements_per_window` | `int` | `1` | Minimum window size before subsampling during merges. |
| `seed` | `int` | `1234` | Random seed for reproducible subsampling. |

### Recommended Production Configuration

```python
from mmdew import MMDEW

# Option 1: Fully automatic (threshold calibrated from stationary data)
detector = MMDEW(
    gamma=None,
    threshold=None,              # run on stationary data first, then set
    confirmation_window=20,
    cooldown=500,
    recalibrate_after_detection=True,
)

# Calibrate threshold from known-stationary data
import numpy as np
for x in stationary_data:
    detector.update(x)
nonzero = [s for s in detector.stats if s > 0]
threshold = float(np.percentile(nonzero, 95))

# Create the production detector with calibrated threshold
detector = MMDEW(
    gamma=detector.gamma,        # reuse calibrated gamma
    threshold=threshold,
    confirmation_window=20,
    cooldown=500,
    recalibrate_after_detection=True,
)

# Option 2: Fixed threshold (if you know your data)
detector = MMDEW(
    gamma=None,
    threshold=0.15,
    confirmation_window=20,
    cooldown=500,
)
```

### Methods

| Method | Returns | Description |
|---|---|---|
| `update(x)` | `MMDEW` | Process a single observation (scalar or array). Returns self for chaining. |
| `drift_detected` | `bool` | Whether drift was confirmed at the most recent update. |
| `reset()` | `None` | Clear all state, preserving gamma, threshold, and configuration. |

### Attributes

| Attribute | Type | Description |
|---|---|---|
| `gamma` | `float` or `None` | Current kernel bandwidth. |
| `threshold` | `float` or `None` | Current detection threshold. |
| `stats` | `list[float]` | Recorded max(MMD²) per observation. |
| `windows` | `list[_Window]` | Active exponential windows. |
| `total_insertions` | `int` | Total observations processed. |

For the full mathematical framework, kernel derivations, and complexity analysis, see [TECHNICAL.md](TECHNICAL.md).

---

## Running Tests

```bash
uv run pytest -v
```

27 tests covering:
- **Detector** (17 tests): stationary false positives, obvious drift, confirmation window behavior, merge-boundary protection, cooldown suppression, two-phase recalibration, Normal-to-Uniform regression test
- **Kernel** (3 tests): kernel sum accuracy, median heuristic properties, edge cases
- **Windows** (7 tests): merge accumulation, cross-kernel sums, MMD² estimation, subsampling

---

## References

- Kalinke, F., Szabo, Z., and Stuckenschmidt, H. (2025). *MMD on Exponential Windows for Online Change Detection.*
- Gretton, A., Borgwardt, K. M., Rasch, M. J., Scholkopf, B., and Smola, A. (2012). *A kernel two-sample test.* Journal of Machine Learning Research, 13:723-773.
