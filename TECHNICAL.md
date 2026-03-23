# MMDEW: Technical Reference

A detailed mathematical and implementation breakdown of the Maximum Mean Discrepancy on Exponential Windows (MMDEW) change detector, as implemented in `src/mmdew/detector.py`. This document bridges the paper (Kalinke et al., 2025) and the code.

---

## 1. Problem Setup

Given a stream of observations x₁, x₂, x₃, ... arriving one at a time, detect the point τ at which the generating distribution changes from P to Q (P ≠ Q). The detector must:

- Process each observation in O(log² t) time (t = number of observations so far)
- Store O(log² t) data
- Work for arbitrary multivariate distributions (non-parametric)
- Control the false positive rate over indefinitely long stationary streams

MMDEW achieves this by maintaining a set of **exponential windows** — a logarithmic number of summary windows whose sizes follow powers of 2 — and computing the **Maximum Mean Discrepancy (MMD)** between every possible left/right partition of those windows.

---

## 2. Mathematical Framework

### 2.1 Maximum Mean Discrepancy (MMD)

The MMD between distributions P and Q under a kernel k is:

```
MMD²(P, Q) = E[k(x,x')] + E[k(y,y')] - 2·E[k(x,y)]
```

where x, x' ~ P and y, y' ~ Q independently. For a characteristic kernel (e.g., Gaussian RBF), MMD²(P, Q) = 0 if and only if P = Q.

**Gaussian RBF kernel:**

```
k(x, y) = exp(-γ · ||x - y||²)
```

where γ > 0 is the bandwidth parameter. The kernel is bounded: k(x,y) ∈ (0, 1] for all x, y.

### 2.2 Biased MMD² Estimator

Given samples X = {x₁,...,xₘ} from P and Y = {y₁,...,yₙ} from Q, the biased estimator is:

```
MMD²_b(X, Y) = (1/m²) Σᵢⱼ k(xᵢ,xⱼ) + (1/n²) Σᵢⱼ k(yᵢ,yⱼ) - (2/mn) Σᵢⱼ k(xᵢ,yⱼ)
```

This is the **sum of all kernel values** (including self-pairs) divided by the total number of pairs. The reference implementation uses this biased form, not the unbiased U-statistic estimator.

In the code, these three terms are tracked as accumulated sums:
- **XX** / **n_XX**: within-left kernel sum and pair count
- **YY** / **n_YY**: within-right kernel sum and pair count
- **XY** / **n_XY**: cross kernel sum and pair count

```
MMD²_b = XX/n_XX + YY/n_YY - 2·XY/n_XY
```

This is computed by `_mmd_at_position(split)` at line 143 of `detector.py`.

### 2.3 Bandwidth Selection (Median Heuristic)

The bandwidth γ controls the kernel's sensitivity to distance. It is set via:

```
γ = 1 / median(||xᵢ - xⱼ||²)
```

computed over all pairs from a calibration sample (the first 50 observations when `gamma=None`). This is the standard median heuristic from the kernel two-sample testing literature (Gretton et al., 2012).

Implemented in `kernel.py:median_heuristic()`. The detector buffers the first 50 observations in `_init_buffer`, computes γ, then replays all buffered observations through `_insert()`.

### 2.4 Threshold Calibration

The paper presents two thresholding approaches:

**Proposition 1 (distribution-free bound):**
```
ε_α = sqrt(K/m + K/n) + sqrt(2K(m+n)·ln(1/α') / (mn))
```
where K=1 (kernel bound), α' = α/(num_splits) (Bonferroni correction). Drift is declared when MMD² ≥ ε_α².

This bound is **too conservative for practical use**. With subsampled windows of size ~5, the threshold is ~4.8, while the maximum possible MMD² is ~2.0. The implementation in `windows.py:threshold()` preserves this for reference but the detector does not use it.

**Empirical calibration (Section 5.2):**
The reference implementation records `max(MMD²)` across all splits at each timestep. A threshold is then chosen externally such that the Average Run Length (ARL) on stationary data is ≥ 10,000 — meaning, on average, fewer than 1 false positive per 10,000 observations.

Our detector supports both modes:
- `threshold=None`: stats-recording mode (matching the reference)
- `threshold=float`: online detection with a fixed threshold

---

## 3. The Exponential Window Structure

### 3.1 Binary Representation

At any time t, the active windows correspond to the binary representation of t. After t=13 observations (binary 1101), the windows have lengths [8, 4, 1]:

```
t=13:  [W₃(len=8), W₂(len=4), W₁(len=1)]
         └ 8 obs     └ 4 obs     └ 1 obs     = 13 total
```

This is maintained by the **merge cascade**: every time a new singleton is inserted, if the last two windows have equal length, they merge into a window of double the length. This repeats recursively.

The number of windows at time t is the number of 1-bits in the binary representation of t: O(log t).

### 3.2 The _Window Data Structure

Each window stores six fields (`detector.py` lines 18–32):

| Field      | Type        | Description |
|------------|-------------|-------------|
| `elements` | np.ndarray  | Subsampled observations, shape (s, d). s = log₂(length) after merge. |
| `length`   | int         | Logical observation count. Doubles on each merge. |
| `XX`       | float       | **Accumulated** within-window kernel sum: Σᵢⱼ k(xᵢ, xⱼ). |
| `XY`       | list[float] | Cross-kernel sums with all preceding windows, in **reversed** order. |
| `n_XX`     | int         | **Accumulated** within-window pair count. |
| `n_XY`     | list[int]   | Cross pair counts, in **reversed** order. |

The critical distinction: `XX` and `n_XX` are **accumulated** through all merges (they reflect the total kernel sum over all original observations that were ever part of this window), while `elements` is **subsampled** (only log₂(length) representative points are kept). This separation is the core of Lemma 2.

### 3.3 The XY List Encoding

This is the most subtle part of the data structure. Each window's `XY` list stores cross-kernel sums with **all preceding windows**, ordered from nearest to farthest:

```
XY[0] = cross-sum with the immediately preceding window
XY[1] = cross-sum with the window before that
...
XY[k] = cross-sum with the (k+1)-th preceding window
```

For a window at index i in the windows list, `len(XY) == i` (one entry per preceding window).

**Why reversed order?** Because Python's negative indexing makes split-point partitioning trivial. Given windows `[W₀, W₁, ..., Wₙ]` and a split at position s (left = `[:s]`, right = `[s:]`):

For a **left-side window** Wᵢ (i < s):
- `Wᵢ.XY[:s]` gives cross-sums with other left windows (all preceding windows of Wᵢ are also on the left, since i < s)
- These contribute to the **within-left** kernel sum XX

For a **right-side window** Wⱼ (j ≥ s):
- `Wⱼ.XY[:-s]` gives cross-sums with other right windows (the first j-s entries, corresponding to windows at indices s through j-1)
- `Wⱼ.XY[-s:]` gives cross-sums with left windows (the last s entries, corresponding to windows at indices 0 through s-1)

This encoding eliminates the need for a symmetric N×N matrix and makes all split computations O(N) list slices.

---

## 4. Algorithm Walkthrough

### 4.1 Insert (`_insert`, lines 116–141)

When observation x arrives:

**Step 1 — Create singleton window:**
```python
x0 = np.array(x).reshape(1, -1)
XX = k(x0, x0)                          # = 1.0 for Gaussian kernel
XY = [k(x0, w.elements) for w in reversed(self.windows)]
n_XY = [len(w.elements) for w in reversed(self.windows)]
```

The XY list is computed against **subsampled elements** of existing windows. This is an approximation — the kernel sums are between the new point and the representative subsample, not all original points. However, the pair counts n_XY correctly reflect how many actual kernel evaluations were performed (1 × len(elements) for each window).

**Step 2 — Append and check for change:**
```python
self.windows.append(X0)
split = self._has_change()
if split > 0:
    self.windows = self.windows[split:]
    for w in self.windows:
        w.XY = w.XY[:-split]
        w.n_XY = w.n_XY[:-split]
```

When drift is detected at position `split`, all windows before the split are discarded. Each remaining window's XY/n_XY lists are truncated by removing the last `split` entries (which pointed to the now-discarded left-side windows).

**Step 3 — Merge cascade:**
```python
self._merge()
```

### 4.2 MMD at Split (`_mmd_at_position`, lines 143–174)

Given a split position s, compute:

```
XX   = Σ_{i<s}  Wᵢ.XX  +  Σ_{i<s}  2·Σ_{j in Wᵢ.XY[:s]}  j
n_XX = Σ_{i<s}  Wᵢ.n_XX + Σ_{i<s}  2·Σ_{j in Wᵢ.n_XY[:s]} j

YY   = Σ_{i≥s}  Wᵢ.XX  +  Σ_{i≥s}  2·Σ_{j in Wᵢ.XY[:-s]}  j
n_YY = Σ_{i≥s}  Wᵢ.n_XX + Σ_{i≥s}  2·Σ_{j in Wᵢ.n_XY[:-s]} j

XY   = Σ_{i≥s}  Σ_{j in Wᵢ.XY[-s:]}  j
n_XY = Σ_{i≥s}  Σ_{j in Wᵢ.n_XY[-s:]} j

MMD² = XX/n_XX + YY/n_YY - 2·XY/n_XY
```

The `2·` multiplier appears because each cross-sum XY(Wᵢ, Wⱼ) represents the sum in one direction; the symmetric contribution doubles it.

**Why divide by pair counts rather than m², n², mn?**

After merges, the pair count n_XX is NOT equal to m² (where m is the number of stored samples). n_XX accumulates through merges:

```
n_XX(merged) = n_XX(left) + n_XX(right) + 2·n_XY(left, right)
```

After several merge levels, n_XX can be much larger than `len(elements)²`. For example, a window at level 6 (holding 64 logical observations) has only log₂(64) = 6 subsampled elements, but n_XX ≈ 4096 (reflecting all pairs from the original 64 observations). Dividing by n_XX rather than 6² = 36 gives the correct normalization.

### 4.3 Has Change (`_has_change`, lines 176–199)

Iterates over all possible split points (1 through len(windows)-1), computes MMD² at each, and records `max(MMD²)` in `self.stats`.

In threshold mode, returns the split position that achieved the maximum if it exceeds the threshold. Otherwise returns 0 (no change).

The reference implementation's `has_change()` always returns 0 because the threshold check is commented out. Our implementation extends this with the threshold parameter.

### 4.4 Merge (`_merge`, lines 201–225)

The merge cascade is the mechanism that maintains the exponential window invariant. It is recursive and operates on the last two windows.

**Precondition:** `windows[-1].length == windows[-2].length`

When two windows X0 (newer) and X1 (older) of equal length merge:

**Step 1 — Double the length:**
```python
X1.length *= 2
```

**Step 2 — Subsample elements:**
```python
sample_size = int(np.log2(X1.length))
X1.elements = rng.choice(
    np.concatenate((X1.elements, X0.elements)),
    size=sample_size, replace=False
)
```

The combined elements are subsampled to `log₂(new_length)` representative points. This keeps storage at O(log n) per window. The subsampled elements are used for computing cross-kernel sums with **future** windows — they are never used to recompute XX or n_XX.

**Step 3 — Accumulate kernel sums (Lemma 2):**
```python
X1.XX  += X0.XX  + 2 * X0.XY[0]
X1.n_XX += X0.n_XX + 2 * X0.n_XY[0]
```

`X0.XY[0]` is the cross-kernel sum between X0 and X1 (the immediately preceding window — which is X1 itself, because X0 was appended right after X1). This is the cross-term needed to combine the within-group kernel sums: all pairs within the merged group = pairs within X1 + pairs within X0 + pairs across X1 and X0.

**Step 4 — Merge cross-sum lists:**
```python
X1.XY  = [xy + X0.XY[i+1]  for i, xy in enumerate(X1.XY)]
X1.n_XY = [n_xy + X0.n_XY[i+1] for i, n_xy in enumerate(X1.n_XY)]
```

For each window W that precedes X1:
- `X1.XY[i]` was the cross-sum between X1 and W
- `X0.XY[i+1]` was the cross-sum between X0 and W (offset by 1 because X0's list includes X1 at position 0)
- The merged cross-sum with W is the sum of both

**Step 5 — Remove X0 and recurse:**
```python
self.windows = self.windows[:-1]
self._merge()
```

If the new last two windows have equal length, merge again. This cascade ensures the binary invariant.

---

## 5. Worked Example

Processing 6 observations with γ=1.0. Let kᵢⱼ denote k(xᵢ, xⱼ).

### t=1: Insert x₁
```
windows = [W₁(len=1, XX=1, XY=[], n_XX=1, n_XY=[])]
has_change: <2 windows → stats=[0.0], return 0
merge: <2 windows → no-op
```

### t=2: Insert x₂
```
X₂ = _Window(len=1, XX=1, XY=[k₂₁], n_XX=1, n_XY=[1])
windows = [W₁, X₂]

has_change: split=1
  XX = W₁.XX = 1,  n_XX = 1
  YY = X₂.XX = 1,  n_YY = 1
  XY = X₂.XY[-1:] = [k₂₁],  n_XY = 1
  MMD² = 1/1 + 1/1 - 2·k₂₁/1 = 2 - 2·k₂₁
  stats = [0.0, 2-2k₂₁]

merge: W₁.length == X₂.length == 1 → merge!
  M₁₂.length = 2
  M₁₂.elements = rng.choice([x₁,x₂], size=log₂(2)=1)  → e.g., [x₁]
  M₁₂.XX = 1 + 1 + 2·k₂₁ = 2 + 2k₂₁
  M₁₂.n_XX = 1 + 1 + 2·1 = 4
  M₁₂.XY = [],  M₁₂.n_XY = []  (no preceding windows)
  windows = [M₁₂(len=2)]
```

### t=3: Insert x₃
```
X₃ = _Window(len=1, XX=1, XY=[k(x₃, M₁₂.elem)], n_XX=1, n_XY=[1])
windows = [M₁₂(len=2), X₃(len=1)]

has_change: split=1
  XX = M₁₂.XX = 2+2k₂₁,  n_XX = 4
  YY = X₃.XX = 1,          n_YY = 1
  XY = X₃.XY[-1:],         n_XY = 1
  MMD² = (2+2k₂₁)/4 + 1/1 - 2·k(x₃,subsample)/1

merge: lengths differ (2 ≠ 1) → no-op
windows = [M₁₂(len=2), X₃(len=1)]
```

### t=4: Insert x₄
```
X₄ = _Window(len=1, XX=1, XY=[k(x₄,X₃.elem), k(x₄,M₁₂.elem)],
             n_XX=1, n_XY=[1, 1])
windows = [M₁₂(2), X₃(1), X₄(1)]

has_change: check splits 1 and 2, record max → stats

merge: X₃.length == X₄.length == 1 → merge into M₃₄(len=2)
  M₃₄.XX = X₃.XX + X₄.XX + 2·X₄.XY[0]
  M₃₄.n_XX = 1 + 1 + 2·1 = 4
  M₃₄.XY = [X₃.XY[0] + X₄.XY[1]]    ← cross-sum with M₁₂
  M₃₄.n_XY = [X₃.n_XY[0] + X₄.n_XY[1]]
  windows = [M₁₂(2), M₃₄(2)]

  recurse! M₁₂.length == M₃₄.length == 2 → merge into M₁₂₃₄(len=4)
  M₁₂₃₄.XX = M₁₂.XX + M₃₄.XX + 2·M₃₄.XY[0]
  M₁₂₃₄.elements = rng.choice(concat, size=log₂(4)=2)
  M₁₂₃₄.XY = [],  M₁₂₃₄.n_XY = []
  windows = [M₁₂₃₄(len=4)]
```

This pattern continues, maintaining the binary invariant.

---

## 6. Complexity Analysis

| Operation | Time per observation | Space |
|-----------|---------------------|-------|
| Insert (create singleton, compute XY with all windows) | O(d · log t) | — |
| Has_change (iterate splits, compute MMD²) | O(log² t) | — |
| Merge cascade (subsample, accumulate sums) | O(d · log t) amortized | — |
| Total per observation | O(d · log² t) | O(d · log² t) total |

where d is the dimensionality and t is the observation count. The d factor comes from kernel evaluations, and the log² t comes from the number of windows (log t) times the number of splits checked (log t).

---

## 7. Code Map

| Code location | Paper reference | Purpose |
|---|---|---|
| `detector.py:_Window` | Window class in reference | Per-window data: elements, XX, XY, n_XX, n_XY, length |
| `detector.py:_insert()` | Algorithm 1, lines 3–15 | Create singleton, check change (with confirmation + cooldown), merge |
| `detector.py:_mmd_at_position()` | Proposition 2 | Biased MMD² at a split using accumulated sums |
| `detector.py:_has_change()` | Algorithm 1, lines 9–12 | Max MMD² across splits with min-split filter, threshold check |
| `detector.py:_merge()` | Algorithm 1, lines 13–15; Lemma 2 | Merge cascade with boundary protection during confirmation |
| `detector.py:_merge_at()` | — | Arbitrary-position merge with XY list updates for subsequent windows |
| `detector.py:_cleanup_windows()` | — | Right-to-left scan merging all consecutive equal-size pairs |
| `detector.py:_recalibrate()` | — | Threshold recalibration from cooldown stats (p95 of non-zero values) |
| `detector.py:_k()` | — | Wraps `kernel_sum`, replaces `fast_rbf.sum_k` |
| `detector.py:update()` | — | Public API with gamma buffering and post-detection recal buffering |
| `kernel.py:gaussian_kernel()` | Section 3.1 | k(x,y) = exp(-γ·\|\|x-y\|\|²) |
| `kernel.py:kernel_sum()` | Lemma 2 (cached sums) | Σᵢⱼ k(xᵢ, yⱼ) over all sample pairs |
| `kernel.py:median_heuristic()` | Section 3.1 | γ = 1/median(\|\|xᵢ-xⱼ\|\|²) |

---

## 8. Two Operating Modes

### 8.1 Stats-Recording Mode (`threshold=None`)

Matches the reference implementation exactly. Every call to `_has_change()` appends `max(MMD²)` to `self.stats` and returns 0 (no detection). The stats list grows by one entry per observation. External code can then choose a threshold by analyzing these stats on stationary calibration data.

**Typical usage:**
```python
detector = MMDEW(gamma=0.01, threshold=None)
for x in stationary_stream:
    detector.update(x)
# Choose threshold as e.g. the 99.99th percentile of detector.stats
threshold = np.percentile(detector.stats, 99.99)
```

### 8.2 Fixed-Threshold Mode (`threshold=float`)

When `max(MMD²) >= threshold`, the split position with the highest MMD² is identified. All windows before that split are discarded (they represent the "old" distribution). The remaining windows' XY/n_XY lists are truncated to remove references to the discarded windows.

**Typical usage:**
```python
detector = MMDEW(gamma=0.01, threshold=0.2)
for x in stream:
    detector.update(x)
    if detector.drift_detected:
        print("Distribution change detected!")
        # detector.windows now contain only post-change data
```

---

## 9. Relationship Between Gamma and Detection Sensitivity

The bandwidth γ controls a fundamental tradeoff:

**Small γ** (flat kernel, k(x,y) ≈ 1 for all pairs):
- MMD² values are small even under drift (the kernel can't distinguish distributions)
- False positive rate is low (stationary MMD² ≈ 0)
- Detection power is low

**Large γ** (sharp kernel, k(x,y) ≈ 0 for x ≠ y):
- MMD² values are high even for stationary data (singleton splits give MMD² ≈ 2)
- False positive rate is high
- Detection is fast once a drift occurs, but hard to distinguish from noise

**Median heuristic** (γ = 1/median distance²):
- Kernel values are spread across [0, 1] for typical pairwise distances
- Balances sensitivity and specificity
- Standard choice in the kernel two-sample testing literature

For a mean shift of δ in d dimensions with γ set by the median heuristic:

```
Population MMD² ≈ 2·E[k(x,x')] - 2·E[k(x,y)]
                ≈ 2·(1+4γ)^(-d/2) - 2·[(1+4γ)^(-1/2)·exp(-γδ²/(d(1+4γ)))]^d
```

The threshold must sit between the stationary `max(stats)` and the post-drift MMD². The empirical calibration step (run the detector on stationary data, observe the distribution of max stats) is essential for choosing a practical threshold.

---

## 10. Extensions Beyond the Reference

The core algorithm (insert, mmd_at_position, merge, has_change, _Window) is a line-by-line port of the reference. The following extensions make the detector robust for production use across mean, variance, and distribution shifts without manual parameter tuning.

### 10.1 Minimum Split Size Filter

`_has_change()` skips splits where either side has fewer than `_MIN_SPLIT_OBS = 10` logical observations. With high gamma, singleton splits give MMD² ≈ 1.0 regardless of the distribution (k(x,x) = 1 dominates when k(x,y) ≈ 0 for all non-self pairs). Without filtering, these inflate the max statistic and force the threshold to be set far above the real drift signal.

### 10.2 Confirmation Window

`confirmation_window` (default 1) requires N consecutive threshold exceedances before declaring drift. During confirmation:

- `_confirm_count` increments on exceedance, resets to 0 on non-exceedance
- `_candidate_split` is fixed on the first exceedance (doesn't drift)
- **Merge-boundary protection**: `_merge()` blocks any cascade that would combine windows from opposite sides of `_candidate_split`. Post-change windows merge freely with each other; only the cross-boundary merge is prevented. This stops the cascade from mixing pre-change and post-change data, which would dilute the signal.
- On reset (signal drops): `_cleanup_windows()` scans right-to-left and merges all consecutive equal-size pairs via `_merge_at()`, restoring the binary invariant.

`_merge_at(pos)` merges windows at an arbitrary position (not just the end). It performs the standard Lemma 2 accumulation, then updates XY/n_XY lists of all subsequent windows by combining the two entries that pointed to the now-merged pair into a single entry.

### 10.3 Cooldown

`cooldown` (default 0) skips detection checks for N observations after a confirmed drift. Observations are still inserted and windows merge normally — only the threshold comparison is paused. This gives the detector time to build a stable reference from the new distribution before resuming.

### 10.4 Two-Phase Post-Detection Recalibration

When `recalibrate_after_detection=True` (default), the detector automatically adapts both gamma and threshold to the post-change distribution:

**Phase 1 — Gamma (50 observations):**

Immediately after detection, a raw-observation buffer (`_recal_buffer`) activates. The next 50 observations are collected as raw data (not subsampled window elements — subsampled elements underestimate gamma because they're not representative). During this phase, change detection is suspended: observations are only buffered, not inserted into the window structure. Gamma is recomputed via `median_heuristic()`. Windows are reset (kernel sums computed with the old gamma are invalid). The 50 buffered observations are replayed with the new gamma, seeding the fresh window structure.

**Phase 2 — Threshold (cooldown observations):**

After the gamma reset, a full cooldown begins. During cooldown, `_has_change()` is called each step to record real MMD² stats in `_cooldown_stats`, but detection results are ignored. At cooldown's end, `_recalibrate()` sets the threshold to the **99th percentile** of non-zero cooldown stats. The 99th percentile (rather than 95th) is needed because consecutive MMD² values are highly autocorrelated (lag-1 ≈ 0.87): exceedances cluster into long runs, and a p95 threshold can produce runs exceeding the confirmation window on stationary data, causing false re-detections (empirically observed on Normal→Uniform).

**Why two phases:** Gamma must be recalibrated before the threshold because the threshold depends on the noise floor under the current gamma. If both were done simultaneously from the same data, the threshold would be calibrated from stats computed with the wrong gamma. The two-phase approach ensures: (1) gamma is set from raw data, (2) windows rebuild with the correct gamma, (3) threshold is set from stable stats under the correct gamma.

**State machine:**

```
Detection confirmed
    → _needs_gamma_recal = True, _recal_buffer = []
    → buffer 50 raw observations (detection suspended)
    → recompute gamma, reset windows, replay buffer
    → _cooldown_remaining = cooldown
    → collect _cooldown_stats during cooldown
    → _recalibrate(): threshold = p99(nonzero_stats)
    → detection resumes
```

### 10.5 Auto-Calibration Workflow

The recommended workflow for robust, generalizable detection:

1. **Gamma = Auto (median heuristic):** Buffer the first 50 observations, compute γ = 1/median(||xᵢ-xⱼ||²). This adapts to the data's natural pairwise distance scale.

2. **Threshold = Auto:** Run the detector in stats-recording mode on `change_at` stationary observations. Set threshold = 95th percentile of non-zero stats. The percentile-based approach is robust to singleton-split outliers, and calibrating on the full pre-change length (not a 500-observation cap) matches the noise floor the detector will actually experience.

3. **Confirmation window = 20:** Requires 20 consecutive exceedances. Filters transient spikes while allowing detection of signals that exceed threshold ≥60% of the time.

4. **Cooldown = 500:** Matches the threshold calibration sample size. After detection, 50 observations recalibrate gamma, then 500 observations recalibrate threshold.

This configuration detects mean shifts, variance changes, and distribution changes (Normal→Uniform, Normal→Laplace, Normal→Mixed) in 1D and 5D without any manual tuning. The one exception is periodicity (oscillatory changes that average out within windows).

### 10.6 Signal-to-Noise Characteristics by Drift Type

The Gaussian RBF kernel's sensitivity varies by drift type because it measures pairwise distances:

| Drift type | Signal mechanism | Relative strength |
|---|---|---|
| Mean shift | All pairwise distances increase uniformly | Strongest |
| Variance change | Pairwise distances increase on average, but the increase is proportional to both within-group and cross-group | Moderate |
| Distribution change | Depends on how different the shapes are in terms of pairwise distance profiles | Varies |
| Periodicity | Oscillatory shifts average out within windows spanning multiple periods | Weakest |

Variance changes are harder than mean shifts because the kernel signal is a second-order effect: both within-group and cross-group distances increase, and the MMD² depends on the *difference* between the two rates of increase. A variance factor of 3× gives similar signal strength to a mean shift of ~3σ.

---

## 11. Differences from the Reference Implementation

| Aspect | Reference | Our implementation |
|--------|-----------|-------------------|
| Kernel | `fast_rbf.sum_k` (numexpr + BLAS) | `kernel_sum` (pure NumPy) |
| Bandwidth | Required as constructor arg | Optional; `gamma=None` triggers median heuristic |
| Detection | Always returns 0 (commented out) | `threshold` parameter enables online detection |
| Cooldown | 500-step fixed cooldown | Configurable; with auto-recalibration of gamma + threshold |
| Split filter | None | `_MIN_SPLIT_OBS = 10` filters singleton-split noise |
| Confirmation | None | `confirmation_window` with merge-boundary protection |
| Post-detection | Manual restart | Two-phase auto-recalibration (gamma from 50 raw obs, threshold from cooldown stats) |
| Max windows | Configurable cap on window count | `_cleanup_windows()` restores binary invariant after confirmation |
| API | `insert()` / `changes_detected_at` list | `update()` / `drift_detected` property / `reset()` |
| RNG | `np.random.default_rng(seed)` | Same |

The core algorithm — insert, mmd_at_position, merge, has_change, and the _Window data structure — is a line-by-line port.
