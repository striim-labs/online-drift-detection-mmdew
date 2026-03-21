# MMDEW — Streaming Drift Detection

Maximum Mean Discrepancy with Exponential Windows: an online, non-parametric change detector for uni or multivariate data streams. Part of the Striim Labs AI Blueprint series.

## Setup

```bash
uv sync --extra dev
```

## Usage

```python
from mmdew import MMDEW

detector = MMDEW(alpha=0.01)
for x in stream:
    detector.update(x)
    if detector.drift_detected:
        print("Distribution shift detected")
```

See `PLAN.md` for the full project roadmap.
