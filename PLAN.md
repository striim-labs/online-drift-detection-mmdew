## Completed

- [x] **Project scaffolding** — `pyproject.toml` (hatchling, core + dev/serve extras), `.gitignore`, `README.md`, `uv.lock`, directory structure (`src/mmdew/`, `tests/`, `scripts/`, `notebooks/`, `data/`). MMDEW class stub with River-compatible `update(x)`/`drift_detected` interface. Two passing smoke tests. Commit `8393cc7`.

- [x] **Kernel and window modules** — `src/mmdew/kernel.py` (gaussian_kernel, kernel_sum, median_heuristic) and `src/mmdew/windows.py` (Window dataclass, create_window, merge_windows, compute_xy_sum, mmd_at_split, threshold). 10 new unit tests across `tests/test_kernel.py` (3 tests) and `tests/test_windows.py` (7 tests), 12 total passing. All functions reference specific Propositions/Lemmas from Kalinke et al. (2025).

### Dev environment notes (uv + hatchling)

The project uses `hatchling` as its build backend with `packages = ["src/mmdew"]` in `pyproject.toml`. The `uv sync --extra dev` command installs the package in editable mode via a `.pth` file in `.venv/lib/.../site-packages/`. If imports fail with `ModuleNotFoundError: No module named 'mmdew'`, the `.venv` is likely corrupted — delete it and recreate:

```bash
rm -rf .venv && uv sync --extra dev
```

Run the full test suite:

```bash
uv run pytest -v
```

---

**Recommended stack:**
- **Core implementation**: Pure Python with NumPy for kernel computations and the exponential window data structure. This matches the reference implementation and keeps the algorithm portable.
- **Streaming interface**: Use **River** (https://riverml.xyz), the Python library for online/streaming machine learning. River provides a well-defined `base.DriftDetector` interface, handles the observation-by-observation processing loop, and integrates naturally with Python-based scoring services. It is the standard library for online learning in Python and already has ADWIN implemented, so MMDEW fits naturally as a new detector in the same interface.
- **Integration layer**: FastAPI for a REST endpoint (matching the existing blueprint pattern). The drift detector runs as a sidecar service: it receives anomaly scores or raw features from the existing blueprint's Kafka topic, runs MMDEW on each observation, and exposes a `/drift-status` endpoint that returns the current MMD values across all splits and whether the threshold has been exceeded.
- **Kafka**: Used only at the integration boundary, not inside the drift detector. The sidecar consumes from the same Kafka topic that feeds the anomaly detector (or from a secondary topic that carries anomaly scores), processes observations through MMDEW, and publishes drift alerts to a separate Kafka topic.
- **Docker Compose**: For the full end-to-end demo in Phase 2, matching the existing blueprint pattern.
 
This architecture keeps the drift detector decoupled from the anomaly detector. You can attach it to any of your three existing blueprints without modifying their code.
 
---
 
## Project Phases
 
### Phase 1: Standalone MMDEW Implementation and Benchmark Reproduction
 
**Goal**: Implement MMDEW from scratch in Python, validate against the paper's results on benchmark datasets.
 
**Tasks**:
 
1. **Implement the core data structure**:
   - Exponential window manager: binary representation logic, window creation, merge cascade
   - Kernel summary storage: XX (within-window) and XY (cross-window) cached sums
   - Gaussian kernel with median heuristic bandwidth selection
   - Subsampling: uniform sampling of log(size) observations per window on merge
 
2. **Implement the hypothesis test**:
   - Distribution-free threshold from Proposition 1 (extended to unequal sample sizes)
   - Bonferroni correction across active splits
   - Stopping time logic: test all splits per observation, flag on first exceedance
 
3. **Implement the detection algorithm (Algorithm 1)**:
   - Per-observation insert: create B0, compute XY0 against stored samples, test all splits, merge equal-size windows
   - Post-detection reset: drop windows older than the flagged split
   - Expose a River-compatible `DriftDetector` interface: `update(x)` returns drift status
 
4. **Benchmark reproduction**:
   - Download and preprocess the HAR dataset (min-max scaling, class-ordered stream with random class permutation)
   - Run grid search over alpha in {0.001, 0.01, 0.1, 0.2} matching Table 3 of the paper
   - Compute F1, precision, recall at beta = 1, 1/2, 1/4
   - Compare against ADWIN (available in River) as a baseline
   - Validate runtime scaling: generate a constant 1D stream of 10^6 observations, measure per-insert time, fit c * log^2(t) curve
 
5. **Synthetic experiments**:
   - Generate 5D multivariate normal (pre-change) to Uniform, Laplace, and mixed distributions (post-change)
   - Measure ARL on stationary streams (10,000 observations, no change)
   - Measure MTD with change at kappa = 513 and kappa = 1025
   - Plot ARL vs alpha and MTD vs alpha curves matching Figure 3 of the paper
 
**Deliverables**:
- `src/mmdew/detector.py` -- core MMDEW implementation
- `src/mmdew/kernel.py` -- Gaussian kernel, median heuristic
- `src/mmdew/windows.py` -- exponential window data structure
- `scripts/download_har.py` -- dataset download
- `notebooks/01_benchmark_reproduction.ipynb` -- benchmark results with plots
- `notebooks/02_synthetic_experiments.ipynb` -- ARL/MTD experiments
- `tests/` -- unit tests for window merging, MMD computation, threshold logic
 
### Phase 2: Integration with TranAD and FCVAE Blueprints as a Drift Sidecar
 
**Goal**: Deploy MMDEW as a sidecar service alongside the TranAD and FCVAE anomaly detection blueprints, monitoring their anomaly score streams for distribution drift and triggering recalibration alerts. The two blueprints exercise different drift detection modes: TranAD produces a multivariate per-feature score vector (38 dimensions on SMD), while FCVAE produces a univariate NLL score per observation. Demonstrating MMDEW on both validates its generality.
 
**Tasks**:
 
1. **Build the sidecar FastAPI service**:
   - `/ingest` endpoint: accepts an anomaly score vector (or raw feature vector) of arbitrary dimensionality, feeds it to MMDEW, returns current drift status
   - `/drift-status` endpoint: returns current MMD values at all active splits, threshold values, whether drift has been detected, and the estimated change point position
   - `/reset` endpoint: manually reset the detector (clear all windows)
   - `/config` endpoint: get/set alpha and kernel bandwidth at runtime
 
2. **Kafka integration**:
   - Consumer: subscribe to either blueprint's anomaly score output topic (the sidecar is agnostic to the upstream model)
   - Producer: publish drift alerts (with timestamp, MMD value, estimated change point) to a `drift-alerts` topic
   - The sidecar runs independently, requiring no modifications to either blueprint's code
 
3. **TranAD integration: end-to-end demonstration on SMD with injected drift**:
   - Take the SMD test data from one reference machine (e.g., machine-1-1)
   - Run the TranAD model to produce a stream of 38-dimensional anomaly scores
   - At a known timestamp, inject a distribution shift: either splice in data from a different machine (covariate shift) or scale the features by a constant (mean shift)
   - Run MMDEW on the anomaly score stream and demonstrate that it detects the drift at or near the injection point
   - Compare detection time against a simple running-mean heuristic (the baseline described in your white paper's lifecycle section)
 
4. **FCVAE integration: end-to-end demonstration on synthetic transactions with injected drift**:
   - Generate the synthetic transaction frequency data for one (network, transaction_type) combination using the FCVAE blueprint's data generation script
   - Run the FCVAE model to produce a stream of univariate NLL anomaly scores
   - At a known timestamp, inject a distribution shift by altering the transaction frequency distribution (e.g., change the mean arrival rate by 30%, or switch to a different seasonal pattern)
   - Run MMDEW on the NLL score stream and demonstrate drift detection
   - This tests a qualitatively different scenario from TranAD: the score stream is univariate and the NLL distribution has heavier tails than reconstruction error, exercising the kernel bandwidth selection differently
   - Additionally, test MMDEW on the raw feature stream (transaction counts per hour) to demonstrate drift detection on the input side, before the model, as a complement to monitoring the output side
 
5. **Drift-triggered recalibration demo (both blueprints)**:
   - When MMDEW flags drift on TranAD's score stream, automatically trigger POT threshold recalibration on the most recent window of scores. Log the old and new per-feature thresholds.
   - When MMDEW flags drift on FCVAE's score stream, automatically trigger F1-calibrated threshold re-sweep on the most recent window of scores. Log the old and new threshold.
   - Both demos demonstrate the "closed loop" vision from Section 7 of the white paper, with the recalibration method matching each blueprint's native threshold strategy.
 
6. **Docker Compose stack**:
   - Zookeeper + Kafka
   - TranAD scoring service (FastAPI)
   - FCVAE scoring service (FastAPI)
   - MMDEW drift sidecar (FastAPI), configured to monitor whichever upstream topic is active
   - Driver scripts that replay SMD data and synthetic transaction data through Kafka
 
**Deliverables**:
- `src/sidecar/app.py` -- FastAPI drift detection service
- `src/sidecar/kafka_consumer.py` -- Kafka consumer for score stream
- `src/sidecar/kafka_producer.py` -- Kafka producer for drift alerts
- `docker-compose.yml` -- full stack
- `notebooks/03_tranad_integration.ipynb` -- TranAD + MMDEW end-to-end demo
- `notebooks/04_fcvae_integration.ipynb` -- FCVAE + MMDEW end-to-end demo
- `README.md` -- setup instructions, architecture diagram, usage guide
 
### Phase 3: Evaluation and Write-up
 
**Goal**: Produce the evaluation artifacts needed for the blueprint write-up and white paper extension.
 
**Tasks**:
- Full benchmark table across all five MMDEW datasets (F1, precision, recall at beta = 1, 1/2, 1/4)
- Runtime scaling plot with log^2(t) fit
- ARL/MTD tradeoff curves on synthetic data
- End-to-end drift detection latency on both SMD (TranAD) and synthetic transactions (FCVAE) integration demos
- Comparison table: MMDEW vs ADWIN vs running-mean heuristic on the score stream drift detection task, evaluated on both multivariate (TranAD) and univariate (FCVAE) score streams
- Analysis of how kernel bandwidth selection behaves differently on the two score distributions (heavy-tailed NLL from FCVAE vs bounded reconstruction error from TranAD)
 
---
 
## Recommended Repository Structure
 
```
mmdew/
├── README.md
├── pyproject.toml
├── docker-compose.yml
├── reference/
│   ├── mmdew-original/          # cloned reference implementation
│   ├── tranad-blueprint/        # cloned TranAD blueprint
│   └── fcvae-blueprint/         # cloned FCVAE blueprint
├── src/
│   └── mmdew/
│       ├── __init__.py
│       ├── detector.py          # main MMDEW detector class
│       ├── kernel.py            # Gaussian kernel, median heuristic
│       └── windows.py           # exponential window data structure
│   └── sidecar/
│       ├── __init__.py
│       ├── app.py               # FastAPI drift detection service
│       ├── kafka_consumer.py
│       └── kafka_producer.py
├── scripts/
│   ├── download_har.py
│   ├── download_smd.py
│   ├── generate_transactions.py # synthetic transaction data (from FCVAE)
│   ├── replay_smd.py            # Kafka replay driver (TranAD)
│   ├── replay_transactions.py   # Kafka replay driver (FCVAE)
│   └── inject_drift.py          # drift injection utility
├── notebooks/
│   ├── 01_benchmark_reproduction.ipynb
│   ├── 02_synthetic_experiments.ipynb
│   ├── 03_tranad_integration.ipynb
│   └── 04_fcvae_integration.ipynb
├── tests/
│   ├── test_windows.py
│   ├── test_kernel.py
│   ├── test_detector.py
│   └── test_threshold.py
└── data/                        # gitignored, populated by download scripts
    ├── har/
    ├── smd/
    └── transactions/
```
 
---