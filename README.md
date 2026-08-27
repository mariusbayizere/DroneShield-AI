# DroneShield-AI

Multi-modal drone-detection system combining RF signal classification,
acoustic motor-signature detection, YOLOv8 visual detection, sensor fusion,
behavioral intent classification (BICE), and swarm-formation analysis
(GNN-SIM).

This repo started life as a research paper design document with
simulation-based projections for BICE/GNN-SIM. It is now being rebuilt as a
**real, working implementation**, phase by phase. Numbers from the original
design doc are treated as *targets to validate*, not established results —
this README only reports what has actually been built and measured here.

## Status: Phase 1 (RF classification) — code complete, awaiting real data

The RF module is fully implemented and verified end to end, but **only on
synthetic fixtures**: the real DroneRF download (>40 GB) is not on this
machine yet, so **no accuracy number has been measured and none is claimed**.
CPU latency *has* been measured — see [Honest numbers](#honest-numbers).

| Module | Status |
|---|---|
| RF (Layer 1) | Code complete; awaiting DroneRF download for real numbers |
| Acoustic (Layer 2) | Not started |
| Visual / YOLOv8 (Layer 3) | Not started |
| Sensor fusion (Layer 4) | Not started (stub only, see below) |
| BICE | Not started |
| GNN-SIM | Not started |
| Alert engine / dashboard | Not started |

**BICE and GNN-SIM will run on simulated trajectory data only until
explicitly stated otherwise. Every README/docstring/model card for those
two modules will say "SIMULATION DATA — not field validated."**

## What's actually implemented right now

- **Repo structure**: `data/{raw,processed,sim}`, `src/{common,rf,acoustic,
  visual,fusion,bice,gnnsim,alert,sim}`, `notebooks/`, `scripts/`, `tests/`,
  `configs/`, `weights/`, `docs/`.
- **`src/common/schema.py`**: the shared `ModalityOutput` Pydantic model
  every detection module will emit (`modality`, `confidence`, `class_label`,
  `timestamp`, `latency_ms`, `metadata`), with validation tests.
- **`src/common/config.py`** + **`configs/default.yaml`**: single YAML
  config for paths, sample rates, model hyperparameters, fusion weights,
  and alert thresholds, shared across future modules.
- **`src/common/tracking.py`**: local MLflow experiment tracking (SQLite
  backend, no cloud dependency).
- **Stub pipeline**: `src/common/dummy_emitter.py` fabricates a fake
  `ModalityOutput`, `src/fusion/stub_fusion.py` averages confidences across
  whatever came in. This exists only to prove the schema-based wiring works
  before any real model is trained — it is throwaway scaffolding, not a
  detector.
- **RF module (`src/rf/`, Phase 1)** — real public dataset (DroneRF), not
  simulation:
  - `labels.py` decodes the dataset's 5-bit BUI ground-truth codes into three
    selectable tasks (`binary`, `drone_type`, `flight_mode`).
  - `preprocess.py` turns raw samples into `(2, 129, 128)` log-power STFT
    spectrograms — the two 40 MHz receiver halves of the 2.4 GHz band become
    two channels of one observation. Used identically at training and
    inference time, so there is no train/serve skew.
  - `dataset.py` discovers L/H file pairs, cuts them into memory-mapped
    window shards, and **splits by segment rather than by window** so
    near-duplicate windows cannot leak from train into test.
  - `model.py` — a 93,700-parameter CNN sized for the CPU-only target.
  - `detector.py` — `RFDetector` emitting `ModalityOutput` with *measured*
    end-to-end latency (preprocessing included, not just the forward pass).
  - `metrics.py` — numpy-only confusion matrix / P-R-F1 / balanced accuracy,
    so the definition behind every reported number is checked in.
- **RF scripts**: `prepare_dronerf.py`, `train_rf.py`, `eval_rf.py`,
  `benchmark_rf_latency.py`, plus `make_synthetic_dronerf.py` for running the
  pipeline without the 40 GB download. Full instructions in
  [`docs/phase1_rf.md`](docs/phase1_rf.md).
- **Tests**: 106 unit tests across the Phase 0 files plus `test_rf_labels.py`,
  `test_rf_preprocess.py`, `test_rf_dataset.py`, `test_rf_model.py`,
  `test_rf_metrics.py`, `test_rf_detector.py`. All passing (see below).

## Setup (verified on a fresh clone)

Requires Python 3.11+. Two supported install paths — pick one:

### Option A: pip + requirements.txt (fastest to verify)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -v
```

### Option B: Poetry

```bash
pipx install poetry   # if not already installed
poetry install
poetry run pytest tests/ -v
```

Both install the same core dependency set: numpy, scipy, pandas, pydantic,
pyyaml, torch (CPU build), torchvision, mlflow, pytest. Phase-specific
dependencies (Ultralytics, PyTorch Geometric, Optuna, pyroomacoustics,
hydra-core, FastAPI, etc.) are added only when their phase begins, and only
after being asked about per the project's dependency policy.

## Running the tests

```bash
pytest tests/ -v
```

Current result: **106 passed**, 0 failed (last verified 2026-08-27).

## Honest numbers

### RF accuracy — not measured yet

No accuracy, precision, recall, or F1 figure exists for the RF module. The
real DroneRF dataset is not on this machine, and the only numbers the pipeline
has produced came from fabricated smoke-test data, which means nothing. The
eval script (`scripts/eval_rf.py`) is checked in and ready; the moment
`data/raw/dronerf/` is populated it produces the first real numbers, and they
get reported here exactly as measured.

### RF CPU latency — measured, on a busy box

Full path (STFT preprocessing + CNN forward), `(2, 16512)` input, 200 reps:

| torch threads | end-to-end mean | median | p95 |
|---|---|---|---|
| 1 | 72.7 ms | 70.3 ms | 98.8 ms |
| 2 | 54.4 ms | 52.4 ms | 76.4 ms |

**These are upper bounds, not the target's figures.** The dev box is a 4-core
machine with ~1.5 GB free RAM that sat at load average 4–8 during measurement;
runs varied by 2× and 4 threads came out *slower* than 2, which is contention,
not scaling. The benchmark records load average and free memory into
`docs/rf_latency.json` so no figure can be quoted without its conditions.
Re-measure on an idle i7 target before treating any of it as the real latency.
The forward pass is ~90% of the cost, so there is clear headroom — see the
follow-ups in [`docs/phase1_rf.md`](docs/phase1_rf.md).

## Repo structure

```
data/{raw,processed,sim}/   # datasets (gitignored, see phase docs for how to obtain)
src/common/                 # shared schema, config, MLflow helpers
src/{rf,acoustic,visual}/   # per-modality detection modules (Phases 1-3)
src/fusion/                 # sensor fusion engine (Phase 4)
src/bice/                   # behavioral intent classification (Phase 6, SIMULATION DATA ONLY)
src/gnnsim/                 # swarm intelligence module (Phase 7, SIMULATION DATA ONLY)
src/alert/                  # alert engine (Phase 8)
src/sim/                    # trajectory simulation framework (Phase 5)
notebooks/, scripts/, tests/, configs/, weights/, docs/
```

See `CLAUDE.md` for detailed session-to-session project state.
