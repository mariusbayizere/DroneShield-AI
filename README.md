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

## Status: Phase 0 (project skeleton) — complete

No detection, fusion, or intent-classification model exists yet. This phase
is scaffolding: repo structure, shared schema, config system, and
experiment tracking, proven end-to-end with a stub pipeline test.

| Module | Status |
|---|---|
| RF (Layer 1) | Not started |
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
- **Tests**: 13 unit tests across `test_schema.py`, `test_config.py`,
  `test_tracking.py`, `test_pipeline_stub.py`. All passing (see below).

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

Current result: **13 passed**, 0 failed (last verified 2026-08-24).

## Honest numbers

None yet — no model has been trained or evaluated. This section will be
filled in, phase by phase, with real measured accuracy/latency numbers
(and will say so plainly if they come in worse than the original design
doc's projections).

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
