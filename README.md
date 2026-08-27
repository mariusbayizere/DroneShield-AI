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

## Status: Phase 1 (RF classification) — trained and evaluated on real DroneRF

The RF module is implemented and has now been trained and evaluated on the
**real DroneRF dataset** (227 segments, 45 GB, every file CRC-verified against
the source archives). Real numbers are reported below, including the bad ones:
drone *presence* detection is near-solved (0.958 F1), drone *type*
discrimination is not (0.6062 accuracy, and Bebop recall is 0.116).

| Module | Status |
|---|---|
| RF (Layer 1) | Trained + evaluated on real DroneRF; presence works, type does not |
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
- **Tests**: 111 unit tests across the Phase 0 files plus `test_rf_labels.py`,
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

Current result: **111 passed**, 0 failed (last verified 2026-08-27).

## Honest numbers

### RF accuracy — measured on real DroneRF (task: `drone_type`)

Produced by `scripts/eval_rf.py` from `weights/rf_cnn.pt` on its stored
held-out split; full output in
[`docs/rf_eval_drone_type_test.json`](docs/rf_eval_drone_type_test.json).
Test set: **45 segments / 1,440 windows**, split by segment (never by window),
so no windows from a training recording appear in test.

| metric | value |
|---|---|
| accuracy | **0.6062** |
| balanced accuracy | **0.6496** |
| macro F1 | **0.6170** |
| weighted F1 | 0.5338 |

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| no_drone | 0.927 | 0.992 | **0.958** | 256 |
| bebop | 0.840 | **0.116** | 0.204 | 544 |
| ar | 0.481 | 0.951 | 0.639 | 512 |
| phantom | 0.873 | 0.539 | 0.667 | 128 |

Confusion matrix (rows = true, cols = predicted):

```
              no_drone  bebop    ar  phantom
no_drone           254      1     0        1
bebop                8     63   469        4
ar                  11      9   487        5
phantom              1      2    56       69
```

**What this actually says.** Drone *presence* is nearly solved: `no_drone`
reaches 0.992 recall and 0.958 F1, with only 2 of 256 background windows
mistaken for a drone. Drone *type* largely failed: 469 of 544 Bebop windows
are classified as AR, which is what drags `ar` precision to 0.481 while its
recall sits at 0.951. The model has learned "is a drone present" and is
mostly guessing "AR" for which one. Bebop's precision of 0.840 against recall
of 0.116 says the signal is there but the decision boundary is not — when it
does commit to Bebop it is usually right, it just almost never commits.

**Caveats that matter more than the headline number.** Validation swung
violently across training (macro F1 by epoch: 0.26, 0.28, 0.04, 0.40, 0.53,
0.17, 0.06, 0.18, 0.44, 0.42, 0.22, **0.62**, 0.35, 0.09, 0.28) while training
loss fell monotonically. Two causes compound: the learning rate is too high
for this setup, and the effective validation sample is **34 segments, not
1,088 windows** — the 32 windows cut from one 0.25 s recording are
near-duplicates and flip together, so a few segments changing class moves the
metric by tens of points. Epoch 12 was selected on val macro F1, and with
swings that large the selected epoch is partly luck. Treat 0.6062 as a
**lower bound from an unconverged, high-variance run**, not this
architecture's ceiling. Phantom's numbers rest on 4 test segments and should
be read as indicative only.

Re-running with a lower learning rate (or an LR schedule) and softer class
weighting is the obvious next step; neither has been done, so neither is
claimed.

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
