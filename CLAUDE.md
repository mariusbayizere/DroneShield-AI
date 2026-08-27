# CLAUDE.md — DroneShield-AI project memory

This file is the source of truth for what has actually been built, so a new
session doesn't need the whole spec re-explained. Update the "Current phase"
section at the end of every session (rule 10 in the original task spec).

## Ground rules (do not violate these)

1. RF/acoustic/visual modules: real public datasets only (DroneRF, UAV Audio
   Dataset, VisDrone2021-DET, DUT Anti-UAV). Every reported number needs a
   checked-in eval script.
2. BICE and GNN-SIM: simulation data only until the user explicitly says
   real field data was used. Every README/docstring/model card for these
   two modules must say **"SIMULATION DATA — not field validated."**
3. Target hardware: CPU-only (i7-class, 16GB RAM). Every inference module
   needs a *measured* CPU latency benchmark (script + logged result).
4. Every detection module emits `ModalityOutput` (see
   `src/common/schema.py`) — no per-module glue code in fusion.
5. Prefer maintained libraries (Ultralytics, PyTorch Geometric, Optuna,
   pyroomacoustics, MLflow) over reimplementation.
6. Report honest numbers, including bad ones. Never tune eval to match the
   original paper's projected numbers.
7. Work phase by phase. Stop after each phase, summarize, wait for
   "continue".
8. Ask before installing dependencies outside the pre-approved stack
   (torch, torchvision, torch_geometric, numpy, scipy, pandas, pydantic,
   pytest, mlflow, optuna, fastapi, ultralytics, pyroomacoustics,
   hydra-core) or before making unlisted architectural decisions.
9. Tests as you go — every module needs at least one unit test on
   synthetic data.
10. Push to GitHub only when: tests pass, README.md reflects real current
    state, CLAUDE.md is updated, commit message is specific and states
    real-data vs. simulation-only status.

## Current phase

**Phase 1 — RF Classification Module: TRAINED AND EVALUATED ON REAL DroneRF.**

The real dataset is now on this machine, extracted, and CRC-verified
(454/454 files against the archive checksums). The full chain has run:
prepare -> train -> eval, producing the first real numbers.

**Measured on real DroneRF, task `drone_type`** (45 test segments / 1,440
windows, split by segment; `docs/rf_eval_drone_type_test.json`):

| metric | value |
|---|---|
| accuracy | 0.6062 |
| balanced accuracy | 0.6496 |
| macro F1 | 0.6170 |

Per class: `no_drone` P .927 / R .992 / F1 **.958**; `bebop` P .840 / R
**.116** / F1 .204; `ar` P .481 / R .951 / F1 .639; `phantom` P .873 / R .539
/ F1 .667.

**Read this correctly:** drone *presence* is nearly solved (2 of 256
background windows misfire). Drone *type* largely failed — 469 of 544 Bebop
windows are predicted AR. The model learned "drone or not" and mostly guesses
"AR" for which one.

**The run was unstable and the number is a lower bound.** Val macro F1 by
epoch: .26 .28 .04 .40 .53 .17 .06 .18 .44 .42 .22 **.62** .35 .09 .28, while
train loss fell monotonically 1.2597 -> 0.6403. Two compounding causes: LR
1e-3 is too high here, and **effective val size is 34 segments, not 1,088
windows** (windows from one recording are near-duplicates and flip together).
Epoch 12 was selected on val macro F1; with swings this large the choice is
partly luck. Do not treat 0.6062 as the architecture's ceiling. Next step is
a lower LR / LR schedule and softer class weighting — NOT done, NOT claimed.

Training took 6,950 s (~1h56m) for 15 epochs on the 4-core dev box.

What exists (`src/rf/`):
- `labels.py` — decodes DroneRF's 5-bit BUI structurally (bit 0 = drone
  present, bits 1-2 = model, bits 3-4 = flight mode), not against a hardcoded
  whitelist. Three tasks: `binary`, `drone_type` (default), `flight_mode`.
- `preprocess.py` — raw samples -> `(2, 129, 128)` log-power STFT
  spectrogram. The two 40 MHz receiver halves (L/H) of the 2.4 GHz band are
  two *channels of one observation*, not two samples. Same function at train
  and inference time (no train/serve skew).
- `dataset.py` — L/H pair discovery, windowing, memory-mapped shards,
  `RFWindowDataset`, and `split_segments`, which splits **by segment, never by
  window** (windows from one 0.25 s recording are near-duplicates; a
  per-window split would leak and inflate every number).
- `model.py` — `RFSpectrogramCNN`, 93,700 params, sized for the CPU target.
- `detector.py` — `RFDetector` -> `ModalityOutput`, latency covers
  preprocessing + forward. `RFDetector.untrained()` for benchmarks, always
  tagged `metadata["weights"] = "untrained_random_init"`.
- `metrics.py` — numpy-only confusion matrix / P-R-F1 / balanced accuracy
  (sklearn is *not* on the approved dep list, so it was not used).

Scripts: `prepare_dronerf.py`, `train_rf.py`, `eval_rf.py`,
`benchmark_rf_latency.py`, `make_synthetic_dronerf.py`.
Docs: `docs/phase1_rf.md` (download instructions, design rationale, status).
Tests: 111 passing (Phase 0's 13 + 98 RF tests across 6 new files).

Verified end to end on synthetic data: generate -> prepare -> train (4 epochs,
MLflow logged) -> eval (reproduced the training run's test numbers exactly
from the checkpoint's stored split) -> benchmark.

**Measured RF latency** (200 reps, full path): 72.7 ms mean / 70.3 median at
1 thread; 54.4 / 52.4 at 2 threads. **Upper bounds only** — the dev box ran at
load average 4-8 on 4 cores with ~1.5 GB free, runs varied 2x, and 4 threads
was slower than 2 (contention). The benchmark now records load average and
free RAM into `docs/rf_latency.json`. Re-measure on an idle target. Forward
pass is ~90% of cost -> real optimization headroom, deliberately not taken yet
(it is an accuracy/latency trade-off to decide against real data).

**Data state on this machine:** `data/raw/dronerf/` holds 454 CSVs (45 GB),
all CRC-verified; `data/processed/dronerf/` holds 227 shards / 7,264 windows;
`weights/rf_cnn.pt` is the epoch-12 checkpoint. Re-running `train_rf.py` does
not need prepare again.

**Phase 0 — Project skeleton: COMPLETE.**

What exists right now:
- Repo structure: `data/{raw,processed,sim}`, `src/{common,rf,acoustic,
  visual,fusion,bice,gnnsim,alert,sim}`, `notebooks/`, `scripts/`, `tests/`,
  `configs/`, `weights/`, `docs/`.
- `pyproject.toml` (Poetry, PEP 621 style) + `requirements.txt` (pip
  fallback). Both install the same core deps: numpy, scipy, pandas,
  pydantic, pyyaml, torch, torchvision, mlflow, pytest.
- `src/common/schema.py`: `ModalityOutput` Pydantic model exactly per spec
  (modality, confidence [0,1], class_label, timestamp, latency_ms,
  metadata dict), with validation tests.
- `src/common/config.py` + `configs/default.yaml`: YAML config covering
  paths, RF/acoustic/visual/fusion/alert/bice/gnnsim parameters. Loaded via
  `load_config()`, works regardless of CWD.
- `src/common/tracking.py`: local MLflow tracking helper. Uses
  `sqlite:///mlflow.db` (MLflow >=3 deprecated the plain filesystem
  `./mlruns` backend) — still fully local, no cloud dependency.
- `src/common/dummy_emitter.py` + `src/fusion/stub_fusion.py`: minimal
  stub pipeline (fake module -> `ModalityOutput` -> stub fusion) proving
  the schema-based wiring works end to end. This is throwaway scaffolding,
  not a real module — Phase 1+ replaces the emitter with real RF/acoustic/
  visual models.
- `tests/`: `test_schema.py`, `test_config.py`, `test_tracking.py`,
  `test_pipeline_stub.py` — 13 tests, all passing.

What is NOT built yet: every real detection/fusion/BICE/GNN-SIM module.
Phase 0 is scaffolding only.

**Environment notes for future sessions:**
- No GPU on this machine/target; torch is CPU-only build (`torch==2.12.0+cpu`).
- PyPI downloads on this network are slow (tens of KB/s) — installs that
  pull in torch/mlflow can take several minutes. Plan accordingly, run
  installs in the background and poll rather than blocking.
- `poetry` was freshly installed via `pipx install poetry` at
  `~/.local/bin/poetry` (not on PATH by default in fresh shells).
- MLflow local store is SQLite-based (`mlflow.db`, gitignored), not the
  old `./mlruns` filesystem backend.

- DroneRF real-release facts (verified against the download itself, which
  overrides the paper on one point):
  - Ships as **23 `.rar` archives** (~3.8 GB) in per-drone folders, not loose
    CSVs. Extract flat with `unrar e`; contents do not collide.
  - Filenames are `{BUI}{L|H}_{segment}.csv` — **with** an underscore, and
    0-based indices (`00000H_0.csv`). The Data in Brief paper's example
    (`11010H3.csv`) omits it and is wrong for the release. The loader regex
    accepts both.
  - 227 segments x 2 halves = 454 CSVs, 1,000,000 samples per half.
- Dev box is 4 cores / 7.6 GB RAM and frequently loaded; it is *not* the
  i7/16 GB target. Any latency measured here needs a caveat.

**Next up:** Phase 2 — Acoustic Module (Layer 2), on hold until the user says
"continue". Phase 1 stays open until the real DroneRF data is downloaded and
`train_rf.py` / `eval_rf.py` have produced real numbers.
