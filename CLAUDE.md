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

**Two runs done. Run 2 is the model to keep** (`weights/rf_cnn.pt`; run 1
kept at `weights/rf_cnn_run1_lr1e-3_inverse.pt`, run 2 also copied to
`weights/rf_cnn_run2_lr3e-4cos_sqrt.pt`). Test = 45 segments / 1,440 windows,
split by segment. Eval JSON for both: `docs/rf_eval_drone_type_test_run{1,2}.json`.

| metric | run 1 (lr 1e-3, inverse) | run 2 (lr 3e-4 cosine, sqrt) |
|---|---|---|
| accuracy | 0.6062 | **0.6125** |
| balanced accuracy | 0.6496 | 0.6412 |
| macro F1 | 0.6170 | **0.6617** |

Run 2 per class: `no_drone` F1 **.962**; `bebop` F1 .496; `ar` F1 .559;
`phantom` F1 .630.

**The key finding — read this before tuning anything else.** Run 1 did not
converge (val macro F1 collapsed below .10 three times while train loss fell
monotonically). Run 2's stability changes fixed that completely: last four
epochs .63 .66 .67 .66, no collapses. **But accuracy moved +0.006.** Macro F1
rose only because Bebop/AR errors were REDISTRIBUTED, not reduced:

| run | bebop->ar | ar->bebop | total cross-errors |
|---|---|---|---|
| 1 | 469 | 9 | 478 |
| 2 | 278 | 184 | 462 |

3% fewer Bebop/AR mistakes. **Optimization was never the bottleneck; the
features are.** Bebop and AR are not separable in a (2,129,128) log-power
STFT at n_fft=256 (~312 kHz/bin) over a 0.41 ms window. Do not spend more
time on LR/weighting.

Untried levers, in order: (1) frequency resolution — n_fft 1024-4096 and/or
longer windows; (2) use more than 5% of each 10M-sample segment; (3) model
capacity — train acc plateaus at 0.57, so it underfits training too; (4)
report the binary task separately, since presence detection genuinely works
at 0.962 F1 and is currently buried in a 4-class number.

Training: run 1 6,950 s, run 2 2,540 s for 15 epochs. The gap is machine
conditions (run 1 competed with concurrent verification work and read shards
from cold cache), not a property of the hyperparameters.

`train_rf.py` now persists the best checkpoint every time val macro F1
improves, atomically (temp file + rename), tagged `training_complete: False`
mid-run so an interrupted run's checkpoint is self-identifying. It also
supports `--class-weighting none|inverse|sqrt`, `--lr-schedule none|cosine`,
and `--lr-min`.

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
Tests: 120 passing (Phase 0's 13 + 107 RF tests across 7 files, incl. test_train_rf.py).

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
