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

**Next up:** Phase 1 — RF Classification Module (Layer 1), on hold until
the user says "continue". Will need DroneRF dataset manually placed in
`data/raw/dronerf/` — exact instructions to be given at that phase.
