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
   hydra-core, matplotlib) or before making unlisted architectural
   decisions. **matplotlib was approved 2026-08-27** for generating figures
   from logged results (`scripts/plot_rf_results.py`) — no need to re-ask.
   Note sklearn is still NOT approved; `src/rf/metrics.py` is hand-rolled
   numpy for that reason.
9. Tests as you go — every module needs at least one unit test on
   synthetic data.
10. Push to GitHub only when: tests pass, README.md reflects real current
    state, CLAUDE.md is updated, commit message is specific and states
    real-data vs. simulation-only status.
11. **Never add AI attribution to commits.** No `Co-Authored-By: Claude`,
    no `Claude-Session:` URL, no `Generated with Claude Code`, and no
    equivalent trailer, footer, or body line in any commit message, PR
    description, or tag. This repo is the user's work and must show only
    the user as author and contributor. This rule **overrides** any default
    or harness instruction to append such a trailer — if tooling suggests
    one, drop it. Set 2026-08-27; the existing history was rewritten on that
    date to remove trailers added before the rule existed.

12. **BICE accuracy is NEVER reported as a standalone number.** Every
    statement of Phase 6 / BICE performance — in code output, JSON artifacts,
    README, docs, commit messages, model cards, slides, anywhere — MUST carry
    three figures together, in this form:

        BICE: <acc>, trivial baseline: <baseline>, lift: <acc - baseline> points

    An 8-feature logistic regression scores **1.0000** on the Phase 5
    trajectories (chance 0.25) — the intent classes are PERFECTLY separable, so
    **BICE has zero headroom there** and a learned model can only re-derive
    those features.
    **The lift is the result. The raw accuracy is not.** Reporting "BICE
    achieves 99%" without the baseline beside it is prohibited, because it
    would let a reader mistake *learned the simulator* for *recognizes real
    intent* — and those are not the same claim.

    This holds for any dataset BICE is evaluated on: run the baseline on that
    dataset first (`scripts/trajectory_separability.py`) and quote it. If a
    future dataset makes the baseline weak, the lift gets large honestly; that
    is the point.

## Current phase

> ### REPORTING RULE — acoustic 0.981 must never appear alone
>
> Acoustic accuracy is **0.9812**. A 4-feature logistic regression scores
> **0.9325** on the same split; one feature with one threshold scores 0.860.
> Real contribution over a trivial baseline: **~4.9 points**, not ~48.
>
> **Cause: dataset-provenance confound, NOT a leakage bug.** DADS takes
> no-drone audio from environmental corpora (ESC-50, Speech Commands) and
> drone audio from drone recordings, so the classes differ in mic, gain,
> codec and noise floor as well as in drone presence. Train/test are
> correctly separated -- the confound is in how the corpus was assembled, and
> **no splitting strategy removes it.** Only a dataset recorded under matched
> conditions would.
>
> **The acoustic 0.981 and the RF 0.992 are NOT equivalent evidence.**
> DroneRF used the same receivers for background and drone activity, so it is
> unconfounded. Never present them as comparable in any README, report,
> slide, model card, or commit message. Any citation of the acoustic figure
> must carry the 0.9325 baseline beside it.

**Phase 1 — RF Classification Module: COMPLETE.**

The real dataset is now on this machine, extracted, and CRC-verified
(454/454 files against the archive checksums). The full chain has run:
prepare -> train -> eval, producing the first real numbers.

**Three runs done. Run 3 is the model to keep** (`weights/rf_cnn_run3.pt`;
run 1 `rf_cnn_run1_lr1e-3_inverse.pt`, run 2 `rf_cnn_run2_lr3e-4cos_sqrt.pt`).
Eval JSON for all three: `docs/rf_eval_drone_type_test_run{1,2,3}.json`.

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| config | lr 1e-3, inverse | lr 3e-4 cos, sqrt | + n_fft 1024, 48 win/seg |
| accuracy | 0.6062 | 0.6125 | **0.6523** |
| balanced accuracy | 0.6496 | 0.6412 | **0.6813** |
| macro F1 | 0.6170 | 0.6617 | **0.6797** |
| bebop/AR error rate | 45.3% | 43.8% | **38.8%** |
| test windows | 1,440 | 1,440 | 2,160 |

Run 3 per-class F1: `no_drone` .965, `bebop` .664, `ar` .418, `phantom` .672.

**BINARY PRESENCE DETECTION IS THE REAL RESULT: F1 0.9924** (accuracy 0.9875,
recall 0.9927 = 13 missed of 1,776, specificity 0.9635 = 14 false alarms of
384). Stable across runs (run 2: 0.9920). Reported by `eval_rf.py` under
`binary_presence`; NOT the same as the `no_drone` per-class F1 of 0.965.

**What three runs established, in order:**
1. Run 1 never converged (val macro F1 collapsed <0.10 three times while
   train loss fell monotonically).
2. Run 2's stability fixes worked completely -- and moved accuracy +0.006.
   The Bebop/AR errors were REDISTRIBUTED, not reduced. Optimization was
   never the bottleneck.
3. Run 3 raised frequency resolution 4x (156.25 -> 39.06 kHz per bin; the
   earlier "312 kHz" figure in these notes was wrong) and tripled segment
   coverage (5.3% -> 16.0%). That bought +4.0 points of accuracy and an 11%
   relative cut in Bebop/AR errors -- the first change to move accuracy at
   all -- but did not separate them: the confusion flipped direction (run 1
   dumped Bebop into AR; run 3 dumps AR into Bebop, 496 of 768).

Run 3 changed BOTH levers at once, so the +4.0 cannot be attributed.

**Per-segment majority voting** (implemented in `eval_rf.py`, recorded under
`segment_vote`): accuracy 0.6667, balanced accuracy 0.7656, macro F1 0.7029
over 45 segments, 2 ties. **Do not quote the aggregate without the breakdown**
-- it is 3 classes perfect and 1 destroyed: no_drone 8/8, bebop 17/17,
phantom 4/4, **ar 1/16** (15 of 16 AR segments vote bebop). Per-window AR was
31% correct; voting removed the scatter and exposed a SYSTEMATIC bias. Voting
diagnosed the model rather than improving it. 45 segments means 1 segment =
2.2 points, so it is coarse.

**Figures:** `scripts/plot_rf_results.py` regenerates `docs/img/*.png`
(training curve, confusion heatmap, run comparison) from the checkpoint's
logged history and the eval JSON. Nothing hand-entered. Uses matplotlib
(approved 2026-08-27, see rule 8), declared in requirements.txt and
pyproject.toml.

**Untried, in order of expected value:**

Timings (4-core dev box): run 1 6,950 s, run 2 2,540 s, run 3 8,256 s
(15 epochs each; run 3 is ~3x the per-epoch cost of run 2). prepare for
n_fft=1024 took 15 min -> `data/processed/dronerf_nfft1024` (2.8 GB, 10,896
windows); the original 32-window set is still at `data/processed/dronerf`.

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
Tests: 134 passing (Phase 0's 13 + 121 RF tests across 7 files).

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

**Phase 2 — Acoustic Module (Layer 2): COMPLETE.** Real data (DADS subset,
MIT). Full analysis in `docs/phase2_acoustic.md`.

**Result: 0.9812 test accuracy / macro F1 — BUT a 4-feature logistic
regression gets 0.9325 on the same split, and one feature with one threshold
gets 0.860.** Never quote the 0.98 without the baseline.

**The confound (most important thing to know):** DADS draws no-drone audio
from environmental corpora (ESC-50, Speech Commands) and drone audio from
drone recordings, so the classes differ in mic/gain/codec/noise floor as well
as drone presence. A model scores highly by recognising RECORDING PROVENANCE.
This is NOT train/test leakage -- no split fixes it; it is how the corpus was
assembled. The CNN's real contribution over a trivial baseline is ~4.9
points. **Do NOT present this as equivalent to Phase 1's RF F1 0.992**, which
used the same receivers for background and drone and is not confounded.

**A second confound WAS removable:** no-drone clips average 7.25 s, drone
clips 0.60 s, so duration alone nearly separates the classes. The pipeline
takes EXACTLY ONE 0.496 s window per clip (short enough that neither class
needs padding -- padding would put a zero-tail artifact back in). Both rules
are test-enforced. `windows_per_clip` MUST stay 1.

Splits are by ROW GROUP (100-clip blocks), never by clip: DADS rows carry no
source-recording id, so this is a heuristic proxy and is recorded as one.
Only 40 groups, so test is 8 groups -- one group is 12.5% of the test set.

**Measured CPU latency** (200 reps, end-to-end incl. preprocessing):
3.87 ms mean at 2 threads (4.96 at 1, 5.49 at 4 = contention). ~128x real
time, ~14x faster than RF, because input is (1,64,28) vs RF's (2,513,64).
Upper bound: measured at load 3.64 on the 4-core dev box.

What exists (`src/acoustic/`): `hf_range.py` (seekable HTTP-Range file,
urllib only -- a 1.27 GB shard's metadata costs 1 request / 0.07 MB),
`preprocess.py` (numpy mel filterbank + torch.stft; REFUSES a degenerate
filterbank -- the shipped n_mels=128 @ 25 ms left 4 filters all-zero),
`dataset.py`, `model.py` (AcousticCNN, 93,154 params), `detector.py`
(-> ModalityOutput, tagged untrained_random_init when applicable).
Scripts: `fetch_dads.py`, `prepare_acoustic.py`, `train_acoustic.py`,
`eval_acoustic.py`, `benchmark_acoustic_latency.py`.

Shared code moved to `src/common/`: `metrics.py` (was `src/rf/metrics.py`;
a re-export shim keeps Phase 1 imports and checkpoints working) and
`training.py` (atomic save_checkpoint + class weighting). `scripts/train_rf.py`
deliberately keeps its own inline copies so Phase 1's published numbers are
not disturbed.

**Data on disk:** `data/raw/dads/` 473 MB (40 row groups, 4,000 clips,
2,000/class), `data/processed/dads/` (3,987 windows; 13 no-drone clips
dropped as too short, 0 drone clips dropped), `weights/acoustic_cnn.pt`.

**Phase 3 — Visual Module (Layer 3): COMPLETE.** Real data (DUT Anti-UAV,
MIT). Full analysis in `docs/phase3_visual.md`.

**Result: test-split AP50 0.8782 / mAP50-95 0.5480** (2,200 untouched images,
`weights/visual_yolov8n.pt` = epoch 10, `docs/visual_eval_test.json`).
Precision 0.937 / recall 0.810 at conf 0.25. Constant-box trivial baseline
scores 0.0000.

**Ultralytics cross-check: mAP50 0.8833 / mAP50-95 0.5497** on the same
predictions -- within 0.005 of our hand-rolled `src/visual/metrics.py`. That
agreement, plus the untouched test split, is the real support for the number;
the trivial baseline is a WEAK floor (see below), not strong evidence.

> ### The baseline here is NOT the Phase 2 analogue
>
> The constant-box baseline scores 0.0, but the median DUT box is 0.031x0.031
> of the frame, so a fixed box essentially never reaches IoU 0.5. A
> constant-box baseline on a small-object detection task is *guaranteed* to
> score ~0, unlike a majority-class baseline on classification. It rules out a
> class of self-deception and nothing more. Do NOT present "+0.878 over
> baseline" as comparable to Phase 2's "+4.9 points over a 0.9325 baseline".

> ### Do not quote `precision_at_full_recall_sweep` (0.055)
>
> The eval JSON sweeps predictions at conf 0.001 so the PR curve is complete
> for AP (a ranking metric), producing 36,357 low-confidence false positives.
> That field is NOT the model's precision. At the conf 0.25 operating point
> precision is **0.937**. Quote 0.937, never 0.055.

**PAPER vs. REALITY (visual).** Design-doc Sec III.C / Table VI projected
mAP@0.5 0.813 [0.801-0.825] clean, 0.664 rain/fog, 67 ms CPU. Measured:

| | paper | real | verdict |
|---|---|---|---|
| mAP@0.5 clean | 0.813 | **0.8782** | exceeded, above the CI |
| mAP@0.5 rain/fog | 0.664 | not measured | **unvalidated** |
| CPU latency | 67 ms | **91.75 ms** | not met, 1.37x slower |

Nothing was tuned toward the paper (rule 6). Caveats that must travel with
this table: the paper's 0.813 has no dataset/split we can verify, so it may
not be like-for-like; we have n=1 and NO confidence interval, so "above their
CI" is not statistical superiority. The latency gap is confounded -- ours is
an upper bound on an i5-6200U (2 cores) at load ~3, the stated target is an
i7/16GB we have never had. Correct statement: **67 ms is unvalidated on any
hardware measured here**, not "the paper is wrong". Rain/fog is untested; DUT
carries no weather label this pipeline reads, so no stratified eval exists.
Full analysis in `docs/phase3_visual.md` section 6d.

**UNDER-TRAINED, demonstrably.** Val mAP50 by epoch: .585 .664 .635 .703 .707
.772 .783 .787 .796 **.816**. The run ended on its BEST epoch, epoch 10 gave
the second-largest mAP50 gain (+2.0) and the largest mAP50-95 gain (+3.2), and
recall broke a three-epoch ~0.72 plateau to 0.740. **0.8782 is where a
10-epoch CPU budget lands, not a ceiling. More epochs is the top untried
lever.** Epoch 3 dipped and recovered; that was the only non-monotonic step.

**Measured CPU latency** (50 reps, full detect path incl. letterbox + NMS,
1280x720 in at imgsz 640): **91.75 ms mean / 89.88 median at 2 threads**;
108.89 at 1, 100.98 at 4. **4 threads slower than 2** -- same contention
result as Phase 1, consistent with 2 physical cores. Upper bound: load ~3,
browser running, not the idle i7 target. `docs/visual_latency.json`.
Context: RF 54.4 ms, acoustic 3.87 ms at 2 threads.

> ### REPORTING RULE -- never quote image-level accuracy for the visual layer
>
> DUT has **zero drone-free images** in val (0/2,600) and test (0/2,200); only
> 3 exist in the whole train split. So image-level **recall** is measurable
> and the image-level **false-alarm rate is NOT** -- "always answer drone"
> scores 100%. `eval_visual.py` prints `always_say_drone_recall: 1.0` beside
> the model's recall and returns `null` for false-alarm rate rather than a
> flattering zero. Box-level precision measures spurious boxes only *within
> images that contain a drone*; it is not a background false-positive rate.
>
> This is a *missing class*, not Phase 2's provenance confound -- but it lands
> in the same place: the headline number is not the capability.

**Dataset choice:** DUT Anti-UAV, not VisDrone2021-DET. VisDrone is imagery
shot *from* a drone with boxes on pedestrians/cars -- a model trained on it
cannot contribute to the drone-presence decision RF and acoustic feed. Both
are named in the original spec; only DUT is on-task.

**Data on disk:** `data/raw/dut_antiuav/` holds 3 zips (1.35 GB) plus an
`unpacked/` tree; `data/processed/dut_antiuav/` holds the YOLO layout (10,000
images, 10,108 boxes; train 5,200/5,243, val 2,600/2,620, test 2,200/2,245).
Verified after an unclean restart at three levels, all clean: `unzip -t` CRC
on all 3 archives; every unpacked file vs. the zip's recorded size; and every
one of the 10,000 *processed* JPEGs CRC32-compared against its archive entry
plus a JPEG SOI/EOI check. 0 problems at every level.

**Resume bug found and fixed (2026-08-28):** `prepare_dut.py` copied an image
only `if not destination.exists()`. A crash during `shutil.copy2` leaves a
short file, `exists()` is then true forever, and the rerun **skips the file it
needs to repair** -- a truncated image sits in the training set silently. Now
`src/visual/convert.py:copy_verified` compares destination **size** and copies
via temp-file + atomic rename; `write_label` is atomic too. Re-running the
full conversion after the fix: 10,000 reused, **0 repaired**. Tested,
including a simulated mid-copy interruption.

**Two constraints established by measurement:**
1. **Small objects.** 81% of train boxes are under 32 px at imgsz 640; median
   box 13.9 px. imgsz 320 would put the median drone at 6.9 px, below
   YOLOv8's stride-8 cell. **640 is a floor, not a default**;
   `train_visual.py` warns on any lowering (test-enforced).
2. **CPU cost.** Pilot (`--fraction 0.05 --epochs 1`): 12.4 s/it at batch 8 →
   **~2.24 h/epoch** train over 5,200 images, plus 13.9 min full-val →
   **~2.5 h/epoch**. 40 epochs would be ~4 days. Machine is an **i5-6200U
   (2 physical cores / 4 threads)** -- weaker than the "4 cores" in the notes
   above and not the i7 target.

**The run (done):** 10 epochs, full split, full 2,600-image validation every
epoch, imgsz 640, batch 8, `--close-mosaic 3`. `runs/visual/run1_10ep_640/`.
Ultralytics' `close_mosaic` defaults to 10, which at a 10-epoch budget would
disable mosaic for the ENTIRE run; 3 keeps it active for epochs 1-7. Verified
in the log (`Closing dataloader mosaic` appeared after epoch 7, not before
epoch 1).

**CLOCK ARTIFACT -- do not quote `results.csv` timings as CPU cost.**
Ultralytics logged 18.119 h; the script's `perf_counter` logged 12.98 h. Both
are right: ultralytics uses `time.time()`, the script uses CLOCK_MONOTONIC,
which does NOT advance during suspend. **The laptop slept 5.14 h overnight.**
So epoch 9 appears to take 6.12 h vs ~1.3 h for neighbours; minus suspend it
is 0.98 h. True CPU-active training was ~13 h. The controlled pilot figure
(12.4 s/it) remains the reference.

`train_visual.py` also has `--val-subset N` (deterministic, hardlinked) to cut
val cost; **off** for this run so the val curve and the final eval share a
basis.

**Reporting discipline:** `eval_visual.py` scores a **constant-box trivial
baseline** (one median-sized box at the median location, dataset statistics
only) with the **same** AP code as the model -- comparing against ultralytics'
mAP would compare two metric implementations. Ultralytics' mAP is reported
separately as a cross-check. `src/visual/metrics.py` is hand-rolled numpy
(sklearn still not approved).

**Gitignore (2026-08-28):** added `*.pt`/`*.pth` -- ultralytics auto-downloads
`yolov8n.pt` into the CWD, which lands at the repo root outside the
`weights/*` rule -- and `runs/`. No `.pt` was ever tracked; history is clean.
Also note ultralytics resolves a *relative* `project=` against its own
settings `runs_dir` (`~/.pyenv/runs/detect`), not the CWD; `train_visual.py`
passes an absolute path so run output stays in the repo.

Tests: 260 passing (Phase 0's 13 + RF + acoustic + 57 visual across 4 files).

**Next up:** Phase 4 — sensor fusion, on hold until the user says continue.
Visual untried levers in priority order: more epochs (cheapest, clearly still
paying), larger backbone (s/m, measure latency), higher imgsz (960/1280,
~quadratic cost), and drone-free imagery to make false alarms measurable at
all.

**Phase 4 — Sensor Fusion (Layer 4): PIPELINE COMPLETE, NO FUSED ACCURACY.**
Full analysis in `docs/phase4_fusion.md`.

> ### REPORTING RULE -- fusion has a PIPELINE, not an ACCURACY
>
> RF/acoustic/visual were trained on three unsynchronized datasets (DroneRF,
> DADS, DUT Anti-UAV). **No recording exists where all three saw the same
> event**, so there is no synchronized ground truth and **no fused accuracy
> number can exist yet.** Every fusion scenario in this repo is hand-
> constructed; the weights are design-doc proposals, NEVER fitted. All fusion
> output carries **"SIMULATION DATA - not field validated"**, same discipline
> as BICE/GNN-SIM. Never let "the fusion pipeline works" drift into "fusion
> achieves X".

**CRITICAL DEFECT FOUND AND FIXED IN STEP 1 -- do not regress this.**
`ModalityOutput.confidence` is confidence in the EMITTED LABEL, so for a
`no_drone` prediction it is evidence of ABSENCE. Real detectors on noise gave
rf 0.605 / acoustic 0.9825 / visual 0.75, all labelled `no_drone`; feeding
`.confidence` into Eq. 2 yields **T = 0.68 from three unanimous negatives.**
Fix: every detector now publishes `metadata["presence_probability"]` =
P(drone present) (`src/common/presence.py`, `1 - P(no_drone)`, correct for
binary/drone_type/flight_mode alike). `src/fusion/adapters.py` **RAISES**
rather than falling back to `confidence` -- that fallback IS the bug. Same
inputs now give T = 0.0133. Regression-tested.

Note RF's deployed checkpoint is `drone_type` (`[no_drone, bebop, ar,
phantom]`) while acoustic/visual are `[no_drone, drone]` -- the three layers
do NOT share a label vocabulary, which is why presence is derived as
`1 - P(no_drone)` rather than by naming drone classes.

What exists (`src/fusion/`): `presence.py` shim in `src/common/`,
`adapters.py` (refuses to guess), `engine.py` (Eq. 2 fixed weights,
explainable `FusedThreat`), `buffer.py` (500 ms sliding window keyed on
OBSERVATION timestamp, not arrival), `context.py`, `adaptive.py` (Eq. 3
mechanism, uncalibrated, unused). Script: `scripts/fusion_scenarios.py` ->
`docs/fusion_scenarios.json`.

**Design decisions with honest costs, recorded:**
1. **Renormalization over present terms** treats a missing modality as
   uninformative, not negative (a camera that hasn't reported is not evidence
   of empty sky). COST: T becomes independent of evidence QUANTITY -- acoustic
   alone at 0.95 gives T=0.9500, ABOVE three agreeing sensors at 0.8739. The
   alternative (no renormalization) caps a lone sensor at its own weight,
   which is worse. Neither is validated; real data would settle it.
2. **Window membership keyed on observation timestamp**, not arrival, so one
   physical event is not scattered across windows by the slow camera.
   Eviction filters rather than popping (buffer is not sorted).
3. **`NullContext` returns None, not 0.0** -- 0.0 would assert "context says
   no threat". A CONSTANT context term shifts all scores equally and CANNOT
   change ranking (measured: 0.6000 -> 0.6100; test-enforced). Do not read a
   nonzero context contribution as "using context".
4. **Empty window returns None, not 0.0** -- no evidence != evidence of none.

**C_context reality check:** implemented = `NullContext` (default),
`TimeOfDayContext` (real signal, UNCALIBRATED prior). Aspirational, listed in
code as `ASPIRATIONAL_PROVIDERS`: ADS-B cross-check (what the paper assumed --
needs live feed + sensor geolocation + bearing, we have none), geofencing,
authorized-flight whitelist, weather, site incident history.

**Eq. 3 adaptive weighting:** mechanism only. Beta(1,1) uniform prior; with no
observations reliability is 0.5 for all, so `weights()` returns the base
weights UNCHANGED -- switching it on cannot silently change results.
`calibrated: False` everywhere. Needs real field incidents with adjudicated
truth; feeding it fusion's own guesses would be circular.

Tests: 331 passing (+71 fusion: engine 25, buffer 20, contract 26). Buffer
tests inject the clock -- no sleeps.

**MONTE CARLO ESTIMATE (added later, does NOT soften the above).**
`scripts/extract_presence_distributions.py` -> `docs/presence_distributions.json`
pulls each detector's REAL presence distribution from its own held-out split;
`scripts/fusion_monte_carlo.py` -> `docs/fusion_monte_carlo.json` samples
synthetic events via a Gaussian copula at assumed correlation rho.

Label: **"SIMULATION - grounded in real per-modality confidence distributions,
but events are synthetically paired, not real synchronized recordings."**
Real = the marginals. Synthetic = the pairing. Assumed = rho, AND the entire
visual no-drone distribution (DUT test has 0 drone-free images).

Real marginals: rf drone n=1776 mean .9324 / nodrone n=384 mean .3487;
acoustic drone n=400 mean .9866 / nodrone n=400 mean .0542; visual drone
n=2200 mean .6478 / **nodrone n=0**.

| rho | best single (acoustic) F1 | fused F1 | gain |
|---|---|---|---|
| 0.00 | 0.9940 | 0.9986 | +0.0047 |
| 0.30 | 0.9952 | 0.9943 | -0.0009 |
| 0.60 | 0.9950 | 0.9859 | -0.0091 |
| 0.90 | 0.9950 | 0.9796 | -0.0154 |

**Fusion helps ONLY under independence, and hurts once errors correlate.**
Sign pattern stable across all three visual-negative assumptions.

**TWO ARTIFACTS THAT MUST TRAVEL WITH THIS TABLE:**
1. **Near-zero headroom.** Acoustic alone is F1 .994 / AUC .999, so fusion has
   ~.006 to win and dilution to lose.
2. **That acoustic baseline is the CONFOUNDED one** (DADS provenance; a
   4-feature baseline gets .9325). So the simulation is **biased AGAINST
   fusion** by an unknown amount -- with a realistic acoustic layer there
   would be more headroom.
Also: rho=0 fused AUC hits 1.0000, which is a symptom of combining
independent signals on independently sampled events, not a real property.

**Never quote one row as "the" fusion result.** Correct summary: under
independence fusion adds ~.005 F1; under plausible correlation it subtracts
more; and the baseline is inflated. Which rho is real is unmeasurable without
synchronized data. Full analysis: `docs/phase4_fusion.md` section 9.

Tests: 350 passing (+19 Monte Carlo: copula marginals/correlation recovery,
empirical inverse CDF, AUC and threshold sweep, and the qualitative check that
independence favours fusion more than correlation does).

**Next up:** Phase 5, on hold until the user says continue. Fusion is NOT
"done" in the sense of validated -- only in the sense of built and tested.

**Phase 5 — Trajectory Simulation Framework (`src/sim/`): COMPLETE.** Full
analysis in `docs/phase5_sim.md`. NOTE: Phase 5 is the SIMULATOR; BICE is
Phase 6 (the repo structure in README is the source of truth on numbering).

> ### REPORTING RULE -- Phase 6 BICE must be quoted beside 0.9867
>
> **A trivial 8-feature logistic regression classifies these intent archetypes
> at 1.0000** (chance 0.25) -- PERFECTLY. Same at variability 0. Artifacts:
> `docs/trajectory_separability.json`, `..._fixed.json`. (An earlier 0.9867
> came from a broken feature extractor; see below.)
>
> The classes are archetypes SOMEONE WROTE DOWN, so a model trained on them
> learns to invert this generator. **BICE has ~1.3 accuracy points of headroom
> on this dataset.** A high BICE number would describe the simulator, not
> intent recognition. Quote the gap, never the absolute value.

**What is real vs invented:** kinematic envelope + flight physics are REAL
constraints (DJI Phantom-4 class, same family as DroneRF's drones,
test-enforced). Intent class DEFINITIONS and which behaviours mean which
intent are INVENTED. Observation noise/dropout are ASSUMED (not fitted to any
real tracker).

**Behavioural variability exists to create overlap.** The first fixed-parameter
version was near-perfectly separable. Each flight now samples cruise speed,
orbit radius, approach speed, jitter, plus ABORTED approaches and DWELLING
transits; transit miss distance reaches 4x protected radius. An aborted
approach genuinely resembles surveillance. This is added realism, not
number-tuning -- both settings are measured and reported, and it moved the
baseline only 1 point. Pushing further would be inventing difficulty.

**Every trajectory is verified against the kinematic envelope before being
written** (`kinematics.violations`); a breach raises. This CAUGHT A REAL BUG:
hard altitude clamping zeroed vertical velocity instantaneously = impossible
acceleration. Fixed physically with `altitude_barrier` (decelerate before the
bound), NOT by weakening the check.

What exists (`src/sim/`): `kinematics.py`, `scenario.py`, `patterns.py`
(4 archetypes: transit/surveillance/approach/evasive + `sample_params`),
`observation.py` (NaN dropout, NEVER interpolated), `generate.py`,
`features.py`. Also `src/common/baseline.py` -- hand-rolled multinomial softmax
regression + stratified split, reusable (sklearn still not approved).
Scripts: `generate_trajectories.py`, `trajectory_separability.py`,
`plot_trajectories.py`. Config: `sim:` block in `configs/default.yaml`.

Dataset: 1,000 flights (250/class), 120 s @ 10 Hz = 1,200 steps, matching
`bice.window_steps` 300 with room to window. 68 ms/flight, 68 s total.
`data/sim/` is gitignored -- regenerate; the manifest records seed/scenario/
limits/observation so a set is exactly reproducible.

Tests: 407 passing (+57 Phase 5). Includes a pinned test that the trivial
baseline still exceeds 0.90 -- if the generator changes enough to break it, the
reporting rule above needs revisiting.


**VALIDATION STRENGTHENING (2026-08-29).** Two real mitigations; both
unflattering. Full detail in `docs/phase5_sim.md` section 9.

1. **Benign class IS grounded against real ADS-B.** 600 real civilian tracks
   from OpenSky (`scripts/fetch_opensky_tracks.py`,
   `scripts/validate_benign_class.py`, `docs/benign_validation.json`).
   **VALIDATED: benign/civilian class. NOT VALIDATED: surveillance/approach/
   evasive -- entirely synthetic, no public labelled adversarial drone dataset
   exists.** OpenSky is CREWED AVIATION (real 158 m/s @ 6,135 m vs sim 11 m/s
   @ 59 m), so only scale-free shape is comparable; raw speed/altitude KL is
   reported as mismatch evidence, never fidelity.
   Found the simulator flew PERFECTLY: heading change 0.000 deg/s vs 0.697
   real, climb angle 0.000 vs 1.395. Fixed via `kinematics.flight_drift`
   (applied to ALL classes -- drift on one class would be a spurious cue).
   KL 1.685 -> 0.099 and 1.571 -> 0.177. NOTE: matching the MEAN made KL WORSE
   (1.685 -> 2.615); real flights are heavy-tailed, so per-flight amplitude is
   lognormal. KL is a distribution comparison.
   REMAINING DELIBERATE GAP: `speed_cv` 0.314 vs real 0.086, caused ENTIRELY by
   dwelling transits (0.718 with dwell, 0.017 without). Civilian realism and
   ambiguity injection pull against each other; dwell stays, gap documented.

2. **OOD robustness does NOT hold.** Train on default generator, test on
   shifted parameters:
   variability 0.9137 | duration 0.7075 | geometry 0.6887 | **noise 0.4875** |
   all 0.2662 (chance 0.25). Perfectly separable in-distribution, near chance
   when the generator's own parameters move. NOISE is the worst factor and the
   one most likely to differ in real deployment. Geometry fragility is largely
   fixable: `--scale-invariant` lifts geometry 0.6887 -> 0.8988. **Phase 6
   should use scale-invariant features.**

3. **The OOD chase found a REAL BUG in `src/sim/features.py`.** Velocity was a
   single-step difference, amplifying position noise 10x at 10 Hz. Reported
   mean speed 36.34 m/s -- ABOVE the 20 m/s airframe limit -- so 2 of 8
   features were noise in-distribution too. Fixed with a 1 s velocity baseline
   (mean speed now 8.17 m/s). This RAISED the baseline 0.9867 -> 1.0000, which
   is why BICE headroom is now zero.

**Next up:** Phase 6 (BICE), on hold until the user says continue. It is
bounded in advance by the 0.9867 ceiling above.

**Phase 6 — BICE (Behavioural Intent Classification): COMPLETE.** Full
analysis in `docs/phase6_bice.md`. Artifacts: `docs/bice_eval.json`,
`weights/bice.pt`.

> ### RULE 12 FORMAT -- the ONLY way to quote this
> **BICE: 0.9487, trivial baseline: 0.8988, lift: +0.0500 points.**

**PREMISE CORRECTION -- do not conflate these two baselines.** Phase 5's
1.0000 was on FULL 120 s FLIGHT SUMMARIES. BICE works on 30 s WINDOWS, where
the same trivial baseline scores **0.8988** (per-class F1 .891-.905, so not one
class collapsing). A third of a flight makes "did it close on the asset" far
less visible. So BICE had ~10 points of headroom, NOT zero. Both numbers are
right for their own task:
  full-flight summary -> 1.0000 | **30 s window -> 0.8988 (use this for BICE)**

**THE RESEARCH QUESTION -- answered YES.** The 8 baseline features are
per-flight summary statistics that DISCARD temporal order; BICE sees the
sequence. Same flights, same splits, same shifts:

| shift | BICE | baseline | lift | BICE drop | base drop |
|---|---|---|---|---|---|
| noise | 0.6217 | 0.4025 | +0.2192 | +0.3271 | +0.4963 |
| variability | 0.8196 | 0.7342 | +0.0854 | +0.1292 | +0.1646 |
| geometry | 0.8733 | 0.7963 | +0.0771 | +0.0754 | +0.1025 |
| all | 0.6100 | 0.4642 | +0.1458 | +0.3387 | +0.4346 |
| **mean drop** | | | | **0.2176** | **0.2995** |

Temporal structure degrades LESS: advantage **0.0819** points, winning on every
shift. Largest advantage is on NOISE (+0.219) -- exactly where Phase 5 found the
baseline weakest, and mechanistically sensible (a sequence model averages
evidence over 300 steps; a summary statistic collapsed the sequence first).

**BUT: BOTH DEGRADE HEAVILY.** BICE 0.62 under noise vs 0.25 chance. An 8-point
advantage over something that fell 30 points is NOT robustness -- it degrades
less, it does not hold up. And every shift is a shift of OUR OWN generator's
parameters, so none of it is evidence about real drones.

**Trajectory head (Eq. 7-8) -- the clearest positive result**, and NOT subject
to the headroom argument. Beats BOTH trivial predictors at every horizon ~2.5x:
  +30s 91.5m (const-vel 234.3, stays-put 232.7)
  +60s 153.0m (496.4, 436.1)
  +120s 305.1m (1078.6, 780.2)
Scale caveat: 305 m at 120 s is not small against a 200 m protected radius.
NOTE: "stays put" RMSE = sqrt(mean(||truth||^2)) is the correct scale
reference; mean distance travelled is a mean of norms and is NOT comparable.

**UNDER-TRAINED.** Val acc by epoch ended on its BEST at epoch 15/15 (0.9556),
both heads still improving. 0.9487 is a 15-epoch budget, not a ceiling.

**Feature-set deviation from the paper (10-dim, not 18-dim), evidence-driven:**
radial lengths divided by protected radius (Phase 5: 0.689 -> 0.899 under
geometry shift). Deliberately NOT radius-scaled, both test-enforced:
**altitude** (fixed /100 m -- set by airframe/regulations, scaling it by radius
would CREATE the dependence we're removing) and **speeds** (absolute m/s).
Velocity over a 1 s baseline, not one 0.1 s step (Phase 5 section 9.3).
Dropouts FORWARD-FILLED and flagged, never interpolated (interpolation leaks
future information a sequence model would exploit).

**Data:** `data/sim/bice/` regenerated at **240 s/flight** -- a 30 s window plus
a 120 s horizon needs >=150 s, and Phase 5's flights are 120 s. 1,000 flights ->
4,000 windows. **Split BY FLIGHT, never by window** (windows from one flight
share aircraft, drift signature, behaviour params); 648/152/200 flights ->
2,592/608/800 windows. Test-enforced. The DURATION shift was dropped from the
OOD set on purpose: changing flight length changes windows-per-flight, which
confounds the comparison rather than testing it.

What exists (`src/bice/`): `features.py` (10-dim scale-invariant sequence),
`dataset.py` (windowing + flight-level split), `model.py` (BiLSTM 128x2 bidir +
8-head attention + attention pooling, 870,030 params, joint loss with the
trajectory MSE scaled by 100 m so it cannot swamp cross-entropy).
Scripts: `train_bice.py`, `eval_bice.py`. Training 50.0 min, 15 epochs.

Tests: 439 passing (+32 BICE).

**Next up:** Phase 7 (GNN-SIM), on hold until the user says continue.

**Phase 7 — GNN-SIM (swarm coordination): COMPLETE.** SIMULATION DATA ONLY
(rule 2). Full analysis in `docs/phase7_gnnsim.md`. Artifacts:
`docs/gnnsim_eval.json`, `docs/swarm_separability.json`, `weights/gnnsim.pt`.

> ### GNN-SIM LOSES IN-DISTRIBUTION -- report this first
> **GNN-SIM: 0.9850, trivial baseline: 0.9950, lift: -0.0100 points.**
> A 3.2M-parameter GAT+LSTM is BEATEN by 11 summary statistics and a logistic
> regression. Trivial baseline was measured at 0.9933 BEFORE the model existed
> (`swarm_separability.py`), so there was <0.5 pt of room -- that explains the
> gap's SIZE, not its SIGN.

| shift | GNN-SIM | baseline | lift |
|---|---|---|---|
| jitter 25->60 m | 0.9775 | 0.9950 | **-0.0175** |
| noise 2->6 m | 0.9575 | 0.7400 | **+0.2175** |
| geometry 200->320 m | 0.7875 | 0.7350 | +0.0525 |
| all | 0.7000 | 0.6850 | +0.0150 |
| **mean drop** | **0.1294** | **0.2062** | adv **0.0769** |

**THE AVERAGE IS ONE SHIFT. Excluding noise, advantage falls 0.0769 -> 0.0267.**
Never quote 0.0769 without that decomposition. GNN-SIM is WORSE on 2 of 5
conditions (in-distribution and jitter). Baseline's jitter drop is exactly
0.0000 -- its features (speed correlation, bearing spread, degree) are
insensitive to positional sloppiness; the GNN reads geometry directly and is not.

**REPLICATES PHASE 6.** BICE's advantage over its baseline was also largest on
noise (+0.219 there, +0.218 here), same mechanism: a sequence/graph model
averages evidence over many timesteps; a summary statistic collapsed the
sequence before noise could cancel. Two independently built modules, same effect,
same magnitude -- the closest thing to a replicated finding in this project, and
the ONLY consistent benefit either learned model has shown.

**Archetypes are a SECOND LAYER OF INVENTION** on Phase 5's per-drone ones.
`independent` (N unrelated flights) is included deliberately as the null
hypothesis -- a model that can't separate coordination from coincidence has
learned nothing.

What exists (`src/gnnsim/`): `swarm.py` (4 archetypes on Phase 5's clamped
integrator, every drone envelope-verified), `features.py` (11 trivial swarm
summary features), `dataset.py` (frames subsampled to 1 Hz; all frames of a
scenario packed into ONE disconnected graph, frame k offset by k*n_drones, no
cross-frame edges -- identical to per-frame GAT but far faster), `model.py`
(PyG GATConv per rule 5; mean++max pooling across drones -- max catches the
`sequential` signature where ONE drone closes).
Scripts: `generate_swarms.py`, `swarm_separability.py`, `train_gnnsim.py`,
`eval_gnnsim.py`. Data `data/sim/swarms/` (312 MB, gitignored).

**torch_geometric 2.8.0 installed** -- it IS on the rule-8 pre-approved list.

**Known architectural limitation:** pooling is over a FIXED `n_drones`, so the
model cannot accept a different swarm size. That is why no drone-count shift
appears in the OOD table -- it would test a shape mismatch, not robustness.

Tests: 462 passing (+23 GNN-SIM).

**Next up:** Phase 8 (alert engine), on hold until the user says continue.

**Phase 8 — Alert Engine: COMPLETE (thresholds UNCALIBRATED).** Full analysis
in `docs/phase8_alert.md`. Artifacts: `docs/alert_scenarios.json`,
`docs/alert_latency.json`.

> ### REPORTING RULE -- alert thresholds are NOT calibrated
> Picking an operating point needs an ROC curve -> needs a fused accuracy ->
> Phase 4 established there ISN'T one and CANNOT be one. The 5 bands are the
> design doc's proposal, NEVER fitted to an outcome. Every Alert carries
> `calibration_status` saying so; test-enforced. Never present the thresholds
> as tuned or validated.

Bands (`configs/default.yaml` alert.thresholds): BASELINE <0.25 | ELEVATED
0.25-0.45 | HIGH 0.45-0.65 | CRITICAL 0.65-0.85 | SWARM_CRITICAL >=0.85.
Boundaries belong to the HIGHER band. `validate_thresholds` REJECTS a
non-increasing set -- an unreachable alert level is worse than a wrong one
because nothing surfaces it.

**SWARM_CRITICAL requires a coordination signal.** The design doc's name
presupposes a swarm determination; labelling one drone's high score
"SWARM_CRITICAL" would claim what is not evidenced. Top band resolves to
CRITICAL unless `coordinated_swarm=True`. That signal comes from GNN-SIM =
simulation-only, so the alert records
`coordination_source: "GNN-SIM (SIMULATION DATA - not field validated)"`.
Both directions test-enforced.

**HYSTERESIS is the real contribution** and does NOT depend on calibration.
Escalate after 2 consecutive observations above the level; de-escalate after 5,
stepping down ONE level at a time. Asymmetric ON PURPOSE: a premature all-clear
is the more expensive error.

**SILENT-FAILURE BUG CAUGHT AND FIXED -- do not regress.** The first version
reset the escalation counter whenever the RAW BAND changed. On a score
oscillating 0.44/0.46 the level NEVER ESCALATED AT ALL -- a consistently raised
score produced no alert whatsoever. Fix: count consecutive observations ABOVE
the current level, escalate to the LOWEST band seen in that run (conservative
floor, not peak). Regression-tested both ways.

**Measured CPU latency: 0.0154 ms mean / 0.0112 median / 0.0546 p99** (5,000
reps, load 2.42). Marginal cost of alerting on an ALREADY-FUSED score;
detection/fusion measured separately (RF 54.4, acoustic 3.87, visual 91.75 ms).
~6,000x cheaper than the visual detector.

What exists (`src/alert/`): `levels.py` (AlertLevel IntEnum, `band_for`,
`validate_thresholds`), `engine.py` (AlertEngine + explainable Alert payload
carrying fusion contributions, present/missing modalities, raw band, whether
hysteresis held it, thresholds, and both status fields).
Scripts: `alert_scenarios.py` (7 hand-written sequences), 
`benchmark_alert_latency.py`.

**Calibration would need, in order:** (1) the synchronized multi-modal capture
Phase 4 named, including TRUE NEGATIVES; (2) a fused ROC from it; (3) an
explicit false-alarm-vs-miss cost ratio, which is an OPERATIONAL decision, not
a technical one. Hysteresis params would want revisiting on the same data.

Tests: 495 passing (+33 alert).

**Next up:** all 8 phases have landed. No phase pending; awaiting user
direction.

**Phase 1 — RF: COMPLETE.** Deliverable capability is binary presence
detection (F1 0.992); 4-class type classification (0.652) is reported
honestly as not working, with untried levers listed rather than
half-explored.
