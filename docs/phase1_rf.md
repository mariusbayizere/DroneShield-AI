# Phase 1 — RF Classification Module (Layer 1)

Classifies drone presence and type from raw 2.4 GHz RF samples using the
public **DroneRF** dataset, and emits a `ModalityOutput` for the fusion layer.

**Data status: real public dataset — not simulation.** The code is complete
and verified end to end, but **on synthetic fixtures only**: the real DroneRF
download is not yet on this machine, so **no accuracy number has been measured
and none is claimed**. See [Status](#status) below.

---

## 1. Getting the data

DroneRF (Al-Sa'd, Allahham, Mohamed, Al-Ali, Khattab, Erbad — *DroneRF
dataset: A dataset of drones for RF-based detection, classification and
identification*, Data in Brief 26:104313, 2019).

- **Download:** <https://data.mendeley.com/datasets/f4c2b4n755/1>
  (DOI [10.17632/f4c2b4n755.1](https://doi.org/10.17632/f4c2b4n755.1))
- **Licence:** CC BY 4.0 — free to use with attribution.
- **Size: over 40 GB.** On this network (tens of KB/s at times) budget hours,
  not minutes, and download it outside the session.

The download arrives as **23 `.rar` archives** (~3.8 GB compressed) in
per-drone folders, not as loose CSVs. Extract them into `data/raw/dronerf/`;
the archives are split per BUI and half and their contents do not collide, so
a flat extraction is safe:

```bash
cd data/raw/dronerf
find . -name '*.rar' -print0 | while IFS= read -r -d '' f; do
    unrar e -o+ "$f" ./       # 'e' extracts flat; some archives nest a folder
done
```

```
data/raw/dronerf/
├── 00000H_0.csv
├── 00000L_0.csv
├── 00000H_1.csv
├── 00000L_1.csv
└── ... 454 files total
```

The loader also recurses, so leaving the per-archive subfolders in place works
too.

Verify what landed before preparing anything:

```bash
python -c "from src.rf.dataset import discover_segments, find_unpaired; \
s=discover_segments('data/raw/dronerf'); print(len(s), 'paired segments'); \
print(len(find_unpaired('data/raw/dronerf')), 'unpaired files')"
```

### File naming

`{BUI}{L|H}_{segment_number}.csv` — e.g. `00000H_0.csv`, `10111L_12.csv`.

**Note:** the Data in Brief paper writes this convention *without* the
underscore (its example is `11010H3.csv`), but every file in the actual
Mendeley release has one, and segment indices are 0-based. The loader accepts
both forms; the real data uses the underscore.

- **BUI** — 5-bit Binary Unique Identifier holding the ground truth.
- **L / H** — which half of the band this receiver covered. Two NI-USRP
  receivers each cover 40 MHz of the 80 MHz 2.4 GHz ISM band: `L` = lower
  half, `H` = upper half. **Both halves are one observation**, so the module
  treats them as two channels, not two samples.
- **segment number** — sequential index within that BUI.

The paper's own example: `11010H3.csv` is segment 3, upper half, of a Phantom
in flight mode 3.

### BUI decoding

`src/rf/labels.py` decodes the 5 bits structurally rather than matching a
hardcoded list, so any BUI actually present in the download is handled:

| bits | meaning |
|---|---|
| bit 0 | drone present (`0` = background RF only, `1` = drone) |
| bits 1–2 | drone model: `00` Bebop, `01` AR, `10` Phantom |
| bits 3–4 | flight mode index → mode 1–4 |

Flight modes: 1 = on & connected, 2 = hovering, 3 = flying, 4 = flying with
video. The public release is generally reported as 10 distinct BUIs
(background, 4 Bebop modes, 4 AR modes, 1 Phantom mode) across **227
segments** — Bebop 84, AR 81, Phantom 21, background 41 — each 1,000,000
samples per half. Nothing in the code depends on those counts.

### Three classification tasks

Selected with `rf.dataset.task` or `--task`; the prepared shards are
task-agnostic, so switching tasks needs **no** re-preparation.

| task | classes |
|---|---|
| `binary` | `no_drone`, `drone` |
| `drone_type` (default) | `no_drone`, `bebop`, `ar`, `phantom` |
| `flight_mode` | `no_drone`, `bebop_connected` … `phantom_flying_video` |

---

## 2. Running the pipeline

```bash
# 1. Cut the CSVs into windowed .npy shards + manifest.json (run once).
python scripts/prepare_dronerf.py

# 2. Train. Splits are grouped by segment; selection is on validation macro F1.
python scripts/train_rf.py --task drone_type

# 3. Evaluate on the held-out segments recorded in the checkpoint.
python scripts/eval_rf.py --split test

# 4. Measure CPU latency (project rule 3).
python scripts/benchmark_rf_latency.py
```

Steps 2–4 log to the local MLflow store (`sqlite:///mlflow.db`); pass
`--no-mlflow` to skip. `eval_rf.py` writes `docs/rf_eval_<task>_<split>.json`
and `benchmark_rf_latency.py` writes `docs/rf_latency.json`.

### Without the real download

`scripts/make_synthetic_dronerf.py` fabricates DroneRF-named CSVs so the whole
pipeline runs today. **Its output is not real data and any accuracy measured
on it is meaningless** — it exists to prove the code path works.

```bash
python scripts/make_synthetic_dronerf.py --out data/raw/dronerf_synthetic
python scripts/prepare_dronerf.py --raw-dir data/raw/dronerf_synthetic \
    --out data/processed/dronerf_synthetic --windows-per-segment 4
python scripts/train_rf.py --manifest data/processed/dronerf_synthetic/manifest.json \
    --epochs 4 --out weights/rf_cnn_synthetic.pt
```

---

## 3. Design decisions and why

**Two receiver halves = two input channels.** A `(2, F, T)` spectrogram keeps
the L/H pairing intact and yields one RF decision per observation, which is
what `ModalityOutput` and the fusion layer expect. Treating the halves as
independent samples would double the apparent dataset size while destroying
the pairing.

**Windows of 16,512 samples.** Chosen so the STFT (`n_fft=256`, `hop=128`,
`center=False`) lands on exactly 128 frames: `(frames-1)*hop + n_fft`. That is
0.413 ms of RF at 40 MSPS, giving ~60 windows per segment half and a compact
`(2, 129, 128)` model input. `window_samples` in the config must stay
consistent with the other three values — a test enforces this.

**Splits are grouped by segment, never by window.** Windows cut from one
0.25 s recording are near-duplicates. A random per-window split would put
near-copies of test windows in training and inflate every reported number.
`split_segments` splits each class's *segments* independently, and guarantees
at least one training segment per class so a rare class cannot vanish.

**Model selection on validation macro F1, not accuracy.** DroneRF is
imbalanced (Phantom is 21 of 227 segments); accuracy would reward ignoring the
rare classes. `eval_rf.py` reports balanced accuracy alongside raw accuracy
for the same reason.

**The checkpoint stores its own split.** `eval_rf.py` reads the exact test
segment ids from the checkpoint instead of re-deriving a split from the
current config, so held-out really means held-out even if the config changes.

**Per-example normalization, no dataset statistics.** Raw amplitudes are
standardized per window and spectrograms per channel, so a live detector needs
no calibration state to match training conditions — and absolute receiver gain,
which carries no class information, is removed.

**Metrics are numpy, not scikit-learn.** sklearn is not on the project's
pre-approved dependency list, and confusion matrix / P-R-F1 is a small amount
of arithmetic. `src/rf/metrics.py` keeps the exact definition behind every
reported number checked in next to it.

**Memory.** Nothing loads more than one segment half (~4 MB) during
preparation, and `RFWindowDataset` memory-maps shards. Peak RSS stays near one
shard regardless of dataset size — necessary on a 16 GB target and doubly so
on this 8 GB dev box.

---

## 4. Status

### Accuracy — not measured

**No accuracy, precision, recall, or F1 number exists for this module yet**,
because the real DroneRF data is not on this machine. The synthetic smoke run
produced numbers (0.625 accuracy on 32 fabricated windows after 4 epochs);
they are noise from fake data and are recorded here only to show the pipeline
executes. They are not a result.

Once `data/raw/dronerf/` is populated, steps 1–3 above produce the first real
numbers, and they get reported here and in the README exactly as measured.

### Latency — measured, but on a contended box

`docs/rf_latency.json`, 200 reps + 20 warmup, `(2, 16512)` input through the
full path (STFT preprocessing + CNN forward), 93,700-parameter model:

| torch threads | end-to-end mean | median | p95 | preprocess | forward |
|---|---|---|---|---|---|
| 1 | 72.7 ms | 70.3 ms | 98.8 ms | 3.5 ms | 64.8 ms |
| 2 | 54.4 ms | 52.4 ms | 76.4 ms | 3.7 ms | 43.0 ms |

**Caveat, and it is a large one:** the dev box is a 4-core machine with ~1.5 GB
free RAM that was running at load average 4–8 throughout. These are upper
bounds under contention, not the i7 target's figures — repeated runs varied by
2× and the 4-thread case was *slower* than 2-thread, which is a contention
artifact. The benchmark now records load average and free memory into its JSON
so no number can be quoted without its conditions. **Re-measure on an idle
target before treating any of this as the module's latency.**

### Known limitations / follow-ups

1. **The forward pass is ~90% of latency.** The first conv block runs 32
   channels over the full 129×128 map. An early stride or a narrower first
   block would likely cut this several-fold. Not done yet — it is a real
   accuracy/latency trade-off that should be decided against measured accuracy
   on real data, not guessed at now.
2. **Duty cycle.** One window covers 0.413 ms of RF but costs tens of ms to
   classify, so continuous coverage is not possible at this window size —
   the module is a periodic sampler. Worth revisiting alongside (1).
3. **Windows per segment defaults to 32** (`rf.dataset.windows_per_segment`),
   ~7,300 examples over 227 segments. Raise it for more data at a linear cost
   in disk (~1 GB at 32) and preparation time.
4. **`flight_mode` on the real data will have at most one Phantom mode**, so
   that task's Phantom classes will be sparse or absent. Expected, not a bug.


## Results on real DroneRF (2026-08-27)

First run against the real dataset. Reproduce with:

```bash
python scripts/eval_rf.py --split test     # reads the split from the checkpoint
```

Task `drone_type`, 45 test segments / 1,440 windows, split by segment.
Full JSON: `docs/rf_eval_drone_type_test.json`.

| metric | value |
|---|---|
| accuracy | 0.6062 |
| balanced accuracy | 0.6496 |
| macro F1 | 0.6170 |
| weighted F1 | 0.5338 |

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| no_drone | 0.927 | 0.992 | 0.958 | 256 |
| bebop | 0.840 | 0.116 | 0.204 | 544 |
| ar | 0.481 | 0.951 | 0.639 | 512 |
| phantom | 0.873 | 0.539 | 0.667 | 128 |

```
rows = true, cols = predicted
              no_drone  bebop    ar  phantom
no_drone           254      1     0        1
bebop                8     63   469        4
ar                  11      9   487        5
phantom              1      2    56       69
```

### Known issues, in priority order

1. **Bebop/AR confusion dominates the error.** 469 of 544 Bebop windows are
   predicted AR. A pre-training separability probe on time-averaged spectra
   already showed Bebop and AR sitting closest together (0.029-0.041 apart)
   while every drone class sat 0.063-0.081 from background — the class
   geometry predicted exactly this failure. Higher frequency resolution
   (larger `n_fft`) or longer windows are the first things to try.
2. **Training did not converge.** Val macro F1 by epoch: .26 .28 .04 .40 .53
   .17 .06 .18 .44 .42 .22 .62 .35 .09 .28, against a monotonically falling
   train loss (1.2597 -> 0.6403). LR 1e-3 is too high for 93.7k params on
   4,736 windows with inverse-frequency class weights. Try 1e-4, or a cosine
   schedule, and square-root class weighting.
3. **Validation is 34 segments, not 1,088 windows.** Windows from one 0.25 s
   recording are near-duplicates and flip class together, so val metrics move
   in whole-segment jumps. This is inherent to honest grouped splitting, but
   it means model selection on val macro F1 is noisy and the selected epoch is
   partly luck. Consider k-fold over segments for a number with error bars.
4. **Phantom rests on 4 test segments.** Its 0.667 F1 is indicative only.
   Phantom also has a single flight mode in DroneRF, so `flight_mode` cannot
   distinguish Phantom states at all.
5. **`train_rf.py` only writes the checkpoint after the final epoch.** A crash
   at epoch 14 of 15 loses ~2 hours. Persist the best state each time it
   improves before the longer Phase 2/3 runs.

### Cost on the dev box (4 cores, 7.6 GB, not the i7 target)

| stage | wall clock |
|---|---|
| unrar extraction (216 of 454 files) | ~9 min |
| CRC verification (454 files, 45 GB) | ~4 min |
| `prepare_dronerf.py` (227 segments) | ~37 min |
| `train_rf.py` (15 epochs) | ~1h56m |
| `eval_rf.py` (test split) | ~75 s |


## Run 2: stability fixes (2026-08-27)

Run 1 did not converge, so it was repeated with three stability changes:
lr 3e-4 with cosine annealing to 1e-5 (was flat 1e-3), `sqrt` class
weighting (was inverse-frequency), same 15 epochs, same seed, same split.

```bash
python scripts/train_rf.py --lr 3e-4 --lr-schedule cosine --lr-min 1e-5 \
    --class-weighting sqrt --num-threads 2
python scripts/eval_rf.py --split test
```

### The stability problem is fixed

Val macro F1 by epoch:

| run | epochs 1-15 |
|---|---|
| 1 | .26 .28 **.04** .40 .53 .17 **.06** .18 .44 .42 .22 .62 .35 **.09** .28 |
| 2 | .29 .37 .33 .34 .35 .49 .31 .66 .43 .54 .61 .63 .66 **.67** .66 |

Run 1 swung across a 0.58 range and collapsed to near-zero three times. Run 2
spans 0.38, never collapses, and converges: the last four epochs are .63 .66
.67 .66. Best epoch moved from 12 (a spike) to 14 (a plateau).

### But it did not improve accuracy

| metric | run 1 | run 2 | delta |
|---|---|---|---|
| accuracy | 0.6062 | 0.6125 | +0.006 |
| balanced accuracy | 0.6496 | 0.6412 | -0.008 |
| macro F1 | 0.6170 | 0.6617 | +0.045 |

| class | run 1 F1 | run 2 F1 | delta |
|---|---|---|---|
| no_drone | 0.958 | 0.962 | +0.004 |
| bebop | 0.204 | 0.496 | **+0.292** |
| ar | 0.639 | 0.559 | -0.080 |
| phantom | 0.667 | 0.630 | -0.037 |

Macro F1 rose only because the Bebop/AR errors were *redistributed*, not
reduced. The decisive number:

| run | bebop -> ar | ar -> bebop | total cross-errors |
|---|---|---|---|
| 1 | 469 | 9 | **478** |
| 2 | 278 | 184 | **462** |

Run 1 dumped Bebop into AR one-way (which flattered AR's recall to 0.951
while destroying its precision). Run 2 confuses them symmetrically. The total
number of Bebop/AR mistakes fell by 16 of 478 — about 3%, i.e. essentially
unchanged. **Optimization was never the bottleneck; the features are.**

### Conclusion

The instability was real and is fixed, and run 2 is the model to keep: same
accuracy, far better-behaved training, and errors that are honestly
distributed rather than hidden in one class. But the low `drone_type`
accuracy is **not** a training-stability problem. Bebop and AR are not
separable in a `(2, 129, 128)` log-power STFT at `n_fft=256` (156.25 kHz per
bin) over a 0.41 ms window, and no amount of LR tuning changes that.

Next levers, in order of expected value — none of these have been run:

1. **Frequency resolution.** `n_fft=256` at 40 MSPS gives 156.25 kHz per bin.
   Both drones sit in the same Wi-Fi-band hopping pattern; distinguishing
   them likely needs finer bins (`n_fft` 1024-4096) and/or longer windows.
2. **Use more of each segment.** Only 32 windows of 16,512 samples are cut
   from each 10,000,000-sample half -- about 5% of the recording.
3. **Model capacity.** 93.7k parameters was sized for CPU latency, before any
   accuracy number existed. Train accuracy plateaus at 0.57, so the model is
   underfitting the training set too, not just failing to generalize.
4. **Report the binary task separately.** `no_drone` F1 is 0.962; presence
   detection is a genuinely working result and should not be buried inside a
   4-class accuracy figure.


## Run 3: finer frequency bins + more of each segment (2026-08-27)

Tests the two levers run 2 pointed at, keeping run 2's training settings
exactly (lr 3e-4 cosine -> 1e-5, `sqrt` weighting, 15 epochs, same seed and
same segment split):

| | runs 1-2 | run 3 |
|---|---|---|
| `n_fft` | 256 | **1024** |
| bin width | 156.25 kHz | **39.06 kHz** |
| `hop_length` / `frames` | 128 / 128 | 512 / 64 |
| `window_samples` | 16,512 (0.413 ms) | **33,280 (0.832 ms)** |
| spectrogram | (2, 129, 128) | (2, 513, 64) |
| `windows_per_segment` | 32 | **48** |
| segment coverage | 5.3% | **16.0%** |
| total windows | 7,264 | 10,896 |

```bash
python scripts/prepare_dronerf.py --out data/processed/dronerf_nfft1024
python scripts/train_rf.py --manifest data/processed/dronerf_nfft1024/manifest.json \
    --lr 3e-4 --lr-schedule cosine --lr-min 1e-5 --class-weighting sqrt \
    --out weights/rf_cnn_run3.pt
python scripts/eval_rf.py --split test --checkpoint weights/rf_cnn_run3.pt \
    --out docs/rf_eval_drone_type_test_run3.json
```

### Result: a real but partial improvement

| metric | run 1 | run 2 | run 3 |
|---|---|---|---|
| accuracy | 0.6062 | 0.6125 | **0.6523** |
| balanced accuracy | 0.6496 | 0.6412 | **0.6813** |
| macro F1 | 0.6170 | 0.6617 | **0.6797** |
| test windows | 1,440 | 1,440 | 2,160 |

Per-class F1:

| class | run 1 | run 2 | run 3 |
|---|---|---|---|
| no_drone | 0.958 | 0.962 | 0.965 |
| bebop | 0.204 | 0.496 | **0.664** |
| ar | 0.639 | 0.559 | **0.418** |
| phantom | 0.667 | 0.630 | 0.672 |

The Bebop/AR cross-error **rate** (the test window count changed, so raw
counts are not comparable):

| run | bebop -> ar | ar -> bebop | cross | of bebop+ar | rate |
|---|---|---|---|---|---|
| 1 | 469 | 9 | 478 | 1,056 | 45.3% |
| 2 | 278 | 184 | 462 | 1,056 | 43.8% |
| 3 | 119 | 496 | 615 | 1,584 | **38.8%** |

**+4.0 points of accuracy and a 5-point (11% relative) cut in the Bebop/AR
error rate.** That is a genuine gain and the first thing to move accuracy at
all -- runs 1 and 2 differed by 0.006. But 38.8% of all Bebop and AR windows
are still wrong, and the confusion did not dissolve so much as **flip
direction**: run 1 dumped Bebop into AR, run 3 dumps AR into Bebop (496 of
768 AR windows, AR recall 0.314). Four times the frequency resolution and
three times the data bought a partial improvement, not separation.

**Attribution caveat:** run 3 changed both levers at once (`n_fft` and
`windows_per_segment`), so the +4.0 points cannot be split between finer bins
and 1.5x more training windows. Neither has been isolated.

### Binary presence detection -- reported separately

Detection and identification are different jobs. Collapsing to
drone-vs-background (any drone class counts as a detection):

| metric | run 2 | run 3 |
|---|---|---|
| **F1** | 0.9920 | **0.9924** |
| accuracy | 0.9868 | 0.9875 |
| recall (drones found) | 0.9958 | 0.9927 |
| specificity (background rejected) | 0.9453 | **0.9635** |
| false positives | 14 / 256 | 14 / 384 |
| false negatives | 5 / 1,184 | 13 / 1,776 |

This is the module's genuinely working capability and is stable across
configurations: **F1 0.992**, with 13 missed drone windows out of 1,776 and
14 false alarms out of 384 background windows. Note this is *not* the same as
the `no_drone` per-class F1 (0.965) quoted from the 4-class report -- that
measures a different quantity.

### Where the ceiling actually is

Three runs now agree: presence detection is solved (F1 0.992), type
classification is not (0.652). Bebop and AR share the 2.4 GHz band and
similar hopping behaviour, and finer bins narrow the gap without closing it.
Train accuracy also only reaches 0.61, so the 93.7k-parameter model
underfits its training set -- capacity, not just representation, is now a
plausible limit.

Untried, in order of expected value:

1. **Model capacity.** 93.7k params was sized for CPU latency before any
   accuracy number existed. Train acc 0.61 says it cannot fit the data it
   already has. This is now the most likely win.
2. **Isolate the run-3 levers.** `n_fft=1024` at 32 windows, or `n_fft=256`
   at 48 windows, would say which half mattered.
3. **Push frequency resolution further** -- `n_fft` 2048/4096 (19.5/9.8 kHz
   per bin), at 2-4x the compute.
4. **Per-segment aggregation.** Operationally the question is "which drone is
   in this recording", not "this 0.8 ms window". Voting 48 windows per
   segment would likely beat per-window accuracy substantially and is nearly
   free -- but it needs a segment-level eval path that does not exist yet.


## Per-segment majority voting (2026-08-27)

`eval_rf.py` now also votes each segment's 48 windows into one prediction
(`segment_vote` in the JSON). No extra training, no second model -- the same
predictions grouped by recording, because an operator classifies a recording,
not a 0.8 ms window.

| metric | per-window | per-segment |
|---|---|---|
| accuracy | 0.6523 | 0.6667 |
| balanced accuracy | 0.6813 | 0.7656 |
| macro F1 | 0.6797 | 0.7029 |

**The aggregate is misleading and must not be quoted alone.** Per class, over
45 test segments:

| class | segments correct |
|---|---|
| no_drone | 8 / 8 |
| bebop | 17 / 17 |
| phantom | 4 / 4 |
| **ar** | **1 / 16** |

Voting makes three classes perfect and destroys the fourth: 15 of 16 AR
segments vote Bebop. Per-window AR was 31% correct, and averaging 48 weak
votes turned a partial error into a near-total one -- which is exactly what
happens when the errors are **systematic rather than random**. Majority
voting assumes independent-ish errors; here they are correlated in one
direction.

So voting is a **diagnostic, not an improvement**. It converts "AR is often
wrong" into the sharper statement "the model has a consistent AR->Bebop bias
that more windows cannot average away". That points back at capacity and
representation, not aggregation.

Caveats: 45 segments means one segment is worth 2.2 points, and 2 segments
were decided by a tie (broken toward the lowest class index, deterministically).

## Figures

`python scripts/plot_rf_results.py` regenerates all three PNGs in
`docs/img/` from the training history logged inside the checkpoint and the
eval JSON written by `eval_rf.py`. No number is hand-entered, so the figures
cannot drift from the results.

- `rf_training_curve.png` -- loss and val macro F1 over 15 epochs, on separate
  panels sharing the epoch axis (deliberately not a dual-axis chart: the two
  scales are unrelated and a crossing point would mean nothing).
- `rf_confusion_matrix.png` -- 4-class test confusion, counts as text, colour
  as share-of-true-class so the imbalance does not swamp the AR row.
- `rf_run_comparison.png` -- accuracy / balanced accuracy / macro F1 across
  runs 1-3, with direct value labels.

Requires matplotlib, which is outside the project's pre-approved dependency
list. It was already installed as an mlflow transitive dependency (nothing
was installed to produce these), and is now declared in `requirements.txt`
and `pyproject.toml` so the script is not silently broken on a clean install.
