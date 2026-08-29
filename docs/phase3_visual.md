# Phase 3 — Visual detection (Layer 3), YOLOv8n on DUT Anti-UAV

**Status: training COMPLETE (10 epochs). Test-split evaluation and the CPU
latency benchmark are the remaining steps.** Everything below that carries a
number is measured.

Real data (DUT Anti-UAV, MIT licence). Project rule 1 satisfied.

---

## 1. Why DUT Anti-UAV and not VisDrone2021-DET

Both are named in the original task spec, but they are not interchangeable
and only one is on-task for this system.

* **VisDrone2021-DET** is imagery captured *from* a drone, annotated with
  pedestrians, cars and bicycles. A model trained on it detects ground
  objects from an aerial viewpoint. It contributes nothing to the
  drone-presence decision that the RF and acoustic layers feed.
* **DUT Anti-UAV** is ground-level imagery *of* drones: 10,000 images,
  10,109 annotated drone positions, 35+ drone models, day/night/dawn/dusk,
  varied weather.

Layer 3 has to answer the same question as Layers 1 and 2 — *is there a
drone?* — so DUT is the dataset, and VisDrone is deliberately not used.

## 2. Data provenance and integrity

| split | images | boxes | drone-free images |
|---|---|---|---|
| train | 5,200 | 5,243 | 3 |
| val | 2,600 | 2,620 | 0 |
| test | 2,200 | 2,245 | 0 |
| **total** | **10,000** | **10,108** | **3** |

Downloaded via `scripts/fetch_dut_antiuav.py` (Google Drive, resumable),
converted by `scripts/prepare_dut.py`.

Integrity was re-verified from scratch after an unclean machine restart, at
three levels, all clean:

1. `unzip -t` CRC check of all three archives — 0 errors.
2. Every unpacked file compared against the zip's recorded uncompressed
   size — 0 missing, 0 mismatched (10,400 / 5,200 / 4,400 entries).
3. Every one of the 10,000 **processed** JPEGs CRC32-compared against its
   source entry in the archive, plus a JPEG SOI/EOI marker check — 0
   mismatches, 0 truncated files.

The conversion reports 32 boxes clamped to image bounds and 1 degenerate box
dropped, all recorded in `manifest.json`. 10,108 converted boxes against the
10,109 the dataset advertises: the missing one is that dropped degenerate box.

### The resume bug this exposed

`prepare_dut.py` originally copied an image only `if not destination.exists()`.
That is unsafe for a job that gets interrupted and re-run, which is exactly
how this dataset was prepared: a crash during `shutil.copy2` leaves a short
file on disk, `exists()` is then true forever, and the rerun **skips the very
file it needs to repair**. A truncated image would sit in the training set
silently.

Fixed in `src/visual/convert.py:copy_verified`: the destination's *size* is
compared rather than its mere existence, and the copy goes through a temp
file plus an atomic rename so a partial copy is never visible under the real
name at all. `write_label` was made atomic the same way. Both are covered by
tests, including a test that simulates an interruption mid-copy and asserts
the destination is left untouched.

Re-running the full conversion after the fix: **10,000 reused, 0 repaired** —
independently confirming the CRC result above.

## 3. VOC → YOLO conversion

`src/visual/convert.py`. Two details that quietly corrupt a detector:

* Boxes are **clamped to the image**. Some VOC boxes exceed the frame by a
  pixel or two, and a normalized coordinate above 1.0 is accepted silently by
  the training loop.
* The **XML's own width/height** is used, not the decoded JPEG's. Where they
  disagree the annotation is wrong relative to one of them, so a mismatch is
  reported rather than averaged over.

Images with no boxes get an **empty** label file, not a missing one:
ultralytics reads that as a background image, which is what an unannotated
frame is.

## 4. The two findings that constrain everything else

### 4a. DUT is a small-object dataset, so resolution is not a free knob

Measured over the 5,243 training boxes:

| | normalized area | side at imgsz 640 | side at imgsz 320 |
|---|---|---|---|
| p10 | 0.00015 | 7.9 px | 3.9 px |
| **p50** | **0.00047** | **13.9 px** | **7.0 px** |
| p90 | 0.01530 | 79.2 px | — |

**81.1% of training boxes are below 32 px at imgsz 640** — COCO's "small
object" threshold. The obvious way to make CPU training affordable is to
halve the input resolution; that would put the median drone at ~7 px, at or
below YOLOv8's finest (stride-8) feature-map cell, which is where small
objects stop being representable at all.

So **640 is the floor, not a default**, and `train_visual.py` warns whenever
`--imgsz` is lowered (test-enforced in `tests/test_visual_train_guards.py`).
At 640 the median drone is still only ~1.7 stride-8 cells across, so the
script warns there too: small-object recall is expected to be the limiting
factor for this layer, and that is a property of the task, not a bug.

### 4b. DUT HAS NO DRONE-FREE TEST IMAGES — the false-alarm rate is not measurable

Every one of the 2,200 test images and 2,600 val images contains at least one
drone (`images_without_boxes` = 0 for both; only 3 such images exist in
train).

Consequences, which apply to **any** number this layer ever reports:

* Image-level **recall** is measurable.
* The image-level **false-alarm rate is not**. "Always answer drone" scores
  100% on this split.
* **Image-level presence accuracy must never be quoted for this layer.**
  `eval_visual.py` emits `always_say_drone_recall: 1.0` next to the model's
  recall so the two are impossible to read apart, and refuses to report a
  false-alarm rate (`null`) rather than printing a flattering zero.
* Box-level **precision** does measure spurious boxes, but only *within
  images that contain a drone*. It is not a background false-positive rate.

Any claim about this layer's false-alarm behaviour needs drone-free imagery
that this dataset does not contain. This is a *different* defect from Phase
2's acoustic provenance confound — that one was a confound in how classes
were assembled; this one is a missing class — but it lands in the same place:
**the headline number is not the capability.**

## 5. Reporting discipline: the trivial baseline

Phase 2 established that a headline number is uninterpretable until something
trivial has been run against it (acoustic 0.9812 vs. a 4-feature baseline at
0.9325 — a real contribution of ~4.9 points, not ~48). Detection gets the
same treatment.

`eval_visual.py` scores a **constant-box baseline**: one box per image at the
dataset's median normalized position and size, using dataset statistics and
never the image content. Critically, it is scored by the *same* AP code as
the model (`src/visual/metrics.py`), because comparing our baseline to
ultralytics' mAP would compare two different metric implementations and mean
nothing. Ultralytics' own mAP is additionally reported as a cross-check on
that code.

`src/visual/metrics.py` is hand-rolled numpy (IoU, greedy one-to-one
matching, COCO 101-point interpolated AP) for the same reason
`src/common/metrics.py` is: sklearn is not on the approved dependency list
(rule 8), and torchmetrics would be a new dependency for one number. 18 unit
tests cover it, including rank-sensitivity and the rule that duplicate boxes
on one object cannot manufacture recall.

## 6. Measured CPU cost (project rule 3)

Machine: **Intel Core i5-6200U** (2 physical cores / 4 threads, 2015
ultrabook), 7.6 GB RAM, load average ~4 during measurement. This is *not* the
i7 / 16 GB target named in the project rules; every figure here is an upper
bound.

Timing pilot (`--fraction 0.05 --epochs 1`, logged in
`runs/visual/pilot_frac05/train_summary.json`):

| | measured | extrapolated to the full split |
|---|---|---|
| train, 260 images (5%) | 33 iters × 12.4 s/it = 6.8 min | 5,200 images = 650 iters ≈ **2.24 h/epoch** |
| val, 2,600 images | 163 iters × 5.1 s/it = **13.9 min** | ≈ 0.23 h/epoch |
| **one epoch, end to end** | **0.345 h** (logged) | **≈ 2.5 h/epoch** |

A conventional 40-epoch fine-tune is therefore ~4 days of wall clock on this
machine. **The run was 10 epochs on the full split**, a budget chosen
deliberately: enough for a COCO-pretrained backbone to yield a genuine
reportable number on a single-class task, short of convergence, and reported
as under-trained rather than as this architecture's ceiling.

### What the run actually cost, and a clock artifact worth knowing

Ultralytics logged **18.119 h**; the script's own timer logged **12.98 h**
(`wall_clock_s: 46734`). The gap is not a bug in either: ultralytics measures
with `time.time()`, the script with `time.perf_counter()` (CLOCK_MONOTONIC),
and **CLOCK_MONOTONIC does not advance while the machine is suspended.** The
laptop slept for **5.14 h** overnight.

That matters for anything read off `results.csv`, whose cumulative `time`
column is wall-clock: epoch 9 appears to have taken 6.12 h against ~1.3 h for
its neighbours. Subtracting the suspend gives **0.98 h**, in line with the
rest. **Do not quote the `results.csv` timings as CPU cost** -- the honest
per-epoch figure is ~1.3 h from the unaffected epochs, and the controlled
pilot measurement (12.4 s/it) remains the reference.

Validation ran on the **full 2,600-image val split every epoch** (13.9
min/epoch). `train_visual.py` also supports
`--val-subset N`, which validates on a deterministic hardlinked subset to cut
that cost; it was **off** for this run, so the per-epoch validation curve is
computed on exactly the same full-split basis as the final evaluation and the
two are directly comparable. The final reported evaluation runs on the
separate, untouched 2,200-image **test** split.

### Mosaic augmentation: `close_mosaic` had to be overridden

Ultralytics' `close_mosaic` defaults to 10, meaning mosaic augmentation is
disabled for the final 10 epochs of a run. At a 10-epoch budget that disables
it for the **whole** run -- the aborted first launch logged `Closing
dataloader mosaic` before epoch 1. That would have been a silent, substantial
reduction in augmentation strength, and a confound against any longer
schedule.

This run therefore sets **`--close-mosaic 3`**: mosaic is active for epochs
1-7 and disabled for the last 3, which is the intended shape of the schedule
(strong augmentation early, clean images at the end) rather than an artifact
of the epoch budget. Recorded per-run in `train_summary.json` as
`close_mosaic` and `mosaic_active_epochs`.

## 6b. Training result: the validation curve

Full 2,600-image val split, scored by ultralytics each epoch. Mosaic active
epochs 1-7, off for 8-10.

| epoch | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| 1 | 0.745 | 0.538 | 0.585 | 0.235 |
| 2 | 0.785 | 0.605 | 0.664 | 0.310 |
| 3 | 0.810 | 0.545 | 0.635 | 0.293 |
| 4 | 0.861 | 0.624 | 0.703 | 0.339 |
| 5 | 0.833 | 0.663 | 0.707 | 0.379 |
| 6 | 0.881 | 0.694 | 0.772 | 0.397 |
| 7 | 0.904 | 0.716 | 0.783 | 0.424 |
| 8 | 0.907 | 0.721 | 0.787 | 0.438 |
| 9 | 0.928 | 0.718 | 0.796 | 0.446 |
| **10** | **0.930** | **0.740** | **0.816** | **0.478** |

`best.pt` is epoch 10; its confirmation pass scored 0.934 / 0.738 / 0.816 /
0.478.

**The run ended on its best epoch and was still improving.** Epoch 10 produced
the second-largest mAP50 gain of the whole run (+2.0) and the largest
mAP50-95 gain (+3.2), and recall broke out of a three-epoch plateau at ~0.72
to reach 0.740. Epoch 3 dipped (recall -6 points) and recovered; that was the
only non-monotonic step and it was noise.

**So 10 epochs is demonstrably under-trained, and this is the single most
valuable untried lever.** 0.816 mAP50 is where a 10-epoch budget lands on this
machine, not where YOLOv8n on DUT tops out. Any longer run should be expected
to beat it, and the number must never be presented as this architecture's
ceiling.

Note also the shape: precision 0.93 against recall 0.74. The model is usually
right when it fires and misses roughly a quarter of drones -- exactly the
failure mode section 4a predicts from a median box of 13.9 px. Small-object
recall is the binding constraint, not optimisation.

## 6c. TEST-SPLIT RESULT (the reportable number)

`weights/visual_yolov8n.pt` (epoch 10) on the untouched 2,200-image test
split. Full report: `docs/visual_eval_test.json`.

| | value |
|---|---|
| **AP50** | **0.8782** |
| **mAP50-95** | **0.5480** |
| constant-box baseline AP50 | **0.0000** |
| gain over baseline | +0.8782 |
| image-level recall @ conf 0.25 | 0.8795 (1,935 of 2,200 images fire) |
| image-level false-alarm rate | **not measurable** (0 negatives) |

**Cross-check passed.** Ultralytics independently scores mAP50 **0.8833** and
mAP50-95 **0.5497** against our 0.8782 / 0.5480 -- agreement within 0.005 on
both. Two independent AP implementations on the same predictions land in the
same place, so `src/visual/metrics.py` is doing what it claims.

Test (AP50 0.878) scores *higher* than val (mAP50 0.816). The test split is
simply easier; nothing was tuned on test, and the val curve selected only the
epoch.

### Read the baseline honestly: it is a weak floor, not a strong one

The constant-box baseline scores **exactly 0.0**, so the model's entire 0.878
is real contribution. But that deserves less celebration than it looks. The
median DUT box is 0.031 x 0.031 of the frame, so a fixed box at the median
location essentially never reaches IoU 0.5 with a real drone -- a constant-box
baseline on a small-object detection task is *guaranteed* to score near zero,
in a way a majority-class baseline on a classification task is not.

**So this is NOT the analogue of Phase 2's finding.** There, a trivial
4-feature baseline scored 0.9325 against the model's 0.9812 and demolished the
headline. Here the trivial baseline establishes only that localisation cannot
be faked from dataset statistics -- a much lower bar. It is worth having (it
rules out a class of self-deception) but clearing it is not by itself strong
evidence of quality. The real supports for this number are the ultralytics
cross-check and the untouched test split.

### One number in the JSON that will be misread

`precision_at_full_recall_sweep` is **0.055**, with 36,357 false positives
against 2,124 true positives. That is *not* the model's precision. Predictions
are swept at conf 0.001 so the precision-recall curve is complete for AP,
which is a ranking metric; nearly all of those 36k boxes sit far below any
usable threshold. At the operating threshold of 0.25, precision is **0.937**
(ultralytics). Quote 0.937, never 0.055.

## 6d. Paper's projected numbers vs. what we actually measured

The original design document (arXiv, Section III.C / Table VI) projected
figures for the visual module. Those were **design targets, not results.**
This table sets them beside what this repo measured. **No number on the "real"
side was adjusted toward the paper's** -- where they disagree, the measured
value stands and the paper's claim is flagged.

The paper's figures below are as supplied in the project spec; they have not
been independently re-derived from the publication here.

| quantity | paper's claim | measured here | verdict |
|---|---|---|---|
| mAP@0.5, clean | **0.813** [0.801-0.825] | **0.8782** (AP50, test split) | **exceeded** (+0.065, above the stated CI) |
| mAP@0.5, rain/fog | **0.664** | **not measured** | **unvalidated** -- no weather-stratified eval was run |
| CPU latency | **67 ms** | **91.75 ms** (2 threads, mean) | **not met** (+24.75 ms, 1.37x slower) |
| training budget | not stated | 10 epochs, provably under-trained | -- |

### Accuracy: we exceeded the projection, but read the comparison carefully

0.8782 is above the paper's point estimate of 0.813 and above the upper bound
of its stated interval (0.825). It was also obtained from a deliberately
under-trained 10-epoch run that ended on its best epoch and was still
improving (6b), so the gap is if anything understated by our side.

Three caveats keep this from being a clean win:

1. **The comparison may not be like-for-like.** The paper's 0.813 is quoted
   without a dataset and split that we can verify. Ours is box-level AP50 on
   DUT Anti-UAV's 2,200-image test split. If the paper's figure came from a
   different corpus, the two numbers are not directly comparable and the
   "+0.065" is not meaningful.
2. **Point estimate vs. interval.** The paper reports [0.801-0.825], implying
   a variance estimate across runs or folds. We have a single run and **no
   confidence interval at all** (n=1). We cannot claim statistical
   superiority, only that our single measurement lands above their range.
3. **AP50 is not the capability.** DUT's test split contains no drone-free
   images, so this says nothing about false alarms (4b).

### Latency: we did not meet the projection, and the comparison is confounded

91.75 ms against a claimed 67 ms -- **1.37x slower**. But the two numbers were
not taken on the same machine, and the paper does not specify one we can match:

* Ours is measured on an **Intel i5-6200U** (2 physical cores, 2015 ultrabook)
  at **load average ~3 with a browser running** -- explicitly an upper bound,
  not an idle-machine figure (section 7).
* The project's stated target hardware is an **i7-class CPU with 16 GB RAM**,
  which this repo has never had access to. A modern i7 with 4-8 physical cores
  would plausibly close much or all of a 1.37x gap.

So this is **not** a refutation of the 67 ms claim. The honest statement is:
**67 ms is unvalidated on any hardware we have measured, and on the hardware
we do have, the real figure is 91.75 ms.** Re-measuring on the actual i7
target is the only thing that would settle it -- and it is worth noting the
paper does not appear to state the CPU its 67 ms was projected for, which is
itself a gap in the original claim.

### Rain/fog: not measured, therefore not validated

The paper projects degradation to 0.664 under rain/fog. **We ran no
weather-stratified evaluation, so we can neither confirm nor refute this.**
DUT does contain day/night/dawn/dusk and varied weather, but the annotations
carry no weather label that this pipeline reads, so the split cannot be
stratified without additional labelling work. Reporting our 0.8782 as though
it addressed the adverse-weather claim would be wrong -- it is a clean-and-
adverse mixture, unstratified.

### Standing rule

Where the paper and reality disagree, **reality wins and the paper's figure is
marked unvalidated.** No eval here was tuned toward a projected number
(ground rule 6). The 67 ms latency claim and the 0.664 rain/fog claim are both
currently unvalidated by this repo; the 0.813 accuracy projection is the only
one of the three we have a real measurement against, and we exceeded it.

## 7. Inference latency (project rule 3)

`scripts/benchmark_visual_latency.py` times the full `VisualDetector.detect`
path -- letterboxing, normalisation, forward pass and NMS -- because that is
what a deployment pays.

Measured on the trained checkpoint, 50 reps, 1280x720 input at imgsz 640:

| threads | mean | median | p90 | load avg |
|---|---|---|---|---|
| 1 | 108.89 ms | 108.37 ms | 111.78 ms | 3.05 |
| **2** | **91.75 ms** | **89.88 ms** | 96.75 ms | 2.97 |
| 4 | 100.98 ms | 96.80 ms | 116.77 ms | 3.29 |

**2 threads is the optimum and 4 is slower than 2** -- the same contention
result Phase 1 found, consistent with 2 physical cores. Ultralytics' own
per-image figures during test eval (140.4 ms inference + 4.0 ms preprocess +
0.7 ms postprocess) are the same order, measured under heavier concurrent
load.

**Upper bound, not a target-hardware number.** Taken at load average ~3 on the
i5-6200U dev box with a browser running, not on the idle i7 / 16 GB target
named in the project rules. Re-measure before quoting as a deployment figure.

For context against the other layers: RF 54.4 ms and acoustic 3.87 ms at 2
threads. Visual is ~24x the acoustic cost, which is expected -- the input is a
640x640x3 image against acoustic's (1, 64, 28) spectrogram.

## 8. Fusion contract

`src/visual/detector.py` emits `ModalityOutput` like every other layer (rule
4). A detector returns *boxes*, but fusion consumes one presence decision per
observation, so:

* `class_label` is `drone` if any box clears the confidence threshold, else
  `no_drone` — the same vocabulary RF and acoustic emit, so fusion needs no
  per-module glue.
* `confidence` is the best box score, or `1 - threshold` when nothing fires,
  so it always reads as confidence *in the label actually emitted*.
* Boxes are preserved in `metadata["detections"]` — localisation is the one
  thing this layer offers that RF and acoustic cannot, and collapsing to a
  label must not discard it.
* `VisualDetector.pretrained()` is tagged
  `weights = "coco_pretrained_not_finetuned"`. COCO has no drone class, so
  that configuration detects nothing meaningful and the tag makes any
  benchmark run on it self-identifying.

## 9. What exists

`src/visual/`: `convert.py` (VOC→YOLO, atomic + resume-safe I/O),
`metrics.py` (IoU / AP / mAP), `detector.py` (→ `ModalityOutput`).
Scripts: `fetch_dut_antiuav.py`, `prepare_dut.py`, `train_visual.py`,
`eval_visual.py`, `benchmark_visual_latency.py`.
Tests: `test_visual_convert.py` (19), `test_visual_detector.py` (14),
`test_visual_metrics.py` (18), `test_visual_train_guards.py` (6).

## 10. Status and the top untried lever

**Phase 3 is COMPLETE.** All three measurements are in: training (10 epochs),
test-split evaluation (AP50 0.8782, cross-checked), and CPU latency (91.75 ms
at 2 threads).

**Untried, in order of expected value:**

1. **More epochs.** The run ended on its best epoch with the second-largest
   mAP50 gain of the whole run and no sign of saturation (see 6b). 0.8782 is
   where a 10-epoch budget lands, not a ceiling. This is by far the cheapest
   remaining gain -- it needs only machine time.
2. **A larger backbone.** YOLOv8n was chosen for the CPU target; s/m would
   likely help small-object recall, at a latency cost that has to be measured
   rather than assumed against the 91.75 ms budget.
3. **Higher input resolution.** 640 leaves the median drone at ~1.7 stride-8
   cells (4a). 960 or 1280 directly attacks the binding constraint, at roughly
   quadratic cost.
4. **Drone-free imagery for false-alarm measurement.** Not a model change, but
   the largest gap in what can be *claimed* (4b). Without negatives this layer
   has no measurable false-alarm rate at all.

**What must accompany any citation of 0.8782:** it is a box-level AP50 on
DUT's test split, from a deliberately under-trained 10-epoch run, and it says
nothing about false-alarm behaviour because the split contains no drone-free
images.
