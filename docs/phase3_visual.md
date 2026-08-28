# Phase 3 — Visual detection (Layer 3), YOLOv8n on DUT Anti-UAV

**Status: infrastructure complete and verified; the training run that
produces the reportable numbers is IN PROGRESS. No detection accuracy is
claimed in this document yet.** Everything below that carries a number is
measured; everything else is explicitly marked as pending.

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
machine. **The planned run is 10 epochs on the full split (~25 h)**, a budget
chosen deliberately: enough for a COCO-pretrained backbone to yield a genuine
reportable number on a single-class task, short of convergence, and it will
be reported as under-trained rather than as this architecture's ceiling.

Validation runs on the **full 2,600-image val split every epoch** (13.9
min/epoch, ~2.3 h of the ~25 h total). `train_visual.py` also supports
`--val-subset N`, which validates on a deterministic hardlinked subset to cut
that cost; it is **off** for this run, so the per-epoch validation curve is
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

## 7. Inference latency

`scripts/benchmark_visual_latency.py` times the full `VisualDetector.detect`
path — letterboxing, normalisation, forward pass and NMS — because that is
what a deployment pays, and records load average and free RAM per row for the
reason Phase 1 learned the hard way (numbers on a loaded box varied 2x, and 4
threads came out slower than 2).

**Not yet run**: it would contend with the training run in progress and both
measurements would be garbage. Pending.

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

## 10. Pending before Phase 3 can be called complete

1. The 10-epoch training run finishes (~23 h).
2. `eval_visual.py` on the full test split → AP50, mAP50-95, and the
   constant-box baseline beside them.
3. `benchmark_visual_latency.py` on an otherwise-idle machine.
4. README + CLAUDE.md updated with the real numbers, including whatever the
   gain over the trivial baseline turns out to be — including if it is small.
