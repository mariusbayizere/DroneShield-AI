# Phase 2 — Acoustic Module (Layer 2)

**Real data.** DADS
([huggingface.co/datasets/geronimobasso/drone-audio-detection-samples](https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples),
MIT licence), 16 kHz mono int16 WAV. A **subset** is used — see *Getting the
data* below.

**Read the headline number with the baseline next to it.** The CNN reaches
0.9812 test accuracy. A logistic regression on four hand-crafted spectral
features reaches **0.9325** on the same split. Most of this task is separable
without any drone-specific modelling; see *The confound* below.

## Result

Task: binary presence (`no_drone` / `drone`). Test = 8 row groups / 800
windows, split by row group. Full output: `docs/acoustic_eval_test.json`.

| metric | CNN | 4-feature baseline |
|---|---|---|
| accuracy | **0.9812** | 0.9325 |
| balanced accuracy | **0.9812** | 0.9325 |
| macro F1 | **0.9812** | 0.9325 |

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| no_drone | 0.992 | 0.970 | 0.981 | 400 |
| drone | 0.971 | 0.993 | 0.981 | 400 |

```
rows = true, cols = predicted
           no_drone  drone
no_drone        388     12
drone             3    397
```

Training: 15 epochs in **246 s** (lr 3e-4 cosine → 1e-5, `sqrt` class
weighting, batch 64, 93,154 parameters). Best epoch selected on val macro F1.

## Measured CPU latency

End-to-end (log-mel preprocessing + CNN forward), 200 reps, 0.496 s input:

| torch threads | mean | median | p95 |
|---|---|---|---|
| 1 | 4.96 ms | 4.53 ms | 8.49 ms |
| 2 | **3.87 ms** | 3.65 ms | 7.46 ms |
| 4 | 5.49 ms | 2.65 ms | 16.02 ms |

Measured at load average 3.64 with 2.91 GB free on the 4-core dev box — an
**upper bound**, not the i7 target's figure. Conditions are recorded in
`docs/acoustic_latency.json`. 4 threads is slower in the mean than 2, which
is contention, not scaling — the same pattern Phase 1 saw.

At 3.87 ms for 0.496 s of audio this runs ~128x faster than real time, and
~14x faster than the RF path (54 ms), because the input tensor is
`(1, 64, 28)` against RF's `(2, 513, 64)`.

## The confound — why 0.98 is not a field-detection claim

DADS assembles its **no-drone** audio from environmental-sound corpora
(ESC-50, Speech Commands) and its **drone** audio from drone recordings. The
two classes therefore differ in microphone, gain staging, codec history and
noise floor, not only in whether a drone is present. A model can score highly
by recognising *recording provenance*.

The evidence that this is happening:

| separator | test accuracy |
|---|---|
| one feature (high-frequency energy ratio), one threshold | 0.860 |
| logistic regression, 4 hand-crafted features | 0.9325 |
| CNN, 93k parameters, log-mel | 0.9812 |

Four numbers describing gross spectral character get within 5 points of the
CNN. The CNN's real contribution over a trivial recording-characteristics
baseline is **~4.9 points**, not the ~48 points its raw accuracy suggests
against chance.

**This cannot be fixed by splitting differently.** It is not leakage between
train and test — it is a property of how the corpus was assembled. Removing
it needs a dataset whose drone and background audio were captured in the same
conditions, the way DroneRF's were.

**Do not compare this to Phase 1's RF binary result (F1 0.992) as equivalent
evidence.** DroneRF recorded background and drone activity with the *same
receivers in the same setup*, so its binary result is not confounded with
provenance. The two numbers look alike and mean different things.

## What was engineered away

Clip duration was a second, worse confound, and this one *was* removable.

| class | mean clip duration | range |
|---|---|---|
| no_drone | 7.25 s | 2.31 – 14.80 s |
| drone | 0.60 s | 0.50 – 3.66 s |

The classes barely overlap, so duration alone nearly separates them. Two
rules in `src/acoustic/dataset.py` remove it, both covered by tests:

1. **Exactly one window per clip.** Taking every available window would give
   a 7 s clip ~14 windows against a drone clip's 1, so duration would set the
   class balance through window counts.
2. **Windows shorter than the shortest drone clip** (0.496 s < 0.50 s), so
   neither class needs padding. Padding was rejected: a zero-padded tail is a
   visible spectrogram artifact, which puts duration straight back in.

13 no-drone clips were dropped for being shorter than the window; **zero
drone clips were dropped**, confirming the window was sized correctly. Drops
are counted per class in the manifest rather than silently discarded.

## Splitting, and its limit

DADS rows carry only `{audio, label}` — **no source-recording id**. Clips
adjacent in the file are very likely segments of one recording, so splits are
by **row group** (100-clip blocks), never by clip. Every group lands in
exactly one split, verified by test.

This is a **heuristic, not a guarantee** of independence, and the manifest
and eval JSON both record it as such. With only 40 groups the split is also
coarse: test is 8 groups, so one group is worth 12.5% of the test set.

## Getting the data

The corpus is 7.0 GB in 39 parquet shards, and **sorted by label** — all
16,729 no-drone clips sit in shards 0–3 and every later shard is pure drone,
so taking "the first few shards" yields a single-class dataset.

`scripts/fetch_dads.py` avoids both problems without new dependencies:

* `src/acoustic/hf_range.py` is a seekable file over HTTP Range requests
  (urllib only). Parquet keeps its footer at the end, so a shard's full
  metadata costs **one request and 0.07 MB** against a 1.27 GB file.
* Each row group's **label statistics** give its class without downloading
  it, so a balanced selection is made from metadata alone.
* Groups are spread across as many shards as possible, so the subset is not a
  handful of recordings.
* Fetched groups are cached; an interrupted run resumes.

```bash
python scripts/fetch_dads.py --groups-per-class 20   # 4,000 clips, ~473 MB
python scripts/prepare_acoustic.py
python scripts/train_acoustic.py --num-threads 2
python scripts/eval_acoustic.py --split test
python scripts/benchmark_acoustic_latency.py
```

The link here runs ~270 KB/s and drops connections mid-transfer, so reads are
retried with backoff and the returned byte count is verified against the
requested range — a truncated body is retried rather than handed to the
parquet reader as valid data.

**The subset is a deliberate sampling decision**: 2,000 clips per class out of
180,320. It is recorded in the manifest and the eval JSON so no number here
can be mistaken for a full-corpus result.

## Config corrections

The shipped `acoustic` config described intent rather than anything runnable:

* **`n_mels: 128` with a 25 ms window was degenerate.** At 16 kHz a 400-point
  FFT gives 201 bins; 128 mel bands leave **4 filters all-zero**, so those
  bands emit a constant for every input — a silent feature bug.
  `mel_filterbank` now *refuses* that combination and names the numbers
  needed to fix it. Now `n_fft=1024, n_mels=64`.
* **`classes: [No_UAV, Single_UAV, Multiple_UAVs]` does not exist** in any
  public dataset I could find. Now the real `[no_drone, drone]`.
* **`mic_array` (4-mic tetrahedral) is marked ASPIRATIONAL.** DADS is mono,
  so no direction-of-arrival work is possible with it; that needs a
  multi-channel corpus (IDMT, RWDA). The key is kept to record intent rather
  than deleted, but it is not implemented.
* Defaults now carry Phase 1's lessons: **lr 3e-4 with cosine annealing** and
  **`sqrt` class weighting**, rather than the flat 1e-3 + inverse-frequency
  that failed to converge there.

## Untried, in order of expected value

None of this has been run, so none of it is claimed.

1. **A dataset without the provenance confound.** This is the only change
   that would make an acoustic detection number mean what it appears to mean.
   Everything else is refinement on top of a compromised measurement.
2. **Cross-corpus evaluation** — train on DADS, test on a different drone
   audio corpus. It would quantify how much of the 0.98 survives a change of
   recording conditions.
3. **More of the corpus.** 4,000 of 180,320 clips were used; the fetch
   machinery scales to more at ~1 GB per 20 additional class-0 groups.
4. **Multi-channel + direction of arrival**, which needs a different dataset
   and would make the `mic_array` config real.
