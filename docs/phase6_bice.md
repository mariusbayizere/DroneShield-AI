# Phase 6 — BICE (Behavioural Intent Classification Engine)

# ⚠️ SIMULATION DATA — not field validated
# ⚠️ GROUND RULE 12: BICE accuracy is NEVER reported standalone

Every statement of BICE performance must carry the trivial baseline and the
lift beside it. The lift is the result; the accuracy is not.

---

# 1. The premise had to be corrected before anything was trained

Phase 5 measured a trivial 8-feature logistic regression at **1.0000** on the
simulated archetypes, which implied BICE had *zero* headroom and that the only
question left was robustness.

**That figure was measured on full 120 s flight summaries. BICE operates on
30 s windows.** Re-running the identical baseline on the identical 30 s windows
BICE sees gives **0.8988**, not 1.0000 — per-class F1 between 0.891 and 0.905,
so it is not one class collapsing.

A third of a flight is genuinely harder: "did this aircraft close on the asset
overall" is much less visible in 30 seconds than in 120. So BICE has roughly
**ten points of headroom**, and the in-distribution comparison is a real
contest rather than a ceiling test.

Both numbers are correct for their own task and must not be conflated:

| task | trivial baseline |
|---|---|
| full 120 s flight summary (Phase 5) | 1.0000 |
| **30 s window (what BICE does)** | **0.8988** |

Ground rule 12 is unchanged; only the number it cites for *this* task differs.

# 2. Deviation from the paper's feature set, and why

The paper specifies an 18-dimensional per-timestep vector. This uses a
**10-dimensional scale-invariant** one (`src/bice/features.py`).

Phase 5 measured what happens when site geometry changes (protected radius
200 → 320 m): a classifier on **absolute** distance features fell from 1.000 to
**0.689**, while the same classifier on **scale-invariant** features held at
**0.899**. Absolute distances encode the site the model trained at.

So every radial length is divided by the protected radius. Two things are
deliberately **not**:

* **Altitude** is normalized by a fixed 100 m. Altitude is set by the airframe
  and regulations (2–120 m) and does not change with site radius — dividing it
  by the radius would have *created* a dependence on the exact parameter the
  representation is meant to be invariant to.
* **Speeds** stay in absolute m/s, normalized by the airframe's limits. 20 m/s
  is a property of the aircraft, not the site.

Getting either wrong would have made the representation *less* robust while
looking more principled. Both are pinned by tests.

Velocity is estimated over a **1 s baseline, not a single 0.1 s step** —
Phase 5 §9.3 found single-step differencing amplifies position noise 10× and
reported a mean drone speed of 36.3 m/s against a 20 m/s airframe limit.

Dropped tracker samples are **forward-filled and flagged**, never interpolated:
interpolation would use future information the tracker did not have at that
instant, which a sequence model would happily exploit.

# 3. Architecture (the paper's, unchanged)

`src/bice/model.py` — 870,030 parameters.

* BiLSTM, 128 hidden units per direction, 2 layers, bidirectional
* Temporal self-attention, 8 heads, residual + LayerNorm
* Attention pooling with a learned query — mean pooling would weight a hovering
  frame the same as the instant an aircraft turns toward the asset. The weights
  are returned so a decision can be inspected.
* Two heads: 4-class intent, and future displacement at +30/+60/+120 s (Eq. 7–8)
* Joint loss = cross-entropy + λ·MSE, λ = 0.4 from config

The trajectory MSE is computed on displacements divided by 100 m. Without that
a 300 m error contributes a squared term of 90,000 against a cross-entropy of
order 1 and the classification head would never train. The scale is a constant,
so reported RMSE is still in real metres.

# 4. Data and splitting

Phase 5's simulator, regenerated at **240 s per flight**: a 30 s window plus a
120 s prediction horizon needs ≥150 s, and Phase 5's canonical flights are
120 s. 1,000 flights → 4,000 non-overlapping windows.

**Windows are split by FLIGHT, never by window.** Several 30 s windows from one
flight share its aircraft, drift signature and sampled behaviour parameters;
splitting by window would put near-duplicates on both sides. This is the same
discipline as Phase 1 (split by DroneRF segment) and Phase 2 (by row group),
and it is test-enforced.

Split: 648 train / 152 val / 200 test flights → 2,592 / 608 / 800 windows.

# 5. How the comparison is kept honest

* The trivial baseline is fit on the **same 30 s windows**, with the **same
  scale-invariant features**, on the **same flight-level splits**. Neither
  model sees data the other does not.
* The OOD shifts are the ones Phase 5 established, regenerated at 240 s:
  observation noise, behavioural variability, site geometry, and all combined.
* **The duration shift was dropped**, deliberately: changing flight length
  changes how many windows each flight yields, which confounds a
  BICE-vs-baseline comparison rather than testing it.
* The trajectory head is scored against **two** trivial predictors, because an
  RMSE in metres means nothing alone:
  - **constant velocity** — the drone keeps doing what it was doing;
  - **stationary** — it stays put. Its RMSE, `sqrt(mean(‖truth‖²))`, is the
    correct scale reference. (Mean distance travelled is a mean of norms and is
    *not* comparable to an RMSE.)
  Both are unit-tested in each direction: exact on a straight flight, exact on
  a hovering one.

---

# 6. RESULTS

15 epochs, 50.0 min on the CPU target. Best epoch: **15 — the last one**.

## 6.1 Classification (ground rule 12 format)

> **BICE: 0.9487, trivial baseline: 0.8988, lift: +0.0500 points**
> (800 held-out windows from 200 held-out flights)

The lift is the result. Read against the *window-level* baseline of 0.8988,
not Phase 5's full-flight 1.0000 — see §1.

Per-class F1: transit 0.940, surveillance 0.961, approach 0.942, evasive 0.954.
Balanced accuracy 0.9488, so no class is carrying the average.

**Under-trained, and demonstrably so.** Validation accuracy by epoch: .773 .829
.885 .898 .880 .923 .911 .895 .931 .921 **.939** .933 .928 .938 **.956** — the
run ended on its best epoch, and the trajectory RMSE improved on almost every
epoch to the last. 0.9487 is where a 15-epoch budget lands, not a ceiling. Same
signature as Phase 3's visual run.

## 6.2 Trajectory prediction (Eq. 7–8)

A genuinely different task, and **not** subject to the headroom argument.
Scored against both trivial predictors:

| horizon | BICE | constant velocity | stays put | beats both? |
|---|---|---|---|---|
| +30 s | **91.5 m** | 234.3 m | 232.7 m | yes |
| +60 s | **153.0 m** | 496.4 m | 436.1 m | yes |
| +120 s | **305.1 m** | 1078.6 m | 780.2 m | yes |

BICE beats both trivial predictors at every horizon, by roughly 2.5×. This is
the clearest positive result in the phase: predicting where a drone will be is
something the model does substantially better than either naive rule, and the
comparison is not confounded by archetype separability.

![Trajectory prediction RMSE by horizon](img/phase6_trajectory.png)

Both figures are generated by `scripts/plot_bice_results.py` from
`docs/bice_eval.json`; nothing is hand-entered.

Absolute scale, for honesty: 305 m of error at 120 s is not a small number for
a 200 m protected radius, and the figure draws that radius as a reference line
so the comparison is visible rather than asserted. The model predicts *much* better than nothing, and
is still far from precise.

## 6.3 THE RESEARCH QUESTION: does temporal structure survive shift better?

The point of the phase. The 8 baseline features are per-flight summary
statistics that discard temporal order; BICE sees the sequence. Both were
trained on identical flights and tested on identical shifted datasets.

| shift | BICE | baseline | lift | BICE drop | baseline drop |
|---|---|---|---|---|---|
| observation noise | 0.6217 | 0.4025 | **+0.2192** | +0.3271 | +0.4963 |
| behavioural variability | 0.8196 | 0.7342 | +0.0854 | +0.1292 | +0.1646 |
| site geometry | 0.8733 | 0.7963 | +0.0771 | +0.0754 | +0.1025 |
| all combined | 0.6100 | 0.4642 | **+0.1458** | +0.3387 | +0.4346 |
| **mean** | | | | **0.2176** | **0.2995** |

![BICE vs trivial baseline across shifts](img/phase6_bice_ood.png)

> **Answer: yes. Temporal structure is more robust — advantage 0.0819 points
> averaged over the shifts, and BICE wins on every individual shift.**

The advantage is largest exactly where Phase 5 found the baseline weakest:
**observation noise**, where BICE leads by 0.219. That makes mechanistic sense
— a sequence model can average evidence across 300 timesteps, while a summary
statistic computed from noisy finite differences has already collapsed the
sequence before the noise can cancel.

### Read the absolute levels too, not just the advantage

**Both models degrade heavily.** BICE falls to 0.6217 under noise and 0.6100
under the combined shift, against 0.25 chance. A relative advantage of 8 points
over something that has itself fallen 30 points is *not* robustness. The honest
statement is: temporal structure degrades **less**, not that it holds up.

### What this does and does not establish

* **Does:** on this simulator, sequence models retain more signal under
  parameter shift than per-flight summary statistics. That is a real,
  measured, mechanistically plausible finding, and it was not guaranteed.
* **Does not:** anything about real drone behaviour. Every shift is a shift of
  *our own generator's parameters*. The adversarial classes remain entirely
  synthetic (only the benign class is grounded, in real ADS-B, per Phase 5 §9.1).
  A model robust to our noise parameter is not thereby robust to a real
  tracker.

# 7. Status and what would change it

**Phase 6 delivers a trained, tested BICE with an honest comparison. It does
NOT deliver evidence of intent recognition**, because the intent labels are
authored archetypes and three of the four classes have no real-world grounding.

Untried, in order of expected value:

1. **More epochs.** The run ended on its best epoch with both heads still
   improving. Cheapest remaining gain.
2. **Noise-augmented training.** The largest robustness gap is observation
   noise; training across a range of noise levels is the obvious mitigation and
   directly targets the measured weakness.
3. **A real labelled corpus of drone incursions.** The only thing that would
   turn any of this into evidence about intent. It does not exist publicly.

Tests: 32 BICE tests covering the scale-invariance contract (including that
altitude and speed are deliberately *not* radius-scaled), forward-fill vs
interpolation, flight-level splitting with no leakage, model shapes, attention
being a distribution over time, the joint-loss scaling, and both trajectory
baselines verified in each direction.
