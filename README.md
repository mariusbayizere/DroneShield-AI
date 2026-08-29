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

## Status: Phases 1–3 COMPLETE (RF + Acoustic + Visual) · Phase 4 PIPELINE built (Fusion) · Phases 5–8 COMPLETE (Simulator + BICE + GNN-SIM + Alerts)

> ### ⚠️ Read before quoting the acoustic 0.981
>
> The acoustic module scores **0.9812 accuracy**. A logistic regression on
> **four hand-crafted spectral features scores 0.9325 on the same split**, and
> a single feature with one threshold scores 0.860. The model's real
> contribution over a trivial baseline is therefore **~4.9 points**, not the
> ~48 points its raw accuracy suggests against chance.
>
> **This is a dataset-provenance confound, not a leakage bug.** DADS draws
> its no-drone audio from environmental-sound corpora (ESC-50, Speech
> Commands) and its drone audio from drone recordings. The two classes
> therefore differ in microphone, gain staging, codec history and noise floor
> as well as in whether a drone is present — so a model can score highly by
> recognising *which corpus a clip came from*. Train and test are correctly
> separated; the confound is in how the corpus was assembled, and **no
> splitting strategy removes it.**
>
> **The acoustic 0.981 and the RF 0.992 are not equivalent evidence and must
> never be presented as if they were.** DroneRF recorded background and drone
> activity with the *same receivers in the same setup*, so its binary result
> is not confounded with provenance. The two numbers look alike and mean
> different things. Any write-up, slide, or report that cites the acoustic
> figure must carry the 0.9325 baseline beside it.
>
> Fixing this requires a dataset whose drone and background audio were
> captured under the same conditions — not more training. See
> [`docs/phase2_acoustic.md`](docs/phase2_acoustic.md).

### Phase 1 — RF classification

The RF module is implemented, trained, and evaluated on the **real DroneRF
dataset** (227 segments, 45 GB, every file CRC-verified against the source
archives). Three training runs were needed to separate a training-stability
problem from a representation problem. Both results are reported below,
including the bad one:

- **Drone presence detection works: F1 0.992.** This is the deliverable
  capability — 13 missed drone windows out of 1,776, 14 false alarms out of
  384 background windows, stable across every configuration tried.
- **Drone type classification does not: 0.652 per-window accuracy**
  (0.667 per-segment). Bebop and AR are not reliably separable with this
  feature representation and model size; under per-segment voting AR
  collapses to 1 of 16 segments correct. Details and the identified ceiling
  are below.

Phase 1 is closed at this state deliberately: the remaining levers are
documented and untried rather than half-explored, and no number here is
tuned to match the source paper's projections.

### Phase 2 — Acoustic

Binary drone presence on a **subset** of DADS (MIT licence, 16 kHz mono):
**0.9812 accuracy against a 0.9325 four-feature baseline** — see the warning
above, which governs how this number may be reported. A second confound,
clip duration (no-drone clips average 7.25 s against drone clips' 0.60 s),
*was* removable and is removed: the pipeline takes exactly one 0.496 s window
per clip, enforced by tests. Measured CPU latency 3.87 ms end to end.

| Module | Status |
|---|---|
| RF (Layer 1) | **COMPLETE** — real DroneRF, 3 runs. Presence detection F1 0.992; type classification 0.652 (ceiling documented) |
| Acoustic (Layer 2) | **COMPLETE** — real DADS subset. 0.981 accuracy vs a 0.933 trivial baseline; **provenance-confounded, not comparable to the RF result** |
| Visual / YOLOv8 (Layer 3) | Not started |
| Sensor fusion (Layer 4) | Not started (stub only, see below) |
| BICE | Not started |
| GNN-SIM | Not started |
| Alert engine / dashboard | Not started |

**BICE and GNN-SIM will run on simulated trajectory data only until
explicitly stated otherwise. Every README/docstring/model card for those
two modules will say "SIMULATION DATA — not field validated."**

### Phase 3 — Visual detection

YOLOv8n fine-tuned on **DUT Anti-UAV** (10,000 real ground-level drone
images, MIT licence), 10 epochs on CPU. Full detail in
[`docs/phase3_visual.md`](docs/phase3_visual.md).

| test split (2,200 images, untouched) | |
|---|---|
| **AP50** | **0.8782** |
| **mAP50-95** | **0.5480** |
| precision @ conf 0.25 | 0.937 |
| recall @ conf 0.25 | 0.810 |
| constant-box trivial baseline AP50 | 0.0000 |
| CPU latency (2 threads) | 91.75 ms mean |

Scored by our own `src/visual/metrics.py`; **ultralytics independently gives
mAP50 0.8833 / mAP50-95 0.5497 on the same predictions** — agreement within
0.005, which is the main evidence the metric code is right.

**The run is deliberately under-trained and it shows.** Epoch 10 produced the
second-largest mAP50 gain of the whole run and the curve had not flattened, so
0.8782 is where a 10-epoch CPU budget lands, *not* this architecture's
ceiling. More epochs is the top untried lever.

#### Paper's projection vs. measured reality

The original design doc (Section III.C / Table VI) projected numbers for this
module. They were targets, not results. Nothing here was tuned toward them:

| quantity | paper's claim | measured here | verdict |
|---|---|---|---|
| mAP@0.5, clean | 0.813 [0.801–0.825] | **0.8782** | **exceeded**, above the stated CI |
| mAP@0.5, rain/fog | 0.664 | **not measured** | **unvalidated** |
| CPU latency | 67 ms | **91.75 ms** | **not met** (1.37× slower) |

The accuracy result exceeds the projection *despite* being under-trained — but
the paper's 0.813 is quoted without a verifiable dataset/split, and we have a
single run with no confidence interval, so this is one measurement landing
above their range, not a demonstration of statistical superiority.

The latency shortfall is **confounded by hardware**: ours is an upper bound on
an i5-6200U (2 cores, 2015) under load ~3, while the project's stated target is
an i7 with 16 GB that this repo has never had access to. The honest reading is
that **67 ms is unvalidated on any hardware measured here**, not that it is
wrong. The rain/fog claim is untested — no weather-stratified eval was run, and
DUT's annotations carry no weather label this pipeline reads.

Where the paper and reality disagree, reality wins and the paper's figure is
marked unvalidated (ground rule 6).

> ### ⚠️ DUT has NO drone-free images in val or test
>
> Every one of the 2,600 val and 2,200 test images contains at least one
> drone. So image-level **recall** is measurable and the image-level
> **false-alarm rate is not** — "always answer drone" scores 100% on this
> split. **Image-level presence accuracy must never be quoted for this
> layer.** `eval_visual.py` prints `always_say_drone_recall: 1.0` beside the
> model's recall and returns `null` for the false-alarm rate rather than a
> flattering zero. Box-level precision measures spurious boxes, but only
> *within images that contain a drone*; it is not a background false-positive
> rate. Characterising this layer's false alarms needs drone-free imagery
> that this dataset does not contain.

Two further facts that shape what this layer can do:

- **It is a small-object problem.** 81% of training boxes are under 32 px at
  imgsz 640; the median drone is 13.9 px. Halving the input to 320 — the
  obvious way to make CPU training affordable — would put the median drone at
  6.9 px, below YOLOv8's finest (stride-8) feature cell. 640 is a floor, not
  a default, and `train_visual.py` warns whenever it is lowered.
- **CPU cost is the binding constraint.** Measured on the dev box (i5-6200U,
  2 cores): **~2.5 h per epoch** over the 5,200-image train split at imgsz
  640. The run under way is 10 epochs (~25 h) with full 2,600-image
  validation each epoch. It will be reported as under-trained, not as this
  architecture's ceiling.

Reporting discipline follows Phase 2: `eval_visual.py` scores a **constant-box
trivial baseline** (one median-sized box at the median location on every
image) using the *same* AP implementation as the model. It scores **0.0000**,
so the model's 0.8782 is all real contribution — but read that as a *weak*
floor, not a strong one. The median DUT box is 0.031×0.031 of the frame, so a
fixed box essentially never reaches IoU 0.5; a constant-box baseline on a
small-object task is guaranteed to score near zero, unlike a majority-class
baseline on a classification task. **This is not the analogue of Phase 2's
result**, where a trivial baseline scored 0.9325 against the model's 0.9812
and demolished the headline.

### Phase 4 — Sensor fusion (PIPELINE only, no fused accuracy)

Implements the design document's Eq. 2, `T = αR + βA + γV + δC_context`, with
a 500 ms sliding window so fusion never blocks on the slowest sensor. Full
detail in [`docs/phase4_fusion.md`](docs/phase4_fusion.md).

> ### ⚠️ THERE IS NO FUSED ACCURACY NUMBER, AND THERE CANNOT BE ONE YET
>
> **Phase 4 delivers a working, tested fusion PIPELINE — not a validated fused
> ACCURACY.** That distinction must never be blurred.
>
> The three layers were trained on three *independently collected,
> unsynchronized* datasets: DroneRF, DADS, and DUT Anti-UAV. **No recording
> exists in which all three sensors observed the same drone at the same
> moment.** There is therefore no synchronized ground truth to score a fused
> decision against, and no amount of better code closes that gap.
>
> Consequently: every fusion scenario in this repo is **hand-constructed**;
> the weights (0.35 / 0.25 / 0.30 / 0.10) are the design document's proposals
> and have **never been fitted to anything**; and all fusion output carries
> **SIMULATION DATA — not field validated**, the same discipline applied to
> BICE and GNN-SIM.
>
> A real fused accuracy claim would need a synchronized multi-modal capture on
> one clock, with adjudicated per-event truth **including true negatives**
> (birds, aircraft, wind, RF interference, empty sky) — then the question that
> actually matters could be asked: *does fusion beat the single best
> modality?* It is currently unanswerable.

**One real defect was found and fixed before any fusion was built.** Running
all three real detectors on noise gave `no_drone` at confidences 0.605, 0.9825
and 0.75. `ModalityOutput.confidence` is confidence *in the emitted label*, so
for a negative prediction it is evidence of **absence** — feeding it into Eq. 2
would have scored **T = 0.68 from three sensors that unanimously said nothing
is there.** Every detector now publishes
`metadata["presence_probability"]` = P(drone present), and the fusion adapter
**raises rather than falling back** to `confidence`. Same inputs now fuse to
**T = 0.0133**, pinned by a regression test.

Also implemented honestly:

- **C_context** — `NullContext` (default) returns `None`, not `0.0`, so the
  engine renormalizes rather than asserting "context says no threat".
  `TimeOfDayContext` is real but an **uncalibrated prior**. ADS-B cross-check
  (what the paper assumed), geofencing, weather, flight whitelists and site
  history are **aspirational** — listed in code as `ASPIRATIONAL_PROVIDERS`, not
  silently stubbed. A constant context term shifts every score equally and
  **cannot change ranking**; that is test-enforced.
- **Adaptive weighting (Eq. 3)** — mechanism implemented, `calibrated: False`,
  unused by the pipeline. With its uniform Beta(1,1) prior it returns the fixed
  weights unchanged, so switching it on cannot silently change results before
  real outcomes exist. Calibration needs field incident data we don't have.
- **A trade-off worth knowing:** renormalizing over present terms makes T
  independent of how much evidence there is — acoustic alone at 0.95 scores
  0.9500, *above* three agreeing sensors at 0.8739. The alternative is worse in
  the other direction. Neither is validated; real data would settle it.

71 fusion tests cover the arithmetic and the async buffering specifically
(not just end-to-end smoke).

#### Monte Carlo estimate — conditional, not measured

`scripts/extract_presence_distributions.py` pulls each detector's **real**
presence-probability distribution from its own held-out test set;
`scripts/fusion_monte_carlo.py` samples synthetic events from those marginals
under an assumed error-correlation `rho` and compares fusion against the best
single sensor.

> **SIMULATION — grounded in real per-modality confidence distributions, but
> the events themselves are synthetically paired, not real synchronized
> recordings.**

| rho (assumed error correlation) | best single (acoustic) F1 | fused F1 | gain |
|---|---|---|---|
| 0.00 (independent) | 0.9940 | 0.9986 | **+0.0047** |
| 0.30 | 0.9952 | 0.9943 | −0.0009 |
| 0.60 | 0.9950 | 0.9859 | **−0.0091** |
| 0.90 | 0.9950 | 0.9796 | **−0.0154** |

*If sensor errors are independent, fusion improves F1 over the best single
sensor by 0.005. If they are correlated at rho=0.6, fusion makes it **worse**
by 0.009.* Which rho is real is **unmeasurable without synchronized field
data** — and real sensors share failure causes (distance, occlusion, weather,
birds) that push errors together, so rho=0 is almost certainly wrong.

Two things keep this from being a verdict on fusion. **The headroom is nearly
zero**: acoustic alone scores F1 0.994 on its own corpus, so fusion has ~0.006
to win and dilution to lose. **And that acoustic baseline is the confounded
one** — the DADS provenance confound means its near-perfect marginal partly
reflects recording provenance, not drone detection. This simulation is
therefore *biased against fusion* by an unknown amount. Full analysis, including
what the method can and cannot establish, in
[`docs/phase4_fusion.md`](docs/phase4_fusion.md) §9.

**This adds to the "no fused accuracy" framing above; it does not replace it.**

![Monte Carlo fusion estimate: F1 against assumed sensor-error correlation](docs/img/fusion_monte_carlo.png)

*Generated by `scripts/plot_fusion_monte_carlo.py` from the logged results in
`docs/fusion_monte_carlo.json` — not hand-drawn, and every value traces to the
simulation output. Top: fused F1 against the best single sensor across the
assumed correlation ρ. Bottom: the difference. All values sit between 0.980 and
0.999 — the near-zero headroom that makes fusion's margin small in either
direction.*

#### Why this stops here

The plausible next improvement is calibrating Eq. 3's adaptive weighting, and
the chart above argues for it: fixed weights dilute a strong sensor at a fixed
rate regardless of how the sensors are actually performing, which is why fusion
turns negative as errors correlate.

**Calibrating it requires real field incident data that does not exist for this
project** — synchronized RF/acoustic/visual recordings with adjudicated ground
truth. There is nothing to update the Beta posteriors from, and feeding the
mechanism fusion's own guesses would be circular.

**That data limitation, not code fragility, is why this phase stops here.** The
codebase is well-tested (350 tests over the fusion math, async buffering, the
presence-probability contract and the Monte Carlo sampler) and is safe to extend
if that data ever becomes available — `AdaptiveWeights.observe()` is the entry
point, and it returns the fixed weights unchanged until real outcomes exist.

### Phase 5 — Trajectory simulation framework (SIMULATION DATA)

Generates labelled synthetic drone flight paths — the input Phase 6 (BICE)
will consume. Since no corpus of real drone incursions with adjudicated intent
exists for this project, simulation is the only possible source, which is why
ground rule 2 marks BICE simulation-only. Full detail in
[`docs/phase5_sim.md`](docs/phase5_sim.md).

> ### ⚠️ A TRIVIAL 8-FEATURE BASELINE SCORES 1.0000 ON THIS DATA
>
> Chance is 0.25. Perfectly separable. The intent classes are **archetypes
> someone wrote down**, so a model trained on them learns to invert this
> generator. With a trivial baseline at 1.0000, a learned BICE model has
> **zero headroom here** — it cannot beat eight obvious geometric numbers,
> only match them.
>
> **A high BICE accuracy would therefore be a statement about this simulator,
> not about intent recognition.** Any Phase 6 number must be quoted beside
> 1.0000, and the *gap* — not the absolute value — is BICE's contribution.
> This is **ground rule 12** in CLAUDE.md, so it cannot be quietly dropped.
> This is the Phase 2 discipline applied *before* the model exists rather than
> after; better to know the ceiling now than to report 0.99 and discover later
> that eight obvious numbers already did the job.

![Simulated intent archetypes](docs/img/sim_trajectories.png)

*Generated by `scripts/plot_trajectories.py` from the dataset and
`docs/trajectory_separability.json` — not hand-drawn.*

| generator setting | trivial baseline |
|---|---|
| fixed parameters | 1.0000 |
| realistic variation (default) | 1.0000 |

Behavioural variation (aborted approaches, dwelling transits, randomized
speeds and standoffs) was added because the first fixed-parameter version was
*perfectly* separable — a dataset nothing can fail to solve cannot demonstrate
anything. That is added realism, not number-tuning: both settings are measured
and reported, and it moved the baseline only 1 point.

What is real here versus invented:

| ingredient | status |
|---|---|
| kinematic envelope, flight physics | **real constraint** (DJI Phantom-4 class, test-enforced) |
| **intent class definitions** | **invented** — authored archetypes |
| **which behaviours mean which intent** | **invented** — untested assumption |
| observation noise / dropout | **assumed** — not fitted to any real tracker |

Every generated trajectory is verified against the kinematic envelope before
being written; a physically impossible track raises rather than becoming
training data. That check caught a real bug — hard altitude clamping produced
an impossible instantaneous acceleration — fixed physically with an envelope
barrier rather than by weakening the check.

#### Grounded against real ADS-B — and it caught a real defect

**600 real civilian flight tracks** were pulled from the OpenSky Network and
compared against the simulator's benign class by symmetric KL
(`docs/benign_validation.json`).

> **VALIDATED: the benign/civilian class is grounded against real trajectory
> data. NOT VALIDATED: the adversarial classes (surveillance, approach,
> evasive) remain entirely synthetic — no real, labelled adversarial drone
> incursion dataset exists publicly.**

OpenSky carries **crewed aviation, not drones** (real mean speed 158 m/s at
6,135 m, against 11 m/s at 59 m simulated), so only scale-free behavioural
shape is comparable. Those raw divergences are reported as evidence of the
vehicle-class mismatch, never as fidelity.

It found the simulator flew *perfectly* — heading-change rate **0.000** deg/s
against 0.697 real, climb angle **0.000** against 1.395. Calibrated drift fixed
both (KL 1.685 → **0.099** and 1.571 → **0.177**).

![Phase 5 ADS-B calibration](docs/img/phase5_calibration.png)

*Generated by `scripts/plot_phase5_validation.py` from
`docs/benign_validation_uncalibrated.json` and `docs/benign_validation.json` —
not hand-drawn, every value traces to the logged validation output. **Left:**
symmetric KL against 600 real civilian ADS-B tracks, before and after
calibration; lower is better. **Right:** each simulated feature divided by its
real measurement, so 1.0 means "matches reality" — the three features have
different units and could not otherwise share an axis. Heading change and climb
angle move from 0.000 (a simulator flying arrow-straight and dead-level, which
no real aircraft does) to close agreement. Speed CV is unchanged and marked as
such: that gap is caused **entirely** by the deliberate dwell behaviour, and is
documented rather than removed. This chart shows the ADS-B drift calibration;
the separate feature-extractor fix is visible in the figure below.* One gap remains and is
deliberate: `speed_cv` is 3.6× too high, caused **entirely** by the dwelling
transits added to create class ambiguity (0.718 with dwell vs 0.017 without,
real 0.086). Civilian realism and ambiguity injection genuinely pull against
each other; the dwell stays and the divergence is documented.

#### Out-of-distribution robustness does NOT hold

Training the baseline on the default generator and testing on shifted
parameters, one factor at a time:

| shifted factor | OOD accuracy | drop from 1.0000 |
|---|---|---|
| behavioural variability | 0.9137 | −0.086 |
| duration | 0.7075 | −0.293 |
| site geometry | 0.6887 | −0.311 |
| **observation noise** | **0.4875** | **−0.513** |
| all combined | **0.2662** | −0.734 (chance 0.25) |

**Read this as the red flag it is.** Perfectly separable in-distribution,
near chance once the generator's own parameters move — so separability depends
on the exact settings, not on anything robust even within the simulated world.
Noise is the worst factor, and it is the one most likely to differ in a real
deployment. Geometry fragility is largely fixable: scale-invariant features
lift that case from 0.6887 to **0.8988**, a concrete recommendation for
Phase 6.

![Phase 5 out-of-distribution robustness](docs/img/phase5_ood.png)

*Generated by `scripts/plot_phase5_validation.py` from
`docs/ood_robustness.json`, produced by `scripts/ood_robustness_sweep.py` — not
hand-drawn. The trivial baseline is trained on the default generator and tested
on datasets built with different simulator parameters, one factor at a time.
Dashed lines mark in-distribution accuracy (1.000) and chance (0.25). Accuracy
falls toward chance as the generator's own parameters move, so separability
depends on the exact settings rather than on anything robust. Observation noise
is the worst single factor — and it is the parameter most likely to differ in a
real deployment, since it belongs to the tracker rather than the flight. The
second series shows scale-invariant features, which recover most of the geometry
fragility but not the noise. This tests robustness **within the simulated world
only**; it says nothing about real drone behaviour.*

Chasing this exposed a **real bug in the feature extractor**: velocity was
computed by differencing consecutive 0.1 s samples, amplifying position noise
10×. It reported a mean drone speed of **36.3 m/s** — above the airframe's
20 m/s limit — so two of eight features were measuring noise, in-distribution
too. Fixed with a 1 s velocity baseline (mean speed now 8.17 m/s). That fix
*raised* the trivial baseline from 0.9867 to 1.0000, which is why BICE's
headroom is now zero.

**Why this stops here:** validating that these archetypes resemble real drone
behaviour needs a corpus of real incursions with adjudicated intent, which does
not exist for this project. That data limitation bounds Phase 6 in advance. The
code is straightforward to extend if such data appears — `INTENT_CLASSES` and
the controllers are the only things that would change, and the separability
probe would immediately re-measure the new ceiling.

### Phase 6 — BICE, behavioural intent classification (SIMULATION DATA)

BiLSTM (128×2, bidirectional) + 8-head temporal self-attention, 870k
parameters, with a classification head and a 30/60/120 s trajectory-prediction
head. Trained on Phase 5's simulator. Full detail in
[`docs/phase6_bice.md`](docs/phase6_bice.md).

> ### GROUND RULE 12 — never quote BICE accuracy alone
>
> **BICE: 0.9487, trivial baseline: 0.8988, lift: +0.0500 points.**
>
> The lift is the result; the accuracy is not. The intent classes are authored
> archetypes, so a model trained on them is partly learning to invert the
> generator.

**The premise needed correcting first.** Phase 5's 1.0000 baseline was measured
on *full 120 s flight summaries*. BICE works on **30 s windows**, where the same
baseline scores **0.8988** — a third of a flight makes "did it close on the
asset" much less visible. So BICE had ~10 points of headroom, not zero, and the
in-distribution comparison was a real contest. Both figures are correct for
their own task and must not be conflated.

#### The research question: does temporal structure survive distribution shift?

The 8 baseline features are per-flight summary statistics that **discard
temporal order**; BICE sees the sequence. Both trained on identical flights,
tested on identical shifts:

| shift | BICE | baseline | lift | BICE drop | baseline drop |
|---|---|---|---|---|---|
| observation noise | 0.6217 | 0.4025 | **+0.2192** | +0.3271 | +0.4963 |
| behavioural variability | 0.8196 | 0.7342 | +0.0854 | +0.1292 | +0.1646 |
| site geometry | 0.8733 | 0.7963 | +0.0771 | +0.0754 | +0.1025 |
| all combined | 0.6100 | 0.4642 | **+0.1458** | +0.3387 | +0.4346 |
| **mean drop** | | | | **0.2176** | **0.2995** |

![BICE vs trivial baseline across distribution shifts](docs/img/phase6_bice_ood.png)

*Generated by `scripts/plot_bice_results.py` from `docs/bice_eval.json` — not
hand-drawn, every value traces to the logged evaluation. **Simulation-based
results:** the intent classes are authored archetypes and every shift is a shift
of our own generator's parameters, so this is not evidence about real drone
behaviour. Blue is BICE (sees the sequence), orange the trivial baseline
(per-flight summary statistics that discard temporal order); both were trained
on identical flights and evaluated on identical 30 s windows. The lift above
each pair is BICE's advantage, largest on observation noise. The dashed line is
chance (0.25) — note how far both models fall toward it.*

**Answer: yes — temporal structure degrades less, by 0.0819 points averaged
over the shifts, winning on every individual shift.** The advantage is largest
exactly where Phase 5 found the baseline weakest — observation noise — which
makes mechanistic sense: a sequence model can average evidence over 300
timesteps, while a summary statistic has already collapsed the sequence before
noise can cancel.

**But read the absolute levels.** Both models fall heavily — BICE to 0.62 under
noise against 0.25 chance. An 8-point advantage over something that has itself
dropped 30 points is **not robustness**; temporal structure degrades *less*, it
does not hold up. And every shift is a shift of *our own generator's
parameters*, so none of this is evidence about real drone behaviour.

#### Trajectory prediction — the clearest positive result

Not subject to the headroom argument, and scored against two trivial predictors:

| horizon | BICE | constant velocity | stays put |
|---|---|---|---|
| +30 s | **91.5 m** | 234.3 m | 232.7 m |
| +60 s | **153.0 m** | 496.4 m | 436.1 m |
| +120 s | **305.1 m** | 1078.6 m | 780.2 m |

BICE beats both at every horizon by roughly 2.5×. For scale though: 305 m of
error at 120 s is not small against a 200 m protected radius — much better than
naive, still far from precise.

![BICE trajectory prediction RMSE by horizon](docs/img/phase6_trajectory.png)

*Generated by `scripts/plot_bice_results.py` from `docs/bice_eval.json` — not
hand-drawn. **Simulation-based results.** RMSE against two trivial predictors at
each horizon; lower is better. The dashed line marks the site's 200 m protected
radius, which makes the scale concrete: at +120 s the model's error (305 m) is
larger than the zone it is meant to defend. Prediction is a different task from
classification and is not subject to the archetype-separability argument, so
these are real numbers — but "2.6× better than naive" and "accurate enough to
act on" are not the same claim.*

**Under-trained.** Validation accuracy ended on its best epoch (0.956 at epoch
15 of 15) with both heads still improving — 0.9487 is where a 15-epoch budget
lands, not a ceiling. Same signature as Phase 3.

### Phase 7 — GNN-SIM, swarm coordination analysis (SIMULATION DATA)

GAT (3 layers, 8 heads) over per-frame drone graphs + LSTM (256), 3.23M
parameters, on simulated multi-drone scenarios. Full detail in
[`docs/phase7_gnnsim.md`](docs/phase7_gnnsim.md).

> ### GNN-SIM **loses** to the trivial baseline in-distribution
>
> **GNN-SIM: 0.9850, trivial baseline: 0.9950, lift: −0.0100 points.**
>
> A 3.2-million-parameter graph attention network is beaten by 11 summary
> statistics and a logistic regression. Reported first because it is the result.
> The baseline was measured at 0.9933 **before** the model was built, so there
> was under half a point of room — but that explains the gap's size, not its
> sign.

| shift | GNN-SIM | baseline | lift |
|---|---|---|---|
| coordination jitter | 0.9775 | 0.9950 | **−0.0175** |
| observation noise | 0.9575 | 0.7400 | **+0.2175** |
| site geometry | 0.7875 | 0.7350 | +0.0525 |
| all combined | 0.7000 | 0.6850 | +0.0150 |
| **mean drop** | **0.1294** | **0.2062** | advantage **0.0769** |

![GNN-SIM vs trivial baseline across distribution shifts](docs/img/phase7_gnnsim.png)

*Generated by `scripts/plot_gnnsim_results.py` from `docs/gnnsim_eval.json` —
not hand-drawn, and the excluding-noise decomposition is recomputed from the
same file rather than typed in. **Simulation-based results.** Blue is GNN-SIM,
orange the trivial baseline. The shaded column is observation noise — the one
shift that produces almost the entire mean advantage, which is why the
decomposition is printed on the chart rather than left to a caption. Two
conditions are marked "▼ GNN worse": in-distribution and coordination jitter.
The dashed line is chance (0.25); note how far both models fall toward it under
geometry and combined shift.*

**But that average is almost entirely one shift.** Excluding observation noise,
the advantage falls from 7.7 points to **2.7**. The benefit is *specifically*
noise robustness, not general robustness — and GNN-SIM is **worse than the
baseline on two of five conditions** (in-distribution and under jitter, where
the baseline's drop is exactly 0.000 because its features are insensitive to
positional sloppiness).

**This replicates Phase 6.** BICE's advantage over its own trivial baseline was
also largest on observation noise (+0.219 there, +0.218 here), with the same
mechanism: a model reading a sequence can average evidence across timesteps,
while a summary statistic collapsed the sequence before noise could cancel. Two
independently built modules showing the same effect at the same magnitude is the
closest thing to a replicated finding here — and it is the *only* consistent
benefit either learned model has shown.

Coordination classes are **authored archetypes** — a second layer of invention
on top of Phase 5's per-drone ones — and `independent` (N unrelated flights) is
included deliberately as the null hypothesis. Every shift is a shift of our own
generator's parameters, so none of this is evidence about real swarms.

### Phase 8 — Alert engine (UNCALIBRATED thresholds)

Maps a fused threat score onto five operator alert levels, with hysteresis so
the level does not flap. Full detail in
[`docs/phase8_alert.md`](docs/phase8_alert.md).

> ### ⚠️ THE THRESHOLDS ARE NOT CALIBRATED, AND CANNOT BE YET
>
> Choosing an alert threshold means picking a point on an ROC curve — trading a
> false-alarm rate against a miss rate at a known cost. That needs a fused
> accuracy, and **Phase 4 established there isn't one and cannot be one**. The
> five bands come from the design document and are carried through faithfully;
> **nothing has ever fitted them to an outcome.** Every alert carries a
> `calibration_status` field saying so, and that is test-enforced.
>
> What this module *does* deliver: the mapping is correct, the level does not
> flap, every alert explains itself, and all of it is tested. Those are real
> properties that do not depend on the thresholds being right.

| level | threat score |
|---|---|
| `BASELINE` | < 0.25 |
| `ELEVATED` | 0.25 – 0.45 |
| `HIGH` | 0.45 – 0.65 |
| `CRITICAL` | 0.65 – 0.85 |
| `SWARM_CRITICAL` | ≥ 0.85, **only with a coordination signal** |

**`SWARM_CRITICAL` requires evidence of a swarm.** The design document names the
top band that way, which presupposes a swarm determination — so it resolves to
`CRITICAL` unless a coordination signal is supplied and positive. Any such
signal comes from GNN-SIM, which is simulation-only, and the alert records that
provenance rather than hiding it.

**Hysteresis is the substantive contribution.** A bare threshold on a noisy
score oscillates, and an operator who sees HIGH/ELEVATED/HIGH/ELEVATED learns to
ignore the system — worse than no alert at all. Escalation needs 2 consecutive
observations above the level; de-escalation needs 5 and steps down one level at
a time. The asymmetry is deliberate: a premature all-clear is the more expensive
error.

**A silent-failure bug this caught.** The first implementation reset the
escalation counter whenever the raw band changed. On a score oscillating between
0.44 and 0.46 the level then **never escalated at all** — a consistently raised
score produced no alert whatsoever. The fix counts observations above the
current level and escalates to the *lowest* band seen in the run; both that and
the choice of floor over peak are pinned by regression tests.

**Measured CPU latency: 0.0154 ms mean** (5,000 reps) — the marginal cost of
alerting on an already-fused score, roughly 6,000× cheaper than the visual
detector.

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
- **Visual module (`src/visual/`, Phase 3)** — real public dataset (DUT
  Anti-UAV), not simulation:
  - `convert.py` — Pascal VOC → YOLO conversion. Boxes are clamped to the
    image (a >1.0 normalized coordinate is accepted silently downstream) and
    the XML's own width/height is trusted over the decoded JPEG's. All file
    writes are atomic, and `copy_verified` compares destination **size**
    rather than mere existence, so a file truncated by an interrupted run is
    repaired on rerun instead of being skipped forever.
  - `metrics.py` — numpy-only IoU, greedy one-to-one matching and COCO
    101-point interpolated AP/mAP. Hand-rolled so the model and the trivial
    baseline are scored by identical code.
  - `detector.py` — `VisualDetector` emitting `ModalityOutput`. Collapses a
    detection *set* to the same `drone`/`no_drone` vocabulary RF and acoustic
    emit, while preserving boxes in `metadata["detections"]`.
- **Visual scripts**: `fetch_dut_antiuav.py`, `prepare_dut.py`,
  `train_visual.py`, `eval_visual.py`, `benchmark_visual_latency.py`. Full
  instructions in [`docs/phase3_visual.md`](docs/phase3_visual.md).
- **Tests**: 260 unit tests across the Phase 0/1/2/3 files, including
  `test_rf_labels.py`, `test_rf_preprocess.py`, `test_rf_dataset.py`,
  `test_rf_model.py`, `test_rf_metrics.py`, `test_rf_detector.py`,
  `test_visual_convert.py`, `test_visual_metrics.py`,
  `test_visual_detector.py`, `test_visual_train_guards.py`. All passing
  (see below).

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

Current result: **203 passed**, 0 failed (last verified 2026-08-28).

## Honest numbers

### RF accuracy — measured on real DroneRF (task: `drone_type`)

Produced by `scripts/eval_rf.py` from `weights/rf_cnn.pt` on its stored
held-out split; full output in
[`docs/rf_eval_drone_type_test.json`](docs/rf_eval_drone_type_test.json).
Test set: **45 segments / 1,440 windows**, split by segment (never by window),
so no windows from a training recording appear in test.

Current model (run 3: `n_fft=1024`, 48 windows/segment, lr 3e-4 cosine,
`sqrt` class weighting, epoch 13). Test = 45 segments / 2,160 windows:

| metric | value |
|---|---|
| accuracy | **0.6523** |
| balanced accuracy | **0.6813** |
| macro F1 | **0.6797** |
| weighted F1 | 0.6310 |

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| no_drone | 0.966 | 0.964 | **0.965** | 384 |
| bebop | 0.552 | 0.833 | 0.664 | 816 |
| ar | 0.624 | 0.314 | 0.418 | 768 |
| phantom | 0.742 | 0.615 | 0.672 | 192 |

Confusion matrix (rows = true, cols = predicted):

```
              no_drone  bebop    ar  phantom
no_drone           370      5     4        5
bebop                1    680   119       16
ar                  11    496   241       20
phantom              1     51    22      118
```

### RF binary presence detection — measured, and the module's real result

Detection and identification are different jobs with different error costs,
so they are reported separately. Collapsing to drone-vs-background (any drone
class counts as a correct detection):

| metric | value |
|---|---|
| **F1** | **0.9924** |
| accuracy | 0.9875 |
| recall (drones detected) | 0.9927 — 13 missed of 1,776 |
| specificity (background rejected) | 0.9635 — 14 false alarms of 384 |
| balanced accuracy | 0.9781 |

Stable across all configurations tried (run 2: F1 0.9920). This is *not* the
same quantity as the `no_drone` per-class F1 of 0.965 above. Produced by the
same `scripts/eval_rf.py` run, recorded under `binary_presence` in the JSON.

### RF per-segment majority voting

An operator classifies a *recording*, not a 0.8 ms window, so `eval_rf.py`
also votes each segment's 48 windows into a single prediction (recorded under
`segment_vote`). This adds no training and is not a second model — it is the
same predictions, grouped:

| metric | per-window | per-segment | delta |
|---|---|---|---|
| accuracy | 0.6523 | **0.6667** | +0.014 |
| balanced accuracy | 0.6813 | **0.7656** | +0.084 |
| macro F1 | 0.6797 | **0.7029** | +0.023 |

**Read the per-segment numbers carefully — the aggregate hides the real
finding.** Voting makes three of four classes perfect and the fourth almost
totally wrong:

| class | segments correct |
|---|---|
| no_drone | 8 / 8 |
| bebop | 17 / 17 |
| phantom | 4 / 4 |
| **ar** | **1 / 16** |

15 of 16 AR segments vote Bebop. Per-window, AR was 31% correct; majority
voting removes that scatter and exposes what it was masking — a *systematic*
bias, not noise. Voting therefore did not "improve" the model so much as
diagnose it. On 45 segments one segment is worth 2.2 points, so these figures
are coarse; 2 segments were decided by a tie.

### Figures

All three are generated from the logged eval JSON and the training history
stored in the checkpoint — not hand-drawn, and not hand-entered.
`python scripts/plot_rf_results.py` regenerates them.

![RF training curve](docs/img/rf_training_curve.png)

*Run 3 training loss and validation macro F1 across all 15 epochs, plotted
from the `history` logged in `weights/rf_cnn_run3.pt`; the dashed line marks
the epoch the checkpoint actually kept.*

![RF confusion matrix](docs/img/rf_confusion_matrix.png)

*4-class test confusion for run 3 (2,160 windows), from
`docs/rf_eval_drone_type_test_run3.json`; cells show raw counts, colour shows
the share of each true class, so the AR row's 65% leak into Bebop is visible
despite the class imbalance.*

![RF run comparison](docs/img/rf_run_comparison.png)

*Accuracy, balanced accuracy and macro F1 across all three runs, from the
three checked-in eval JSON files.*

**What this actually says.** Drone *presence* is solved to F1 0.992. Drone
*type* is not: 496 of 768 AR windows are called Bebop, holding AR's recall at
0.314.

Three runs were needed to establish that, and the sequence is the useful part:

| run | change | accuracy | Bebop/AR error rate |
|---|---|---|---|
| 1 | lr 1e-3, inverse weighting | 0.6062 | 45.3% |
| 2 | lr 3e-4 cosine, `sqrt` weighting | 0.6125 | 43.8% |
| 3 | + `n_fft` 1024, 48 windows/segment | **0.6523** | **38.8%** |

Run 1 never converged (val macro F1 collapsed below 0.10 three times while
train loss fell monotonically). Run 2 fixed the training dynamics completely
— and accuracy moved +0.006, because the errors were *redistributed*, not
reduced. Run 3 raised frequency resolution 4x (156.25 → 39.06 kHz per bin)
and tripled segment coverage, and bought +4.0 points of accuracy and an 11%
relative cut in the Bebop/AR error rate — real, but not separation: the
confusion flipped direction rather than dissolving.

All three runs' eval JSON is checked in
(`docs/rf_eval_drone_type_test_run{1,2,3}.json`); the analysis and the
remaining untried levers are in [`docs/phase1_rf.md`](docs/phase1_rf.md).

**Caveats that matter more than the headline number.** The effective
validation sample is **34 segments, not 1,088 windows** — the 32 windows cut
from one 0.25 s recording are near-duplicates that flip class together, so
val metrics move in whole-segment jumps and model selection is noisy. Run 2
converges (last four epochs: .63 .66 .67 .66) so the selected epoch is no
longer luck, but the metric still carries segment-level variance. Phantom's
numbers rest on 4 test segments and are indicative only.

### The ceiling, and why Phase 1 stops here

The remaining limit is not the optimizer, and only partly the frequency
resolution. Bebop and AR share the 2.4 GHz band and similar hopping
behaviour; 4x finer bins narrowed the gap without closing it. Train accuracy
reaches only 0.61, so the 93.7k-parameter model — sized for CPU latency
before any accuracy number existed — now underfits its own training set, and
capacity is the most likely next win. Per-segment voting has now been implemented and
measured, and it did not rescue AR — it showed the AR failure is systematic
rather than noisy, which points at the same capacity/representation limit
rather than at aggregation.

Untried, in order of expected value, none of it run and none of it claimed:

1. **Model capacity** — 93.7k parameters, sized for CPU latency before any
   accuracy number existed; train accuracy reaches only 0.61.
2. **Isolate the run-3 levers** — `n_fft=1024` at 32 windows, or `n_fft=256`
   at 48 windows, would say which half of run 3's gain mattered.
3. **Higher frequency resolution still** — `n_fft` 2048/4096 (19.5/9.8 kHz
   per bin), at 2–4× the compute.

Full analysis in [`docs/phase1_rf.md`](docs/phase1_rf.md).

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

## Honest numbers — acoustic (Phase 2)

Task: binary presence (`no_drone` / `drone`) on a **subset** of DADS
(MIT licence, 16 kHz mono). Test = 8 row groups / 800 windows, split by row
group. Produced by `scripts/eval_acoustic.py`; full output in
[`docs/acoustic_eval_test.json`](docs/acoustic_eval_test.json).

| metric | CNN | 4-feature baseline |
|---|---|---|
| accuracy | **0.9812** | 0.9325 |
| balanced accuracy | **0.9812** | 0.9325 |
| macro F1 | **0.9812** | 0.9325 |

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| no_drone | 0.992 | 0.970 | 0.981 | 400 |
| drone | 0.971 | 0.993 | 0.981 | 400 |

**The baseline column is the important one.** A logistic regression on four
hand-crafted spectral features — zero-crossing rate, spectral centroid,
spectral flatness, high-frequency ratio — reaches 0.9325 on the same split.
A *single* feature with one threshold reaches 0.860. None of those describe
anything drone-specific.

The reason is structural: DADS draws its no-drone audio from environmental
corpora (ESC-50, Speech Commands) and its drone audio from drone recordings,
so the classes differ in microphone, gain, codec and noise floor as well as
in drone presence. A model can score highly by recognising **recording
provenance**. This is not train/test leakage — no split strategy fixes it —
it is how the corpus was assembled. The CNN's contribution over a trivial
recording-characteristics baseline is **~4.9 points**, not the ~48 its raw
accuracy suggests.

**Do not read this as equivalent to the RF binary result (F1 0.992).**
DroneRF captured background and drone activity on the *same receivers in the
same setup*, so it is not confounded this way. The two numbers look alike and
are not the same kind of evidence.

Clip duration was a second confound and *was* removable: no-drone clips
average 7.25 s against drone clips' 0.60 s, so the pipeline takes **exactly
one 0.496 s window per clip**, short enough that neither class needs padding.
Both rules are enforced by tests. Details and the untried next steps are in
[`docs/phase2_acoustic.md`](docs/phase2_acoustic.md).

### Acoustic CPU latency — measured, on a busy box

End-to-end (log-mel preprocessing + CNN forward), 200 reps, 0.496 s input:

| torch threads | mean | median | p95 |
|---|---|---|---|
| 1 | 4.96 ms | 4.53 ms | 8.49 ms |
| 2 | **3.87 ms** | 3.65 ms | 7.46 ms |
| 4 | 5.49 ms | 2.65 ms | 16.02 ms |

~128x faster than real time, and ~14x faster than the RF path, because the
input is `(1, 64, 28)` against RF's `(2, 513, 64)`. Measured at load average
3.64 on the 4-core dev box — an upper bound, with conditions recorded in
[`docs/acoustic_latency.json`](docs/acoustic_latency.json). Re-measure on an
idle i7 before quoting.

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
