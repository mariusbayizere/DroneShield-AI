# Phase 4 — Sensor Fusion Engine (Layer 4)

Implements the design document's Eq. 2:

    T = alpha*R + beta*A + gamma*V + delta*C_context

---

# ⚠️ READ FIRST: THERE IS NO FUSED ACCURACY NUMBER, AND THERE CANNOT BE ONE YET

**Phase 4 delivers a working, tested fusion PIPELINE. It does NOT deliver a
validated fused ACCURACY. That distinction is not a technicality and must
never be blurred in any README, report, slide, or model card.**

## Why

The three detection layers were each trained and evaluated on a *different,
independently collected* dataset:

| layer | dataset | what it recorded |
|---|---|---|
| RF | DroneRF | RF spectrum, 3 drone models, one lab setup |
| acoustic | DADS (subset) | audio clips, drone vs. environmental corpora |
| visual | DUT Anti-UAV | ground-level drone imagery, 35+ models |

**No recording exists in which all three sensors observed the same drone at
the same moment.** The datasets share no drones, no sites, no clocks, and no
events. There is therefore no synchronized multi-modal ground truth against
which a fused decision could be scored.

This is not a gap that better code closes. Fusing three modalities requires
knowing, for a single real event, what all three sensors saw and what the
truth was. That data does not exist in this project.

## What this means concretely

* **We cannot report fused accuracy, precision, recall, ROC, or a tuned
  operating threshold.** Any such number would be measuring a scenario we
  invented, not the world.
* **Every fusion scenario in this repo is CONSTRUCTED.** The test harness
  (`scripts/fusion_scenarios.py`, `tests/test_fusion_*.py`) builds
  `ModalityOutput` objects by hand with chosen confidences. They exercise the
  arithmetic and the buffering. They are not observations.
* **The fusion weights (alpha/beta/gamma/delta) are the design document's
  proposed values, not fitted ones.** Nothing in this repo has ever optimized
  them against an outcome, because there is no outcome to optimize against.

## What a real fused accuracy claim WOULD require

1. A **synchronized multi-modal capture**: RF receiver, microphone (or array)
   and camera recording the same airspace on a common clock, with per-event
   ground truth (drone present/absent, type, position).
2. Enough events to cover the conditions that matter: distance, weather,
   day/night, multiple drone models, and **true negatives** — birds, aircraft,
   wind, RF interference, empty sky.
3. Held-out evaluation on that corpus, with the same discipline applied to the
   individual layers: a trivial baseline scored by identical code, and honest
   reporting of what the fusion adds *over the single best modality*. That
   last comparison is the one that matters, and it is currently unanswerable.

Until (1)-(3) exist, the honest claim is: **"the fusion logic computes Eq. 2
correctly and combines asynchronous modality outputs without blocking."**

## Labelling requirement

Same discipline as BICE and GNN-SIM. Every artifact this phase produces that
involves a fused score must carry:

> **SIMULATION DATA — not field validated.**

The individual layer numbers (RF F1 0.9924 binary presence, acoustic 0.9812
with its 0.9325 baseline caveat, visual AP50 0.8782) remain real and measured.
Fusion does not inherit their validity.

---

# 1. Interface audit (step 1) — one real defect found and fixed

Before building on the `ModalityOutput` contract, all three detectors were
instantiated from their **real trained checkpoints** and their emissions
inspected.

## Structural conformance: PASS

All three emit exactly the six schema fields, with `confidence` in [0, 1] and
a measured `latency_ms`.

## Semantic defect: `confidence` is NOT a presence probability

This is the important finding. A live run of all three detectors on noise
produced:

| layer | class_label | confidence |
|---|---|---|
| rf | `no_drone` | 0.605 |
| acoustic | `no_drone` | 0.9825 |
| visual | `no_drone` | 0.75 |

**All three said "no drone".** Feeding `.confidence` straight into
`T = alpha*R + beta*A + gamma*V` would have produced

    0.35(0.605) + 0.25(0.9825) + 0.30(0.75) = 0.68

a high threat score from three detectors that unanimously reported *nothing
there*. `confidence` is confidence **in the emitted label**, so for a negative
prediction it is evidence of ABSENCE. Using it as evidence of presence
inverts the meaning.

A second, quieter version of the same defect: RF's deployed checkpoint is the
`drone_type` model with classes `[no_drone, bebop, ar, phantom]`. When it
predicts `bebop` at 0.50, P(drone present) is `1 - P(no_drone)`, which is a
different number. Acoustic and visual use `[no_drone, drone]`, so the three
layers do not even share a label vocabulary.

## Fix: a canonical `presence_probability`

Each detector now emits `metadata["presence_probability"]` — a single number
meaning **P(a drone is present), independent of which label was argmax**:

| layer | derivation |
|---|---|
| rf | `1 - P(no_drone)`, summing all drone classes; works for `binary`, `drone_type` and `flight_mode` alike |
| acoustic | `P(drone)` |
| visual | highest detection score at the operating threshold, else 0.0 |

`src/fusion/adapters.py:presence_probability()` reads this field and **raises
rather than guessing** if a modality does not provide it. Silently falling
back to `.confidence` is exactly the bug above, so it is not permitted.

**Caveat on all three: these are model scores, not calibrated
probabilities.** A softmax output of 0.9 does not mean 90% of such cases
contain a drone. Calibration needs held-out data per modality and has not
been done. Treat the numbers as comparable-ish scores, and note that fusing
uncalibrated scores with fixed weights is itself an assumption the design
document makes without justification.

## Visual's cold-start latency

The first `VisualDetector.detect()` call took **2,042 ms** against a warm
steady state of ~92 ms — model load plus first-inference graph setup. Fusion
must not treat a cold first frame as representative. The orchestrator warms
each detector before timing anything.

---

# 2. Fixed-weight fusion engine (step 2)

`src/fusion/engine.py`. Weights are the design document's proposed values,
read from `configs/default.yaml`:

    alpha (rf) 0.35   beta (acoustic) 0.25   gamma (visual) 0.30   delta (context) 0.10

**Nothing has ever fitted these.** There is no synchronized outcome to fit
against. They are a proposal, carried through faithfully.

Every result is a `FusedThreat` carrying per-term value, configured weight,
effective weight and contribution, so any score can be explained line by line
and `validation_status` travels with it.

## Missing terms are renormalized -- and that is a real design decision

Weights of the terms actually present are renormalized to sum to 1:

    T = sum(w_i * x_i) / sum(w_i)   over present terms

**The assumption: a missing modality is uninformative, not negative.** A
camera that has not reported is not evidence of an empty sky. Scoring it 0
would be an assertion nobody made.

### The cost of that choice, stated plainly

Renormalization makes T **independent of how much evidence there is**. From
the scenario harness:

| scenario | T |
|---|---|
| acoustic alone at 0.95 | **0.9500** |
| rf 0.85 + acoustic 0.90 + visual 0.88 | 0.8739 |

**One sensor at 0.95 outscores three agreeing sensors at ~0.88.** That is
arguably wrong -- corroboration ought to count for something -- but the
alternative (not renormalizing) is worse in the other direction: a single
sensor could then never exceed its own weight, so acoustic alone would cap at
0.25 no matter how certain it was.

Neither behaviour is validated, because validating it needs the synchronized
dataset we do not have. The renormalizing form is implemented because its
failure mode is more legible, and this trade-off is recorded here rather than
buried. **A confidence-vs-corroboration weighting is exactly the kind of thing
real field data would settle.**

# 3. Async orchestration (step 3)

`src/fusion/buffer.py`. Measured latencies on this project's hardware:
acoustic 3.87 ms, rf 54.4 ms, visual 91.75 ms -- visual is ~24x acoustic.
Blocking on the camera would put system response time at the mercy of its
slowest element.

`SlidingWindowFusion` holds recent outputs and fuses whatever falls inside a
500 ms window (the design document's figure, `fusion.window_ms`).

* `fuse_now()` -- never blocks; fuses whoever has reported. Returns **None**
  for an empty window, because no evidence is not a threat score of 0.0.
* `fuse_when_ready(required=...)` -- for a caller that genuinely needs a
  specific sensor.

**Window membership is keyed on `ModalityOutput.timestamp` -- the observation
capture time, not arrival time.** Two sensors observing the same instant
belong in the same window even though their results land tens of ms apart.
Buffering on arrival would scatter one physical event across windows purely
because the camera is slow. Eviction filters rather than pops from the front,
because a slow modality can append an older observation after a fast one.

**Caveat:** a caller that does not pass a real capture time gets `time.time()`
at the end of inference -- 92 ms late for visual. Real deployments should pass
true capture timestamps; all three detectors accept them.

# 4. C_context: what is real, what is aspirational (step 4)

`src/fusion/context.py`. Not stubbed silently -- every provider reports
`implemented: True/False` and its description travels with each fused result.

## Implemented

* **`NullContext` (default)** -- reports that no contextual signal exists.
  Returns `None`, not `0.0`: returning zero would assert "context says no
  threat", which is a claim. `None` says "no information" and the engine
  renormalizes instead.
* **`TimeOfDayContext`** -- derived from the observation timestamp, which we
  genuinely have. **A weak, uncalibrated prior**, not a measurement: it encodes
  a guess that night flights are more suspicious. Configurable, and marked
  UNCALIBRATED in its own description.

## NOT implemented -- needs data sources this project does not have

Listed in code as `ASPIRATIONAL_PROVIDERS` so the gap is visible to a reader
of the source, not only of this document:

| provider | what it needs |
|---|---|
| `adsb_crosscheck` (**what the paper assumed**) | a live ADS-B feed, sensor geolocation, and a bearing estimate from the detectors -- we have none of the three |
| `geofence_proximity` | sensor geolocation + airspace polygons |
| `authorized_flight_whitelist` | an operations schedule |
| `weather` | a weather feed |
| `site_incident_history` | a real deployment with a history |

## What a constant context term can and cannot do

If a provider returns a constant -- as `NullContext` does, and as
`TimeOfDayContext` does within any given period -- then `delta * C_context`
adds the same offset to every score in that period. It shifts the absolute
number and **cannot change the ranking of one observation against another**.
Measured in the harness: three inputs at 0.60 give T = 0.6000 with no context
and T = 0.6100 with the time-of-day provider. **Do not read a nonzero context
contribution as the system "using context".** This is test-enforced.

# 5. Constructed scenario harness (step 5)

`scripts/fusion_scenarios.py` -> `docs/fusion_scenarios.json`. Nine scenarios
plus a context comparison, every input hand-written. **No sensor produced
these numbers.**

The load-bearing one is `all_three_agree_no_drone`: three confident negative
verdicts fuse to **T = 0.0133**. The naive implementation -- using
`.confidence` -- gives **0.68** on the same inputs. That gap is the entire
reason `src/common/presence.py` exists, and it is pinned by a regression test.

Others cover: unanimous detection, visual-not-yet-arrived, single-modality,
modality disagreement, uniformly weak evidence, stale-observation eviction,
and duplicate frames from a fast sensor.

# 6. Tests (step 6)

**71 fusion tests**, targeting the math and the buffering rather than
end-to-end smoke:

* `tests/test_fusion_engine.py` (25) -- Eq. 2 hand-computed with all four
  terms, renormalization exactness, effective weights summing to 1,
  contributions summing to T, monotonicity, relative weight influence,
  duplicate resolution, rejection of unknown modalities / empty input /
  negative weights, and the unanimous-negative regression.
* `tests/test_fusion_buffer.py` (20) -- window membership and boundaries,
  eviction including out-of-order arrival, non-blocking fusion, `None` on an
  empty window, `fuse_when_ready`, and clock-driven expiry. Time is injected,
  never slept on.
* `tests/test_fusion_contract.py` (26) -- presence derivation across binary
  and multiclass vocabularies, the adapter's refusal to fall back to
  `confidence`, the real `VisualDetector` publishing the field, context
  provider behaviour, and the Beta update arithmetic.

# 7. Bayesian-adaptive weighting (step 7)

`src/fusion/adaptive.py`. **The mechanism is implemented. The weights are not
calibrated, and nothing in the pipeline uses it.**

Beta-Bernoulli conjugacy per modality: each adjudicated correct call
increments alpha, each incorrect one beta, and posterior mean
`alpha/(alpha+beta)` scales that modality's base weight.

The prior is **Beta(1,1) -- uniform, i.e. "we know nothing"**. Its mean is
0.5, which is a statement of ignorance, not a measurement that a sensor is a
coin flip. With no observations every reliability is 0.5, scaling is uniform,
and `weights()` returns the base weights **unchanged** -- so switching
adaptation on cannot silently change results before real outcomes exist. That
is deliberate and test-enforced.

**Calibrating it requires real field incident data**: recorded events,
per-modality decisions, and adjudicated truth. Feeding it the fusion engine's
own guesses would be circular and would manufacture confidence from nothing;
the docstring says so. Every state dump carries `calibrated: False` and the
observation count.

# 8. Status

**Phase 4 delivers a working, tested fusion PIPELINE. It does NOT deliver a
validated fused ACCURACY, and cannot until a synchronized multi-modal dataset
exists.**

| | status |
|---|---|
| Eq. 2 fixed-weight fusion | implemented, 25 tests |
| async 500 ms sliding window | implemented, 20 tests |
| presence-probability contract | implemented across all 3 real detectors, 26 tests |
| C_context | `NullContext` + `TimeOfDayContext` real; ADS-B and 4 others aspirational and listed |
| Eq. 3 adaptive weighting | mechanism implemented, **uncalibrated**, unused by the pipeline |
| **fused accuracy** | **does not exist -- no synchronized data** |
| fusion weights | design-doc proposals, **never fitted** |

## What would change this

Only a synchronized multi-modal capture (RF + microphone + camera on one
clock, with adjudicated per-event truth, including true negatives: birds,
aircraft, wind, RF interference, empty sky). With it, the open questions are:
whether fusion beats the single best modality, whether renormalization or
corroboration-weighting is right, and what the weights actually should be.

---

# 9. Monte Carlo fusion estimate under stated assumptions

**This section ADDS to the "unanswerable" framing above. It does not soften
it.** Section 8's conclusion stands unchanged: there is no measured fused
accuracy, and there cannot be one without synchronized field data.

What this adds is a *conditional* answer -- what follows from the real
per-modality score distributions under explicitly stated correlation
assumptions.

## Label

> **SIMULATION — grounded in real per-modality confidence distributions, but
> the events themselves are synthetically paired, not real synchronized
> recordings.**

Precisely:

| ingredient | status |
|---|---|
| per-modality presence distributions | **REAL** — each detector's own held-out test set |
| pairing of three modalities into one "event" | **SYNTHETIC** — three unrelated corpora |
| error-correlation structure between modalities | **ASSUMED** — swept, never measured |
| visual no-drone distribution | **ASSUMED ENTIRELY** — DUT test has 0 drone-free images |

## The real marginals (`scripts/extract_presence_distributions.py`)

Extracted by re-running each trained checkpoint over its own held-out split
(RF and acoustic read the split ids stored in their checkpoints), recording
`1 - P(no_drone)` per sample. Output: `docs/presence_distributions.json`.

| modality | drone-present (n, mean) | no-drone (n, mean) |
|---|---|---|
| rf | 1,776 · 0.9324 | 384 · 0.3487 |
| acoustic | 400 · 0.9866 | 400 · 0.0542 |
| visual | 2,200 · 0.6478 | **0 · none exist** |

## Method

A Gaussian copula imposes a chosen equicorrelation `rho` on three latent
variables; each is mapped through the **empirical inverse CDF of that
modality's real distribution for the event's true class**. Marginals therefore
stay exactly as measured, and only the dependence is assumed. The real
`FusionEngine` then scores each event, and fused performance is compared
against each single modality at its own best-F1 operating point.

19 tests (`tests/test_fusion_monte_carlo.py`) verify the sampler reproduces
the requested marginals and correlation and that the metric code is correct.

## Result (8,000 events per row, prevalence 0.5, moderate visual-negative assumption)

| rho | best single | single F1 | fused F1 | F1 gain | AUC gain |
|---|---|---|---|---|---|
| 0.00 | acoustic | 0.9940 | 0.9986 | **+0.0047** | +0.0009 |
| 0.30 | acoustic | 0.9952 | 0.9943 | −0.0009 | +0.0001 |
| 0.60 | acoustic | 0.9950 | 0.9859 | **−0.0091** | −0.0011 |
| 0.90 | acoustic | 0.9950 | 0.9796 | **−0.0154** | −0.0034 |

Stated the way it must be quoted:

> *If sensor errors are independent, fusion improves F1 over the best single
> sensor by 0.005 points. If errors are correlated at rho=0.6, the
> "improvement" is −0.009 — fusion makes it worse. At rho=0.9, −0.015.*

Sensitivity to the assumed visual negatives (6,000 events):

| visual-negative assumption | gain at rho=0 | gain at rho=0.6 |
|---|---|---|
| optimistic | +0.0035 | −0.0045 |
| moderate | +0.0047 | −0.0091 |
| pessimistic | +0.0004 | −0.0196 |

The sign pattern is stable across all three: **small positive under
independence, negative under correlation.**

## Why the gain is so small — and why that is mostly an ARTIFACT

Per-modality detail at rho=0:

| modality | F1 | AUC |
|---|---|---|
| rf | 0.9822 | 0.9983 |
| **acoustic** | **0.9940** | **0.9991** |
| visual | 0.8944 | 0.8753 |

**There is almost no headroom.** Acoustic alone scores F1 0.994 / AUC 0.999 on
its own corpus, so fusion has ~0.006 of F1 to win and everything to lose by
dilution. That is the dominant driver of the table above.

**And that acoustic baseline is the confounded one.** Phase 2 established that
DADS draws no-drone audio from environmental corpora and drone audio from
drone recordings, so the classes differ in microphone, gain, codec and noise
floor as well as in drone presence — a 4-feature logistic regression scores
0.9325 on the same split. The near-perfect acoustic marginal fed into this
simulation therefore reflects **recording provenance as much as drone
detection.**

So this simulation is **biased against fusion**, by an unknown amount: it
compares fusion against an unrealistically strong acoustic sensor. With a
realistically-performing acoustic layer there would be far more headroom and
fusion would plausibly look better. **How much better is not estimable**,
because the unconfounded acoustic performance is itself unknown.

A second artifact: the three marginals come from corpora of very different
difficulty (acoustic near-separable, visual much harder). Pairing them treats
one "event" as simultaneously easy for one sensor and hard for another, which
is not a coherent physical scenario. The rho=0 fused AUC of **1.0000** is a
symptom — perfect separation is what you get from combining independent
signals on independently sampled events, not a property any real system has.

## Figure

![Monte Carlo fusion estimate](img/fusion_monte_carlo.png)

Generated by `scripts/plot_fusion_monte_carlo.py` from
`docs/fusion_monte_carlo.json` -- the logged simulation output. Nothing is
hand-drawn or hand-entered; re-run the simulation and re-run the plot script
and the figure follows the data. Same pattern as the Phase 1 figures.

Note the top panel's narrow y-range (0.980-0.999): that compression *is* the
headroom finding, not a presentation trick, and the figure says so on its face.

## What this method CAN tell us

* Whether fusion is **plausible** to help, conditional on an assumed
  correlation structure — a genuine step up from "nothing can be said".
* **The direction and rough magnitude of the correlation sensitivity**: the
  benefit is monotonically decreasing in rho and turns negative somewhere
  between rho=0.0 and rho=0.3 under these marginals. That is a real,
  actionable warning about fixed-weight fusion.
* That the **current weighting can actively hurt** when a strong sensor is
  diluted by weaker correlated ones — an argument for the adaptive weighting
  of Eq. 3 that is currently uncalibrated.

## What this method CANNOT tell us

* **Which rho is real.** Fusion's benefit hinges on it, and it is unmeasurable
  without synchronized field data. Real sensors share failure causes —
  distance, occlusion, weather, birds, RF interference — that push errors
  together, so rho=0 is almost certainly wrong, and it is the only setting
  where fusion wins here.
* **Whether fusion actually helps in the field.** Every number above inherits
  the synthetic pairing, the assumed correlation, the assumed visual
  negatives, and the confounded acoustic marginal.
* **A tuned operating threshold.** The thresholds above are fitted to
  simulated data and must not be deployed.

**Do not quote any single row of these tables as "the" fusion result.** The
honest one-line summary is: *under independence fusion adds ~0.005 F1; under
plausible correlation it subtracts more than that; and the comparison is
against an acoustic baseline known to be inflated by a corpus confound.*

## What would replace this with a real answer

The same synchronized multi-modal capture named in section 8 — which would
also, for the first time, let `rho` be **measured** instead of swept.

---

# 10. Why this stops here

The plausible next improvement is calibrating Eq. 3's Bayesian adaptive
weighting -- and the Monte Carlo above is a direct argument for it: fixed
weights actively *hurt* once sensor errors correlate, because a strong sensor
gets diluted by weaker ones at a fixed rate regardless of how they are
performing. Adaptive weights are the mechanism designed to fix exactly that.

**Calibrating them requires real field incident data that does not exist for
this project**: synchronized RF, acoustic and visual recordings of the same
events, on a common clock, with adjudicated ground truth. Without recorded
events and per-modality outcomes there is nothing to update the Beta posteriors
from, and feeding the mechanism the fusion engine's own guesses would be
circular -- it would manufacture confidence from nothing.

**That data limitation is why this phase stops here.** The mechanism is
written and tested against its own arithmetic; what is missing is the
observations to calibrate it with.

The codebase itself is in good shape to extend whenever such data becomes
available: 350 tests cover the fusion math, the async buffering, the
presence-probability contract across all three real detectors, and the Monte
Carlo sampler. `AdaptiveWeights.observe()` is the entry point, and with the
uniform prior it returns the fixed weights unchanged until real outcomes are
supplied -- so switching it on is a safe, incremental step rather than a
rewrite.
