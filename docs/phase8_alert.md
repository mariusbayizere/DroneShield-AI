# Phase 8 — Alert Engine (Layer 8)

# ⚠️ THE THRESHOLDS ARE UNCALIBRATED, AND CANNOT BE CALIBRATED YET

---

# 1. What this module can and cannot claim

**Cannot claim: that the thresholds are right.**

Choosing an alert threshold normally means picking a point on an ROC curve —
trading a false-alarm rate against a miss rate at a known cost. That requires
knowing how often the fused score is right. Phase 4 established there is **no
fused accuracy and cannot be one**: the three detection layers were trained on
three unsynchronized datasets, so no synchronized ground truth exists to score
a fused decision against. See `docs/phase4_fusion.md`.

The five bands come from the design document (`alert.thresholds` in
`configs/default.yaml`) and are carried through faithfully. **Nothing has ever
fitted them to an outcome.** Every alert this module emits carries a
`calibration_status` field saying so, and it is test-enforced.

**Can claim, and does:** the mapping is correct, the level does not flap, every
alert explains itself, and all of that is tested. Those are real properties and
none of them depend on the thresholds being calibrated. A well-behaved alert
engine on an uncalibrated score is worth building; a badly-behaved one would be
worth nothing even if the thresholds were perfect.

# 2. The bands

| level | threat score |
|---|---|
| `BASELINE` | < 0.25 |
| `ELEVATED` | 0.25 – 0.45 |
| `HIGH` | 0.45 – 0.65 |
| `CRITICAL` | 0.65 – 0.85 |
| `SWARM_CRITICAL` | ≥ 0.85, **and only with a coordination signal** |

Boundaries belong to the higher band, and `validate_thresholds` **rejects a
non-increasing set**: an alert level that can never fire is worse than a wrong
one, because nothing surfaces it.

## SWARM_CRITICAL requires evidence of a swarm

The design document names the top band `SWARM_CRITICAL`, which presupposes a
swarm determination. Labelling one drone's high score "SWARM_CRITICAL" would be
a claim the evidence does not support, so **the top band resolves to `CRITICAL`
unless a coordination signal is supplied and positive.**

Any such signal currently comes from GNN-SIM, which is simulation-only (project
rule 2) — so an escalation to `SWARM_CRITICAL` inherits that status, and the
alert records `coordination_source: "GNN-SIM (SIMULATION DATA - not field
validated)"`. Both behaviours are test-enforced.

# 3. Hysteresis is the substantive contribution

A bare threshold on a noisy score oscillates. A fused score hovering around
0.45 with a little jitter produces HIGH, ELEVATED, HIGH, ELEVATED… — an
operator learns to ignore the system within minutes, which is **worse than no
alert at all**.

Two mechanisms prevent it, deliberately **asymmetric**:

* **Escalation** needs `escalate_after` (default 2) consecutive observations
  above the current level. Small, so a real threat is not delayed.
* **De-escalation** needs `deescalate_after` (default 5) consecutive
  observations below, and steps down **one level at a time**. Larger, because
  declaring a premature all-clear is the more expensive error.

That asymmetry is a safety judgement, stated rather than buried in constants.

## A bug this design caught, and the fix

The first implementation reset the escalation counter whenever the *raw band*
changed. Testing on a score oscillating between 0.44 and 0.46 revealed the
consequence: the level **never escalated at all**, because the pending band
kept alternating between ELEVATED and HIGH. A consistently raised score
produced no alert whatsoever — a silent failure, and the worst kind for an
alerting system.

The fix counts consecutive observations **above the current level** and
escalates to the **lowest band seen during that run**. A score oscillating
between two raised bands is genuinely raised, and the floor is the conservative
reading of it. Both the escalation and the choice of floor over peak are pinned
by regression tests.

# 4. Every alert explains itself

Each `Alert` carries the fused score's per-term contributions, which modalities
were present and which were missing, the raw band before hysteresis, whether
hysteresis held the level, the threshold set that produced it, fusion's
simulation status, and the calibration notice. An alert that cannot be
reconstructed after the fact is not usable in an incident review.

# 5. Measured CPU latency (project rule 3)

`scripts/benchmark_alert_latency.py`, 5,000 reps → `docs/alert_latency.json`.

| | |
|---|---|
| mean | **0.0154 ms** |
| median | 0.0112 ms |
| p99 | 0.0546 ms |

This is the **marginal** cost of turning an already-fused score into an alert;
detection and fusion costs are measured separately (RF 54.4 ms, acoustic
3.87 ms, visual 91.75 ms at 2 threads). Alerting is roughly **6,000× cheaper
than the visual detector** and is nowhere near the budget.

Measured at load average 2.42 on the dev box rather than the i7/16 GB target, so
it is an upper bound — though at 15 microseconds the caveat is academic.

# 6. Constructed scenarios

`scripts/alert_scenarios.py` → `docs/alert_scenarios.json`. Seven hand-written
score sequences. **No sensor produced them.** They establish behaviour, not
threshold correctness:

| scenario | what it establishes |
|---|---|
| `quiet_site` | stays BASELINE, zero transitions |
| `single_noise_spike` | one spurious 0.92 raises **no alert** |
| `sustained_approach` | escalates through bands as evidence accumulates |
| `boundary_jitter` | settles at ELEVATED and **does not flap** (1 transition over 12 observations) |
| `threat_departs` | steps down one level at a time, slowly |
| `coordinated_swarm` | reaches SWARM_CRITICAL, recording its simulation-only source |
| `very_high_no_swarm_signal` | identical scores top out at CRITICAL |

# 7. Status and what would change it

**Phase 8 delivers a correct, stable, explainable, benchmarked alert engine on
an uncalibrated threat score.** It does not deliver validated alert thresholds,
and cannot until a fused accuracy exists.

What calibration would require, in order:

1. The synchronized multi-modal capture Phase 4 named — RF, microphone and
   camera on one clock with adjudicated per-event truth, **including true
   negatives** (birds, aircraft, wind, RF interference, empty sky).
2. A fused ROC curve from that data.
3. An explicit cost ratio between a false alarm and a miss, which is an
   operational decision rather than a technical one — nobody can pick the
   operating point without it.

Only then do the numbers 0.25 / 0.45 / 0.65 / 0.85 become defensible rather
than merely proposed. The hysteresis parameters would want revisiting on the
same data, since the right escalation delay depends on the score's real noise
characteristics.

Tests: 33, covering band mapping and boundaries, threshold validation
including the unreachable-level case, single-spike rejection, the
oscillation-escalation regression, no-flapping, asymmetric and stepwise
de-escalation, the SWARM_CRITICAL evidence requirement in both directions, and
the payload's provenance fields.
