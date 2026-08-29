# DroneShield-AI

Multi-modal counter-UAS detection: RF, acoustic and visual sensing, fused into
a single threat score, with behavioural intent and swarm-coordination analysis
and an operator alert engine.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![tests](https://img.shields.io/badge/tests-495%20passing-brightgreen.svg)](#reproducing-results)
[![phases](https://img.shields.io/badge/phases-8%2F8%20landed-blue.svg)](#results-at-a-glance)

**Bayizere Marius** — Software Engineer, AI/ML Engineer, AI Researcher

---

## Overview

This repository began as a research paper design document containing projected
performance figures for an eight-layer counter-UAS pipeline. It has been
rebuilt phase by phase into a working, tested implementation, using real public
datasets wherever they exist and clearly labelled simulation where they do not.

Every number below is produced by a checked-in evaluation script and written to
a committed JSON artifact; every figure is regenerated from those artifacts by a
checked-in plotting script. Nothing is hand-entered or transcribed.

Where a measured result contradicts the original design document's projection,
the measurement stands and the projection is marked unvalidated. Where a
capability cannot be measured with the data available, that is stated in place
of a number rather than estimated.

---

## Results at a glance

| Phase | Module | Real result | Data source | Status |
|---|---|---|---|---|
| 1 | [RF classification](docs/phase1_rf.md) | **Binary presence F1 0.9924** (acc 0.9875, recall 0.9927). 4-class drone-type 0.6523 | DroneRF — real, 227 segments, 45 GB, CRC-verified | Complete |
| 2 | [Acoustic](docs/phase2_acoustic.md) | 0.9812 accuracy — **against a 0.9325 four-feature baseline** | DADS subset — real, corpus-confounded | Complete, confounded |
| 3 | [Visual](docs/phase3_visual.md) | **AP50 0.8782**, mAP50-95 0.5480 (independent cross-check 0.8833) | DUT Anti-UAV — real, 10,000 images | Complete, under-trained |
| 4 | [Sensor fusion](docs/phase4_fusion.md) | **No accuracy exists.** Pipeline verified: Eq. 2, 500 ms async window | — no synchronized corpus | Pipeline only |
| 5 | [Trajectory simulator](docs/phase5_sim.md) | Benign class matched to real flight: KL **1.685→0.099** (heading), **1.571→0.177** (climb) | Simulation + 600 real OpenSky ADS-B tracks | Complete |
| 6 | [BICE (intent)](docs/phase6_bice.md) | **0.9487 vs 0.8988 baseline, lift +0.0500.** Trajectory RMSE 91.5 m @30 s | Simulation only | Complete |
| 7 | [GNN-SIM (swarm)](docs/phase7_gnnsim.md) | **0.9850 vs 0.9950 baseline, lift −0.0100** — a negative result | Simulation only | Complete, negative |
| 8 | [Alert engine](docs/phase8_alert.md) | 0.0154 ms mean; hysteresis verified. **Thresholds uncalibrated** | — no ROC obtainable | Complete, uncalibrated |

Measured CPU latency, end-to-end including preprocessing, 2 threads on an
i5-6200U: acoustic **3.87 ms**, RF **56.8 ms** mean / 47.9 median, visual
**91.75 ms**, alerting **0.0154 ms**. All are upper bounds taken on a loaded
development machine, not the i7/16 GB target
([`docs/rf_latency.json`](docs/rf_latency.json),
[`docs/acoustic_latency.json`](docs/acoustic_latency.json),
[`docs/visual_latency.json`](docs/visual_latency.json),
[`docs/alert_latency.json`](docs/alert_latency.json)).

---

## Key findings

**1. RF binary presence detection is the deliverable capability — F1 0.9924 on
real data.** 13 missed detections of 1,776 and 14 false alarms of 384, on
DroneRF's held-out segments, split by segment rather than by window so
near-duplicate windows cannot leak across the split. It is the only headline
number in this project that needs no caveat to be read correctly.
Source: [`docs/rf_eval_drone_type_test_run3.json`](docs/rf_eval_drone_type_test_run3.json).

**2. A cross-module finding replicated.** BICE (Phase 6) and GNN-SIM (Phase 7)
were built independently, on different data, with different architectures.
Both show a robustness advantage over their own trivial baselines that is
concentrated almost entirely on observation noise: **+0.219** and **+0.218**
respectively. The mechanism is the same in both — a model that reads a sequence
can average evidence across timesteps, while a summary statistic computed from
noisy finite differences has already collapsed the sequence before the noise can
cancel. Two independent measurements of the same effect at the same magnitude is
the strongest result here.
Sources: [`docs/bice_eval.json`](docs/bice_eval.json),
[`docs/gnnsim_eval.json`](docs/gnnsim_eval.json).

**3. A negative result, reported plainly: GNN-SIM underperforms its baseline
in-distribution.** A 3.2-million-parameter graph attention network scores
0.9850 against 0.9950 for eleven summary statistics and a logistic regression —
a lift of **−0.0100**. The trivial baseline was measured *before* the model was
built, so under half a point of headroom existed; that explains the gap's size
but not its sign. The larger model is genuinely worse on this task.
Source: [`docs/swarm_separability.json`](docs/swarm_separability.json),
[`docs/gnnsim_eval.json`](docs/gnnsim_eval.json).

**4. Sensor fusion is implemented and tested but has no validated accuracy.**
The three detection layers were trained on three independently collected,
unsynchronized corpora. No recording exists in which all three sensors observed
the same drone at the same moment, so there is no synchronized ground truth
against which a fused decision could be scored. This is not a gap better code
closes. Phase 4 delivers a working pipeline and says so in place of a number.
Source: [`docs/phase4_fusion.md`](docs/phase4_fusion.md).

**5. Trivial baselines were run before models, and repeatedly changed the
conclusion.** The acoustic CNN's 0.9812 sits against 0.9325 from four
hand-crafted features. The Phase 5 simulator's intent archetypes are separated
perfectly by eight geometric features, so a learned model there has zero
headroom. Measuring the baseline first is what turned three of these phases from
apparent successes into accurate ones.

---

## Architecture

Eight layers. Detection runs in parallel and asynchronously; fusion combines
whatever has reported inside a sliding window rather than blocking on the
slowest sensor.

```mermaid
flowchart TD
    subgraph L1["Layers 1-3 — Detection (real datasets)"]
        RF["Phase 1 · RF<br/>CNN on STFT spectrograms<br/>F1 0.9924 · 56.8 ms"]
        AC["Phase 2 · Acoustic<br/>CNN on log-mel<br/>0.9812 / 0.9325 base · 3.87 ms"]
        VI["Phase 3 · Visual<br/>YOLOv8n<br/>AP50 0.8782 · 91.75 ms"]
    end

    SCHEMA{{"ModalityOutput schema<br/>presence_probability"}}
    RF --> SCHEMA
    AC --> SCHEMA
    VI --> SCHEMA

    FUSE["Phase 4 · Fusion<br/>T = αR + βA + γV + δC<br/>500 ms sliding window<br/>NO validated accuracy"]
    SCHEMA --> FUSE

    subgraph L2["Layers 5-7 — Analysis (simulation only)"]
        SIM["Phase 5 · Trajectory simulator<br/>benign class ADS-B grounded"]
        BICE["Phase 6 · BICE<br/>BiLSTM + attention<br/>lift +0.0500"]
        GNN["Phase 7 · GNN-SIM<br/>GAT + LSTM<br/>lift −0.0100"]
        SIM --> BICE
        SIM --> GNN
    end

    ALERT["Phase 8 · Alert engine<br/>5 bands + hysteresis<br/>thresholds UNCALIBRATED"]
    FUSE --> ALERT
    GNN -. "coordination signal<br/>(gates SWARM_CRITICAL)" .-> ALERT
    BICE -. "intent context" .-> ALERT
```

Every detection module emits the same `ModalityOutput` (`src/common/schema.py`),
so fusion needs no per-module glue. Each publishes
`metadata["presence_probability"]` — P(drone present), independent of which
class label won. The fusion adapter **raises rather than falling back** to
`confidence`: for a negative prediction `confidence` is belief in *absence*, and
substituting it made three unanimous "no drone" verdicts fuse to a threat score
of 0.68.

---

## Limitations

These are structural, not open work items. Each one bounds what the
corresponding module is permitted to claim.

### Fused accuracy cannot be measured

Phases 1–3 use three unsynchronized public datasets: DroneRF, DADS and DUT
Anti-UAV. They share no drones, no sites and no clocks. **No recording exists in
which all three sensors observed the same event**, so no synchronized ground
truth exists and no fused accuracy, ROC curve or operating threshold can be
derived. Every fusion scenario in this repository is hand-constructed and
labelled as such. The fusion weights (0.35 / 0.25 / 0.30 / 0.10) are the design
document's proposal and have never been fitted to an outcome.

A Monte Carlo estimate grounded in the real per-modality score distributions is
provided, but its conclusion depends entirely on an *assumed* error-correlation
structure that cannot be measured without the same missing data.

### BICE and GNN-SIM are simulation-only

No public corpus of real drone incursions with adjudicated intent labels exists,
and none of coordinated multi-drone incursions with coordination labels. The
intent and coordination classes are **authored archetypes** — behaviours written
down by hand, not distilled from observed incidents. A model trained on them
learns to invert the generator, and its accuracy measures archetype
separability. Every artifact these modules produce carries
`SIMULATION DATA — not field validated`.

One partial mitigation was possible and was taken: the benign/civilian class is
grounded against **600 real ADS-B tracks** from the OpenSky Network. That
comparison found the simulator flew perfectly straight and level (heading-change
rate 0.000 deg/s against 0.697 measured) and forced a calibration. The
adversarial classes remain ungrounded, and no comparable real reference exists
for them.

Robustness was tested only against shifts in the simulator's *own parameters*.
Passing that would not imply real-world validity; both learned models in fact
degrade heavily under it.

### Alert thresholds are uncalibrated by construction

Choosing an alert threshold means selecting a point on an ROC curve, trading a
false-alarm rate against a miss rate at a known cost. That requires a fused
accuracy, which the first limitation rules out. The five bands are the design
document's proposal, carried through faithfully and **never fitted to an
outcome**. Every alert emitted carries a `calibration_status` field stating
this, and that field is test-enforced.

### Further constraints on individual results

- **Acoustic (Phase 2)** — DADS draws no-drone audio from environmental corpora
  and drone audio from drone recordings, so the classes differ in microphone,
  gain, codec and noise floor as well as in drone presence. A model scores
  highly partly by recognising recording provenance. This is a property of how
  the corpus was assembled; **no splitting strategy removes it.** The 0.9812
  must never be quoted without the 0.9325 baseline beside it.
- **Visual (Phase 3)** — DUT contains **zero drone-free images** in val or test.
  Image-level recall is measurable; the **false-alarm rate is not**, since
  "always answer drone" scores 100%. 81% of training boxes are under 32 px.
- **Hardware** — all latency figures are upper bounds measured on a loaded
  Intel i5-6200U (2 physical cores), not the i7 / 16 GB target named in the
  project requirements.

---

## Reproducing results

Verified on Python 3.11.9, CPU only. No GPU is required or used.

```bash
git clone https://github.com/mariusbayizere/DroneShield-AI.git
cd DroneShield-AI

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Full test suite — 495 tests, ~75 s on a 2-core CPU.
python -m pytest tests/ -q
```

### Regenerating every figure from its logged artifact

Each script reads a committed JSON (or checkpoint) and rewrites the PNG.
Nothing is hand-drawn; re-running the upstream evaluation and then the plot
script propagates new numbers into the figure automatically.

```bash
python scripts/plot_rf_results.py           # docs/img/rf_*.png            <- checkpoint history + docs/rf_eval_*.json
python scripts/plot_fusion_monte_carlo.py   # docs/img/fusion_monte_carlo.png <- docs/fusion_monte_carlo.json
python scripts/plot_trajectories.py         # docs/img/sim_trajectories.png   <- data/sim + docs/trajectory_separability.json
python scripts/plot_phase5_validation.py    # docs/img/phase5_*.png        <- docs/benign_validation*.json, docs/ood_robustness.json
python scripts/plot_bice_results.py         # docs/img/phase6_*.png        <- docs/bice_eval.json
python scripts/plot_gnnsim_results.py       # docs/img/phase7_gnnsim.png   <- docs/gnnsim_eval.json
python scripts/plot_alert_behaviour.py      # docs/img/phase8_alert_hysteresis.png <- docs/alert_scenarios.json
```

### Re-running the evaluations themselves

Datasets are gitignored. Each phase document contains download instructions;
the RF, acoustic and visual corpora total roughly 48 GB.

```bash
# Phase 1-3 — real data, requires the downloaded corpora
python scripts/eval_rf.py --checkpoint weights/rf_cnn_run3.pt --split test
python scripts/eval_acoustic.py --checkpoint weights/acoustic_cnn.pt --split test
python scripts/eval_visual.py --split test

# Phase 4 — constructed scenarios and the Monte Carlo estimate
python scripts/fusion_scenarios.py
python scripts/extract_presence_distributions.py && python scripts/fusion_monte_carlo.py

# Phase 5-7 — simulation; regenerates its own data
python scripts/generate_trajectories.py && python scripts/trajectory_separability.py
python scripts/fetch_opensky_tracks.py && python scripts/validate_benign_class.py
python scripts/ood_robustness_sweep.py
python scripts/generate_swarms.py && python scripts/swarm_separability.py

# Phase 8 — no training required
python scripts/alert_scenarios.py
python scripts/benchmark_alert_latency.py
```

Latency benchmarks (`scripts/benchmark_{rf,acoustic,visual,alert}_latency.py`)
record the machine's load average and free RAM alongside every measurement, so a
figure taken on a busy machine is identifiable as such.

---

## Figures

All figures are generated from committed JSON artifacts by the scripts listed
above.

### Phase 1 — RF

![RF training curve](docs/img/rf_training_curve.png)

*Training loss and validation macro F1 per epoch, read from the checkpoint's own
logged history.*

![RF confusion matrix](docs/img/rf_confusion_matrix.png)

*Four-class confusion on the held-out test segments. Binary presence is strong
(F1 0.9924); separating Bebop from AR is where the model fails — 496 of 768 AR
windows are called Bebop.*

![RF run comparison](docs/img/rf_run_comparison.png)

*Three training runs. Run 2's stability fixes redistributed the Bebop/AR errors
without reducing them, which established that optimization was never the
bottleneck.*

### Phase 4 — Fusion

![Monte Carlo fusion estimate](docs/img/fusion_monte_carlo.png)

*Fused F1 against the best single sensor across an assumed error-correlation ρ.
Under independence fusion adds 0.005; at ρ=0.6 it subtracts 0.009. Which ρ is
real is unmeasurable without synchronized field data.*

### Phase 5 — Trajectory simulator

![Simulated intent archetypes](docs/img/sim_trajectories.png)

*The four authored archetypes. A trivial eight-feature baseline separates them
perfectly, which is why Phase 6 is reported as a lift over that baseline rather
than as an accuracy.*

![ADS-B calibration](docs/img/phase5_calibration.png)

*Divergence from 600 real civilian ADS-B tracks, before and after calibration.
The uncalibrated simulator flew perfectly straight and level, which no real
aircraft does. Speed CV is unchanged and marked as such — that gap is a
deliberate ambiguity feature.*

![Out-of-distribution robustness](docs/img/phase5_ood.png)

*Baseline accuracy under shifts of the simulator's own parameters. Perfectly
separable in-distribution, near chance once parameters move.*

### Phase 6 — BICE

![BICE vs baseline across shifts](docs/img/phase6_bice_ood.png)

*BICE against its trivial baseline across all conditions. The advantage is
largest on observation noise. Both models fall heavily; degrading less is not
robustness.*

![BICE trajectory prediction](docs/img/phase6_trajectory.png)

*Trajectory RMSE by horizon against two trivial predictors. The dashed line is
the 200 m protected radius — at +120 s the error exceeds the zone being
defended.*

### Phase 7 — GNN-SIM

![GNN-SIM vs baseline](docs/img/phase7_gnnsim.png)

*GNN-SIM loses in-distribution and under coordination jitter. The shaded column
is observation noise, which produces almost the entire mean advantage — excluding
it, the advantage falls from +0.077 to +0.027.*

### Phase 8 — Alert engine

![Alert hysteresis across seven scenarios](docs/img/phase8_alert_hysteresis.png)

*Escalation and de-escalation timing across all seven constructed scenarios.
Orange is the raw band a bare threshold would emit; blue is the level the engine
actually holds. Where they diverge, hysteresis is doing work. In
`boundary_jitter` the raw band flaps 11 times and the engine transitions once;
in `single_noise_spike` a spurious 0.92 raises no alert at all; in
`threat_departs` de-escalation steps down one level at a time. The last two
panels have identical scores and differ only in whether a coordination signal
was supplied.*

---

## Repository structure

```
src/
  common/        ModalityOutput schema, config, metrics, baselines, presence probability
  rf/            Phase 1 — labels, preprocessing, dataset, CNN, detector
  acoustic/      Phase 2 — HTTP-range fetch, log-mel, dataset, CNN, detector
  visual/        Phase 3 — VOC->YOLO conversion, detection metrics, detector
  fusion/        Phase 4 — adapters, Eq. 2 engine, sliding-window buffer, context, adaptive weights
  sim/           Phase 5 — kinematics, scenarios, archetypes, observation model, features
  bice/          Phase 6 — sequence features, windowed dataset, BiLSTM + attention
  gnnsim/        Phase 7 — swarm generator, graph dataset, GAT + LSTM
  alert/         Phase 8 — alert levels, hysteresis engine

scripts/         38 scripts: fetch, prepare, train, eval, benchmark, plot
tests/           29 test files, 495 tests
docs/            8 phase documents + 23 JSON result artifacts + docs/img/ figures
configs/         default.yaml — every module's parameters in one place
weights/         trained checkpoints (gitignored)
data/            raw/, processed/, sim/ (gitignored)
```

Each phase document (`docs/phaseN_*.md`) records the design rationale, the
measured numbers, the failures encountered, and what would be required to
improve the result.

---

## License

Released under the [MIT License](LICENSE).

## Citation

```bibtex
@software{bayizere_droneshield_ai,
  author  = {Bayizere, Marius},
  title   = {DroneShield-AI: A Multi-Modal Counter-UAS Detection Pipeline},
  year    = {2026},
  url     = {https://github.com/mariusbayizere/DroneShield-AI},
  note    = {Phases 1--3 evaluated on real public datasets;
             Phases 5--7 simulation only}
}
```

## Acknowledgements

Public datasets used: **DroneRF** (Al-Sa'd et al.), **DADS** drone audio subset
(MIT licence), **DUT Anti-UAV** (Dalian University of Technology, MIT licence),
and the **OpenSky Network** for real ADS-B trajectories.
