# Phase 7 — GNN-SIM (swarm coordination analysis)

# ⚠️ SIMULATION DATA — not field validated (project rule 2)
# ⚠️ Coordination classes are AUTHORED ARCHETYPES, not observed behaviour

Rule 2 requires this module to be simulation-only until the user says real field
data was used. There is no public corpus of real coordinated multi-drone
incursions with adjudicated coordination labels, so simulation is the only
possible source — and the warning Phase 5 earned applies with more force here,
because a *swarm* archetype is a **second layer of invention** on top of a
per-drone one.

---

# 1. The trivial baseline, measured BEFORE the model was built

Phases 5 and 6 both turned on this question, so Phase 7 asked it first.

> **Trivial 11-feature baseline: 0.9933** (chance 0.25).
> Single best feature — `speed_correlation` — **0.8500**.

Artifact: `docs/swarm_separability.json`.

So GNN-SIM has **under one point of in-distribution headroom**, and the useful
research question is Phase 6's: does the graph + temporal representation survive
a distribution shift better than swarm-level summary statistics? The baseline
collapses an entire scenario into 11 numbers; the GNN sees per-frame drone
graphs.

Per-class baseline F1: independent 0.986, formation 1.000, encirclement 0.987,
sequential 1.000 — uniformly high, so it is not one class carrying it.

# 2. The four coordination archetypes

`src/gnnsim/swarm.py`. Per-drone motion reuses Phase 5's clamped integrator, so
every drone in every swarm is still physically flyable and is **verified as
such** before the scenario is written.

| class | what it encodes |
|---|---|
| `independent` | N unrelated flights — **the null hypothesis**, no coordination at all |
| `formation` | rigid geometry held while transiting; fixed offsets from a leader |
| `encirclement` | drones distribute around the asset at a shared radius, distinct bearings |
| `sequential` | drones take turns closing while the others hold standoff |

**`independent` exists deliberately.** Without it the dataset would contain only
coordinated cases, and a model that cannot separate coordination from
coincidence has learned nothing. It is the class the whole module has to earn.

**Jitter defaults to 25 m, not zero.** With zero jitter a formation is
geometrically perfect and trivially detectable, which is nothing like real
coordination. Sloppiness is the default and is one of the distribution shifts
(25 → 60 m).

# 3. Graph construction

`src/gnnsim/dataset.py`. At each sampled frame the drones are nodes and an edge
joins any pair within `edge_radius_m` (500 m from config) — drones too far apart
to be coordinating are simply not connected, which is the modelling assumption
the radius encodes. Edge weight is the separation divided by that radius.

Frames are subsampled to **1 Hz**: a 120 s scenario at 10 Hz is 1,200 frames,
and coordination geometry does not change meaningfully between consecutive
0.1 s samples. 120 frames keeps the sequence length comparable to Phase 6's
while cutting graph construction tenfold.

All frames of one scenario are packed into a **single disconnected graph** —
frame *k*'s nodes offset by `k · n_drones`, no edge crossing frames. That is
mathematically identical to running the GAT per frame and far faster than
building hundreds of small graph objects per batch.

Node features reuse **Phase 6's 10-dimensional scale-invariant representation**:
radial lengths divided by the protected radius; altitude and speeds deliberately
**not** (Phase 5 measured why — absolute distances encode one site's geometry
and collapse under a geometry shift, 0.689 vs 0.899 scale-invariant).

# 4. Architecture

`src/gnnsim/model.py` — 3,231,876 parameters, matching the design document's
`gnnsim` config: 3 GAT layers, 8 attention heads, LSTM 256 hidden, 500 m edge
radius, 120 s window.

Uses PyTorch Geometric's `GATConv` rather than a hand-rolled attention layer
(rule 5: prefer maintained libraries). `torch_geometric` 2.8.0 is on the
pre-approved dependency list.

Pooling across drones concatenates **mean and max**: mean captures what the
swarm is doing collectively, max captures whether *any single* drone is doing
something extreme — which is precisely the `sequential` archetype's signature,
where one drone closes while the rest hold off.

# 5. How the comparison is kept honest

* The trivial baseline is fit on the **same training scenarios** and scored on
  the **same held-out scenarios** and the **same shifted datasets**. Neither
  model sees data the other does not.
* Shifts: coordination jitter (25 → 60 m), observation noise (2 → 6 m, dropout
  5% → 20%), site geometry (200/800 → 320/1200 m), and all combined.
* **A drone-count shift was NOT included.** The model's pooling is defined over
  a fixed `n_drones`, so changing it would test a shape mismatch rather than
  robustness. That is a real limitation of this architecture and is recorded
  here rather than hidden by omitting the topic.

---

# 6. RESULTS

12 epochs, 36.7 min. 3,231,876 parameters.

## 6.1 In-distribution: GNN-SIM LOSES

> **GNN-SIM: 0.9850, trivial baseline: 0.9950, lift: −0.0100 points**
> (200 held-out scenarios)

A 3.2-million-parameter graph attention network is **beaten** by 11 summary
statistics and a logistic regression. It is reported first and plainly, because
it is the result.

That is not surprising given the setup — the baseline had 0.9950 and there was
under half a point of room above it — but "no headroom" explains the *size* of
the gap, not its *sign*. The larger model is genuinely worse here.

## 6.2 Under distribution shift

| shift | GNN-SIM | baseline | lift | GNN drop | baseline drop |
|---|---|---|---|---|---|
| coordination jitter (25→60 m) | 0.9775 | 0.9950 | **−0.0175** | +0.0075 | +0.0000 |
| observation noise (2→6 m) | 0.9575 | 0.7400 | **+0.2175** | +0.0275 | +0.2550 |
| site geometry (200→320 m) | 0.7875 | 0.7350 | +0.0525 | +0.1975 | +0.2600 |
| all combined | 0.7000 | 0.6850 | +0.0150 | +0.2850 | +0.3100 |
| **mean drop** | | | | **0.1294** | **0.2062** |

Averaged over the four shifts GNN-SIM degrades **0.1294** against the baseline's
**0.2062** — an advantage of **0.0769** points.

![GNN-SIM vs trivial baseline across shifts](img/phase7_gnnsim.png)

Generated by `scripts/plot_gnnsim_results.py` from `docs/gnnsim_eval.json`;
the excluding-noise decomposition on the chart is recomputed from that file,
not hand-entered.

### That average is almost entirely one shift, and saying so matters

| | GNN drop | baseline drop | advantage |
|---|---|---|---|
| all four shifts | 0.1294 | 0.2062 | **0.0769** |
| **excluding observation noise** | 0.1633 | 0.1900 | **0.0267** |

Drop the noise shift and the advantage falls from 7.7 points to **2.7**. The
robustness benefit is **specifically a noise-robustness benefit**, not a general
one, and quoting the 0.0769 without that decomposition would overstate it.

**GNN-SIM is worse than the baseline on two of five conditions** —
in-distribution (−0.0100) and under coordination jitter (−0.0175). The
baseline's drop under jitter is exactly **0.0000**: its features (speed
correlation, bearing spread, graph degree) are simply insensitive to positional
sloppiness, while the GNN, which reads geometry directly, is not.

### This matches Phase 6, and the mechanism is the same

Phase 6 found BICE's robustness advantage over *its* trivial baseline was also
largest on observation noise (+0.219 there, +0.218 here). The explanation is the
same in both: a model that reads a sequence can average evidence across many
timesteps, while a summary statistic computed from noisy finite differences has
already collapsed the sequence before the noise can cancel.

Two modules, independently built, showing the same effect with the same
magnitude is the closest thing to a replicated finding this project has. It is
also the *only* consistent benefit either learned model has demonstrated.

### Read the absolute levels

Both models fall heavily under geometry shift and the combined shift — GNN-SIM
to 0.7875 and 0.7000 against 0.25 chance. Degrading less is not holding up.

## 6.3 What this does and does not establish

* **Does:** on this simulator, a graph + temporal representation is markedly
  more noise-robust than swarm summary statistics, and roughly a wash on
  everything else. It does not justify its 3.2M parameters on any other axis.
* **Does not:** anything about real swarms. Every shift is a shift of *our own
  generator's parameters*, the coordination classes are authored archetypes,
  and they are a second layer of invention on top of Phase 5's per-drone ones.

# 7. Status and untried levers

**Phase 7 delivers a trained, tested GNN-SIM with an honest comparison. It does
NOT deliver evidence of swarm coordination recognition**, for the same reason
Phase 6 did not deliver evidence of intent recognition: the labels are invented.

1. **Noise-augmented training**, for both this and BICE. Two modules now show
   the same noise-robustness gap; training across noise levels targets the one
   axis where the learned models measurably help.
2. **A variable drone count.** The pooling is defined over a fixed `n_drones`,
   so the model cannot currently accept a different swarm size. That is a real
   architectural limitation, not just an untested axis, and it is why no
   drone-count shift appears above.
3. **A real corpus of coordinated incursions.** The only thing that would make
   any of this evidence about swarms. It does not exist publicly.
