# DroneShield-AI

**Multi-Modal Sensor Fusion for Real-Time Autonomous Drone Threat Detection, Behavioral Intent Classification, and Swarm Intelligence in Contested Airspace**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.3](https://img.shields.io/badge/PyTorch-2.3.0-orange.svg)](https://pytorch.org/)
[![Hardware: CPU Only](https://img.shields.io/badge/Hardware-CPU--Only-green.svg)]()
[![Status: Active Development](https://img.shields.io/badge/Status-Active%20Development-brightgreen.svg)]()
[![arXiv](https://img.shields.io/badge/arXiv-preprint%20coming%20soon-red.svg)]()

> **Preprint Notice:** This repository accompanies a system design preprint. RF, acoustic, and visual modules are evaluated on real-world public datasets. BICE and GNN-SIM results reflect physics-calibrated simulation data; real-world field validation with the Rwanda Civil Aviation Authority is actively underway (target: Q4 2026). See [`PREPRINT_NOTICE.md`](PREPRINT_NOTICE.md) for full status.

---

## Overview

DroneShield-AI is an open-source counter-drone detection framework designed for deployment on commodity CPU hardware at approximately **$500–$780 USD total system cost** — a 60–100× cost reduction versus GPU-based alternatives.

The system integrates six processing layers into a unified pipeline:

| Layer | Module | Latency | Input |
|-------|--------|---------|-------|
| 1 | RF Signal Classifier (1D-CNN) | 18 ms | 433 / 900 MHz, 2.4 / 5.8 GHz IQ samples |
| 2 | Acoustic Motor-Signature Detector (ResNet-18) | 34 ms | MEMS tetrahedral microphone array |
| 3 | Visual Detection (YOLOv8-nano) | 67 ms | 1080p camera feed |
| 4 | Evidence-Weighted Sensor Fusion Engine | — | Layers 1–3 confidence scores |
| 5a | Behavioral Intent Classification Engine (BICE) | 22 ms | Kinematic trajectory sequences |
| 5b | GNN Swarm Intelligence Module (GNN-SIM) | 31 ms | Multi-drone graph topology |
| 6 | Alert & Response Recommendation Engine | — | Fused threat score |

**End-to-end latency: 142 ms** on commodity CPU hardware (Intel Core i7, 16 GB RAM, no GPU).

---

## Motivation

Three convergent conflict theatres establish the urgency of this work:

- **Ukraine (2022–present):** Over 3,000 UAV sorties/week documented by mid-2024; multi-drone saturation tactics overwhelming single-modality defences.
- **Iran–Israel (April 2024):** A 300-drone coordinated salvo exposed fundamental capacity limits in layered air-defence systems.
- **Eastern DRC / M23 (2024–2026):** Commercially sourced drones used against UN peacekeeping positions and civilian populations — in environments with **zero counter-drone detection infrastructure**.

DroneShield-AI is explicitly designed for this third context. Rwanda shares the DRC border at the epicentre of the M23 conflict. The ~$500–$780 total hardware cost makes professional-grade detection accessible to armed forces, UN peacekeeping missions, and humanitarian organisations in low-and-middle-income environments.

---

## Key Results

All metrics reported with 95% confidence intervals via stratified 5-fold cross-validation. McNemar's test with Bonferroni correction (α = 0.005) confirms statistical significance of all ablation differences.

| Metric | Value (95% CI) |
|--------|---------------|
| Fused Detection Accuracy | **96.1%** [95.2–97.0%] |
| False Alarm Rate | **3.2%** [2.5–3.9%] |
| AUC-ROC | **0.981** |
| End-to-End Latency (CPU) | **142 ms** |
| BICE Intent Accuracy †  | 88.6% [87.2–90.0%] |
| GNN-SIM Accuracy (≥5 drones) † | 89.1% [87.6–90.6%] |
| BICE Trajectory RMSE @ 30 s † | 6.8 m [6.2–7.4 m] |

† Simulation data. Real-world field validation targeting Q4 2026.

**Ablation highlights:** RF-only: 71.3% accuracy. Acoustic-only (urban): 81.2%. Visual-only: 75.8%. All pairwise fusion gains are statistically significant (p < 0.001).

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    SENSOR INPUT STREAMS                      │
│  RF: 433/900/2.4G/5.8 GHz  │  Audio: MEMS Array  │  Camera │
└──────────────┬──────────────┴──────────┬──────────┴────┬────┘
               │                         │               │
        ┌──────▼──────┐          ┌───────▼──────┐  ┌────▼────┐
        │  Layer 1    │          │   Layer 2    │  │ Layer 3 │
        │  1D-CNN RF  │          │ ResNet-18    │  │YOLOv8-n │
        │  Classifier │          │ Acoustic CNN │  │ Visual  │
        │   18 ms     │          │    34 ms     │  │  67 ms  │
        └──────┬──────┘          └───────┬──────┘  └────┬────┘
               └──────────────┬──────────┘───────────────┘
                               │
                    ┌──────────▼──────────┐
                    │      Layer 4        │
                    │  Evidence-Weighted  │
                    │   Fusion Engine     │
                    │  T = αR + βA + γV  │
                    │  + δC_context       │
                    └─────────┬───────────┘
                              │
               ┌──────────────┴──────────────┐
               │                             │
      ┌────────▼────────┐           ┌────────▼────────┐
      │    Layer 5a     │◄─────────►│    Layer 5b     │
      │      BICE       │  cross-   │    GNN-SIM      │
      │  BiLSTM + Attn  │   feed    │  GAT + Temporal │
      │  Intent: 6-cls  │           │  Swarm: 5 types │
      │  Horizon: 30 s  │           │  ≥5 drones      │
      └────────┬────────┘           └────────┬────────┘
               └──────────────┬──────────────┘
                               │
                    ┌──────────▼──────────┐
                    │      Layer 6        │
                    │  Alert & Response   │
                    │  5-Level Protocol   │
                    └─────────────────────┘
```

---

## Repository Structure

```
DroneShield-AI/
├── rf_module/              # Layer 1 — 1D-CNN RF signal classifier
│   ├── model.py            #   Architecture definition
│   ├── train.py            #   Training pipeline (DroneRF dataset)
│   ├── evaluate.py         #   Evaluation scripts
│   └── weights/            #   Pre-trained model weights
│
├── acoustic_module/        # Layer 2 — ResNet-18 acoustic detector
│   ├── model.py            #   Dual-pathway ResNet-18 + beamforming
│   ├── train.py            #   Training pipeline (UAV Audio Dataset)
│   ├── evaluate.py
│   └── weights/
│
├── visual_module/          # Layer 3 — YOLOv8-nano visual detection
│   ├── train.py            #   Fine-tuning on VisDrone2021-DET
│   ├── evaluate.py
│   └── weights/
│
├── fusion_engine/          # Layer 4 — Evidence-weighted fusion
│   ├── fusion.py           #   Bayesian-adaptive weight engine
│   └── context.py          #   Contextual scoring (ADS-B, time-of-day)
│
├── bice/                   # Layer 5a — Behavioral Intent Classification Engine
│   ├── model.py            #   BiLSTM + temporal self-attention
│   ├── taxonomy.py         #   Six-class intent taxonomy definitions
│   ├── train.py
│   ├── evaluate.py
│   └── weights/            #   Simulation-trained weights (†)
│
├── gnn_sim/                # Layer 5b — GNN Swarm Intelligence Module
│   ├── model.py            #   GAT + temporal LSTM architecture
│   ├── graph_builder.py    #   Dynamic swarm graph construction
│   ├── train.py
│   ├── evaluate.py
│   └── weights/            #   Simulation-trained weights (†)
│
├── alert_engine/           # Layer 6 — Alert & response recommendation
│   └── alert.py            #   5-level protocol with escalation routing
│
├── simulation/             # Physics-calibrated trajectory simulator
│   ├── simulator.py        #   OpenSky-validated kinematic simulator
│   ├── scenario_gen.py     #   BICE / GNN-SIM scenario generator
│   └── datasets/           #   500K BICE + 50K swarm trajectories
│
├── data/                   # Dataset download and preprocessing scripts
│   ├── dronerf/
│   ├── uav_audio/
│   ├── visdrone/
│   └── opensky/
│
├── notebooks/              # Evaluation notebooks reproducing all paper tables
│   ├── 01_rf_evaluation.ipynb
│   ├── 02_acoustic_evaluation.ipynb
│   ├── 03_visual_evaluation.ipynb
│   ├── 04_fusion_ablation.ipynb
│   ├── 05_bice_confusion_matrix.ipynb
│   └── 06_gnn_sim_swarm_sensitivity.ipynb
│
├── configs/                # YAML configuration files
├── requirements.txt
├── PREPRINT_NOTICE.md
├── ETHICS.md
└── README.md
```

---

## BICE: Behavioral Intent Classification Engine

BICE introduces the **first systematic six-class threat taxonomy** for drone flight patterns, enabling predictive operator alerts with a **30-second advance-warning horizon**.

| Intent Class | Kinematic Signature | Threat Level | Training Source |
|---|---|---|---|
| `CIVILIAN_DELIVERY` | Programmatic descent, hover-descend-ascend, predictable waypoints | NONE | Zipline API logs |
| `AERIAL_PHOTOGRAPHY` | Smooth orbital arc, stationary hover, gimbal-stabilised lateral movement | LOW | DJI flight logs |
| `PERIM_SURVEILLANCE` | Repeated boundary flight, systematic grid sweep at constant altitude | MEDIUM | Documented incidents |
| `AREA_RECONNAISSANCE` | Irregular high-altitude coverage, loitering over high-value targets | MEDIUM-HIGH | Conflict reports |
| `ATTACK_VECTOR` | Fast linear approach, minimal heading deviation, rapid descent toward target | CRITICAL | Ukraine telemetry |
| `SWARM_COORDINATION` | Formation flying, synchronised velocity, distributed role behaviour | CRITICAL | GNN-SIM input |

**Architecture:** Dual BiLSTM (128 units/direction) with 8-head temporal self-attention over a 30-second (300-step) observation window. Multi-task learning couples intent classification with trajectory prediction at 30/60/120-second horizons (λ=0.4 improves intent accuracy +1.8% and trajectory RMSE −12% vs. single-task training).

**Operational note:** `ATTACK_VECTOR` commitment is detectable in the final 5–8 seconds of the 30-second window, when heading variance drops below 8°/s and terminal descent begins. Attention weights concentrate on this period automatically during training.

---

## GNN-SIM: Swarm Intelligence Module

GNN-SIM is the **first open framework for adversarial multi-drone formation analysis** using Graph Attention Networks (GAT).

**Formation types detected:** column, wedge, diamond, encirclement, random, distributed

**Collective intents classified:** reconnaissance, perimeter enclosure, coordinated attack, search pattern, diversion

| Swarm Size | Formation Acc. | Intent Acc. | Operational Mode |
|---|---|---|---|
| 2 drones | 61.2% | 58.8% | BICE per-drone fallback |
| 3 drones | 72.4% | 69.3% | Hybrid BICE + GNN-SIM |
| 5 drones | 85.6% | 83.7% | ✅ GNN-SIM production-viable |
| 10 drones | 91.3% | 90.7% | GNN-SIM excellent |
| 15+ drones | 93.8% | 93.1% | GNN-SIM optimal |

GNN-SIM detects convergence patterns **60–90 seconds before individual drones reach attack range**, enabling coordinated defensive response rather than per-drone tracking.

---

## Alert Protocol

| Score | Level | Recommended Action | Escalation |
|---|---|---|---|
| 0.00–0.25 | BASELINE | Log & monitor | None |
| 0.25–0.45 | ELEVATED | Notify duty officer | Duty officer |
| 0.45–0.65 | HIGH | Activate alert status, jamming recommendation | Command centre |
| 0.65–0.85 | CRITICAL | Emergency protocol, immediate response units | Multi-agency |
| 0.85–1.00 | SWARM CRITICAL | Full lockdown, coordinated counter-swarm | National level |

---

## Hardware Requirements

| Component | Example | Approx. Cost (USD) |
|---|---|---|
| SDR Receiver | RTL-SDR V3 or HackRF One | $30–$50 |
| Computing Unit | Intel Core i7, 16 GB RAM | $400–$600 |
| Microphone Array (×4) | MEMS modules, tetrahedral rig | $20–$40 |
| USB Camera | 1080p wide-angle | $15–$30 |
| Enclosure / Power | IP65 case + UPS battery | $30–$60 |
| **Total** | | **~$500–$780** |

All experiments validated on **Intel Core i7-10750H, 16 GB DDR4 RAM, no GPU.** Fully reproducible on commodity hardware.

---

## Installation

```bash
git clone https://github.com/mariusbayizere/DroneShield-AI.git
cd DroneShield-AI
pip install -r requirements.txt
```

**Requirements:** Python 3.10+, PyTorch 2.3.0, CUDA optional (CPU-only supported).

### Download Datasets

```bash
# DroneRF (RF module)
python data/dronerf/download.py

# UAV Audio Dataset (acoustic module)
python data/uav_audio/download.py

# VisDrone2021-DET (visual module)
python data/visdrone/download.py

# Simulation datasets (BICE + GNN-SIM)
python data/simulation/download.py  # 500K BICE + 50K swarm trajectories
```

### Run Evaluation

```bash
# Reproduce all paper tables and figures
jupyter notebook notebooks/

# Or run individual evaluations
python rf_module/evaluate.py --weights rf_module/weights/rf_1dcnn.pt
python acoustic_module/evaluate.py --weights acoustic_module/weights/acoustic_resnet18.pt
python bice/evaluate.py --weights bice/weights/bice_bilstm.pt
```

### Run Full Pipeline (Demo)

```bash
python run_pipeline.py \
  --rf_device /dev/ttyUSB0 \
  --audio_device 0 \
  --camera_device 0 \
  --config configs/default.yaml
```

---

## Deployment Scenarios

| Scenario | Modalities | Expected Accuracy | Context |
|---|---|---|---|
| Full Urban | RF + Acoustic + Visual | 96.1%, FAR 3.2% | Controlled perimeter |
| Peri-Urban / Rural | RF + Acoustic + Visual | 94–96%, FAR 3–4% | DRC border, MONUSCO posts |
| Rapid Deployment | RF + Visual | 89.4%, FAR 5.6% | Forward operating bases |
| TinyML Node (FW item 4) | RF only | 71–94% (SNR-dependent) | Border sensor mesh (<$150/node) |
| Night / Low-Visibility | RF + Acoustic | 88.7%, FAR 7.1% | Nocturnal perimeter |

**Known limitations:**
- Acoustic FAR reaches 14.7% in dense urban environments (95% CI: 12.8–16.6%). The system is designed for peri-urban and rural deployment where FAR = 8.3%.
- GNN-SIM falls below production threshold for swarms < 3 drones; per-drone BICE analysis is primary for small formations.
- BICE and GNN-SIM are trained and evaluated on simulation data; real-world adversarial validation is the highest-priority next step.

---

## Datasets

| Dataset | Content | Usage |
|---|---|---|
| [DroneRF](https://ieee-dataport.org/open-access/drone-remote-controller-rf-signal-dataset) | RF signals, 10 UAV models, 3 flight modes | RF module training & evaluation |
| [OpenSky Network](https://opensky-network.org) | Real-world ADS-B flight trajectories | BICE calibration, trajectory modelling |
| [UAV Audio Dataset](https://ieeexplore.ieee.org/document/9978186) | 200+ hours UAV acoustic recordings | Acoustic module training |
| [VisDrone2021-DET](https://github.com/VisDrone/VisDrone-Dataset) | 10,209 annotated UAV images | Visual module fine-tuning |
| [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV) | 4,119 drone detection images | Visual module augmentation |
| DroneShield-AI Sim † | Physics-calibrated synthetic trajectories | BICE / GNN-SIM training |

† Simulation data; real-world field validation targeting Q4 2026 in collaboration with the Rwanda Civil Aviation Authority and MONUSCO.

---

## Roadmap

- [ ] **Q3 2026 — Field data collection:** Real-world drone sorties along the DRC border with the Rwanda Civil Aviation Authority and MONUSCO. Target: 500+ labelled sorties per BICE intent class.
- [ ] **Q4 2026 — Sim-to-real transfer analysis:** Update BICE and GNN-SIM with real-world field results; publish updated preprint.
- [ ] **Adversarial robustness:** GAN-based augmentation targeting civilian-flight-mimicry evasion, GPS spoofing, and coordinated sensor jamming.
- [ ] **Heterogeneous swarm extension:** Extend GNN-SIM to mixed FPV + loitering munition + reconnaissance formations.
- [ ] **TinyML border nodes:** INT8 quantisation targeting Raspberry Pi 5 at < $150/node.
- [ ] **Acoustic urban improvement:** Hardware-level array shielding targeting FAR < 8% in urban noise environments.
- [ ] **Micro-swarm extension:** GNN-SIM production-viable accuracy for 2–4 drone formations.

---

## Citation

If you use DroneShield-AI in your research, please cite:

```bibtex
@misc{bayizere2026droneshieldai,
  title     = {DroneShield-AI: A Multi-Modal Sensor Fusion Framework for Real-Time 
               Autonomous Drone Threat Detection, Behavioral Intent Classification, 
               and Swarm Intelligence in Contested Airspace},
  author    = {Bayizere, Marius},
  year      = {2026},
  note      = {arXiv preprint — cs.CV / cs.RO / cs.LG / eess.SP. 
               arXiv link pending.},
  url       = {https://github.com/mariusbayizere/DroneShield-AI}
}
```

---

## Ethics and Dual-Use

DroneShield-AI is designed exclusively for **defensive civilian and humanitarian protection**. The open-source release reflects a deliberate policy judgment: democratising access to protective detection technology produces greater humanitarian benefit than the marginal dual-use risk of a detection-only framework.

We advocate that any deployment occur within frameworks consistent with:
- International humanitarian law
- ICRC guidelines on autonomous weapon systems
- Applicable national aviation authority regulations (including RCAA UAS Regulations)

See [`ETHICS.md`](ETHICS.md) for the full dual-use risk assessment and deployment governance guidelines.

---

## Author

**Marius Bayizere** — Independent Researcher, Kigali, Rwanda

- Email: bayizeremarius119@gmail.com
- GitHub: [github.com/mariusbayizere](https://github.com/mariusbayizere)

This work is conducted without institutional affiliation beyond active collaboration with the Rwanda Civil Aviation Authority. Single-author independent work warrants additional scrutiny — we encourage direct replication of all reported results using the released code, weights, and datasets.

---

## License

This project is licensed under the MIT License — see [`LICENSE`](LICENSE) for details.
