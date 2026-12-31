# AntBrain: Ultra-Compact Visual Memory and Self-Supervised Homing Across Cluttered 3D Terrains

[![CI](https://github.com/Mikop22/AntBrain/actions/workflows/ci.yml/badge.svg)](https://github.com/Mikop22/AntBrain/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](pyproject.toml)
[![PyTorch 2.6 CPU](https://img.shields.io/badge/PyTorch-2.6%20(CPU)-ee4c2c.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AntBrain** is a reproducible 3D robotics simulation and closed-loop visual navigation stack modeled on solo foraging desert ants (*Cataglyphis* and *Melophorus*). Designed for the tight SRAM and compute budgets of sub-100 g micro-robots, AntBrain unifies calibrated open-set contrastive visual memory, circularly equivariant distance-graded representations, self-supervised 1-shot home-vector prediction, and motion-gated long-range route recovery inside **55,511 parameters (216.8 KB)** and **< 1.0 ms single-core CPU inference latency**.

<p align="center">
  <img src="docs/assets/homing-demo.gif" alt="Closed-loop Lazy Hybrid homing across a 36 m cluttered 3D arena (28 m outbound forage)" width="100%" />
</p>
<p align="center">
  <em>Closed-loop return across a 36 m &times; 36 m cluttered PyBullet arena (108 pillars, 28 m outbound route, 56 m round trip) under heavy odometry drift, 3&deg; compass jitter, and combined per-step exposure + occlusion noise.</em>
</p>

---

## System Footprint & Empirical Highlights

### Onboard Memory & Single-Core CPU Latency

| Module / Representation | Parameters | Weights | Memory / View | Single-Core CPU |
| :--- | ---: | ---: | ---: | ---: |
| Normalized Pixels (`ant_homing.level1.pixels`) | 0 | 0.0 KB | 49,152 B | 0.07 ms |
| Baseline InfoNCE CNN (`ant_homing.level1.infonce`) | 42,728 | 166.9 KB | 256 B | 0.70 ms |
| Graded InfoNCE Encoder (`ant_homing.level2.graded_infonce`) | 43,388 | 169.5 KB | 256 B | 0.74 ms |
| `AzimuthalVectorNet` (`ant_homing.level2.azimuth_vector`) | 12,123 | 47.4 KB | 1,792 B<sup>&dagger;</sup> | 0.21 ms |
| **Complete Hybrid Agent** | **55,511** | **216.8 KB** | **256 B / wpt**<sup>&dagger;</sup> | **< 1.0 ms** |

<sub><sup>&dagger;</sup>Intermediate familiarity waypoints store a 256 B unit descriptor ($\mathbf{z}_k \in \mathbb{S}^{63}$); the nest and sparse re-anchoring waypoints additionally store a 1,792 B (`14 x 32` float32) azimuthal feature ring ($\mathbf{F}_{\text{ref}}$) for 1-shot vector homing (&lt; 25 KB total route memory across a 28 m route).</sub>

### Three-Stage Research Progression

| Stage | Research Focus | Held-Out Test Suite | Key Quantitative Result | Documentation |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Open-Set Visual Memory** | Scenes `300..311` (12 arenas, 3 seeds) | Symmetric InfoNCE cuts unfamiliar false-positive rate (FPR) from **48.61%** (normalized pixels, 49 KB) to **6.25%** (**0.989** AUROC) at a validation-calibrated 95% TPR inside **256 B** (192&times; compression). | [`docs/level1`](docs/level1/README.md) |
| **2** | **Graded Catchment & Self-Supervised 1-Shot Vector Homing** | Scenes `500..511` & `600..611` (96 episodes) | 360&deg; `GradedInfoNCEEncoder` enforces **95.05%** radial monotonicity; paired with `AzimuthalVectorNet` (trained self-supervised from 3-step exploratory learning walks), closed-loop homing rises from **80.2%** (`probe4`, 10.23 m path) to **96.9%** (**4.91 m** path, &minus;52% travel; **97.9%** vs. **66.7%** under combined noise). | [`docs/level2`](docs/level2/README.md) |
| **3** | **Long-Range Cluttered Route Recovery** | Scenes `600..611` (12–36 m arenas, up to 108 pillars) | Idiothetic turn-summation PI collapses at 6 m (**0.0%**) and direct sky-compass shortcuts drop to **39.6%** at 36 m (2.19 m turnaround drift &gt; ~1 m catchment); `Lazy Hybrid` (motion-gated re-anchoring + Archimedean search spiral) recovers **83.3%** success (**0.083 m** median error). | [`docs/level3`](docs/level3/README.md) |

Full architectural specifications: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Experimental Integrity & Design Principles

- **Strict Sensor Isolation (`AgentInterface`):** Navigation controllers observe *only* a compass-aligned $32 \times 128 \times 3$ RGB panorama (four stitched 90&deg; perspective views facing East, South, West, North), corrupted dead-reckoning increments, a noisy sky-compass heading, and a binary collision flag. Ground-truth coordinates (`Arena.true_pose`) are structurally inaccessible to controllers and restricted to offline evaluation and replay rendering.
- **Strictly Disjoint Procedural Arenas:** Models are trained exclusively on scenes `0..23` and calibrated/selected on validation scenes `200..207`. All reported metrics are evaluated on untouched held-out test suites (`300..311`, `500..511`, `600..611`).
- **Zero Test-Set Threshold Tuning:** Open-set familiarity cutoffs ($\theta_{\text{cal}}$) are fixed once on validation scenes as the 95th percentile of squared Euclidean descriptor distances among truly familiar views ($r \le 0.20\text{ m}$).
- **Cryptographic Checkpoint Provenance & Paired Bootstrap CIs:** Frozen multi-seed PyTorch checkpoints in [`models/`](models/) are verified against SHA-256 digests in [`models/level1/manifest.json`](models/level1/manifest.json) and [`models/level2/manifest.json`](models/level2/manifest.json) during automated testing, and primary comparisons use 10,000-sample paired whole-scene bootstrap 95% confidence intervals.

---

## Quick Start & Reproducibility

Requires **Linux (x86-64)** and **[uv](https://docs.astral.sh/uv/)** (which automatically provisions CPython 3.11 and CPU-only PyTorch 2.6 from [`uv.lock`](uv.lock)).

### 1. Bootstrap Environment & Run Verification Suite

```bash
# Provision locked Python 3.11 environment (.venv)
bash scripts/bootstrap.sh

# Run full 201-test verification suite and linter
.venv/bin/python -m pytest
.venv/bin/ruff check .

# Execute end-to-end rendering, demo, and benchmark smoke pipeline
bash scripts/smoke.sh artifacts/smoke
```

### 2. Render Single-Episode Replays & Multi-Strategy Comparison Grids

Each CLI run writes a self-contained output directory with trajectory JSON logs, `provenance.json`, overhead PNGs, animated GIFs, and interactive standalone HTML viewers:

```bash
# Flagship Lazy Hybrid + 1-shot vector homing under heavy odometry & combined visual noise
.venv/bin/python -m ant_homing demo \
  --method odom_lazy_hybrid \
  --controller vector \
  --seed 604 \
  --noise-preset heavy \
  --condition combined \
  --compass-std-deg 3.0 \
  --cluttered-interior \
  --output artifacts/lazy-hybrid-demo

# Side-by-side 7-strategy comparison grid on held-out scene 604
.venv/bin/python -m ant_homing compare \
  --seed 604 \
  --noise-preset moderate \
  --condition combined \
  --compass-std-deg 3.0 \
  --max-frames 64 \
  --output artifacts/level3-compare
```

### 3. Reproduce Stage 1–3 Training & Held-Out Benchmarks

```bash
# Stage 1: Generate disjoint visual-memory dataset, train InfoNCE seeds, and evaluate
.venv/bin/python -c 'from ant_homing.level1.data import generate_dataset; generate_dataset("artifacts/level1/data")'
.venv/bin/python -m ant_homing.level1.experiment train --data artifacts/level1/data --output artifacts/level1/training
.venv/bin/python -m ant_homing.level1.experiment evaluate --data artifacts/level1/data --run-dir artifacts/level1/training --output artifacts/level1/evaluation

# Stage 2: Train 360-degree Graded InfoNCE encoder, self-supervised AzimuthalVectorNet, and catchment sweeps
.venv/bin/python -m ant_homing.level2.graded_infonce train --output artifacts/level2/graded-training
.venv/bin/python -m ant_homing.level2.azimuth_vector --supervision learning_walk
.venv/bin/python -m ant_homing.level2.experiment catchment --condition combined --output artifacts/level2/catchment
.venv/bin/python -m ant_homing.level2.experiment homing --conditions clean,combined --output artifacts/level2/homing

# Stage 3: Full-loop foraging + homing benchmark across held-out scenes 600..611
OMP_NUM_THREADS=1 .venv/bin/python -m ant_homing.level3.experiment \
  --noise-presets moderate,heavy \
  --conditions clean,combined \
  --compass-stds-deg 0,3 \
  --output artifacts/level3/benchmark
```

---

## Repository Structure

```text
AntBrain/
├── configs/
│   └── noise-mild.json              # Reference dead-reckoning noise configuration
├── docs/
│   ├── ARCHITECTURE.md              # System architecture & sensor-isolation specification
│   ├── assets/homing-demo.gif       # 36 m cluttered long-range return trajectory
│   ├── level1/                      # Stage 1 visual memory benchmarks & sensor previews
│   ├── level2/                      # Stage 2 catchment sweeps, Graded InfoNCE & VectorNet docs
│   └── level3/                      # Stage 3 hybrid homing, terrain & scaling-limit benchmarks
├── models/
│   ├── level1/                      # Frozen InfoNCE checkpoints (seeds 0–2) & SHA-256 manifest
│   └── level2/                      # Frozen Graded InfoNCE (seeds 0–2), AzimuthalVectorNet & manifest
├── scripts/
│   ├── bootstrap.sh                 # Reproducible uv environment bootstrapper
│   └── smoke.sh                     # End-to-end CLI & artifact verification workflow
├── src/ant_homing/
│   ├── simulation.py                # Headless 3D PyBullet arena, panorama camera & collision physics
│   ├── navigation.py                # Sensor-isolated AgentInterface & baseline episode runner
│   ├── cli.py                       # Unified command-line interface (render, demo, compare, benchmark)
│   ├── artifacts.py                 # JSON serialization & runtime provenance tracking
│   ├── replay.py & replay_grids.py  # Synchronized GIF, PNG & standalone HTML trajectory renderers
│   ├── search.py & showcase.py      # Food-discovery foraging & obstacle-detour showcase
│   ├── level1/                      # Normalized-pixel & symmetric InfoNCE visual place memory
│   ├── level2/                      # Appearance perturbations, Graded InfoNCE & AzimuthalVectorNet
│   └── level3/                      # Path-integration handoff, breadcrumbs & Lazy Hybrid recovery
└── tests/                           # 201 automated unit, invariance & checkpoint-integrity tests
```

---

## Citation

If you build upon **AntBrain** in academic research, please cite:

```bibtex
@misc{wilson2026antbrain,
  author       = {Wilson, Mikhai},
  title        = {Ultra-Compact Visual Memory and Self-Supervised Homing Across Cluttered 3D Terrains},
  year         = {2026},
  institution  = {Department of Computer Science, Western University},
  howpublished = {\url{https://github.com/Mikop22/AntBrain}}
}
```

## License

Released under the [MIT License](LICENSE).
