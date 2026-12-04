## *AntBrain* simulates how desert ants find their way back to the nest using a CNN, a rough sense of how far it has walked (odometry) and less than 256 KB.
<p align="center">
  <img src="docs/assets/homing-demo.gif" alt="Desert-ant hybrid homing across a 36 m cluttered arena (28 m outbound route)" />
</p>

## Levels

| Level | Focus | Docs |
| --- | --- | --- |
| 1 | View-based place recognition (normalized pixels vs. 256 B InfoNCE descriptors) | [docs/level1](docs/level1/README.md) |
| 2 | Visual catchment basins, closed-loop local homing, graded InfoNCE encoder | [docs/level2](docs/level2/README.md) |
| 3 | Dead reckoning combined with camera-based homing near the nest (long-range routes & terrain benchmarks) | [docs/level3](docs/level3/README.md) |


Design notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Requires Linux x86-64, Python 3.11, and [uv](https://docs.astral.sh/uv/).

```bash
bash scripts/bootstrap.sh
.venv/bin/python -m pytest
bash scripts/smoke.sh artifacts/smoke
.venv/bin/python -m ant_homing compare --seed 604 --noise-preset moderate \
  --condition combined --compass-std-deg 3.0 --output artifacts/level3-compare
```

## Repository layout

- `src/ant_homing/` — 3D PyBullet arena (`simulation.py`), homing controllers (`navigation.py`), foraging showcase (`showcase.py`, `search.py`), replay renderer (`replay.py`, `replay_grids.py`), CLI (`cli.py`), Level 1 visual models (`level1/`), Level 2 local homing and graded InfoNCE (`level2/`), and Level 3 combined navigation (`level3/`).
- `models/level1/` — Frozen InfoNCE checkpoints (`infonce-seed-{0,1,2}.pt`) and calibrated threshold manifest (`manifest.json`).
- `models/level2/` — Graded InfoNCE checkpoints (`graded-infonce-seed-{0,1,2}.pt`) and manifest.
- `configs/` — Odometry-noise configuration (`noise-mild.json`).
- `scripts/` — Environment bootstrap (`bootstrap.sh`) and end-to-end smoke check (`smoke.sh`).
- `tests/` — Automated test suite.
