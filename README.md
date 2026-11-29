# AntBrain


![Ant foraging around pillars, finding food and returning home](docs/assets/homing-demo.gif)

[Arena overview](docs/assets/arena.png) · [Trajectory example](docs/assets/trajectory.png)

## Levels

| Level | Focus | Docs |
| --- | --- | --- |
| 1 | View-based place recognition (normalized pixels vs. 256 B InfoNCE descriptors) | [docs/level1](docs/level1/README.md) |
| 2 / 2.5 | Visual catchment basins, closed-loop local homing, graded InfoNCE encoder | [docs/level2](docs/level2/README.md) |
| 3 | Noisy path integration with a visual handoff (7 strategies, side-by-side replays) | [docs/level3](docs/level3/README.md) |

![Level 3 seven-strategy comparison](docs/level3/assets/comparison.gif)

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

- `src/ant_homing/` — 3D PyBullet arena (`simulation.py`), homing controllers (`navigation.py`), foraging showcase (`showcase.py`, `search.py`), replay renderer (`replay.py`), CLI (`cli.py`), Level 1 visual models (`level1/`), Level 2 local homing and graded InfoNCE (`level2/`), and Level 3 combined navigation (`level3/`).
- `models/level1/` — Frozen InfoNCE checkpoints (`infonce-seed-{0,1,2}.pt`) and calibrated threshold manifest (`manifest.json`).
- `models/level2/` — Graded InfoNCE checkpoints (`graded-infonce-seed-{0,1,2}.pt`) and manifest.
- `configs/` — Arena, route, and odometry-noise configurations.
- `scripts/` — Environment bootstrap (`bootstrap.sh`) and end-to-end smoke check (`smoke.sh`).
- `tests/` — Automated test suite.
