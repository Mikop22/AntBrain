# Architecture

## Simulator (`ant_homing.simulation`)

`Arena(SimConfig(...), noise=NoiseConfig(...))` manages an isolated headless PyBullet (`DIRECT`) client.

```python
from ant_homing.simulation import Arena, Motion, NoiseConfig, Pose, SimConfig

with Arena(
    SimConfig(seed=3, cluttered_interior=False), noise=NoiseConfig(seed=17, distance_std=0.01)
) as arena:
    arena.reset(Pose(0, 0, 0))
    obs = arena.step(Motion(forward=0.1, turn=0.2))
```

- **Kinematics & collisions:** `Motion` turns first, then translates along the new heading. Swept collision checks against the agent's square footprint (`agent_radius = 0.12 m`) reject colliding translations while preserving the turn. Setting `SimConfig(cluttered_interior=True)` allows landmarks inside `r >= 0.65 m` instead of the default `max(1.65, half * 0.65)`.
- **Panorama (`CAMERA_CONVENTION`):** Four $90^\circ$ perspective views ($32 \times 32$ each) facing **East, South, West, North**, concatenated into a $32 \times 128 \times 3$ compass-aligned RGB strip. `Arena.observe(compass_offset=...)` shifts both camera bearings and `compass_heading` when simulating compass error.
- **Information boundary:** `Observation` exposes only `rgb`, relative `odometry`, `compass_heading`, and `collision`. `Arena.true_pose` and `render_overhead()` are restricted to evaluation and replay rendering.
- **Odometry noise:** `NoiseConfig` corrupts dead-reckoning increments (`distance_std`, `distance_bias`, `heading_std`, `heading_bias`) without altering physical movement.

## Visual memory (`ant_homing.level1`)

- `pixels.py`: Z-score normalized RGB descriptors (`encode`) and image distance (`normalized_image_distance`).
- `infonce.py`: 42,728-parameter spatial CNN producing 64D unit descriptors (`build_model`, `encode`, `load_checkpoint`, `load_image_scorer`). Frozen checkpoints live in `models/level1/`.
- `data.py` & `evaluation.py`: Scene-disjoint dataset generator and retrieval/familiarity metrics (`paired_scene_interval`).

## Local homing & Graded InfoNCE (`ant_homing.level2`)

- `conditions.py`: Appearance perturbations (`clean`, `exposure`, `occlusion`, `combined`), circular panorama yaw shift (`shift_panorama_yaw`), `PerturbedAgent` sensor wrapper, and `load_calibrated_thresholds`.
- `catchment.py` (Stage 2A): Radial catchment-basin sweep (`0.05–1.50 m`) measuring probe improvement rate, cosine alignment, and $R_{75} / R_{50}$ catchment radii on disjoint test scenes `500..511`.
- `controllers.py` & `homing.py` (Stage 2B): 4-probe physical gradient descent (`probe4_home`) and forward-only trajectory-gradient weaving (`klinotaxis_home`) with 4-way collision recovery, evaluated across off-grid bearings and `local_min` / `threshold` stop rules.
- `graded_infonce.py` (Level 2.5): Circularly padded, anti-aliased 32-azimuth-bin `GradedInfoNCEEncoder` (`64D`, `256 B` unit descriptor) with per-channel spatial standardization and multi-radius graded InfoNCE + margin + Huber calibration (`models/level2/`).

## Combined navigation (`ant_homing.level3`)

- `controllers.py`: Sensor-isolated return policies (`odometry_return`, `visual_only_return`, `hybrid_handoff_return`, `coarse_to_fine_return`) supporting dead-reckoned radius handoff (`0.35 m`) and early visual familiarity watchdogs (`<= 1.20 m`).
- `benchmark.py` & `experiment.py`: Meandering outbound foraging routes (`generate_foraging_route`, `2.40 m` path to `~1.60 m` displacement), `NOISE_PRESETS` (`none`, `mild`, `moderate`, `heavy`), and 7 Level 3 `STRATEGIES`:
  `odometry_only`, `visual_only_infonce`, `odom_norm`, `odom_norm_early`, `odom_infonce`, `odom_coarse_fine`, `odom_graded_infonce`.

## CLI & Replays (`ant_homing.cli`, `ant_homing.replay`)

```bash
.venv/bin/python -m ant_homing render --seed 0 --output artifacts/arena
.venv/bin/python -m ant_homing demo --method odom_graded_infonce --seed 602 --noise-preset moderate --condition combined --output artifacts/demo
.venv/bin/python -m ant_homing compare --seed 602 --noise-preset moderate --condition combined --output artifacts/level3-compare
.venv/bin/python -m ant_homing benchmark --seeds 600,601,602 --methods odometry_only,odom_infonce,odom_coarse_fine,odom_graded_infonce --noise-preset moderate --output artifacts/bench
.venv/bin/python -m ant_homing showcase --food-seed 0 --search-seed 0 --output artifacts/foraging
```
