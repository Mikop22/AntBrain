# System Architecture & Experimental Design

AntBrain separates physical world simulation and evaluation ground truth from sensor-isolated robotic perception and control across three progressive packages (`level1`, `level2`, `level3`).

---

## 1. Physics Simulator & Sensor-Isolation Boundary (`ant_homing.simulation`, `ant_homing.navigation`)

`Arena(SimConfig(...), noise=NoiseConfig(...))` manages an isolated headless PyBullet (`DIRECT`) 3D physics instance.

```python
from ant_homing.simulation import Arena, Motion, NoiseConfig, Pose, SimConfig

with Arena(
    SimConfig(seed=3, cluttered_interior=False),
    noise=NoiseConfig(seed=17, distance_std=0.01),
) as arena:
    arena.reset(Pose(0.0, 0.0, 0.0))
    obs = arena.step(Motion(forward=0.1, turn=0.2))
```

- **Kinematics & Swept Collisions:** Each `Motion(forward, turn)` rotates in place first, then translates forward along the updated heading. Swept collision checks against the agent's footprint (`agent_radius = 0.12 m`) halt colliding translations while preserving the turn and setting `Observation.collision = True`. Setting `SimConfig(cluttered_interior=True)` allows textured 3D box pillars inside `r >= 0.65 m` of the nest instead of the open-arena clearance `max(1.65 m, 0.325 * arena_size)`.
- **Panoramic Camera (`compass-east-south-west-north-v1`):** Four $90^\circ$ RGB perspective cameras ($32 \times 32$ each) facing **East ($0^\circ$), South ($270^\circ$), West ($180^\circ$), and North ($90^\circ$)** are stitched into a $32 \times 128 \times 3$ compass-aligned strip. `Arena.observe(compass_offset=...)` shifts both horizontal camera bearings and `compass_heading` when simulating sky-compass heading jitter.
- **Strict Information Boundary (`AgentInterface`):** Controllers interact solely through `AgentInterface` and receive `Observation(rgb, odometry, compass_heading, collision)`. Ground-truth poses (`Arena.true_pose`) and overhead renders (`Arena.render_overhead()`) are structurally inaccessible to controllers and restricted to post-hoc metric computation and replay rendering.
- **Dead-Reckoning Noise (`NoiseConfig`):** Multiplicative bias and zero-mean Gaussian noise (`distance_std`, `distance_bias`, `heading_std`, `heading_bias`) corrupt step-length and turn-angle odometry increments without altering physical motion. Level 3 contrasts purely internal (*idiothetic*) turn-summation path integration ($O(n^3)$ lateral variance growth) against *allothetic* sky-compass-projected path integration ($O(n)$ variance growth).

---

## 2. Stage 1 — Contrastive Visual Memory (`ant_homing.level1`)

- **`pixels.py`:** Per-frame z-score standardized $32 \times 128 \times 3$ float32 baseline (`49,152 B` per stored view; mean squared Euclidean difference).
- **`infonce.py`:** 42,728-parameter spatial CNN (`166.9 KB`) compressing each panorama into a 64-dimensional unit vector $\mathbf{z} \in \mathbb{S}^{63}$ (`256 B`, $192\times$ compression over float32 pixels), trained with symmetric paired InfoNCE ($\tau = 0.1$). Frozen 3-seed checkpoints and validation-calibrated 95% familiar TPR thresholds ($\theta_{\text{cal}}$) reside in [`models/level1/`](../models/level1/).
- **`data.py` & `evaluation.py`:** Scene-disjoint dataset generation (`0..23` train, `200..207` val, `300..311` test), closed-set `Recall@K`, open-set familiarity AUROC / unfamiliar FPR at $\theta_{\text{cal}}$, and 10,000-sample paired whole-scene bootstrap confidence intervals (`paired_scene_interval`).

---

## 3. Stage 2 — Distance-Graded 360° Encoder & Self-Supervised Vector Homing (`ant_homing.level2`)

- **`conditions.py`:** Visual sensor perturbations (`clean`, `exposure`, `occlusion`, per-step `combined`), circular panorama yaw shifting (`shift_panorama_yaw`), `PerturbedAgent` wrapper, and calibrated threshold loaders.
- **`catchment.py` (Stage 2A):** Radial catchment-basin sweeps (`0.05–1.50 m`) across held-out scenes `500..511` measuring directional probe improvement rate, cosine alignment, and $R_{75} / R_{50}$ catchment radii.
- **`graded_infonce.py` (`GradedInfoNCEEncoder`):** 43,388-parameter (`169.5 KB`) circularly equivariant encoder resolving baseline InfoNCE's coarse 8-sector pooling and flat near-nest similarity plateau via:
  1. Per-channel spatial standardization across $(H, W)$ clamped to $[-3.5, 3.5]$ for affine brightness, contrast, and color-tint invariance.
  2. Exact $360^\circ$ circular horizontal padding with `[1, 2, 1] / 4` anti-aliased height-first striding $(2,1) \to (2,2) \to (2,2)$ retaining **32 azimuthal compass bins** ($11.25^\circ/\text{bin}$).
  3. Early spatial and opponent-color (`L, R-G, B-(R+G)/2`) skip connections fused into a `(14, 32)` azimuthal feature ring (`1,792 B` float32) before projecting to a `256 B` unit descriptor $\mathbf{z} \in \mathbb{S}^{63}$.
  4. Multi-radius graded training across concentric place shells ($r \in \{0, [0.04, 0.10], [0.15, 0.25], [0.35, 0.55]\}\text{ m}$) summing symmetric InfoNCE, concentric ring-ordering hinge margins, and Huber regression onto a piecewise-linear radial slope.
- **`azimuth_vector.py` (`AzimuthalVectorNet`) & `controllers.py` (Stage 2B):** Five sensor-isolated local visual homing policies:
  - `probe4` (`probe4_home`): 4-cardinal-axis out-and-back physical probing ($\pm 0.15\text{ m}$).
  - `klinotaxis` (`klinotaxis_home`): Forward-only 1D trajectory-gradient weaving with collision recovery.
  - `tropotaxis` (`tropotaxis_home`): Forward-only 3-point arc scan ($\pm 0.28\text{ rad}$ bilateral steering).
  - `simplex` (`simplex_home`): 3-vertex triangular gradient plane fitted over recent odometry steps.
  - `vector` (`AzimuthalVectorNet` / `vector_home`): 12,123-parameter (`47.4 KB`) 3-layer circular 1D CNN taking stacked azimuthal feature comparisons $[\mathbf{F}_{\text{cur}}, \mathbf{F}_{\text{ref}}, \mathbf{F}_{\text{cur}} - \mathbf{F}_{\text{ref}}, \mathbf{F}_{\text{cur}} \odot \mathbf{F}_{\text{ref}}]$ (56 ch), 9-lag circular cross-correlations $\ell \in \{-4,\dots,4\}$ (9 ch), and compass-angle harmonics $[\cos\phi_b, \sin\phi_b, \cos 2\phi_b, \sin 2\phi_b]$ (4 ch) to regress the 1-shot homeward unit vector and range $(\hat{v}_x, \hat{v}_y, \hat{r})$. Trained completely self-supervised from short 3-step exploratory learning walks around the nest without ground-truth pose labels (`models/level2/azimuth-vector-seed-0.pt`), with optional online ridge-regression nest calibration (`execute_learning_walk_and_calibrate`).

---

## 4. Stage 3 — Combined Path Integration & Long-Range Cluttered Recovery (`ant_homing.level3`)

- **`controllers.py` & `benchmark.py`:** Full-loop outbound foraging (`generate_foraging_route`), named dead-reckoning noise schedules (`none`, `mild`, `moderate`, `heavy`), and seven core return strategies (`odometry_only`, `visual_only_infonce`, `odom_norm`, `odom_norm_early`, `odom_infonce`, `odom_coarse_fine`, `odom_graded_infonce`) evaluated on held-out scenes `600..611`.
- **`breadcrumbs.py` (`odom_breadcrumbs_graded`):** Multi-snapshot route memory storing `256 B` intermediate descriptors and re-anchoring odometry along the inbound path.
- **`lazy_hybrid.py` (`odom_lazy_hybrid`):** Four-state long-range return controller scaling across cluttered arenas up to $36\text{ m} \times 36\text{ m}$ (28 m outbound walks, 108 pillars):
  1. **Shortcut / Corridor:** Follows the direct sky-compass chord toward `(0, 0)` on short forages ($\hat{r}_{\text{turn}} \le 4.2\text{ m}$, consulting `256 B` outbound snapshots only if blocked by an obstacle) or traverses sparse corridor snapshots ($\sim 1.65\text{ m}$ spacing) on multi-meter routes.
  2. **Motion-Gated Waypoint Re-Anchor:** Periodically (~$2.75\text{ m}$) and at near-nest sentinel waypoints ($W_2, W_1$), homes onto saved re-anchoring waypoints via `AzimuthalVectorNet` ($d^2 \le 1.25\theta_{\text{cal}}$) and updates the odometry offset only if the proposed correction passes an anti-aliasing motion gate ($\|\Delta\mathbf{o}\|_2 \le 1.75\text{ m}$).
  3. **Nest Vector Homing:** Hands off inside the calibrated nest catchment ($d^2 \le 0.90\theta_{\text{cal}}$, $\hat{r} \le 1.20\text{ m}$) to 1-shot `AzimuthalVectorNet` with adaptive step lengths $\text{clip}(0.55\hat{r}, 0.04, 0.15)\text{ m}$.
  4. **Expanding Search Spiral:** Triggers an outward Archimedean spiral ($0.42 \to 3.00\text{ m}$) whenever arrival at dead-reckoned `(0, 0)` lacks visual nest confirmation ($d^2 > 1.65\theta_{\text{cal}}$), scanning for the nest or sentinel waypoints $W_{1,2}$ to re-enter State 3.

---

## 5. CLI, Provenance & Replay Rendering (`ant_homing.cli`, `artifacts.py`, `replay.py`, `replay_grids.py`)

Every CLI execution records exact software/platform provenance (`provenance.json`) and refuses to overwrite non-empty output directories (`new_output`). Replays render synchronized overhead evaluator views alongside live $32 \times 128$ agent panoramas and descriptor-distance traces as `PNG`, `GIF`, and interactive standalone `HTML`.

```bash
.venv/bin/python -m ant_homing render --seed 0 --output artifacts/arena
.venv/bin/python -m ant_homing demo --method odom_lazy_hybrid --controller vector --seed 604 --noise-preset heavy --condition combined --compass-std-deg 3.0 --output artifacts/demo
.venv/bin/python -m ant_homing compare --seed 604 --noise-preset moderate --condition combined --compass-std-deg 3.0 --output artifacts/level3-compare
.venv/bin/python -m ant_homing benchmark --seeds 600,601,602 --methods odometry_only,odom_infonce,odom_coarse_fine,odom_graded_infonce --noise-preset moderate --output artifacts/bench
.venv/bin/python -m ant_homing showcase --food-seed 0 --search-seed 0 --output artifacts/foraging
```
