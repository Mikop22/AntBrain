# Level 3: combined odometry + visual homing

Level 3 tests whether visual homing can fix the endpoint error that builds up in path integration. The agent forages outbound, then returns using drifting odometry and a single stored home panorama. All controllers act only through `AgentInterface` and never read `true_pose`.

![7-strategy side-by-side comparison on scene 604](assets/comparison.gif)

## Task

- **Outbound route** (`generate_foraging_route`): 4 meandering waypoints, 12 collision-free 0.20 m steps (2.40 m of path), finishing 1.35–1.85 m from home.
- **Return**: the agent gets up to 220 steps in total. Success means the true endpoint is within 0.25 m of home.
- **Odometry noise presets** (`NOISE_PRESETS`):

| Preset | `distance_std` | `heading_std` | `distance_bias` | `heading_bias` |
| --- | ---: | ---: | ---: | ---: |
| `none` | 0.00 | 0.00 | 0.00 | 0.000 |
| `mild` | 0.04 | 0.03 | 0.06 | 0.015 |
| `moderate` | 0.07 | 0.05 | 0.10 | 0.025 |
| `heavy` | 0.10 | 0.07 | 0.14 | 0.035 |

## Strategies (`ant_homing.level3.benchmark.STRATEGIES`)

| Strategy | Return policy |
| --- | --- |
| `odometry_only` | Walks to the dead-reckoned origin and stops on odometry arrival. |
| `visual_only_infonce` | Uses Level 1 InfoNCE with `probe4` visual homing from the foraging endpoint; no odometry. |
| `odom_norm` | Odometry until the estimate is within 0.35 m, then normalized-pixel visual homing. |
| `odom_norm_early` | Same as `odom_norm`, plus an early handoff when normalized-pixel familiarity reaches 0.35× the calibrated threshold. |
| `odom_infonce` | Odometry with an early handoff on InfoNCE familiarity (0.45× threshold), then InfoNCE visual homing. |
| `odom_coarse_fine` | Odometry, then coarse InfoNCE descent (switches at 0.25× threshold or after 36 steps), then fine normalized-pixel docking at 0.10 m steps. |
| `odom_graded_infonce` | Odometry with an early handoff on Level 2.5 graded InfoNCE (0.90× threshold), then graded-descriptor visual homing. |

Early handoff only triggers when the dead-reckoned distance is 1.20 m or less.

## Results (held-out scenes `600..611`)

There are 96 episodes per strategy: 12 scenes × noise {`moderate`, `heavy`} × condition {`clean`, `combined`} × compass std {0°, 3°}.

| Strategy | Success | Mean error | Median error | `clean` success | `combined` success | `combined` median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `odometry_only` | 4.2% | 1.854 m | 2.081 m | 4.2% | 4.2% | 2.085 m |
| `visual_only_infonce` | 8.3% | 1.251 m | 1.400 m | 16.7% | 0.0% | 1.476 m |
| `odom_norm` | 56.2% | 0.513 m | 0.155 m | 87.5% | 25.0% | 0.508 m |
| `odom_norm_early` | 68.8% | 0.286 m | 0.131 m | **95.8%** | 41.7% | 0.304 m |
| `odom_infonce` | 72.9% | 0.305 m | 0.133 m | 83.3% | 62.5% | 0.197 m |
| `odom_coarse_fine` | 79.2% | 0.258 m | 0.110 m | 93.8% | 64.6% | 0.208 m |
| `odom_graded_infonce` | **80.2%** | **0.203 m** | **0.105 m** | 93.8% | **66.7%** | **0.160 m** |

Takeaways:
- Neither cue works on its own. Odometry drift leaves the agent outside the success radius, and visual-only homing from about 1.6 m starts outside the visual catchment.
- Under clean appearance, the pixel handoff variants are about as good as the neural ones.
- Under `combined` exposure and occlusion perturbations, raw-pixel matching degrades badly. The compact 256 B neural descriptors stay reliable, and the graded encoder gives the best success rate and median error.

## Showcase scene replays

The showcase uses scene 604, `moderate` odometry noise, the `combined` appearance condition, and a 3° compass std. Every strategy runs from the same outbound route and the same perturbation seed.

| Strategy | Result | Final error | GIF | Interactive replay |
| --- | --- | ---: | --- | --- |
| `odometry_only` | Fail | 0.367 m | [GIF](assets/odometry_only.gif) | [HTML](replays/odometry_only.html) |
| `visual_only_infonce` | Fail | 1.582 m | [GIF](assets/visual_only_infonce.gif) | [HTML](replays/visual_only_infonce.html) |
| `odom_norm` | Fail | 0.805 m | [GIF](assets/odom_norm.gif) | [HTML](replays/odom_norm.html) |
| `odom_norm_early` | Fail | 0.805 m | [GIF](assets/odom_norm_early.gif) | [HTML](replays/odom_norm_early.html) |
| `odom_infonce` | Pass | 0.163 m | [GIF](assets/odom_infonce.gif) | [HTML](replays/odom_infonce.html) |
| `odom_coarse_fine` | Pass | 0.163 m | [GIF](assets/odom_coarse_fine.gif) | [HTML](replays/odom_coarse_fine.html) |
| `odom_graded_infonce` | Pass | 0.162 m | [GIF](assets/odom_graded_infonce.gif) | [HTML](replays/odom_graded_infonce.html) |

[Synchronized comparison (HTML)](replays/comparison.html)

Each replay shows:
- phase labels (Outbound Foraging → Odometry Return → Handoff Point → Coarse/Fine Visual Homing);
- the true trajectory and the dead-reckoned trajectory (amber);
- the handoff and coarse-to-fine switch markers;
- a strip comparing the current panorama with the home panorama.

The HTML replays are standalone files. Download one and open it in a browser to scrub, step, and jump between phases.

## Beyond `probe4` and `klinotaxis`: 4 Bio-Inspired Movement & Memory Extensions

In addition to `probe4` (4-way out-and-back `+` crosshairs) and `klinotaxis` (1D forward weaving), four forward-only and multi-snapshot mechanisms eliminate backward probing while dramatically improving perturbed homing accuracy:

1. **Idea 1 — `tropotaxis` (`tropotaxis_home`)**: Forward-only rotational 3-point triangle/arc scanning combined with bilateral (`±0.28 rad`) azimuthal steering (zero backward steps).
2. **Idea 2 — `vector` (`vector_home` + `AzimuthalVectorNet`)**: 1-shot 2D home-bearing and radial distance prediction directly from the `32`-bin circular azimuthal feature rings of `GradedInfoNCEEncoder` (`models/level2/azimuth-vector-seed-0.pt`, `10.5°` median angular error on `clean`, `13.5°` on `combined`), walking in a smooth, direct curve into the nest with adaptive step length.
3. **Idea 3 — `simplex` (`simplex_home`)**: Forward-only 3-point triangular 2D plane gradient estimation over sliding local odometry vertices with azimuthal regularization and best-vertex recovery.
4. **Idea 4 — `odom_breadcrumbs_graded` (`breadcrumb_return`)**: Drops up to 3 compact `256 B` route snapshots (`1,024 B` total including home) every `0.45 m` outbound, re-anchoring odometry drift on intermediate breadcrumbs via visual shortcuts or drift recovery.
5. **Idea 5 — Self-Supervised Learning Walk (`collect_learning_walk_pairs`, `execute_learning_walk`, `odom_learning_walk`)**:
   - **Self-supervised training (`supervision="learning_walk"`)**: Instead of training `AzimuthalVectorNet` with oracle ground-truth `true_pose` displacements, the ant executes short 3-step physical learning walks under `moderate` odometry drift (`pi_teacher_median_deg = 3.24°`, radial MAE `0.068 m`) and trains **100% on its own noisy short-range `obs.odometry` labels**, achieving **`10.35°` clean** and **`13.98°` combined** median validation angular error against true home vectors.
   - **Live in-episode Phase 0 Learning Walk (`odom_learning_walk`)**: At `t = 0..8` ([GIF](controllers_showcase/learning_walk/replay.gif) · [HTML](controllers_showcase/learning_walk/replay.html)), the ant executes a 4-petal learning walk (`0.18 m` radius, magenta) around the nest entrance to fit an online nest-specific ridge calibrator from its own short-range `obs.odometry` before departing on the `2.40 m` foraging trip (`0.039 m` final error on Scene 604; `84.4%` success / `0.080 m` median error across all 96 held-out episodes).

![Movement patterns compared side-by-side on Scene 604](controllers_showcase/comparison.gif)

### Held-out Level 3 benchmark across movement controllers (96 episodes/variant, scenes `600..611`)

| Variant | Strategy | Controller | Overall Success | Median Error | Mean Steps | Mean Path | `clean` Success | `combined` Success | `combined` Median |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline `+` probing | `odom_graded_infonce` | `probe4` | 80.2% | 0.105 m | 64.2 | 10.23 m | 93.8% | 66.7% | 0.160 m |
| Baseline 1D weave | `odom_graded_infonce` | `klinotaxis` | 55.2% | 0.223 m | 40.2 | 5.21 m | 70.8% | 39.6% | 0.285 m |
| **Idea 1: Rotational arc scan** | `odom_graded_infonce` | `tropotaxis` | **93.8%** | 0.149 m | 47.4 | 5.97 m | **100.0%** | **87.5%** | 0.163 m |
| **Idea 2: 1-shot azimuthal vector (self-supervised)** | `odom_graded_infonce` | `vector` | **96.9%** | **0.079 m** | **32.5** | **4.91 m** | **95.8%** | **97.9%** | **0.078 m** |
| **Idea 3: 3-point triangular simplex** | `odom_graded_infonce` | `simplex` | **96.9%** | 0.145 m | 40.9 | 5.49 m | **100.0%** | **93.8%** | 0.175 m |
| **Idea 4: Route breadcrumbs + `probe4`** | `odom_breadcrumbs_graded` | `probe4` | 75.0% | 0.113 m | 66.0 | 10.49 m | 91.7% | 58.3% | 0.198 m |
| **Ideas 2 + 4: Route breadcrumbs + `vector`** | `odom_breadcrumbs_graded` | `vector` | **96.9%** | **0.082 m** | 33.9 | 4.95 m | **100.0%** | **93.8%** | **0.093 m** |
| **Idea 5: Live Phase 0 Learning Walk + `vector`** | `odom_learning_walk` | `vector` | **84.4%** | **0.080 m** | 56.3 | 7.82 m | 83.3% | **85.4%** | **0.086 m** |

[Interactive side-by-side controller comparison (HTML)](controllers_showcase/comparison.html) · [Live Phase 0 Learning Walk Replay (HTML)](controllers_showcase/learning_walk/replay.html)

## Scaling Up: `12 m × 12 m` Cluttered Arena & `6.0 m` Outbound Foraging Route

When the arena is scaled to `12.0 m × 12.0 m` (`32` pillars, `cluttered_interior=True`) and the outbound foraging walk is extended to `30` steps of `0.20 m` (`6.0 m` outbound path, `~3.8 m` Euclidean displacement from home), two distinct failure modes emerge across 48 held-out episodes (scenes `600..611`, `moderate` + `heavy` noise, `clean` + `combined` perturbations, `3°` compass std):

1. **Idiothetic (leg-turn summation) path integration collapses (`0.0%` success, `2.93 m` median error):** Over 30+ steps, systematic heading bias (`0.025–0.035 rad/step`) rotates `odometry.yaw` past `54°–90°`, curling the dead-reckoned trajectory far outside the nest's visual catchment basin.
2. **Compass-stabilized path integration ($\Delta s_t \cos\theta_{\text{compass}}, \Delta s_t \sin\theta_{\text{compass}}$) + Multi-Snapshot Breadcrumbs reaches `100.0%` success:** Integrating noisy step lengths along the sky compass bounds return drift to `~0.4–0.9 m` (`4.2%` success without vision), where single-snapshot `vector` homing reaches **`87.5%` success (`0.077 m` median error)** and **Multi-Snapshot Route Breadcrumbs (`11 × 256 B = 2.8 KB`) + `vector` reaches `100.0%` success (`48 / 48` episodes, `0.066 m` median error)**.

![12m Arena / 6.0m Route comparison](long_range_showcase/comparison.gif)

| Long-Range Method (`12 m` Arena, `6.0 m` Route) | Snapshots | Overall Success | Median Error | Mean Steps | `clean` Success | `combined` Success | `combined` Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Idiothetic PI + `vector` (no compass PI) | 1 (`256 B`) | 0.0% | 2.930 m | 90.5 | 0.0% | 0.0% | 2.851 m |
| 2. Compass PI Only (no vision) | 0 (`0 B`) | 4.2% | 2.131 m | 44.5 | 4.2% | 4.2% | 2.131 m |
| 3. Compass PI + Normalized Pixels (`probe4`) | 1 (`49 KB`) | 75.0% | 0.069 m | 94.4 | 79.2% | 70.8% | 0.083 m |
| 4. Compass PI + Graded InfoNCE (`probe4`) | 1 (`256 B`) | 83.3% | 0.092 m | 95.5 | 83.3% | 83.3% | 0.087 m |
| 5. Compass PI + Graded InfoNCE (`simplex`) | 1 (`256 B`) | 85.4% | 0.135 m | 80.0 | 87.5% | 83.3% | 0.138 m |
| 6. Compass PI + Graded InfoNCE (1-Snap `vector`) | 1 (`256 B`) | 87.5% | 0.077 m | **74.5** | 87.5% | 87.5% | 0.085 m |
| **7. Compass PI + Route Breadcrumbs + `vector`** | **11 (`2.8 KB`)** | **100.0%** | **0.066 m** | 112.3 | **100.0%** | **100.0%** | **0.091 m** |

[Interactive 12 m Arena / 6.0 m Route Comparison (HTML)](long_range_showcase/comparison.html)

## Lazy Hybrid Model (`odom_lazy_hybrid`) Across 4 Terrains

Combining **Method 6** (fast beeline Compass-PI shortcut + 1-shot `vector` homing) and **Method 7** (route breadcrumbs + obstacle corridor recovery), `lazy_hybrid_return` (`odom_lazy_hybrid`) walks the direct Compass-PI chord toward `(0, 0)` without detouring through intermediate waypoints when the path is clear, and activates the stored breadcrumb corridor only when an interior pillar blocks the direct chord:

![Lazy Hybrid model across 4 terrains (minimal UI)](terrains_showcase/comparison.gif)

| Terrain | Arena & Landmarks | Outbound Route | Overall Success (`48` eps) | Median Error | Mean Homing Steps | Scene 604 (`heavy` + `combined`) | Minimal Replay |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **Salt Pan (6m)** | `6 m × 6 m`, `7` sparse pillars, open interior | `2.8 m` (`14` steps) | **95.8%** (`46/48`) | **0.065 m** | **21.5** | **0.210 m** | [GIF](terrains_showcase/salt_pan/comparison.gif) · [HTML](terrains_showcase/salt_pan/comparison.html) |
| **Scrubland (6m)** | `6 m × 6 m`, `16` pillars, open interior | `3.2 m` (`16` steps) | **97.9%** (`47/48`) | **0.074 m** | **21.1** | **0.118 m** | [GIF](terrains_showcase/scrubland/comparison.gif) · [HTML](terrains_showcase/scrubland/comparison.html) |
| **Dense Clutter (8m)** | `8 m × 8 m`, `28` pillars, cluttered interior | `4.0 m` (`20` steps) | **93.8%** (`45/48`) | **0.061 m** | **36.6** | **0.143 m** | [GIF](terrains_showcase/dense_clutter/comparison.gif) · [HTML](terrains_showcase/dense_clutter/comparison.html) |
| **Labyrinth (12m)** | `12 m × 12 m`, `36` pillars, cluttered interior | `7.0 m` (`35` steps) | **91.7%** (`44/48`) | **0.060 m** | **61.4** | **0.052 m** | [GIF](terrains_showcase/labyrinth/comparison.gif) · [HTML](terrains_showcase/labyrinth/comparison.html) |

[Interactive 4-Terrain Minimal Grid (HTML)](terrains_showcase/comparison.html)

## Long-Range Desert-Ant Scaling: `12 m → 36 m` Arenas & `7 m → 28 m` Routes

In `18 m – 36 m` cluttered arenas (`54 – 108` pillars, `12 m – 28 m` outbound walks), pure shortcut dead-reckoning accumulates `1.17 m – 2.19 m` of pedometer drift — outside the nest's `~1.0 m` visual catchment basin (`39.6%` success at `36 m`). Adding the two long-range survival mechanisms of real *Cataglyphis* and *Melophorus* desert ants restores high success all the way to `36 m`:

1. **Route-Corridor Visual Re-Anchoring (`> 4.2 m` turnaround):** Follows spaced outbound corridor breadcrumbs (`~1.65 m` intervals) and periodically locks onto familiar route snapshots (`~2.75 m` intervals plus inner nest-approach crumbs `W_2, W_1`) with an incremental-drift sanity gate (`<= 1.75 m`) to reset accumulated pedometer drift without perceptual-aliasing jumps.
2. ***Cataglyphis* Systematic Expanding Search Spiral (`search_spiral`):** Whenever fine visual homing at `(0, 0)` does not confirm a true nest match, sweeps outward from `(0, 0)` in an Archimedean spiral (`0.42 m → 3.00 m`) monitoring `home_rgb` and inner breadcrumbs `W_1, W_2` until intersecting the nest's catchment basin.

![Scaling limits showcase (12m to 36m arenas, 7m to 28m routes)](scaling_limits_showcase/comparison.gif)

| Scale Tier | Arena & Pillars | Outbound Route | Turnaround Drift | Shortcut Only Success | **+ Corridor Re-Anchor & Search Spiral** | **Median Error** | **`P90` Error** | **Scene 604 (`heavy`+`combined`)** | Minimal Replay |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Tier 1: `12m \| 7m Route`** | `12 m × 12 m`, `36` pillars | `7.0 m` (`35` steps) | `0.55 m` | 91.7% (`0.060 m`) | **89.6%** (`43/48`) | **0.058 m** | `0.371 m` | **0.035 m** | [GIF](scaling_limits_showcase/12m/comparison.gif) · [HTML](scaling_limits_showcase/12m/comparison.html) |
| **Tier 2: `18m \| 12m Route`** | `18 m × 18 m`, `54` pillars | `12.0 m` (`60` steps) | `1.17 m` | 58.3% (`P90 1.87 m`) | **87.5%** (`42/48`) | **0.082 m** | **0.231 m** | **0.112 m** | [GIF](scaling_limits_showcase/18m/comparison.gif) · [HTML](scaling_limits_showcase/18m/comparison.html) |
| **Tier 3: `24m \| 18m Route`** | `24 m × 24 m`, `72` pillars | `18.0 m` (`90` steps) | `1.28 m` | 66.7% (`P90 2.49 m`) | **93.8%** (`45/48`) | **0.084 m** | **0.189 m** | **0.013 m** | [GIF](scaling_limits_showcase/24m/comparison.gif) · [HTML](scaling_limits_showcase/24m/comparison.html) |
| **Tier 4: `36m \| 28m Route`** | `36 m × 36 m`, `108` pillars | `28.0 m` (`140` steps) | `2.19 m` | 39.6% (`Med 1.18 m`) | **83.3%** (`40/48`) | **0.083 m** | `2.342 m` | **0.012 m** | [GIF](scaling_limits_showcase/36m/comparison.gif) · [HTML](scaling_limits_showcase/36m/comparison.html) |

[Interactive Scaling-Limits Minimal Grid (HTML)](scaling_limits_showcase/comparison.html)

## Reproducing

```bash
# Showcase bundle: per-strategy replays plus comparison.{gif,png,html,json}
.venv/bin/python -m ant_homing compare --seed 604 --noise-preset moderate \
  --condition combined --compass-std-deg 3.0 --max-frames 64 --output artifacts/level3/showcase

# Single-strategy replay (supports --controller {probe4,klinotaxis,tropotaxis,simplex,vector})
.venv/bin/python -m ant_homing demo --method odom_lazy_hybrid --controller vector --seed 604 \
  --noise-preset heavy --condition combined --compass-std-deg 3.0 --output artifacts/level3/demo

# Held-out benchmark (about 10 minutes on 2 CPUs)
OMP_NUM_THREADS=1 .venv/bin/python -m ant_homing.level3.experiment \
  --noise-presets moderate,heavy --conditions clean,combined --compass-stds-deg 0,3 \
  --output artifacts/level3/benchmark
```


