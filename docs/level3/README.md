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

## Reproducing

```bash
# Showcase bundle: per-strategy replays plus comparison.{gif,png,html,json}
.venv/bin/python -m ant_homing compare --seed 604 --noise-preset moderate \
  --condition combined --compass-std-deg 3.0 --max-frames 64 --output artifacts/level3/showcase

# Single-strategy replay (supports --controller {probe4,klinotaxis,tropotaxis,simplex,vector})
.venv/bin/python -m ant_homing demo --method odom_graded_infonce --controller vector --seed 604 \
  --noise-preset moderate --condition combined --compass-std-deg 3.0 --output artifacts/level3/demo

# Held-out benchmark (about 10 minutes on 2 CPUs)
OMP_NUM_THREADS=1 .venv/bin/python -m ant_homing.level3.experiment \
  --noise-presets moderate,heavy --conditions clean,combined --compass-stds-deg 0,3 \
  --output artifacts/level3/benchmark
```
