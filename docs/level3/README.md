# Stage 3: Combined Path Integration & Long-Range Cluttered Recovery

Stage 3 (`ant_homing.level3`) evaluates how visual homing and sparse route memory correct cumulative dead-reckoning drift across closed-loop foraging round trips. The agent forages outbound, then returns using drifting odometry and stored panoramic views. All controllers act exclusively through `AgentInterface` and never read `true_pose`.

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
| `odom_graded_infonce` | Odometry with an early handoff on graded InfoNCE (0.90× threshold), then graded-descriptor visual homing. |

Early handoff only triggers when the dead-reckoned distance is 1.20 m or less.

## Results (held-out scenes 600–611)

Each strategy runs 96 episodes: 12 scenes × noise {`moderate`, `heavy`} × condition {`clean`, `combined`} × compass std {0°, 3°}.

| Strategy | Success | Mean error | Median error | `clean` | `combined` | `combined` median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `odometry_only` | 4.2% | 1.854 m | 2.081 m | 4.2% | 4.2% | 2.085 m |
| `visual_only_infonce` | 8.3% | 1.251 m | 1.400 m | 16.7% | 0.0% | 1.476 m |
| `odom_norm` | 56.2% | 0.513 m | 0.155 m | 87.5% | 25.0% | 0.508 m |
| `odom_norm_early` | 68.8% | 0.286 m | 0.131 m | 95.8% | 41.7% | 0.304 m |
| `odom_infonce` | 72.9% | 0.305 m | 0.133 m | 83.3% | 62.5% | 0.197 m |
| `odom_coarse_fine` | 79.2% | 0.258 m | 0.110 m | 93.8% | 64.6% | 0.208 m |
| `odom_graded_infonce` | 80.2% | 0.203 m | 0.105 m | 93.8% | 66.7% | 0.160 m |

Neither cue suffices alone. Odometry drift leaves the agent outside the success radius, and visual-only homing from about 1.6 m starts outside the visual catchment. Under clean appearance, pixel and neural handoffs perform similarly; under `combined` perturbations raw-pixel matching degrades sharply while the 256 B graded descriptor remains reliable.

## Local controllers

The final visual stage can use any of five controllers (`--controller`): `probe4` (four-way out-and-back probing), `klinotaxis` (one-dimensional forward weaving), `tropotaxis` (forward-only three-point arc scan with ±0.28 rad bilateral steering), `simplex` (three-point triangular gradient estimate over recent odometry vertices) and `vector` (`AzimuthalVectorNet`, which regresses the home bearing and distance from the 32-bin azimuthal ring of the graded descriptor; `models/level2/azimuth-vector-seed-0.pt`). The vector network is trained from the agent's own noisy short-range odometry during learning walks (median angular error 10.35° clean, 13.98° combined). `odom_learning_walk` additionally performs a four-petal learning walk (0.18 m radius) at the nest before departure to fit a nest-specific calibrator. `odom_breadcrumbs_graded` stores up to three 256 B route snapshots (1,024 B with home) at 0.45 m spacing and uses them to re-anchor odometry.

| Strategy | Controller | Success | Median error | Mean steps | Mean path | `clean` | `combined` | `combined` median |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `odom_graded_infonce` | `probe4` | 80.2% | 0.105 m | 64.2 | 10.23 m | 93.8% | 66.7% | 0.160 m |
| `odom_graded_infonce` | `klinotaxis` | 55.2% | 0.223 m | 40.2 | 5.21 m | 70.8% | 39.6% | 0.285 m |
| `odom_graded_infonce` | `tropotaxis` | 93.8% | 0.149 m | 47.4 | 5.97 m | 100.0% | 87.5% | 0.163 m |
| `odom_graded_infonce` | `vector` | 96.9% | 0.079 m | 32.5 | 4.91 m | 95.8% | 97.9% | 0.078 m |
| `odom_graded_infonce` | `simplex` | 96.9% | 0.145 m | 40.9 | 5.49 m | 100.0% | 93.8% | 0.175 m |
| `odom_breadcrumbs_graded` | `probe4` | 75.0% | 0.113 m | 66.0 | 10.49 m | 91.7% | 58.3% | 0.198 m |
| `odom_breadcrumbs_graded` | `vector` | 96.9% | 0.082 m | 33.9 | 4.95 m | 100.0% | 93.8% | 0.093 m |
| `odom_learning_walk` | `vector` | 84.4% | 0.080 m | 56.3 | 7.82 m | 83.3% | 85.4% | 0.086 m |

## Scaling to larger arenas

In a 12 m arena (32 pillars, 6.0 m outbound route, 48 held-out episodes) idiothetic path integration fails completely (0.0%, 2.93 m median error): systematic heading bias rotates the yaw estimate by 54°–90° over 30 steps. Integrating step lengths along the sky compass bounds the drift to roughly 0.4–0.9 m.

| Method | Snapshots | Success | Median error | Mean steps | `clean` | `combined` | `combined` median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Idiothetic PI + `vector` | 1 (256 B) | 0.0% | 2.930 m | 90.5 | 0.0% | 0.0% | 2.851 m |
| Compass PI only | 0 | 4.2% | 2.131 m | 44.5 | 4.2% | 4.2% | 2.131 m |
| Compass PI + normalized pixels (`probe4`) | 1 (49 KB) | 75.0% | 0.069 m | 94.4 | 79.2% | 70.8% | 0.083 m |
| Compass PI + graded InfoNCE (`probe4`) | 1 (256 B) | 83.3% | 0.092 m | 95.5 | 83.3% | 83.3% | 0.087 m |
| Compass PI + graded InfoNCE (`simplex`) | 1 (256 B) | 85.4% | 0.135 m | 80.0 | 87.5% | 83.3% | 0.138 m |
| Compass PI + graded InfoNCE (`vector`) | 1 (256 B) | 87.5% | 0.077 m | 74.5 | 87.5% | 87.5% | 0.085 m |
| Compass PI + route breadcrumbs + `vector` | 11 (2.8 KB) | 100.0% | 0.066 m | 112.3 | 100.0% | 100.0% | 0.091 m |

## Lazy hybrid model across terrains

`odom_lazy_hybrid` (`lazy_hybrid_return`) walks the direct compass-PI chord toward the origin and consults the stored breadcrumb corridor only when an interior pillar blocks the chord. It is evaluated on four terrains (48 episodes each); the last column is scene 604 (`heavy`, `combined`).

![Lazy hybrid across four terrains](assets/terrains.gif)

| Terrain | Arena | Route | Success | Median error | Mean steps | Scene 604 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Salt pan | 6 m, 7 pillars, open | 2.8 m | 95.8% (46/48) | 0.065 m | 21.5 | 0.210 m |
| Scrubland | 6 m, 16 pillars, open | 3.2 m | 97.9% (47/48) | 0.074 m | 21.1 | 0.118 m |
| Dense clutter | 8 m, 28 pillars | 4.0 m | 93.8% (45/48) | 0.061 m | 36.6 | 0.143 m |
| Labyrinth | 12 m, 36 pillars | 7.0 m | 91.7% (44/48) | 0.060 m | 61.4 | 0.052 m |

## Scaling limits (12–36 m)

Beyond 18 m, pure shortcut dead reckoning accumulates 1.2–2.2 m of drift, which exceeds the nest's roughly 1 m visual catchment (39.6% success at 36 m). Two mechanisms borrowed from *Cataglyphis* and *Melophorus* restore performance:

1. **Route-corridor re-anchoring.** The agent locks onto familiar corridor snapshots (about 1.65 m and 2.75 m spacing, plus inner approach crumbs) to reset accumulated drift. A 1.75 m incremental-drift gate rejects perceptual-aliasing jumps.
2. **Systematic search spiral** (`search_spiral`). When fine homing at the origin does not confirm the nest, the agent sweeps an Archimedean spiral (0.42–3.00 m) until the nest catchment is found.

![Scaling limits from 12 m to 36 m](assets/scaling-limits.gif)

| Arena | Route | Turnaround drift | Shortcut only | With re-anchoring + spiral | Median error | P90 error | Scene 604 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 m, 36 pillars | 7 m | 0.55 m | 91.7% | 89.6% (43/48) | 0.058 m | 0.371 m | 0.035 m |
| 18 m, 54 pillars | 12 m | 1.17 m | 58.3% | 87.5% (42/48) | 0.082 m | 0.231 m | 0.112 m |
| 24 m, 72 pillars | 18 m | 1.28 m | 66.7% | 93.8% (45/48) | 0.084 m | 0.189 m | 0.013 m |
| 36 m, 108 pillars | 28 m | 2.19 m | 39.6% | 83.3% (40/48) | 0.083 m | 2.342 m | 0.012 m |

## Reproducing

```bash
# Per-strategy replays plus comparison.{gif,png,html,json}
.venv/bin/python -m ant_homing compare --seed 604 --noise-preset moderate \
  --condition combined --compass-std-deg 3.0 --max-frames 64 --output artifacts/level3/showcase

# Single replay (--controller {probe4,klinotaxis,tropotaxis,simplex,vector})
.venv/bin/python -m ant_homing demo --method odom_lazy_hybrid --controller vector --seed 604 \
  --noise-preset heavy --condition combined --compass-std-deg 3.0 --output artifacts/level3/demo

# Held-out benchmark (about 10 minutes on 2 CPUs)
OMP_NUM_THREADS=1 .venv/bin/python -m ant_homing.level3.experiment \
  --noise-presets moderate,heavy --conditions clean,combined --compass-stds-deg 0,3 \
  --output artifacts/level3/benchmark
```
