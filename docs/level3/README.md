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

## Reproducing

```bash
# Showcase bundle: per-strategy replays plus comparison.{gif,png,html,json}
.venv/bin/python -m ant_homing compare --seed 604 --noise-preset moderate \
  --condition combined --compass-std-deg 3.0 --max-frames 64 --output artifacts/level3/showcase

# Single-strategy replay
.venv/bin/python -m ant_homing demo --method odom_graded_infonce --seed 604 \
  --noise-preset moderate --condition combined --compass-std-deg 3.0 --output artifacts/level3/demo

# Held-out benchmark (about 10 minutes on 2 CPUs)
OMP_NUM_THREADS=1 .venv/bin/python -m ant_homing.level3.experiment \
  --noise-presets moderate,heavy --conditions clean,combined --compass-stds-deg 0,3 \
  --output artifacts/level3/benchmark
```
