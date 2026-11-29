# Level 2 local homing & Graded InfoNCE

Level 2 characterizes visual familiarity catchment basins (Stage 2A, held-out scenes `500..511`) and closed-loop local homing controllers (Stage 2B) across `clean`, `exposure`, `occlusion`, and `combined` appearance perturbations, compass noise, and interior clutter, and introduces **Level 2.5 (`GradedInfoNCEEncoder`)** to combine compact `256 B` neural descriptors with smooth radial gradients and fine azimuthal resolution.

## Level 2.5: `GradedInfoNCEEncoder` (`ant_homing.level2.graded_infonce`)

`GradedInfoNCEEncoder` (`43,388` parameters, `64D` unit-norm float32 descriptor = `256 B`) addresses Level 1 InfoNCE's coarse `8`-bin spatial pooling and flat inner-basin plateau:

- **Intrinsic affine exposure invariance:** Per-channel spatial standardization across `(H, W)` (`clamp(-3.5, 3.5)`) cancels uniform brightness, contrast, and per-channel white-balance shifts before convolution.
- **Exact $360^\circ$ circular geometry & `32` azimuthal bins:** Circular horizontal padding (`'circular'` on $W$, `'replicate'` on $H$) with `[1, 2, 1] / 4` circular horizontal anti-aliasing preserves `32` compass bins ($11.25^\circ/\text{bin}$, $4\times$ finer than Level 1) fused with multi-scale `conv1` and opponent-color (`L, RG, BY`) skips.
- **Multi-radius graded objective:** Trained for `24` epochs (`AdamW`, `lr = 2e-3`, cosine schedule) on concentric place rings ($r = 0$, $v_1 \in [0.04, 0.10]\text{ m}$, $v_2 \in [0.15, 0.25]\text{ m}$, $v_3 \in [0.35, 0.55]\text{ m}$ across train scenes `0..23`) combining symmetric InfoNCE ($\tau = 0.1$), concentric + outer-shell margin ranking ($m_{12} = 0.08, m_{23} = 0.15$), and Huber calibration toward $d_{\text{target}}(r) = 1.20\min(r, 0.60) + 0.60\,\text{clamp}(r - 0.60, 0.0, 1.60)$.

### Saved Level 2 checkpoints ([`models/level2/manifest.json`](../../models/level2/manifest.json))

| Seed | Checkpoint | Epoch | Val Recall@1 | Val AUROC | Unfamiliar FPR | Radial Monotonicity | Threshold ($d^2$) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `models/level2/graded-infonce-seed-0.pt` | 16 | 100.00% | 0.9987 | 0.00% | 94.79% | `0.3892` |
| 1 | `models/level2/graded-infonce-seed-1.pt` | 16 | 100.00% | 0.9988 | 0.00% | 95.57% | `0.3650` |
| 2 | `models/level2/graded-infonce-seed-2.pt` | 17 | 99.87% | 0.9979 | 0.52% | 94.79% | `0.3693` |

## Stage 2A: Static catchment sweep (scenes `500..511`, $0.05\text{–}1.50\text{ m}$)

| Method | Cache / Ref | Condition | Probe Improvement | Mean Cosine Alignment | Improvement @ $0.30\text{ m}$ | $R_{50}$ (m) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| **Normalized Pixels** | 49,152 B | `clean` | **82.7%** | **0.895** | **100.0%** | 1.50 |
| **InfoNCE CNN** (Level 1) | 256 B | `clean` | 76.7% | 0.749 | 95.3% | 1.50 |
| **Graded InfoNCE** (Level 2.5) | 256 B | `clean` | 77.6% | 0.787 | 99.5% | 1.50 |
| **Normalized Pixels** | 49,152 B | `combined` | 35.7% | 0.160 | 45.3% | 0.00 |
| **InfoNCE CNN** (Level 1) | 256 B | `combined` | 51.2% | 0.469 | 58.9% | **1.50** |
| **Graded InfoNCE** (Level 2.5) | 256 B | `combined` | **57.7%** | **0.583** | **78.6%** | **1.50** |

## Stage 2B: Closed-loop local homing (`0.20–1.00 m` off-grid starts)

Two sensor-isolated controllers operate strictly through `AgentInterface`:
- **`probe4` (`probe4_home`):** 4-direction cardinal physical probing ($+0.15\text{ m}$ / $-0.15\text{ m}$).
- **`klinotaxis` (`klinotaxis_home`):** Forward-only ($+0.075\text{ m}$) weaving trajectory-gradient descent with 4-way $+\pi/2$ collision recovery.

| Method | Controller | `clean` Success | `clean` Median Error | `combined` Success | `combined` Median Error |
| --- | --- | ---: | ---: | ---: | ---: |
| **Normalized Pixels** | `probe4` | 81.7% | **0.044 m** | 20.0% | 0.469 m |
| **InfoNCE CNN** | `probe4` | 77.5% | 0.082 m | 40.0% | 0.295 m |
| **Graded InfoNCE** | `probe4` | **85.0%** | 0.047 m | **50.8%** | **0.196 m** |
| **Normalized Pixels** | `klinotaxis` | **73.3%** | **0.155 m** | 10.0% | 0.701 m |
| **InfoNCE CNN** | `klinotaxis` | 48.3% | 0.260 m | 13.3% | 0.587 m |
| **Graded InfoNCE** | `klinotaxis` | 58.3% | 0.196 m | **19.2%** | **0.494 m** |

## Reproducing Level 2 & Level 2.5

```bash
.venv/bin/python -m ant_homing.level2.graded_infonce train --output artifacts/level2/graded-training
.venv/bin/python -m ant_homing.level2.experiment catchment --condition combined --output artifacts/level2/catchment
.venv/bin/python -m ant_homing.level2.experiment homing --conditions clean,combined --output artifacts/level2/homing
```
