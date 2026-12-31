# Stage 2: Catchment Geometry, Graded InfoNCE & Self-Supervised Vector Homing

Stage 2 characterizes visual familiarity catchment basins (Stage 2A, held-out scenes `500..511`) and closed-loop local homing controllers (Stage 2B) across `clean`, `exposure`, `occlusion`, and `combined` appearance perturbations, compass jitter, and interior clutter. It introduces two compact neural modules stored in [`models/level2/`](../../models/level2/):

1. **`GradedInfoNCEEncoder` (`ant_homing.level2.graded_infonce`):** `43,388` parameters (`169.5 KB`), `256 B` unit familiarity descriptor (`64D` float32) plus `1,792 B` (`14 x 32` float32) azimuthal feature ring.
2. **`AzimuthalVectorNet` (`ant_homing.level2.azimuth_vector`):** `12,123` parameters (`47.4 KB`), single-pass 1-shot homeward direction and distance predictor trained completely self-supervised from 3-step exploratory learning walks.

---

## 1. Distance-Graded 360° Encoder (`GradedInfoNCEEncoder`)

`GradedInfoNCEEncoder` resolves baseline InfoNCE's coarse 8-bin horizontal pooling and flat inner-catchment similarity plateau through three architectural choices and a graded radial objective:

- **Intrinsic Per-Channel Exposure Invariance:** Spatial standardization across $(H, W)$ per RGB channel (`clamp(-3.5, 3.5)`) removes uniform brightness, contrast, and per-channel color-tint shifts prior to feature extraction.
- **Exact $360^\circ$ Circular Equivariance & 32 Azimuthal Bins:** Circular horizontal padding (`'circular'` on $W$, `'replicate'` on $H$) with `[1, 2, 1] / 4` circular low-pass anti-aliasing and height-first strides $(2, 1) \to (2, 2) \to (2, 2)$ preserves **32 azimuthal compass bins** ($11.25^\circ/\text{bin}$, $4\times$ finer than Stage 1), fused with early spatial and opponent-color (`L, RG, BY`) skips into a `(14, 32)` azimuthal ring $\mathbf{F}(x)$.
- **Multi-Radius Graded Objective:** Trained for `24` epochs (`AdamW`, `lr = 2e-3`, cosine annealing) across concentric place shells ($r = 0$, $v_1 \in [0.04, 0.10]\text{ m}$, $v_2 \in [0.15, 0.25]\text{ m}$, $v_3 \in [0.35, 0.55]\text{ m}$ on train scenes `0..23`) summing symmetric InfoNCE ($\tau = 0.1$), concentric ring-ordering hinge margins ($m_{12} = 0.08, m_{23} = 0.15$), and Huber calibration toward $d_{\text{target}}(r) = 1.20\min(r, 0.60) + 0.60\,\text{clamp}(r - 0.60, 0.0, 1.60)$.

---

## 2. Self-Supervised 1-Shot Vector Homing (`AzimuthalVectorNet`)

Classical local homing (`probe4`) physically steps $\pm 0.15\text{ m}$ out-and-back along four cardinal axes to estimate the descriptor descent direction, roughly doubling travel distance and exposing each probe to independent per-step sensor noise.

`AzimuthalVectorNet` predicts the homeward unit bearing and range $(\hat{v}_x, \hat{v}_y, \hat{r})$ in **one forward pass** (`0.21 ms` on a single CPU core) without physical probing:

- **69-Channel Azimuthal Pair Tensor (`69 x 32`):** Stacks four `14 x 32` elementwise ring comparisons $[\mathbf{F}_{\text{cur}}, \mathbf{F}_{\text{ref}}, \mathbf{F}_{\text{cur}} - \mathbf{F}_{\text{ref}}, \mathbf{F}_{\text{cur}} \odot \mathbf{F}_{\text{ref}}]$ (56 channels), 9 circular cross-correlations across horizontal bin lags $\ell \in \{-4,\dots,4\}$ capturing tangential landmark bearing shifts, and 4 compass harmonics $[\cos\phi_b, \sin\phi_b, \cos 2\phi_b, \sin 2\phi_b]$ encoding global bin azimuth.
- **Circular 1D CNN Head:** Three circular `Conv1d` + `GroupNorm` + `SiLU` residual blocks (`hidden_channels = 24`) pooled via mean and compass-harmonic projections into an MLP outputting L2-normalized $(\hat{v}_x, \hat{v}_y)$ and `softplus` range $\hat{r}$.
- **Self-Supervised 3-Step Learning Walks:** Mirrors desert-ant learning walks by executing short 3-step exploratory loops around the nest under noisy odometry ($3.24^\circ$ median angular teacher drift, $0.068\text{ m}$ range MAE) and regressing against its own short-horizon sky-compass path-integration displacement—requiring **zero external ground-truth pose labels**.

---

## 3. Saved Checkpoints ([`models/level2/manifest.json`](../../models/level2/manifest.json))

### `GradedInfoNCEEncoder` (`43,388` params)

| Seed | Checkpoint | Epoch | Val Recall@1 | Val AUROC | Unfamiliar FPR | Radial Monotonicity | Threshold ($d^2$) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `models/level2/graded-infonce-seed-0.pt` | 16 | 100.00% | 0.9987 | 0.00% | 94.79% | `0.3892` |
| 1 | `models/level2/graded-infonce-seed-1.pt` | 16 | 100.00% | 0.9988 | 0.00% | 95.57% | `0.3650` |
| 2 | `models/level2/graded-infonce-seed-2.pt` | 17 | 99.87% | 0.9979 | 0.52% | 94.79% | `0.3693` |

### `AzimuthalVectorNet` (`12,123` params, `learning_walk` self-supervision)

| Seed | Checkpoint | Epoch | Clean Median Bearing Err. | Clean Mean $\cos$ | Combined Median Bearing Err. | Combined Mean $\cos$ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | `models/level2/azimuth-vector-seed-0.pt` | 23 | **10.35°** | `0.933` | **13.98°** | `0.878` |

---

## 4. Stage 2A: Static Catchment Sweep (Held-Out Scenes `500..511`, `0.05–1.50 m`)

| Method | Cache / Ref | Condition | Probe Improvement | Mean Cosine Alignment | Improvement @ `0.30 m` | $R_{50}$ (m) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **Normalized Pixels** | 49,152 B | `clean` | **82.7%** | **0.895** | **100.0%** | 1.50 |
| **InfoNCE CNN** (Stage 1) | 256 B | `clean` | 76.7% | 0.749 | 95.3% | 1.50 |
| **Graded InfoNCE** | 256 B | `clean` | 77.6% | 0.787 | 99.5% | 1.50 |
| **Normalized Pixels** | 49,152 B | `combined` | 35.7% | 0.160 | 45.3% | 0.00 |
| **InfoNCE CNN** (Stage 1) | 256 B | `combined` | 51.2% | 0.469 | 58.9% | **1.50** |
| **Graded InfoNCE** | 256 B | `combined` | **57.7%** | **0.583** | **78.6%** | **1.50** |

---

## 5. Stage 2B & Local Homing Controllers

Five sensor-isolated local controllers operate strictly through `AgentInterface` (`ant_homing.level2.controllers`):

- **`probe4` (`probe4_home`):** 4-direction cardinal out-and-back physical probing ($\pm 0.15\text{ m}$).
- **`klinotaxis` (`klinotaxis_home`):** Forward-only ($+0.075\text{ m}$) 1D weaving trajectory-gradient descent.
- **`tropotaxis` (`tropotaxis_home`):** Forward-only 3-point arc scan with $\pm 0.28\text{ rad}$ bilateral heading steering.
- **`simplex` (`simplex_home`):** Forward-only 3-vertex triangular gradient estimate fitted over recent odometry steps.
- **`vector` (`vector_home`):** Single-pass `AzimuthalVectorNet` direction and adaptive-step ($\text{clip}(0.55\hat{r}, 0.04, 0.15)\text{ m}$) controller.

### Gradient-Descent Baselines (`0.20–1.00 m` off-grid starts, vision only)

| Representation | Controller | `clean` Success | `clean` Median Error | `combined` Success | `combined` Median Error |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Normalized Pixels** | `probe4` | 81.7% | **0.044 m** | 20.0% | 0.469 m |
| **InfoNCE CNN** | `probe4` | 77.5% | 0.082 m | 40.0% | 0.295 m |
| **Graded InfoNCE** | `probe4` | **85.0%** | 0.047 m | **50.8%** | **0.196 m** |
| **Normalized Pixels** | `klinotaxis` | **73.3%** | **0.155 m** | 10.0% | 0.701 m |
| **InfoNCE CNN** | `klinotaxis` | 48.3% | 0.260 m | 13.3% | 0.587 m |
| **Graded InfoNCE** | `klinotaxis` | 58.3% | 0.196 m | **19.2%** | **0.494 m** |

Closed-loop full-foraging comparisons across all five local controllers (`probe4`, `klinotaxis`, `tropotaxis`, `simplex`, `vector`) paired with path integration on held-out scenes `600..611` are reported in [`docs/level3/README.md`](../level3/README.md#local-controllers).

---

## Reproducing Stage 2

```bash
.venv/bin/python -m ant_homing.level2.graded_infonce train --output artifacts/level2/graded-training
.venv/bin/python -m ant_homing.level2.azimuth_vector --supervision learning_walk
.venv/bin/python -m ant_homing.level2.experiment catchment --condition combined --output artifacts/level2/catchment
.venv/bin/python -m ant_homing.level2.experiment homing --conditions clean,combined --output artifacts/level2/homing
```
