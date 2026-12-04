"""1-Shot Azimuthal Home-Vector Predictor (Idea 2).

Predicts the 2D home-bearing unit vector ``(cos(theta_home), sin(theta_home))``
and estimated radial distance ``r_hat`` (in meters) directly from a single pair
of compass-aligned ``(current_rgb, reference_rgb)`` ``(32, 128, 3)`` panoramas:

1. ``analytical_home_vector(current_rgb, reference_rgb)``: Closed-form azimuthal
   optic-flow and looming Fourier landmark vector estimator.
2. ``AzimuthalVectorNet``: Lightweight circular 1D CNN head operating on frozen
   ``GradedInfoNCEEncoder.extract_azimuth_features`` ``(N, 14, 32)`` and 9-lag
   circular cross-correlations ``[-4..4]``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable, Sequence
from functools import lru_cache
from math import atan2, cos, hypot, pi, radians, sin
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..navigation import AgentInterface, _turn_to
from ..simulation import CAMERA_CONVENTION, Arena, Motion, NoiseConfig, Pose, _angle
from .conditions import _validate_panorama, apply_appearance, shift_panorama_yaw
from .graded_infonce import (
    DEFAULT_TRAIN_SCENES,
    DEFAULT_VAL_SCENES,
    FORMAT_VERSION,
    MODELS_DIR,
    GradedInfoNCEEncoder,
    _images_to_tensor,
    _sample_places,
    _scene_spec,
)
from .graded_infonce import (
    load_checkpoint as load_graded_checkpoint,
)

NAME = "azimuth_vector"
NUM_BINS = 32
XCORR_LAGS = (-4, -3, -2, -1, 0, 1, 2, 3, 4)

# In Arena.observe (compass-east-south-west-north-v1), 4 perspective faces at
# base_yaw in (0.0, -pi/2, pi, pi/2) are concatenated horizontally into 128 cols.
# Because PyBullet's right-hand camera runs from yaw + pi/4 (left col) to
# yaw - pi/4 (right col), azimuthal bin b in 0..31 (4 columns/bin) has center
# compass bearing phi_b = pi/4 - 2*pi*(b + 0.5)/32.
_BIN_INDICES = np.arange(NUM_BINS, dtype=np.float64)
AZIMUTH_BIN_ANGLES_RAD = (pi / 4.0) - (2.0 * pi * (_BIN_INDICES + 0.5) / float(NUM_BINS))
_COS_PHI = np.cos(AZIMUTH_BIN_ANGLES_RAD)
_SIN_PHI = np.sin(AZIMUTH_BIN_ANGLES_RAD)


def _standardize_panorama_np(image: np.ndarray) -> np.ndarray:
    """Standardize an RGB panorama per channel across (H, W), clamped to [-3.5, 3.5]."""
    _validate_panorama(image, require_four_views=True)
    x = image.astype(np.float32)
    mean = x.mean(axis=(0, 1), keepdims=True)
    std = np.maximum(x.std(axis=(0, 1), keepdims=True), 1e-5)
    return np.clip((x - mean) / std, -3.5, 3.5)


def compute_azimuth_profile(image: np.ndarray) -> np.ndarray:
    """Compute standardized 32-bin azimuthal RGB profile with shape ``(3, 32)``."""
    x_std = _standardize_panorama_np(image)
    height, width, channels = x_std.shape
    if width % NUM_BINS != 0:
        raise ValueError(f"Expected panorama width divisible by {NUM_BINS}, got {width}")
    bin_width = width // NUM_BINS
    reshaped = x_std.reshape(height, NUM_BINS, bin_width, channels)
    return reshaped.mean(axis=(0, 2)).T.astype(np.float64)


def analytical_home_vector(
    current_rgb: np.ndarray,
    reference_rgb: np.ndarray,
) -> tuple[float, float, float]:
    """Estimate ``(cos_home, sin_home, r_hat_m)`` analytically via azimuthal optic flow.

    When displaced by ``(dx, dy) = r * (cos(theta), sin(theta))`` away from the
    home nest, distant landmarks at compass azimuth ``phi`` experience tangential
    horizontal optic flow ``delta_phi ~ (-dx * sin(phi) + dy * cos(phi)) / D``
    toward the home bearing ``theta_home = theta + pi``, while landmarks in the
    direction of displacement expand (loom) and landmarks toward home contract.
    """
    p_cur = compute_azimuth_profile(current_rgb)
    p_ref = compute_azimuth_profile(reference_rgb)

    # Multi-lag circular cross-correlation asymmetry estimates local angular shift delta_phi.
    # Because phi_b decreases with bin index b, a shift toward +b corresponds to -phi.
    flow_phi = np.zeros(NUM_BINS, dtype=np.float64)
    for lag, weight in ((1, 1.0), (2, 0.70), (3, 0.40)):
        cc_plus = (p_cur * np.roll(p_ref, shift=lag, axis=1)).mean(axis=0)
        cc_minus = (p_cur * np.roll(p_ref, shift=-lag, axis=1)).mean(axis=0)
        flow_phi += weight * (-(cc_plus - cc_minus))

    # High-frequency azimuthal gradient energy increases in the looming direction
    # (away from home) and decreases toward home.
    grad_cur = np.abs(p_cur - np.roll(p_cur, shift=1, axis=1)).mean(axis=0)
    grad_ref = np.abs(p_ref - np.roll(p_ref, shift=1, axis=1)).mean(axis=0)
    loom_toward_home = -(grad_cur - grad_ref)

    vx = float(np.sum(-_SIN_PHI * flow_phi + 0.30 * _COS_PHI * loom_toward_home))
    vy = float(np.sum(_COS_PHI * flow_phi + 0.30 * _SIN_PHI * loom_toward_home))
    norm = hypot(vx, vy)
    if norm <= 1e-9:
        cos_home, sin_home = 1.0, 0.0
    else:
        cos_home, sin_home = vx / norm, vy / norm

    rms_diff = float(np.sqrt(np.mean((p_cur - p_ref) ** 2)))
    r_hat = float(np.clip(0.55 * rms_diff, 0.0, 1.60))
    return cos_home, sin_home, r_hat


class AzimuthalVectorNet(nn.Module):
    """3-layer circular 1D CNN predicting ``(vx, vy, r_pred)`` from azimuthal features."""

    pos_enc: torch.Tensor

    def __init__(self, hidden_channels: int = 24) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        b = torch.arange(NUM_BINS, dtype=torch.float32)
        phi = (pi / 4.0) - (2.0 * pi * (b + 0.5) / float(NUM_BINS))
        pos = torch.stack(
            [
                torch.cos(phi),
                torch.sin(phi),
                torch.cos(2.0 * phi),
                torch.sin(2.0 * phi),
            ],
            dim=0,
        ).unsqueeze(0)
        self.register_buffer("pos_enc", pos, persistent=False)

        in_channels = 14 * 4 + len(XCORR_LAGS) + 4
        self.conv1 = nn.Conv1d(
            in_channels,
            self.hidden_channels,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        self.gn1 = nn.GroupNorm(4, self.hidden_channels)

        self.conv2 = nn.Conv1d(
            self.hidden_channels + 4,
            self.hidden_channels,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        self.gn2 = nn.GroupNorm(4, self.hidden_channels)

        self.conv3 = nn.Conv1d(
            self.hidden_channels + 4,
            self.hidden_channels,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        self.gn3 = nn.GroupNorm(4, self.hidden_channels)

        self.act = nn.SiLU()
        self.head = nn.Sequential(
            nn.Linear(self.hidden_channels * 5, 24),
            nn.SiLU(),
            nn.Linear(24, 3),
        )

    def build_pair_features(
        self,
        az_curr: torch.Tensor,
        az_ref: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble ``(N, 65, 32)`` pair interaction features across the 32 azimuthal bins."""
        if (
            az_curr.ndim != 3
            or az_ref.ndim != 3
            or az_curr.shape != az_ref.shape
            or az_curr.shape[1:] != (14, NUM_BINS)
        ):
            raise ValueError("Expected azimuthal feature tensors with shape (N, 14, 32)")
        xcorr_9 = torch.cat(
            [
                (az_curr * torch.roll(az_ref, shifts=k, dims=-1)).mean(dim=1, keepdim=True)
                for k in XCORR_LAGS
            ],
            dim=1,
        )
        return torch.cat(
            [
                az_curr,
                az_ref,
                az_curr - az_ref,
                az_curr * az_ref,
                xcorr_9,
            ],
            dim=1,
        )

    def forward_features(
        self,
        az_curr: torch.Tensor,
        az_ref: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict L2-normalized home unit vector ``(N, 2)`` and radial distance ``(N,)``."""
        pair_65 = self.build_pair_features(az_curr, az_ref)
        pos = self.pos_enc.expand(pair_65.shape[0], -1, -1)

        h1 = self.act(self.gn1(self.conv1(torch.cat([pair_65, pos], dim=1))))
        h2 = self.act(self.gn2(self.conv2(torch.cat([h1, pos], dim=1)))) + h1
        h3 = self.act(self.gn3(self.conv3(torch.cat([h2, pos], dim=1)))) + h2

        mean_pool = h3.mean(dim=-1)
        harmonic_pool = (h3.unsqueeze(2) * pos.unsqueeze(1)).mean(dim=-1).flatten(1)
        pooled = torch.cat([mean_pool, harmonic_pool], dim=1)

        raw = self.head(pooled)
        vec = F.normalize(raw[:, :2], p=2, dim=-1, eps=1e-8)
        r_pred = F.softplus(raw[:, 2])
        return vec, r_pred

    def forward(
        self,
        encoder: GradedInfoNCEEncoder,
        current_images: torch.Tensor,
        reference_images: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            az_curr = encoder.extract_azimuth_features(current_images)
            az_ref = encoder.extract_azimuth_features(reference_images)
        return self.forward_features(az_curr, az_ref)


def _extract_azimuth_features_batch(
    encoder: GradedInfoNCEEncoder,
    images_np: np.ndarray,
    batch_size: int = 256,
) -> torch.Tensor:
    encoder.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(images_np), batch_size):
            batch = _images_to_tensor(images_np[start : start + batch_size])
            chunks.append(encoder.extract_azimuth_features(batch).cpu())
    return torch.cat(chunks, dim=0)


def collect_vector_pairs(
    scenes: Sequence[int],
    *,
    places_per_scene: int = 12,
    rays_per_place: int = 8,
    r_min: float = 0.05,
    r_max: float = 1.35,
    compass_std_deg: float = 3.0,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Collect ``(curr, ref, target_vec, r)`` pairs across clean and combined conditions."""
    curr_clean, curr_combined, ref_imgs = [], [], []
    target_vecs, radii, scene_ids = [], [], []

    for scene_seed in scenes:
        config, min_spacing = _scene_spec(int(scene_seed))
        geom_rng = np.random.default_rng(np.random.SeedSequence([seed, int(scene_seed), 10]))
        ray_rng = np.random.default_rng(np.random.SeedSequence([seed, int(scene_seed), 11]))
        pert_rng = np.random.default_rng(np.random.SeedSequence([seed, int(scene_seed), 12]))
        with Arena(config) as arena:
            places = _sample_places(arena, places_per_scene, min_spacing, geom_rng)
            for place in places:
                ref_rgb = arena.reset(place).rgb
                for r_idx in range(rays_per_place):
                    base_angle = -pi + (2.0 * pi * r_idx) / max(1, rays_per_place)
                    for _ in range(200):
                        theta = base_angle + float(
                            ray_rng.uniform(-pi / rays_per_place, pi / rays_per_place)
                        )
                        r = float(ray_rng.uniform(r_min, r_max))
                        cx = place.x + r * cos(theta)
                        cy = place.y + r * sin(theta)
                        if arena._is_free(cx, cy):
                            break
                    else:
                        continue
                    cur_raw = arena.reset(Pose(cx, cy, 0.0)).rgb
                    yaw_err = (
                        float(pert_rng.normal(0.0, radians(compass_std_deg)))
                        if compass_std_deg > 0.0
                        else 0.0
                    )
                    cur_pert = apply_appearance(
                        shift_panorama_yaw(cur_raw, yaw_err),
                        "combined",
                        pert_rng,
                    )
                    dx = cx - place.x
                    dy = cy - place.y
                    dist = hypot(dx, dy)
                    curr_clean.append(cur_raw)
                    curr_combined.append(cur_pert)
                    ref_imgs.append(ref_rgb)
                    target_vecs.append([-dx / dist, -dy / dist])
                    radii.append(dist)
                    scene_ids.append(int(scene_seed))

    return {
        "curr_clean": np.stack(curr_clean, axis=0).astype(np.uint8),
        "curr_combined": np.stack(curr_combined, axis=0).astype(np.uint8),
        "ref": np.stack(ref_imgs, axis=0).astype(np.uint8),
        "target_vec": np.asarray(target_vecs, dtype=np.float32),
        "radius": np.asarray(radii, dtype=np.float32),
        "scene_id": np.asarray(scene_ids, dtype=np.int64),
    }


def collect_learning_walk_pairs(
    scenes: Sequence[int],
    *,
    places_per_scene: int = 12,
    walks_per_place: int = 4,
    steps_per_walk: int = 3,
    compass_std_deg: float = 3.0,
    noise: NoiseConfig | None = None,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Collect self-supervised ``(curr, ref, pi_target_vec, pi_r)`` pairs via physical learning walks.

    Unlike ``collect_vector_pairs``, the ant physically walks short multi-step
    excursions out from each nest under realistic odometry drift, and its
    training targets ``target_vec`` and ``radius`` are computed **exclusively**
    from its noisy internal path integrator ``(obs.odometry.x, obs.odometry.y)``
    (zero ground-truth ``true_pose`` supervision).
    """
    walk_noise = (
        noise
        if noise is not None
        else NoiseConfig(
            distance_std=0.07,
            heading_std=0.05,
            distance_bias=0.10,
            heading_bias=0.025,
            seed=seed,
        )
    )
    curr_clean, curr_combined, ref_imgs = [], [], []
    pi_vecs, pi_radii, true_vecs, true_radii, scene_ids = [], [], [], [], []

    for scene_seed in scenes:
        config, min_spacing = _scene_spec(int(scene_seed))
        geom_rng = np.random.default_rng(np.random.SeedSequence([seed, int(scene_seed), 20]))
        walk_rng = np.random.default_rng(np.random.SeedSequence([seed, int(scene_seed), 21]))
        pert_rng = np.random.default_rng(np.random.SeedSequence([seed, int(scene_seed), 22]))
        scene_noise = NoiseConfig(
            distance_std=walk_noise.distance_std,
            heading_std=walk_noise.heading_std,
            distance_bias=walk_noise.distance_bias,
            heading_bias=walk_noise.heading_bias,
            seed=int(seed + int(scene_seed) * 17),
        )
        with Arena(config, noise=scene_noise) as arena:
            places = _sample_places(arena, places_per_scene, min_spacing, geom_rng)
            for place in places:
                for w_idx in range(walks_per_place):
                    ref_obs = arena.reset(place)
                    ref_rgb = ref_obs.rgb.copy()
                    base_angle = -pi + (2.0 * pi * w_idx) / max(1, walks_per_place)
                    heading = _angle(
                        base_angle
                        + float(walk_rng.uniform(-pi / walks_per_place, pi / walks_per_place))
                    )
                    for s_idx in range(steps_per_walk):
                        step_len = float(walk_rng.uniform(0.11, 0.26))
                        turn_jitter = 0.0 if s_idx == 0 else float(walk_rng.uniform(-0.45, 0.45))
                        desired_h = _angle(heading + turn_jitter)
                        cur_obs = arena.observe()
                        moved = arena.step(
                            Motion(step_len, _turn_to(cur_obs.compass_heading, desired_h))
                        )
                        if moved.collision:
                            break
                        heading = desired_h
                        ox, oy = float(moved.odometry.x), float(moved.odometry.y)
                        r_pi = hypot(ox, oy)
                        if r_pi < 0.04:
                            continue
                        cur_raw = moved.rgb.copy()
                        yaw_err = (
                            float(pert_rng.normal(0.0, radians(compass_std_deg)))
                            if compass_std_deg > 0.0
                            else 0.0
                        )
                        cur_pert = apply_appearance(
                            shift_panorama_yaw(cur_raw, yaw_err),
                            "combined",
                            pert_rng,
                        )
                        # Self-supervised target comes ONLY from noisy short-range path integration!
                        pi_vecs.append([-ox / r_pi, -oy / r_pi])
                        pi_radii.append(r_pi)

                        # True pose recorded only for evaluator diagnostics, never used as training target
                        tp = arena.true_pose
                        tdx, tdy = tp.x - place.x, tp.y - place.y
                        tr = max(hypot(tdx, tdy), 1e-6)
                        true_vecs.append([-tdx / tr, -tdy / tr])
                        true_radii.append(tr)

                        curr_clean.append(cur_raw)
                        curr_combined.append(cur_pert)
                        ref_imgs.append(ref_rgb)
                        scene_ids.append(int(scene_seed))

    return {
        "curr_clean": np.stack(curr_clean, axis=0).astype(np.uint8),
        "curr_combined": np.stack(curr_combined, axis=0).astype(np.uint8),
        "ref": np.stack(ref_imgs, axis=0).astype(np.uint8),
        "target_vec": np.asarray(pi_vecs, dtype=np.float32),
        "radius": np.asarray(pi_radii, dtype=np.float32),
        "true_target_vec": np.asarray(true_vecs, dtype=np.float32),
        "true_radius": np.asarray(true_radii, dtype=np.float32),
        "scene_id": np.asarray(scene_ids, dtype=np.int64),
    }


def evaluate_vector_net(
    net: AzimuthalVectorNet,
    az_ref: torch.Tensor,
    az_clean: torch.Tensor,
    az_combined: torch.Tensor,
    target_vec: torch.Tensor,
    target_r: torch.Tensor,
) -> dict[str, float]:
    """Evaluate cosine similarity, median/mean angular error (deg), and radial MAE."""
    net.eval()
    metrics: dict[str, float] = {}
    with torch.inference_mode():
        for cond, az_cur in (("clean", az_clean), ("combined", az_combined)):
            v_pred, r_pred = net.forward_features(az_cur, az_ref)
            cos_sim = (v_pred * target_vec).sum(dim=-1).clamp(-1.0, 1.0)
            ang_deg = torch.rad2deg(torch.acos(cos_sim))
            r_mae = (r_pred - target_r).abs().mean()
            metrics[f"{cond}_mean_cos"] = float(cos_sim.mean())
            metrics[f"{cond}_median_deg"] = float(ang_deg.median())
            metrics[f"{cond}_mean_deg"] = float(ang_deg.mean())
            metrics[f"{cond}_r_mae_m"] = float(r_mae)
    metrics["selection_score"] = 0.5 * (
        metrics["clean_mean_cos"] + metrics["combined_mean_cos"]
    ) - 0.1 * (metrics["clean_r_mae_m"] + metrics["combined_r_mae_m"])
    return metrics


def default_vector_checkpoint(seed: int = 0) -> Path:
    """Return path to ``models/level2/azimuth-vector-seed-<seed>.pt``."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    path = MODELS_DIR / f"azimuth-vector-seed-{seed}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Saved AzimuthalVectorNet checkpoint not found: {path}")
    return path


def train_vector_net(
    *,
    seed: int = 0,
    encoder_seed: int = 0,
    train_scenes: Sequence[int] = DEFAULT_TRAIN_SCENES,
    val_scenes: Sequence[int] = DEFAULT_VAL_SCENES,
    places_per_scene: int = 12,
    rays_per_place: int = 8,
    supervision: str = "learning_walk",
    epochs: int = 55,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Train ``AzimuthalVectorNet`` on top of frozen ``GradedInfoNCEEncoder``.

    When ``supervision == "learning_walk"`` (default), training labels come
    strictly from the ant's noisy short-range path integration during physical
    multi-step learning walks around each training place (zero oracle ``true_pose``
    supervision). Validation metrics are always evaluated against true ground-truth
    home bearings on held-out validation scenes ``200..207``.
    """
    if supervision not in {"learning_walk", "oracle"}:
        raise ValueError(f"supervision must be 'learning_walk' or 'oracle', got {supervision!r}")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    torch.manual_seed(seed)

    started = perf_counter()
    encoder, enc_info = load_graded_checkpoint(encoder_seed)
    for param in encoder.parameters():
        param.requires_grad_(False)
    encoder.eval()

    if supervision == "learning_walk":
        train_data = collect_learning_walk_pairs(
            train_scenes,
            places_per_scene=places_per_scene,
            walks_per_place=max(4, rays_per_place // 2),
            steps_per_walk=3,
            seed=2026 + seed,
        )
    else:
        train_data = collect_vector_pairs(
            train_scenes,
            places_per_scene=places_per_scene,
            rays_per_place=rays_per_place,
            seed=2026 + seed,
        )
    val_data = collect_vector_pairs(
        val_scenes,
        places_per_scene=places_per_scene,
        rays_per_place=max(6, rays_per_place - 2),
        seed=3026 + seed,
    )

    az_tr_ref = _extract_azimuth_features_batch(encoder, train_data["ref"])
    az_tr_clean = _extract_azimuth_features_batch(encoder, train_data["curr_clean"])
    az_tr_comb = _extract_azimuth_features_batch(encoder, train_data["curr_combined"])

    az_va_ref = _extract_azimuth_features_batch(encoder, val_data["ref"])
    az_va_clean = _extract_azimuth_features_batch(encoder, val_data["curr_clean"])
    az_va_comb = _extract_azimuth_features_batch(encoder, val_data["curr_combined"])

    x_curr = torch.cat([az_tr_clean, az_tr_comb], dim=0)
    x_ref = torch.cat([az_tr_ref, az_tr_ref], dim=0)
    y_vec = torch.from_numpy(
        np.concatenate([train_data["target_vec"], train_data["target_vec"]], axis=0)
    )
    y_r = torch.from_numpy(np.concatenate([train_data["radius"], train_data["radius"]], axis=0))

    va_vec = torch.from_numpy(val_data["target_vec"])
    va_r = torch.from_numpy(val_data["radius"])

    net = AzimuthalVectorNet(hidden_channels=24)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    best_score = -np.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 1

    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(len(x_curr))
        for start in range(0, len(x_curr), batch_size):
            idx = perm[start : start + batch_size]
            v_pred, r_pred = net.forward_features(x_curr[idx], x_ref[idx])
            loss_vec = (1.0 - (v_pred * y_vec[idx]).sum(dim=-1)).mean()
            loss_r = F.huber_loss(r_pred, y_r[idx], delta=0.15)
            loss = loss_vec + 0.35 * loss_r
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            optimizer.step()
        scheduler.step()

        val_metrics = evaluate_vector_net(net, az_va_ref, az_va_clean, az_va_comb, va_vec, va_r)
        if val_metrics["selection_score"] > best_score:
            best_score = val_metrics["selection_score"]
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Failed to select best AzimuthalVectorNet state")

    net.load_state_dict(best_state, strict=True)
    net.eval()
    final_val = evaluate_vector_net(net, az_va_ref, az_va_clean, az_va_comb, va_vec, va_r)

    if "true_target_vec" in train_data:
        pi_cos = np.clip(
            (train_data["target_vec"] * train_data["true_target_vec"]).sum(axis=-1),
            -1.0,
            1.0,
        )
        final_val["pi_teacher_median_deg"] = float(np.median(np.degrees(np.arccos(pi_cos))))
        final_val["pi_teacher_r_mae_m"] = float(
            np.mean(np.abs(train_data["radius"] - train_data["true_radius"]))
        )

    dest = checkpoint_path or (MODELS_DIR / f"azimuth-vector-seed-{seed}.pt")
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": FORMAT_VERSION,
        "module": NAME,
        "seed": int(seed),
        "encoder_seed": int(encoder_seed),
        "supervision": supervision,
        "epoch": int(best_epoch),
        "hidden_channels": net.hidden_channels,
        "num_bins": NUM_BINS,
        "xcorr_lags": list(XCORR_LAGS),
        "image_shape": [32, 128, 3],
        "camera_convention": CAMERA_CONVENTION,
        "encoder_threshold": float(enc_info.get("threshold", 0.45)),
        "scene_seeds": {
            "train": [int(s) for s in train_scenes],
            "val": [int(s) for s in val_scenes],
        },
        "val_metrics": final_val,
        "state_dict": net.state_dict(),
    }
    torch.save(payload, dest)
    with dest.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    load_vector_predictor.cache_clear()

    return {
        "seed": int(seed),
        "supervision": supervision,
        "checkpoint": str(dest),
        "sha256": sha,
        "file_bytes": dest.stat().st_size,
        "selected_epoch": int(best_epoch),
        "training_seconds": float(perf_counter() - started),
        "val_metrics": final_val,
    }


def load_vector_checkpoint(
    checkpoint: str | Path | int = 0,
) -> tuple[AzimuthalVectorNet, GradedInfoNCEEncoder, dict[str, Any]]:
    """Load a trained ``AzimuthalVectorNet`` and its frozen ``GradedInfoNCEEncoder``."""
    if isinstance(checkpoint, bool):
        raise TypeError("checkpoint must be a seed integer or path")
    path = (
        default_vector_checkpoint(checkpoint) if isinstance(checkpoint, int) else Path(checkpoint)
    )
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format_version") != FORMAT_VERSION or saved.get("module") != NAME:
        raise ValueError("Unsupported AzimuthalVectorNet checkpoint format or module")
    if saved.get("camera_convention") != CAMERA_CONVENTION:
        raise ValueError("Checkpoint camera convention is incompatible")
    hidden_channels = int(saved.get("hidden_channels", 24))
    net = AzimuthalVectorNet(hidden_channels=hidden_channels)
    net.load_state_dict(saved["state_dict"], strict=True)
    net.eval()

    encoder_seed = int(saved.get("encoder_seed", 0))
    encoder, _ = load_graded_checkpoint(encoder_seed)
    encoder.eval()
    return net, encoder, dict(saved)


@lru_cache(maxsize=4)
def load_vector_predictor(
    seed: int = 0,
) -> Callable[[np.ndarray, np.ndarray], tuple[float, float, float]]:
    """Return a cached callable predicting ``(bearing_rad, predicted_distance_m, visual_dissimilarity)``."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    net, encoder, saved = load_vector_checkpoint(seed)
    expected_shape = tuple(saved.get("image_shape", (32, 128, 3)))

    def predict(current_rgb: np.ndarray, reference_rgb: np.ndarray) -> tuple[float, float, float]:
        if (
            not isinstance(current_rgb, np.ndarray)
            or not isinstance(reference_rgb, np.ndarray)
            or current_rgb.shape != expected_shape
            or reference_rgb.shape != expected_shape
        ):
            raise ValueError(f"Vector predictor expects RGB images with shape {expected_shape}")
        pair = np.stack([current_rgb, reference_rgb], axis=0).transpose(0, 3, 1, 2)
        tensor = torch.from_numpy(np.ascontiguousarray(pair)).float() / 255.0
        with torch.inference_mode():
            az = encoder.extract_azimuth_features(tensor)
            out = encoder.proj(az.flatten(1))
            z = F.normalize(out, p=2, dim=-1)
            diff = z[0] - z[1]
            visual_dissimilarity = float(torch.dot(diff, diff).clamp_min(0.0).item())
            vec, r_pred = net.forward_features(az[0:1], az[1:2])
            vx = float(vec[0, 0].item())
            vy = float(vec[0, 1].item())
            dist_m = float(r_pred[0].item())
        bearing_rad = float(atan2(vy, vx))
        return bearing_rad, dist_m, visual_dissimilarity

    return predict


def _harmonic_pair_features(
    az_curr: np.ndarray,
    az_ref: np.ndarray,
) -> np.ndarray:
    """Compute compact 12D circular harmonic dipole features from ``(14, 32)`` azimuthal rings."""
    diff = az_curr - az_ref  # (14, 32)
    prod = az_curr * az_ref
    flow_1 = az_curr * np.roll(az_ref, shift=1, axis=-1) - az_curr * np.roll(
        az_ref, shift=-1, axis=-1
    )
    flow_2 = az_curr * np.roll(az_ref, shift=2, axis=-1) - az_curr * np.roll(
        az_ref, shift=-2, axis=-1
    )
    feats = []
    for mat in (
        diff.mean(axis=0),
        diff.std(axis=0),
        prod.mean(axis=0),
        flow_1.mean(axis=0),
        flow_2.mean(axis=0),
    ):
        feats.append(float(np.dot(mat, _COS_PHI) / NUM_BINS))
        feats.append(float(np.dot(mat, _SIN_PHI) / NUM_BINS))
    ax, ay, ar = analytical_home_vector_from_az(az_curr, az_ref)
    feats.extend([ax, ay, ar])
    return np.asarray(feats, dtype=np.float64)


def analytical_home_vector_from_az(
    az_curr: np.ndarray,
    az_ref: np.ndarray,
) -> tuple[float, float, float]:
    """Compute analytical optic-flow and looming home vector directly from ``(14, 32)`` rings."""
    flow_phi = np.zeros(NUM_BINS, dtype=np.float64)
    for lag, weight in ((1, 1.0), (2, 0.70), (3, 0.40)):
        cc_plus = (az_curr * np.roll(az_ref, shift=lag, axis=1)).mean(axis=0)
        cc_minus = (az_curr * np.roll(az_ref, shift=-lag, axis=1)).mean(axis=0)
        flow_phi += weight * (-(cc_plus - cc_minus))
    grad_cur = np.abs(az_curr - np.roll(az_curr, shift=1, axis=1)).mean(axis=0)
    grad_ref = np.abs(az_ref - np.roll(az_ref, shift=1, axis=1)).mean(axis=0)
    loom = -(grad_cur - grad_ref)
    vx = float(np.sum(-_SIN_PHI * flow_phi + 0.30 * _COS_PHI * loom))
    vy = float(np.sum(_COS_PHI * flow_phi + 0.30 * _SIN_PHI * loom))
    norm = hypot(vx, vy)
    if norm <= 1e-9:
        return 1.0, 0.0, 0.25
    rms = float(np.sqrt(np.mean((az_curr - az_ref) ** 2)))
    return vx / norm, vy / norm, float(np.clip(0.85 * rms, 0.04, 1.60))


def execute_learning_walk(
    agent: AgentInterface,
    home_rgb: np.ndarray,
    *,
    loop_radius: float = 0.20,
    seed: int = 0,
    use_pretrained: bool = True,
) -> tuple[Callable[[np.ndarray, np.ndarray], tuple[float, float, float]], dict[str, Any]]:
    """Execute a physical 8-step learning walk around the nest and self-calibrate vision from PI.

    The ant walks a small loop around ``(0, 0)`` using ``AgentInterface`` only
    (never accessing ``true_pose``), records ``(obs.rgb, obs.odometry)`` pairs,
    and fits an online ridge-regression azimuthal home-vector calibrator using
    its own short-range path integration ``(-odom_x / r, -odom_y / r)`` as the
    teaching signal, returning to dead-reckoned ``(0, 0)`` before outbound foraging.
    """
    if isinstance(loop_radius, bool) or not np.isfinite(loop_radius) or loop_radius <= 0.0:
        raise ValueError("loop_radius must be finite and positive")

    if hasattr(agent, "phase"):
        agent.phase = "learning_walk"
    if hasattr(agent, "mark_event"):
        agent.mark_event("learning_walk_start", {"loop_radius_m": float(loop_radius)})

    obs0 = agent.observe()
    nest_ox = float(obs0.odometry.x)
    nest_oy = float(obs0.odometry.y)

    # 4 cardinal/intercardinal learning-walk petals out from the nest entrance and back (8 steps)
    petal_angles = (0.0, pi / 2.0, pi, -pi / 2.0)
    collected_rgbs: list[np.ndarray] = []
    pi_targets: list[tuple[float, float, float]] = []
    steps_taken = 0
    net_turn_rad = 0.0

    for angle in petal_angles:
        cur = agent.observe()
        nest_ox = float(cur.odometry.x)
        nest_oy = float(cur.odometry.y)
        cmd_turn = _turn_to(cur.compass_heading, float(angle))
        out_obs = agent.step(Motion(float(loop_radius), cmd_turn))
        net_turn_rad = _angle(net_turn_rad + cmd_turn)
        steps_taken += 1
        if out_obs.collision:
            continue

        rel_ox = float(out_obs.odometry.x) - nest_ox
        rel_oy = float(out_obs.odometry.y) - nest_oy
        r_pi = hypot(rel_ox, rel_oy)
        if r_pi >= 0.03:
            collected_rgbs.append(out_obs.rgb.copy())
            pi_targets.append((-rel_ox / r_pi, -rel_oy / r_pi, r_pi))

        # Return along the petal back to the nest entrance
        agent.step(Motion(-float(loop_radius), 0.0))
        steps_taken += 1

    net, encoder, saved = load_vector_checkpoint(seed)
    expected_shape = tuple(saved.get("image_shape", (32, 128, 3)))

    # Fit online ridge-regression azimuthal calibrator on the self-collected learning walk
    with torch.inference_mode():
        ref_t = _images_to_tensor(home_rgb[None, ...])
        az_home_np = encoder.extract_azimuth_features(ref_t)[0].cpu().numpy()

    w_online: np.ndarray | None = None
    if len(collected_rgbs) >= 3:
        with torch.inference_mode():
            walk_t = _images_to_tensor(np.stack(collected_rgbs, axis=0))
            az_walk_np = encoder.extract_azimuth_features(walk_t).cpu().numpy()
        x_rows = []
        y_rows = []
        for idx, (vx_pi, vy_pi, r_pi) in enumerate(pi_targets):
            f_vec = _harmonic_pair_features(az_walk_np[idx], az_home_np)
            x_rows.append(np.append(f_vec, 1.0))
            y_rows.append([vx_pi, vy_pi, r_pi])
        x_mat = np.asarray(x_rows, dtype=np.float64)
        y_mat = np.asarray(y_rows, dtype=np.float64)
        reg = 0.35 * np.eye(x_mat.shape[1], dtype=np.float64)
        reg[-1, -1] = 0.05
        w_online = np.linalg.solve(x_mat.T @ x_mat + reg, x_mat.T @ y_mat)

    def calibrated_predict(
        current_rgb: np.ndarray,
        reference_rgb: np.ndarray,
    ) -> tuple[float, float, float]:
        if (
            not isinstance(current_rgb, np.ndarray)
            or not isinstance(reference_rgb, np.ndarray)
            or current_rgb.shape != expected_shape
            or reference_rgb.shape != expected_shape
        ):
            raise ValueError(f"Vector predictor expects RGB images with shape {expected_shape}")
        pair = np.stack([current_rgb, reference_rgb], axis=0).transpose(0, 3, 1, 2)
        tensor = torch.from_numpy(np.ascontiguousarray(pair)).float() / 255.0
        with torch.inference_mode():
            az = encoder.extract_azimuth_features(tensor)
            out = encoder.proj(az.flatten(1))
            z = F.normalize(out, p=2, dim=-1)
            diff = z[0] - z[1]
            visual_dissimilarity = float(torch.dot(diff, diff).clamp_min(0.0).item())
            vec, r_pred = net.forward_features(az[0:1], az[1:2])
            vx_net = float(vec[0, 0].item())
            vy_net = float(vec[0, 1].item())
            r_net = float(r_pred[0].item())
            az_cur_np = az[0].cpu().numpy()
            az_ref_np = az[1].cpu().numpy()

        if w_online is not None:
            f_now = np.append(_harmonic_pair_features(az_cur_np, az_ref_np), 1.0)
            pred_online = f_now @ w_online
            ox, oy, orad = float(pred_online[0]), float(pred_online[1]), float(pred_online[2])
            onorm = hypot(ox, oy)
            if onorm > 1e-6:
                ox, oy = ox / onorm, oy / onorm
            else:
                ox, oy = vx_net, vy_net
            if use_pretrained:
                vx = 0.80 * vx_net + 0.20 * ox
                vy = 0.80 * vy_net + 0.20 * oy
                dist_m = 0.80 * r_net + 0.20 * float(np.clip(orad, 0.04, 1.60))
            else:
                vx, vy = ox, oy
                dist_m = float(np.clip(orad, 0.04, 1.60))
        else:
            vx, vy, dist_m = vx_net, vy_net, r_net

        norm = hypot(vx, vy)
        if norm > 1e-8:
            vx, vy = vx / norm, vy / norm
        return float(atan2(vy, vx)), float(dist_m), visual_dissimilarity

    walk_info = {
        "learning_walk_steps": int(steps_taken),
        "learning_walk_samples": len(collected_rgbs),
        "online_calibrated": w_online is not None,
        "net_turn_rad": float(net_turn_rad),
    }
    return calibrated_predict, walk_info


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point to train and save the Level 2 AzimuthalVectorNet checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--places-per-scene", type=int, default=12)
    parser.add_argument("--rays-per-place", type=int, default=8)
    parser.add_argument(
        "--supervision",
        choices=["learning_walk", "oracle"],
        default="learning_walk",
        help="Train from noisy short-range learning-walk odometry ('learning_walk') or true poses",
    )
    args = parser.parse_args(argv)
    info = train_vector_net(
        seed=args.seed,
        epochs=args.epochs,
        places_per_scene=args.places_per_scene,
        rays_per_place=args.rays_per_place,
        supervision=args.supervision,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
