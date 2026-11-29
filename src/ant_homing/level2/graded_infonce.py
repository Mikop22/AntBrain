"""Multi-scale circular azimuthal CNN with graded metric InfoNCE supervision.

Level 2.5 preserves 32 compass-aligned azimuthal bins (11.25 deg/bin, 4x finer
than Level 1), applies per-channel spatial standardization for intrinsic affine
exposure/white-balance invariance, uses exact 360-degree circular horizontal
padding and [1, 2, 1]/4 anti-aliasing, and calibrates 64D unit-norm descriptor
distances smoothly across local and outer homing catchment shells.
Saved Level 2 checkpoints live in ``models/level2/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..artifacts import provenance, write_json
from ..level1.data import CONDITIONS, _perturb
from ..simulation import CAMERA_CONVENTION, Arena, Pose, SimConfig

NAME = "graded_infonce"
DESCRIPTOR_DIM = 64
TEMPERATURE = 0.1
IMAGE_SHAPE = (3, 32, 128)
FORMAT_VERSION = 1
MODELS_DIR = Path(__file__).resolve().parents[3] / "models" / "level2"
DEFAULT_TRAIN_SCENES = tuple(range(24))
DEFAULT_VAL_SCENES = tuple(range(200, 208))

CLOSE_NEGATIVE_GUARD_M = 0.55
OUTER_MIN_RADIUS_M = 0.60
OUTER_MAX_RADIUS_M = 1.60
OUTER_BOUNDARY_MARGIN = 0.10
OUTER_SHELL_STEP_M = 0.25
OUTER_SHELL_MARGIN = 0.06
HUBER_DELTA = 0.20
RANK_LOSS_WEIGHT = 4.0
HUBER_LOSS_WEIGHT = 6.0


def _pad_circular_w_replicate_h(x: torch.Tensor, pad_h: int = 1, pad_w: int = 1) -> torch.Tensor:
    """Pad width circularly (360-degree panorama) and height by replication."""
    if pad_w > 0:
        x = F.pad(x, (pad_w, pad_w, 0, 0), mode="circular")
    if pad_h > 0:
        x = F.pad(x, (0, 0, pad_h, pad_h), mode="replicate")
    return x


def _blur_w_circular(x: torch.Tensor) -> torch.Tensor:
    """Apply exact circular [1, 2, 1]/4 horizontal anti-aliasing."""
    xp = F.pad(x, (1, 1, 0, 0), mode="circular")
    return 0.25 * xp[..., :-2] + 0.5 * xp[..., 1:-1] + 0.25 * xp[..., 2:]


def _blur_and_pad_for_conv(x: torch.Tensor) -> torch.Tensor:
    """Apply circular [1, 2, 1]/4 horizontal blur and pad (W circular, H replicate)."""
    xp = F.pad(x, (2, 2, 0, 0), mode="circular")
    blurred_padded_w = 0.25 * xp[..., :-2] + 0.5 * xp[..., 1:-1] + 0.25 * xp[..., 2:]
    return F.pad(blurred_padded_w, (0, 0, 1, 1), mode="replicate")


def _downsample_w_circular(x: torch.Tensor) -> torch.Tensor:
    """Anti-alias horizontally with [1, 2, 1]/4 and subsample width by 2."""
    xp = F.pad(x, (1, 1, 0, 0), mode="circular")
    return 0.25 * xp[..., :-2:2] + 0.5 * xp[..., 1:-1:2] + 0.25 * xp[..., 2::2]


class GradedInfoNCEEncoder(nn.Module):
    """43,388-parameter circular panoramic encoder preserving 32 azimuthal bins."""

    elev: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        elev = torch.linspace(-1.0, 1.0, IMAGE_SHAPE[1], dtype=torch.float32).view(
            1, 1, IMAGE_SHAPE[1], 1
        )
        self.register_buffer("elev", elev, persistent=False)

        # conv1: stride (2, 1) -> spatial (16, 128)
        self.conv1 = nn.Conv2d(4, 16, kernel_size=3, stride=(2, 1), padding=0, bias=False)
        self.gn1 = nn.GroupNorm(4, 16)

        # conv2: after circular [1, 2, 1]/4 anti-alias, stride (2, 2) -> spatial (8, 64)
        self.conv2 = nn.Conv2d(16, 24, kernel_size=3, stride=(2, 2), padding=0, bias=False)
        self.gn2 = nn.GroupNorm(6, 24)

        # conv3: after circular [1, 2, 1]/4 anti-alias, stride (2, 2) -> spatial (4, 32)
        self.conv3 = nn.Conv2d(24, 32, kernel_size=3, stride=(2, 2), padding=0, bias=False)
        self.gn3 = nn.GroupNorm(8, 32)

        # Fuse conv3 (32ch) + conv1 skip (16ch) + luminance/opponent skip (3ch) at (4, 32)
        self.head_fuse = nn.Conv2d(32 + 16 + 3, 16, kernel_size=1, bias=False)
        self.gn_fuse = nn.GroupNorm(4, 16)

        # Circular azimuthal 1D head across the 32 compass bins (11.25 deg/bin)
        self.azimuth_conv = nn.Conv1d(
            16 * 4, 14, kernel_size=3, padding=1, padding_mode="circular", bias=False
        )
        self.gn_az = nn.GroupNorm(2, 14)

        self.proj = nn.Linear(14 * 32, DESCRIPTOR_DIM, bias=True)
        self.act = nn.SiLU()

    def standardize_input(self, images: torch.Tensor) -> torch.Tensor:
        """Per-channel spatial standardization across (H, W), clamped to [-3.5, 3.5]."""
        mean = images.mean(dim=(2, 3), keepdim=True)
        std = images.std(dim=(2, 3), unbiased=False, keepdim=True).clamp_min(1e-5)
        return ((images - mean) / std).clamp(-3.5, 3.5)

    def extract_azimuth_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return (N, 14, 32) azimuthal features equivariant to 4-pixel circular W shifts."""
        x_std = self.standardize_input(images)

        # Luminance and red-green / blue-yellow opponent-color skip down to (4, 32)
        r_ch, g_ch, b_ch = x_std[:, 0:1], x_std[:, 1:2], x_std[:, 2:3]
        lum = (r_ch + g_ch + b_ch) * 0.5773502691896258
        rg = (r_ch - g_ch) * 0.7071067811865475
        by = (b_ch - 0.5 * (r_ch + g_ch)) * 0.816496580927726
        opp = torch.cat([lum, rg, by], dim=1)
        opp_skip = F.avg_pool2d(opp, kernel_size=(8, 1), stride=(8, 1))
        opp_skip = _downsample_w_circular(_downsample_w_circular(opp_skip))

        elev = self.elev.expand(images.shape[0], -1, -1, images.shape[3])
        x_in = torch.cat([x_std, elev], dim=1)

        h1 = self.act(self.gn1(self.conv1(_pad_circular_w_replicate_h(x_in, 1, 1))))
        h1_skip = F.avg_pool2d(h1, kernel_size=(4, 1), stride=(4, 1))
        h1_skip = _downsample_w_circular(_downsample_w_circular(h1_skip))

        h2 = self.act(self.gn2(self.conv2(_blur_and_pad_for_conv(h1))))
        h3 = self.act(self.gn3(self.conv3(_blur_and_pad_for_conv(h2))))

        fused = self.act(self.gn_fuse(self.head_fuse(torch.cat([h3, h1_skip, opp_skip], dim=1))))
        az_in = fused.reshape(images.shape[0], 16 * 4, 32)
        return self.act(self.gn_az(self.azimuth_conv(az_in)))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        az = self.extract_azimuth_features(images)
        out = self.proj(az.flatten(1))
        norms = torch.linalg.vector_norm(out, dim=-1, keepdim=True)
        fallback = torch.zeros_like(out)
        fallback[:, 0] = 1e-3
        return torch.where(norms <= 1e-8, out + fallback, out)


def build_model() -> GradedInfoNCEEncoder:
    """Construct the 43,388-parameter circular azimuthal CNN encoder."""
    return GradedInfoNCEEncoder()


def _validate_images(images: torch.Tensor) -> None:
    if not isinstance(images, torch.Tensor):
        raise TypeError("Images must be a torch tensor")
    if images.ndim != 4 or tuple(images.shape[1:]) != IMAGE_SHAPE or len(images) == 0:
        raise ValueError("Expected a nonempty image batch with shape (N, 3, 32, 128)")
    if not images.is_floating_point():
        raise TypeError("Images must be floating point values on [0, 1]")
    if not bool(torch.isfinite(images).all()) or bool((images < 0).any() | (images > 1).any()):
        raise ValueError("Images must contain finite values on [0, 1]")


def encode(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Return differentiable unit-length 64D descriptors from image tensors only."""
    _validate_images(images)
    descriptors = model(images)
    if descriptors.shape != (len(images), DESCRIPTOR_DIM):
        raise ValueError("Encoder must produce one 64-dimensional descriptor per image")
    if not bool(torch.isfinite(descriptors).all()):
        raise ValueError("Encoder produced nonfinite descriptors")
    norms = torch.linalg.vector_norm(descriptors, dim=1)
    if bool((norms <= 1e-12).any()):
        raise ValueError("Encoder produced a zero-length descriptor")
    return F.normalize(descriptors, p=2, dim=-1)


def target_squared_distance(radii: torch.Tensor) -> torch.Tensor:
    """Target squared chordal distance schedule saturating at 1.68 for r >= 2.20 m."""
    return 1.20 * torch.clamp(radii, min=0.0, max=0.60) + 0.60 * torch.clamp(
        radii - 0.60, min=0.0, max=1.60
    )


def graded_infonce_loss(
    model: nn.Module,
    batch: torch.Tensor,
    positions: torch.Tensor,
    *,
    temperature: float = TEMPERATURE,
    margin_12: float = 0.08,
    margin_23: float = 0.15,
) -> torch.Tensor:
    """Combine symmetric InfoNCE, concentric radial ranking, and Huber distance calibration."""
    if not isinstance(batch, torch.Tensor):
        raise TypeError("Training batch must be a torch tensor")
    if not isinstance(positions, torch.Tensor):
        raise TypeError("Positions must be a torch tensor")
    if batch.ndim != 5 or batch.shape[0] < 2 or batch.shape[1] != 4:
        raise ValueError("Expected batch shape (P, 4, 3, 32, 128) with P >= 2")
    if tuple(batch.shape[2:]) != IMAGE_SHAPE:
        raise ValueError("Expected batch shape (P, 4, 3, 32, 128) with P >= 2")
    places = batch.shape[0]
    if not positions.is_floating_point():
        raise TypeError("Positions must be floating-point metric coordinates")
    if (
        positions.ndim != 3
        or positions.shape[0] != places
        or positions.shape[1] != 4
        or positions.shape[2] not in (2, 3)
        or not bool(torch.isfinite(positions).all())
    ):
        raise ValueError("Expected finite positions with shape (P, 4, 2) or (P, 4, 3)")
    if (
        not np.isfinite([temperature, margin_12, margin_23]).all()
        or temperature <= 0
        or margin_12 < 0
        or margin_23 < 0
    ):
        raise ValueError("Require finite temperature > 0 and nonnegative margins")

    descriptors = encode(model, batch.reshape(places * 4, *IMAGE_SHAPE)).reshape(
        places, 4, DESCRIPTOR_DIM
    )
    xy = positions[..., :2].to(dtype=descriptors.dtype, device=descriptors.device)

    # 1. Symmetric paired InfoNCE pairing (v0, v1) and (v0, v2) with close-negative guard
    anchors = descriptors[:, 0]
    anchor_xy = xy[:, 0]
    labels = torch.arange(places, device=descriptors.device)
    off_diag = ~torch.eye(places, dtype=torch.bool, device=descriptors.device)
    infonce_terms = []
    for visit in (1, 2):
        positives = descriptors[:, visit]
        visit_xy = xy[:, visit]
        pair_r = torch.linalg.vector_norm(anchor_xy[:, None, :] - visit_xy[None, :, :], dim=-1)
        close_neg = off_diag & (pair_r < CLOSE_NEGATIVE_GUARD_M)
        logits = (anchors @ positives.T) / temperature
        masked = logits.masked_fill(close_neg, -1e9)
        infonce_terms.append(
            0.5 * (F.cross_entropy(masked, labels) + F.cross_entropy(masked.T, labels))
        )
    loss_infonce = 0.5 * (infonce_terms[0] + infonce_terms[1])

    # Pairwise squared chordal distances d(z_{i,0}, z_{j,v}) = 2 - 2 <z_{i,0}, z_{j,v}>
    all_z = descriptors.reshape(places * 4, DESCRIPTOR_DIM)
    dist_mat = (2.0 - 2.0 * (anchors @ all_z.T)).clamp_min(0.0).reshape(places, places, 4)
    rad_mat = torch.linalg.vector_norm(anchor_xy[:, None, None, :] - xy[None, :, :, :], dim=-1)

    # 2a. Intra-place concentric ring ordering: d(v0, v1) < d(v0, v2) < d(v0, v3)
    idx = torch.arange(places, device=descriptors.device)
    d_v1 = dist_mat[idx, idx, 1]
    d_v2 = dist_mat[idx, idx, 2]
    d_v3 = dist_mat[idx, idx, 3]
    loss_intra_rank = (F.relu(d_v1 - d_v2 + margin_12) + F.relu(d_v2 - d_v3 + margin_23)).mean()

    # 2b. Inter-place boundary ranking: d(z_{i,0}, z_{i,3}) + 0.10 <= d(z_{i,0}, z_{j,v})
    off_place = off_diag[:, :, None].expand_as(rad_mat)
    in_outer = off_place & (rad_mat >= OUTER_MIN_RADIUS_M) & (rad_mat <= OUTER_MAX_RADIUS_M)
    if bool(in_outer.any()):
        boundary_margins = F.relu(d_v3[:, None, None] - dist_mat + OUTER_BOUNDARY_MARGIN)
        loss_boundary_rank = boundary_margins[in_outer].mean()
    else:
        loss_boundary_rank = descriptors.new_zeros(())

    # 2c. Outer-shell radial ordering across [0.60, 1.60] m around each anchor
    d_flat = dist_mat.reshape(places, places * 4)
    r_flat = rad_mat.reshape(places, places * 4)
    outer_flat = in_outer.reshape(places, places * 4)
    shell_pairs = (
        outer_flat[:, :, None]
        & outer_flat[:, None, :]
        & ((r_flat[:, None, :] - r_flat[:, :, None]) >= OUTER_SHELL_STEP_M)
    )
    if bool(shell_pairs.any()):
        shell_violations = F.relu(d_flat[:, :, None] - d_flat[:, None, :] + OUTER_SHELL_MARGIN)
        loss_shell_rank = shell_violations[shell_pairs].mean()
    else:
        loss_shell_rank = descriptors.new_zeros(())

    loss_rank = loss_intra_rank + loss_boundary_rank + loss_shell_rank

    # 3. Smooth Huber calibration toward d_target(r) across intra-place and inter-place shells
    intra_d = torch.stack([d_v1, d_v2, d_v3], dim=1)
    intra_r = torch.stack([rad_mat[idx, idx, 1], rad_mat[idx, idx, 2], rad_mat[idx, idx, 3]], dim=1)
    huber_intra = F.huber_loss(intra_d, target_squared_distance(intra_r), delta=HUBER_DELTA)
    huber_inter = F.huber_loss(
        dist_mat[off_place], target_squared_distance(rad_mat[off_place]), delta=HUBER_DELTA
    )
    loss_huber = 0.5 * (huber_intra + huber_inter)

    return loss_infonce + RANK_LOSS_WEIGHT * loss_rank + HUBER_LOSS_WEIGHT * loss_huber


def _scene_spec(scene_seed: int, camera_size: int = 32) -> tuple[SimConfig, float]:
    """Alternate 6 m (14 landmarks) and 8 m (24 landmarks) procedural arenas."""
    if scene_seed % 2 == 0:
        return (
            SimConfig(seed=scene_seed, arena_size=6.0, camera_size=camera_size, landmark_count=14),
            0.65,
        )
    return (
        SimConfig(seed=scene_seed, arena_size=8.0, camera_size=camera_size, landmark_count=24),
        0.85,
    )


def _sample_places(
    arena: Arena, count: int, min_spacing: float, rng: np.random.Generator
) -> list[Pose]:
    """Sample separated anchor places with rich medium-range [spacing, spacing+0.65] pairs."""
    poses: list[Pose] = []
    for index in range(count):
        for _ in range(10000):
            if index % 2 == 1 and poses:
                ref = poses[int(rng.integers(0, len(poses)))]
                angle = float(rng.uniform(-np.pi, np.pi))
                distance = float(rng.uniform(min_spacing + 0.03, min_spacing + 0.65))
                candidate = Pose(
                    ref.x + distance * np.cos(angle),
                    ref.y + distance * np.sin(angle),
                    0.0,
                )
                if not arena._is_free(candidate.x, candidate.y):
                    continue
            else:
                sampled = arena.sample_free_pose(rng)
                candidate = Pose(sampled.x, sampled.y, 0.0)
            if all(np.hypot(candidate.x - p.x, candidate.y - p.y) >= min_spacing for p in poses):
                poses.append(candidate)
                break
        else:
            raise ValueError(f"Could not place {count} anchors with spacing >= {min_spacing} m")
    return poses


def _sample_displaced_ray(
    arena: Arena, anchor: Pose, base_angle: float, rng: np.random.Generator
) -> list[Pose]:
    """Sample a collision-free outward ray across [0.04, 0.10], [0.15, 0.25], [0.35, 0.55] m."""
    for attempt in range(2000):
        spread = 0.35 if attempt < 200 else float(np.pi)
        theta = base_angle + float(rng.uniform(-spread, spread))
        radii = (
            float(rng.uniform(0.04, 0.10)),
            float(rng.uniform(0.15, 0.25)),
            float(rng.uniform(0.35, 0.55)),
        )
        jitters = (
            float(rng.uniform(-0.18, 0.18)),
            float(rng.uniform(-0.15, 0.15)),
            float(rng.uniform(-0.12, 0.12)),
        )
        visits = [
            Pose(
                anchor.x + radius * np.cos(theta + delta),
                anchor.y + radius * np.sin(theta + delta),
                0.0,
            )
            for radius, delta in zip(radii, jitters, strict=True)
        ]
        if all(arena._is_free(p.x, p.y) for p in visits):
            return visits
    raise ValueError("Could not sample a collision-free multi-radius ray")


def _sample_jittered_pose(
    arena: Arena, anchor: Pose, r_min: float, r_max: float, rng: np.random.Generator
) -> Pose:
    for _ in range(2000):
        angle = float(rng.uniform(-np.pi, np.pi))
        radius = float(rng.uniform(r_min, r_max))
        candidate = Pose(anchor.x + radius * np.cos(angle), anchor.y + radius * np.sin(angle), 0.0)
        if arena._is_free(candidate.x, candidate.y):
            return candidate
    raise ValueError("Could not sample a collision-free familiar query pose")


def collect_ring_dataset(
    output_dir: str | Path | None = None,
    *,
    seed: int = 2026,
    train_scenes: Sequence[int] = DEFAULT_TRAIN_SCENES,
    val_scenes: Sequence[int] = DEFAULT_VAL_SCENES,
    places_per_scene: int = 24,
    rays_per_place: int = 4,
    unfamiliar_per_scene: int = 24,
) -> tuple[dict[str, np.ndarray], dict]:
    """Collect multi-radius ring training data and held-out validation scenes."""
    if output_dir is not None:
        dest = Path(output_dir)
        npz_path = dest / "ring_data.npz"
        meta_path = dest / "metadata.json"
        if npz_path.is_file() and meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
            if sha == meta.get("data_sha256"):
                with np.load(npz_path, allow_pickle=False) as archive:
                    return {k: archive[k] for k in archive.files}, meta

    train_list = [int(s) for s in train_scenes]
    val_list = [int(s) for s in val_scenes]
    if set(train_list) & set(val_list):
        raise ValueError("Train and validation scene seeds must be disjoint")

    train_anchors, train_anchor_pos, train_scene_ids = [], [], []
    train_rays, train_ray_pos, train_ray_cond = [], [], []
    scene_configs = []

    for scene_seed in train_list:
        config, min_spacing = _scene_spec(scene_seed)
        scene_configs.append(asdict(config))
        geom_rng = np.random.default_rng(np.random.SeedSequence([seed, scene_seed, 10]))
        ray_rng = np.random.default_rng(np.random.SeedSequence([seed, scene_seed, 11]))
        with Arena(config) as arena:
            places = _sample_places(arena, places_per_scene, min_spacing, geom_rng)
            s_anchors, s_anchor_pos = [], []
            s_rays, s_ray_pos, s_ray_cond = [], [], []
            for place in places:
                s_anchors.append(arena.reset(place).rgb)
                s_anchor_pos.append([place.x, place.y, place.yaw])
                # Permute condition order across the 4 quadrants: 1/4 clean, 3/4 perturbed
                cond_order = ray_rng.permutation(len(CONDITIONS))
                p_rays, p_ray_pos, p_ray_cond = [], [], []
                for r_idx in range(rays_per_place):
                    base_angle = -np.pi + (2.0 * np.pi * r_idx) / max(1, rays_per_place)
                    visits = _sample_displaced_ray(arena, place, base_angle, ray_rng)
                    cond = CONDITIONS[int(cond_order[r_idx % len(CONDITIONS)])]
                    v_imgs, v_pos = [], []
                    for v_pose in visits:
                        raw_rgb = arena.reset(v_pose).rgb
                        v_imgs.append(_perturb(raw_rgb, cond, ray_rng))
                        v_pos.append([v_pose.x, v_pose.y, v_pose.yaw])
                    p_rays.append(np.stack(v_imgs, axis=0))
                    p_ray_pos.append(v_pos)
                    p_ray_cond.append(cond)
                s_rays.append(np.stack(p_rays, axis=0))
                s_ray_pos.append(p_ray_pos)
                s_ray_cond.append(p_ray_cond)
            train_anchors.append(np.stack(s_anchors, axis=0))
            train_anchor_pos.append(s_anchor_pos)
            train_scene_ids.append(scene_seed)
            train_rays.append(np.stack(s_rays, axis=0))
            train_ray_pos.append(s_ray_pos)
            train_ray_cond.append(s_ray_cond)

    val_gallery, val_gallery_pos, val_gallery_scenes, val_place_ids = [], [], [], []
    val_queries, val_query_pos, val_query_scenes = [], [], []
    val_query_conds, val_query_familiar, val_query_places = [], [], []
    val_basin_imgs, val_basin_pos, val_basin_scenes, val_basin_places = [], [], [], []

    for scene_seed in val_list:
        config, min_spacing = _scene_spec(scene_seed)
        scene_configs.append(asdict(config))
        geom_rng = np.random.default_rng(np.random.SeedSequence([seed, scene_seed, 20]))
        query_rng = np.random.default_rng(np.random.SeedSequence([seed, scene_seed, 21]))
        basin_rng = np.random.default_rng(np.random.SeedSequence([seed, scene_seed, 22]))
        with Arena(config) as arena:
            places = _sample_places(arena, places_per_scene, min_spacing, geom_rng)
            ref_xy = np.asarray([[p.x, p.y] for p in places], dtype=np.float64)
            for local_idx, place in enumerate(places):
                place_id = len(val_gallery)
                val_gallery.append(arena.reset(place).rgb)
                val_gallery_pos.append([place.x, place.y, place.yaw])
                val_gallery_scenes.append(scene_seed)
                val_place_ids.append(place_id)

                # 4 familiar queries per place with r <= 0.20 m (2 near, 2 mid across conditions)
                shell_order = query_rng.permutation(4)
                for c_idx, cond in enumerate(CONDITIONS):
                    if int(shell_order[c_idx]) < 2:
                        q_pose = _sample_jittered_pose(arena, place, 0.04, 0.11, query_rng)
                    else:
                        q_pose = _sample_jittered_pose(arena, place, 0.11, 0.20, query_rng)
                    q_img = _perturb(arena.reset(q_pose).rgb, cond, query_rng)
                    val_queries.append(q_img)
                    val_query_pos.append([q_pose.x, q_pose.y, q_pose.yaw])
                    val_query_scenes.append(scene_seed)
                    val_query_conds.append(cond)
                    val_query_familiar.append(True)
                    val_query_places.append(place_id)

                # Multi-radius basin probes (clean ray + perturbed ray) for radial metrics
                for b_idx in range(2):
                    b_angle = -np.pi + np.pi * b_idx + float(basin_rng.uniform(-0.3, 0.3))
                    visits = _sample_displaced_ray(arena, place, b_angle, basin_rng)
                    cond = "clean" if b_idx == 0 else CONDITIONS[1 + ((local_idx + b_idx) % 3)]
                    b_imgs, b_pos = [], []
                    for v_pose in visits:
                        b_imgs.append(_perturb(arena.reset(v_pose).rgb, cond, basin_rng))
                        b_pos.append([v_pose.x, v_pose.y, v_pose.yaw])
                    val_basin_imgs.append(np.stack(b_imgs, axis=0))
                    val_basin_pos.append(b_pos)
                    val_basin_scenes.append(scene_seed)
                    val_basin_places.append(place_id)

            for u_idx in range(unfamiliar_per_scene):
                for _ in range(10000):
                    sampled = arena.sample_free_pose(query_rng)
                    u_pose = Pose(sampled.x, sampled.y, 0.0)
                    if np.linalg.norm(ref_xy - [u_pose.x, u_pose.y], axis=1).min() >= 0.60:
                        break
                else:
                    raise ValueError(f"Could not sample unfamiliar query in scene {scene_seed}")
                cond = CONDITIONS[u_idx % len(CONDITIONS)]
                u_img = _perturb(arena.reset(u_pose).rgb, cond, query_rng)
                val_queries.append(u_img)
                val_query_pos.append([u_pose.x, u_pose.y, u_pose.yaw])
                val_query_scenes.append(scene_seed)
                val_query_conds.append(cond)
                val_query_familiar.append(False)
                val_query_places.append(-1)

    arrays: dict[str, np.ndarray] = {
        "train_anchors": np.stack(train_anchors, axis=0).astype(np.uint8),
        "train_anchor_positions": np.asarray(train_anchor_pos, dtype=np.float64),
        "train_scene_ids": np.asarray(train_scene_ids, dtype=np.int64),
        "train_rays": np.stack(train_rays, axis=0).astype(np.uint8),
        "train_ray_positions": np.asarray(train_ray_pos, dtype=np.float64),
        "train_ray_conditions": np.asarray(train_ray_cond, dtype="U12"),
        "val_gallery": np.stack(val_gallery, axis=0).astype(np.uint8),
        "val_gallery_positions": np.asarray(val_gallery_pos, dtype=np.float64),
        "val_gallery_scene_ids": np.asarray(val_gallery_scenes, dtype=np.int64),
        "val_place_ids": np.asarray(val_place_ids, dtype=np.int64),
        "val_query_images": np.stack(val_queries, axis=0).astype(np.uint8),
        "val_query_positions": np.asarray(val_query_pos, dtype=np.float64),
        "val_query_scene_ids": np.asarray(val_query_scenes, dtype=np.int64),
        "val_query_conditions": np.asarray(val_query_conds, dtype="U12"),
        "val_query_familiar": np.asarray(val_query_familiar, dtype=np.bool_),
        "val_query_place_ids": np.asarray(val_query_places, dtype=np.int64),
        "val_basin_images": np.stack(val_basin_imgs, axis=0).astype(np.uint8),
        "val_basin_positions": np.asarray(val_basin_pos, dtype=np.float64),
        "val_basin_scene_ids": np.asarray(val_basin_scenes, dtype=np.int64),
        "val_basin_place_ids": np.asarray(val_basin_places, dtype=np.int64),
    }

    digest_hasher = hashlib.sha256()
    for key in sorted(arrays):
        digest_hasher.update(key.encode("utf-8"))
        digest_hasher.update(np.ascontiguousarray(arrays[key]).tobytes())
    array_digest = digest_hasher.hexdigest()

    metadata = {
        "format_version": FORMAT_VERSION,
        "seed": seed,
        "camera_convention": CAMERA_CONVENTION,
        "image_shape": [32, 128, 3],
        "scene_seeds": {"train": train_list, "val": val_list},
        "places_per_scene": places_per_scene,
        "rays_per_place": rays_per_place,
        "unfamiliar_per_scene": unfamiliar_per_scene,
        "retrieval_tolerance_m": 0.25,
        "familiar_query_max_radius_m": 0.20,
        "unfamiliar_min_distance_m": 0.60,
        "ring_radii_m": {"v1": [0.04, 0.10], "v2": [0.15, 0.25], "v3": [0.35, 0.55]},
        "displaced_ray_conditions": {"clean_fraction": 0.25, "perturbed_fraction": 0.75},
        "scene_configs": scene_configs,
        "array_sha256": array_digest,
    }

    if output_dir is not None:
        dest = Path(output_dir)
        dest.mkdir(parents=True, exist_ok=True)
        npz_path = dest / "ring_data.npz"
        np.savez_compressed(npz_path, **arrays)
        metadata["data_sha256"] = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        write_json(dest / "metadata.json", metadata)
    else:
        metadata["data_sha256"] = array_digest

    return arrays, metadata


def _images_to_tensor(images: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(images.transpose(0, 3, 1, 2))).float() / 255.0


def _encode_numpy(model: nn.Module, images: np.ndarray, batch_size: int = 128) -> np.ndarray:
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            chunk = _images_to_tensor(images[start : start + batch_size])
            parts.append(encode(model, chunk).cpu().numpy())
    return np.concatenate(parts, axis=0)


def _rankdata_average_ties(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_vals = values[order]
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = _rankdata_average_ties(x)
    ry = _rankdata_average_ties(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(rx, ry) / denom)


def evaluate_validation(
    model: nn.Module,
    arrays: dict[str, np.ndarray],
    *,
    tolerance: float = 0.25,
    threshold: float | None = None,
) -> dict:
    """Evaluate Recall@1, AUROC, radial monotonicity/Spearman, and threshold on val."""
    scenes = np.unique(arrays["val_gallery_scene_ids"])
    familiar_dists, novel_dists = [], []
    within_tol_1, within_tol_5, correct_place = [], [], []
    errors_m = []
    monotonic_flags, spearman_scores = [], []

    for scene in scenes:
        g_idx = np.flatnonzero(arrays["val_gallery_scene_ids"] == scene)
        q_idx = np.flatnonzero(arrays["val_query_scene_ids"] == scene)
        b_idx = np.flatnonzero(arrays["val_basin_scene_ids"] == scene)

        g_feat = _encode_numpy(model, arrays["val_gallery"][g_idx])
        q_feat = _encode_numpy(model, arrays["val_query_images"][q_idx])
        g_xy = arrays["val_gallery_positions"][g_idx, :2]
        q_xy = arrays["val_query_positions"][q_idx, :2]
        g_places = arrays["val_place_ids"][g_idx]

        dists = np.maximum(2.0 - 2.0 * (q_feat @ g_feat.T), 0.0)
        ranked = np.argsort(dists, axis=1, kind="stable")

        for local_q, row in enumerate(q_idx):
            top5 = ranked[local_q, :5]
            min_dist = float(dists[local_q, top5[0]])
            pose_errs = np.linalg.norm(g_xy[top5] - q_xy[local_q], axis=1)
            if bool(arrays["val_query_familiar"][row]):
                familiar_dists.append(min_dist)
                within_tol_1.append(bool(pose_errs[0] <= tolerance))
                within_tol_5.append(bool(np.any(pose_errs <= tolerance)))
                correct_place.append(bool(g_places[top5[0]] == arrays["val_query_place_ids"][row]))
                errors_m.append(float(pose_errs[0]))
            else:
                novel_dists.append(min_dist)

        # Evaluate radial catchment quality on multi-radius rays + outer gallery anchors
        b_imgs = arrays["val_basin_images"][b_idx]  # (B, 3, 32, 128, 3)
        b_feat = _encode_numpy(model, b_imgs.reshape(-1, 32, 128, 3)).reshape(
            len(b_idx), 3, DESCRIPTOR_DIM
        )
        b_xy = arrays["val_basin_positions"][b_idx, :, :2]
        b_places = arrays["val_basin_place_ids"][b_idx]
        place_to_local = {int(pid): loc for loc, pid in enumerate(g_places)}

        for local_b in range(len(b_idx)):
            g_loc = place_to_local[int(b_places[local_b])]
            anchor_z = g_feat[g_loc]
            anchor_pos = g_xy[g_loc]
            ray_d = np.maximum(2.0 - 2.0 * (b_feat[local_b] @ anchor_z), 0.0)
            ray_r = np.linalg.norm(b_xy[local_b] - anchor_pos[None, :], axis=1)

            other_r = np.linalg.norm(g_xy - anchor_pos[None, :], axis=1)
            outer_mask = (other_r >= 0.60) & (other_r <= 1.60)
            if np.any(outer_mask):
                outer_d = np.maximum(2.0 - 2.0 * (g_feat[outer_mask] @ anchor_z), 0.0)
                outer_r_sel = other_r[outer_mask]
                mean_outer_d = float(np.mean(outer_d))
                monotonic_flags.append(bool(ray_d[0] < ray_d[1] < ray_d[2] < mean_outer_d))
                all_r = np.concatenate([ray_r, outer_r_sel])
                all_d = np.concatenate([ray_d, outer_d])
            else:
                monotonic_flags.append(bool(ray_d[0] < ray_d[1] < ray_d[2]))
                all_r, all_d = ray_r, ray_d
            spearman_scores.append(_spearman_corr(all_r, all_d))

    fam_arr = np.asarray(familiar_dists, dtype=np.float64)
    nov_sorted = np.sort(np.asarray(novel_dists, dtype=np.float64))
    left = np.searchsorted(nov_sorted, fam_arr, side="left")
    right = np.searchsorted(nov_sorted, fam_arr, side="right")
    auroc = float(np.mean((len(nov_sorted) - right + 0.5 * (right - left)) / len(nov_sorted)))

    calibrated_threshold = (
        float(threshold)
        if threshold is not None
        else float(np.quantile(fam_arr, 0.95, method="higher"))
    )
    recall_1 = float(np.mean(within_tol_1))
    mono_rate = float(np.mean(monotonic_flags))
    spearman = float(np.mean(spearman_scores))
    selection_score = recall_1 + 0.25 * auroc + 0.35 * mono_rate + 0.25 * spearman

    return {
        "recall_at_1": recall_1,
        "recall_at_5": float(np.mean(within_tol_5)),
        "place_identity_accuracy": float(np.mean(correct_place)),
        "median_error_m": float(np.median(errors_m)),
        "familiarity_auroc": auroc,
        "threshold": calibrated_threshold,
        "familiar_acceptance": float(np.mean(fam_arr <= calibrated_threshold)),
        "unfamiliar_false_acceptance": float(np.mean(nov_sorted <= calibrated_threshold)),
        "radial_monotonicity": mono_rate,
        "radial_spearman": spearman,
        "selection_score": selection_score,
    }


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def train_seed(
    arrays: dict[str, np.ndarray],
    metadata: dict,
    checkpoint_path: Path,
    *,
    seed: int,
    epochs: int = 24,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    batches_per_scene: int = 1,
) -> dict:
    """Train one seeded GradedInfoNCEEncoder and save the best validation checkpoint."""
    torch.manual_seed(seed)
    model = build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)

    num_scenes, places, num_rays = arrays["train_rays"].shape[:3]
    init_rng = np.random.default_rng(np.random.SeedSequence([seed, 4242]))
    base_offsets = np.stack(
        [init_rng.permutation(places) % num_rays for _ in range(num_scenes)], axis=0
    )
    best_score = -np.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 1
    history = []
    started = perf_counter()

    for epoch in range(epochs):
        model.train()
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 7919]))
        scene_order = rng.permutation(num_scenes)
        epoch_losses = []

        for s_idx in scene_order:
            anchors_np = arrays["train_anchors"][s_idx]  # (P, 32, 128, 3)
            anchor_pos_np = arrays["train_anchor_positions"][s_idx]  # (P, 3)
            rays_np = arrays["train_rays"][s_idx]  # (P, R, 3, 32, 128, 3)
            ray_pos_np = arrays["train_ray_positions"][s_idx]  # (P, R, 3, 3)

            for sub in range(batches_per_scene):
                # Stratified round-robin: mix all 4 conditions per batch and cycle all 4 rays
                step_offset = batches_per_scene * epoch + sub
                ray_choices = (base_offsets[s_idx] + step_offset) % num_rays
                p_idx = np.arange(places)
                chosen_rays = rays_np[p_idx, ray_choices]  # (P, 3, 32, 128, 3)
                chosen_pos = ray_pos_np[p_idx, ray_choices]  # (P, 3, 3)

                batch_imgs = np.concatenate(
                    [anchors_np[:, None], chosen_rays], axis=1
                )  # (P, 4, 32, 128, 3)
                batch_pos = np.concatenate(
                    [anchor_pos_np[:, None], chosen_pos], axis=1
                )  # (P, 4, 3)

                flat_imgs = batch_imgs.reshape(places * 4, 32, 128, 3)
                batch_tensor = _images_to_tensor(flat_imgs).reshape(places, 4, *IMAGE_SHAPE)
                pos_tensor = torch.from_numpy(np.ascontiguousarray(batch_pos)).float()

                optimizer.zero_grad()
                loss = graded_infonce_loss(model, batch_tensor, pos_tensor)
                if not bool(torch.isfinite(loss)):
                    raise ValueError("Nonfinite graded InfoNCE loss encountered during training")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                epoch_losses.append(float(loss.detach()))

        scheduler.step()
        val_metrics = evaluate_validation(model, arrays)
        mean_loss = float(np.mean(epoch_losses))
        history.append({"epoch": epoch + 1, "loss": mean_loss, "val": val_metrics})

        if val_metrics["selection_score"] > best_score:
            best_score = val_metrics["selection_score"]
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            json.dumps(
                {
                    "method": NAME,
                    "seed": seed,
                    "epoch": epoch + 1,
                    "loss": round(mean_loss, 4),
                    "val_recall_at_1": round(val_metrics["recall_at_1"], 4),
                    "val_auroc": round(val_metrics["familiarity_auroc"], 4),
                    "val_mono": round(val_metrics["radial_monotonicity"], 4),
                    "val_spearman": round(val_metrics["radial_spearman"], 4),
                }
            ),
            flush=True,
        )

    if best_state is None:
        raise RuntimeError("No valid checkpoint state was selected")

    model.load_state_dict(best_state, strict=True)
    model.eval()
    final_val = evaluate_validation(model, arrays)
    threshold = float(final_val["threshold"])

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": FORMAT_VERSION,
        "module": NAME,
        "seed": int(seed),
        "epoch": int(best_epoch),
        "threshold": threshold,
        "descriptor_dim": DESCRIPTOR_DIM,
        "image_shape": [32, 128, 3],
        "camera_convention": CAMERA_CONVENTION,
        "dataset_sha256": str(metadata["data_sha256"]),
        "scene_seeds": {
            "train": [int(s) for s in metadata["scene_seeds"]["train"]],
            "val": [int(s) for s in metadata["scene_seeds"]["val"]],
        },
        "state_dict": model.state_dict(),
    }
    torch.save(payload, checkpoint_path)

    return {
        "seed": int(seed),
        "checkpoint": f"models/level2/{checkpoint_path.name}",
        "sha256": _file_sha256(checkpoint_path),
        "selected_epoch": int(best_epoch),
        "threshold": threshold,
        "training_seconds": float(perf_counter() - started),
        "val_recall_at_1": final_val["recall_at_1"],
        "val_recall_at_5": final_val["recall_at_5"],
        "val_familiarity_auroc": final_val["familiarity_auroc"],
        "val_familiar_acceptance": final_val["familiar_acceptance"],
        "val_unfamiliar_false_acceptance": final_val["unfamiliar_false_acceptance"],
        "val_radial_monotonicity": final_val["radial_monotonicity"],
        "val_radial_spearman": final_val["radial_spearman"],
        "history": history,
    }


def _summarize_saved_checkpoint(
    ckpt_path: Path, arrays: dict[str, np.ndarray], metadata: dict
) -> dict:
    model, saved = load_checkpoint(ckpt_path)
    if saved.get("dataset_sha256") != metadata["data_sha256"]:
        raise ValueError("Existing checkpoint dataset_sha256 differs from current dataset")
    threshold = float(saved["threshold"])
    val = evaluate_validation(model, arrays, threshold=threshold)
    return {
        "seed": int(saved["seed"]),
        "checkpoint": f"models/level2/{ckpt_path.name}",
        "sha256": _file_sha256(ckpt_path),
        "selected_epoch": int(saved["epoch"]),
        "threshold": threshold,
        "val_recall_at_1": val["recall_at_1"],
        "val_recall_at_5": val["recall_at_5"],
        "val_familiarity_auroc": val["familiarity_auroc"],
        "val_familiar_acceptance": val["familiar_acceptance"],
        "val_unfamiliar_false_acceptance": val["unfamiliar_false_acceptance"],
        "val_radial_monotonicity": val["radial_monotonicity"],
        "val_radial_spearman": val["radial_spearman"],
    }


def train_all(
    *,
    models_dir: Path = MODELS_DIR,
    data_dir: Path | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    epochs: int = 24,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    batches_per_scene: int = 1,
    skip_existing: bool = False,
) -> dict:
    """Collect ring data, train all seeded checkpoints, and write models/level2/manifest.json."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    arrays, metadata = collect_ring_dataset(data_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    probe_model = build_model()
    param_count = sum(p.numel() for p in probe_model.parameters())
    state_bytes = sum(p.numel() * p.element_size() for p in probe_model.state_dict().values())

    checkpoint_entries = []
    for seed in seeds:
        ckpt_path = models_dir / f"graded-infonce-seed-{int(seed)}.pt"
        if skip_existing and ckpt_path.is_file():
            checkpoint_entries.append(_summarize_saved_checkpoint(ckpt_path, arrays, metadata))
            continue
        run_info = train_seed(
            arrays,
            metadata,
            ckpt_path,
            seed=int(seed),
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            batches_per_scene=batches_per_scene,
        )
        checkpoint_entries.append(
            {k: v for k, v in run_info.items() if k not in {"history", "training_seconds"}}
        )

    manifest = {
        "format_version": FORMAT_VERSION,
        "dataset_sha256": metadata["data_sha256"],
        "camera_convention": CAMERA_CONVENTION,
        "image_shape": [32, 128, 3],
        "scene_seeds": metadata["scene_seeds"],
        "retrieval_tolerance_m": 0.25,
        "familiar_query_max_radius_m": 0.20,
        "unfamiliar_min_distance_m": 0.60,
        "threshold_calibration": (
            "validation familiar-query (r <= 0.20 m) 95th squared-distance percentile"
        ),
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "provenance": provenance(),
        "models": {
            NAME: {
                "module": "ant_homing.level2.graded_infonce",
                "descriptor_dimension": DESCRIPTOR_DIM,
                "descriptor_bytes": DESCRIPTOR_DIM * 4,
                "parameter_count": param_count,
                "model_state_bytes": state_bytes,
                "temperature": TEMPERATURE,
                "loss_configuration": {
                    "temperature": TEMPERATURE,
                    "margin_12": 0.08,
                    "margin_23": 0.15,
                    "outer_boundary_margin": OUTER_BOUNDARY_MARGIN,
                    "outer_shell_step_m": OUTER_SHELL_STEP_M,
                    "outer_shell_margin": OUTER_SHELL_MARGIN,
                    "close_negative_guard_m": CLOSE_NEGATIVE_GUARD_M,
                    "huber_delta": HUBER_DELTA,
                    "rank_loss_weight": RANK_LOSS_WEIGHT,
                    "huber_loss_weight": HUBER_LOSS_WEIGHT,
                    "target_schedule": ("1.20 * min(r, 0.60) + 0.60 * clamp(r - 0.60, 0.0, 1.60)"),
                },
                "optimizer": {
                    "type": "AdamW",
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "scheduler": "CosineAnnealingLR",
                    "epochs": epochs,
                    "batches_per_scene": batches_per_scene,
                },
                "val_recall_at_1_mean": float(
                    np.mean([c["val_recall_at_1"] for c in checkpoint_entries])
                ),
                "val_familiarity_auroc_mean": float(
                    np.mean([c["val_familiarity_auroc"] for c in checkpoint_entries])
                ),
                "val_familiar_acceptance_mean": float(
                    np.mean([c["val_familiar_acceptance"] for c in checkpoint_entries])
                ),
                "val_unfamiliar_false_acceptance_mean": float(
                    np.mean([c["val_unfamiliar_false_acceptance"] for c in checkpoint_entries])
                ),
                "val_radial_monotonicity_mean": float(
                    np.mean([c["val_radial_monotonicity"] for c in checkpoint_entries])
                ),
                "val_radial_spearman_mean": float(
                    np.mean([c["val_radial_spearman"] for c in checkpoint_entries])
                ),
                "checkpoints": checkpoint_entries,
            }
        },
    }
    write_json(models_dir / "manifest.json", manifest)
    return manifest


def default_checkpoint(seed: int = 0) -> Path:
    """Return the path to a saved Level 2.5 GradedInfoNCE checkpoint."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    path = MODELS_DIR / f"graded-infonce-seed-{seed}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Saved GradedInfoNCE checkpoint not found: {path}")
    return path


def load_checkpoint(checkpoint: str | Path | int = 0) -> tuple[GradedInfoNCEEncoder, dict]:
    """Load a trained GradedInfoNCE encoder and its metadata."""
    if isinstance(checkpoint, bool):
        raise TypeError("checkpoint must be a seed integer or path")
    path = default_checkpoint(checkpoint) if isinstance(checkpoint, int) else Path(checkpoint)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format_version") != FORMAT_VERSION or saved.get("module") != NAME:
        raise ValueError("Unsupported GradedInfoNCE checkpoint format or module")
    if saved.get("camera_convention") != CAMERA_CONVENTION:
        raise ValueError("Checkpoint camera convention is incompatible")
    if saved.get("descriptor_dim", DESCRIPTOR_DIM) != DESCRIPTOR_DIM:
        raise ValueError("Checkpoint descriptor dimension is incompatible")
    model = build_model()
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    info = dict(saved)
    manifest_path = MODELS_DIR / "manifest.json"
    if manifest_path.is_file() and "threshold" not in info:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest.get("models", {}).get(NAME, {}).get("checkpoints", []):
            if entry.get("seed") == info.get("seed"):
                info["threshold"] = entry.get("threshold")
                break
    return model, info


def load_image_scorer(
    checkpoint: str | Path | int = 0,
) -> Callable[[np.ndarray, np.ndarray], float]:
    """Return an image-only scorer measuring squared 64D descriptor distance."""
    model, saved = load_checkpoint(checkpoint)
    expected_shape = tuple(saved.get("image_shape", (32, 128, 3)))

    def score(current_rgb: np.ndarray, reference_rgb: np.ndarray) -> float:
        if current_rgb.shape != expected_shape or reference_rgb.shape != expected_shape:
            raise ValueError(f"Checkpoint expects RGB images with shape {expected_shape}")
        pair = np.stack([current_rgb, reference_rgb]).transpose(0, 3, 1, 2)
        tensor = torch.from_numpy(np.ascontiguousarray(pair)).float() / 255.0
        with torch.inference_mode():
            descriptors = encode(model, tensor).numpy()
        difference = descriptors[0] - descriptors[1]
        return float(np.dot(difference, difference))

    return score


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for reproducible Level 2.5 GradedInfoNCE training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batches-per-scene", type=int, default=1)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args(argv)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    manifest = train_all(
        models_dir=args.models_dir,
        data_dir=args.data_dir,
        seeds=seeds,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batches_per_scene=args.batches_per_scene,
        skip_existing=args.skip_existing,
    )
    summary = manifest["models"][NAME]
    print(
        json.dumps(
            {
                "val_recall_at_1_mean": summary["val_recall_at_1_mean"],
                "val_familiarity_auroc_mean": summary["val_familiarity_auroc_mean"],
                "val_radial_monotonicity_mean": summary["val_radial_monotonicity_mean"],
                "val_radial_spearman_mean": summary["val_radial_spearman_mean"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
