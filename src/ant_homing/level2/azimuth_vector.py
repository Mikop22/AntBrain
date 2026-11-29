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

from ..simulation import CAMERA_CONVENTION, Arena, Pose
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
    epochs: int = 55,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Train ``AzimuthalVectorNet`` on top of frozen ``GradedInfoNCEEncoder``."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    torch.manual_seed(seed)

    started = perf_counter()
    encoder, enc_info = load_graded_checkpoint(encoder_seed)
    for param in encoder.parameters():
        param.requires_grad_(False)
    encoder.eval()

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

    dest = checkpoint_path or (MODELS_DIR / f"azimuth-vector-seed-{seed}.pt")
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": FORMAT_VERSION,
        "module": NAME,
        "seed": int(seed),
        "encoder_seed": int(encoder_seed),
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

    return {
        "seed": int(seed),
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


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point to train and save the Level 2 AzimuthalVectorNet checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--places-per-scene", type=int, default=12)
    parser.add_argument("--rays-per-place", type=int, default=8)
    args = parser.parse_args(argv)
    info = train_vector_net(
        seed=args.seed,
        epochs=args.epochs,
        places_per_scene=args.places_per_scene,
        rays_per_place=args.rays_per_place,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
