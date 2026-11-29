"""Verify the Level 2.5 GradedInfoNCE architecture, loss, and frozen checkpoints."""

from __future__ import annotations

import hashlib
import json
from math import cos, pi, sin

import numpy as np
import pytest
import torch
from torch import nn

from ant_homing.level2 import graded_infonce
from ant_homing.simulation import CAMERA_CONVENTION, Arena, Pose, SimConfig


class _RadialMockEncoder(nn.Module):
    """Deterministic test encoder mapping channel-0 mean to a controlled angle on S^1."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        theta = images[:, 0].mean(dim=(1, 2)) * (pi / 2.0)
        out = torch.zeros(len(images), graded_infonce.DESCRIPTOR_DIM, device=images.device)
        out[:, 0] = torch.cos(theta)
        out[:, 1] = torch.sin(theta)
        return out


def test_encoder_parameter_count_and_unit_norm_descriptors() -> None:
    torch.manual_seed(4)
    model = graded_infonce.build_model()
    param_count = sum(p.numel() for p in model.parameters())
    assert 30_000 <= param_count <= 50_000

    batch = torch.rand(4, 3, 32, 128)
    descriptors = graded_infonce.encode(model, batch)
    assert descriptors.shape == (4, 64)
    assert descriptors.dtype == torch.float32
    assert descriptors[0].numel() * descriptors[0].element_size() == 256
    torch.testing.assert_close(torch.linalg.vector_norm(descriptors, dim=1), torch.ones(4))

    for constant_val in (0.0, 0.5, 1.0):
        const_imgs = torch.full((2, 3, 32, 128), constant_val)
        const_desc = graded_infonce.encode(model, const_imgs)
        assert torch.isfinite(const_desc).all()
        torch.testing.assert_close(torch.linalg.vector_norm(const_desc, dim=1), torch.ones(2))


def test_circular_horizontal_equivariance_and_smooth_azimuth_response() -> None:
    torch.manual_seed(11)
    model = graded_infonce.build_model()
    model.eval()
    images = torch.rand(3, 3, 32, 128)

    base_az = model.extract_azimuth_features(images)
    assert base_az.shape == (3, 14, 32)
    for k in (1, 5, 19, 31):
        shifted_az = model.extract_azimuth_features(torch.roll(images, shifts=4 * k, dims=-1))
        expected_az = torch.roll(base_az, shifts=k, dims=-1)
        torch.testing.assert_close(shifted_az, expected_az, atol=1e-5, rtol=1e-5)

    # Smooth low-frequency panorama should vary gradually across small horizontal shifts
    u = torch.linspace(0.0, 2.0 * pi, 129)[:-1].view(1, 1, 1, 128)
    v = torch.linspace(0.2, 0.8, 32).view(1, 1, 32, 1)
    smooth = torch.cat(
        [
            0.5 + 0.35 * torch.sin(u) * v,
            0.5 + 0.35 * torch.cos(2.0 * u) * (1.0 - 0.5 * v),
            0.5 + 0.30 * torch.sin(u + 0.7) * v,
        ],
        dim=1,
    ).clamp(0.0, 1.0)
    z0 = graded_infonce.encode(model, smooth)
    z1 = graded_infonce.encode(model, torch.roll(smooth, shifts=1, dims=-1))
    z8 = graded_infonce.encode(model, torch.roll(smooth, shifts=8, dims=-1))
    d1 = float(((z0 - z1) ** 2).sum())
    d8 = float(((z0 - z8) ** 2).sum())
    assert d1 < d8


def test_per_channel_affine_exposure_and_white_balance_invariance() -> None:
    torch.manual_seed(9)
    model = graded_infonce.build_model()
    model.eval()

    base = 0.15 + 0.45 * torch.rand(3, 3, 32, 128)
    gain = torch.tensor([1.25, 0.82, 1.15]).view(1, 3, 1, 1)
    offset = torch.tensor([0.06, 0.08, -0.04]).view(1, 3, 1, 1)
    transformed = base * gain + offset
    assert bool((transformed >= 0.0).all() and (transformed <= 1.0).all())

    z_base = graded_infonce.encode(model, base)
    z_trans = graded_infonce.encode(model, transformed)
    torch.testing.assert_close(z_base, z_trans, atol=1e-5, rtol=1e-5)


def test_target_squared_distance_schedule() -> None:
    radii = torch.tensor([0.0, 0.05, 0.20, 0.60, 1.00, 1.60, 2.20, 3.50])
    expected = torch.tensor([0.0, 0.06, 0.24, 0.72, 0.96, 1.32, 1.68, 1.68])
    torch.testing.assert_close(
        graded_infonce.target_squared_distance(radii), expected, atol=1e-6, rtol=1e-6
    )


def test_graded_infonce_loss_finite_gradients_and_radial_ranking() -> None:
    torch.manual_seed(3)
    model = graded_infonce.build_model()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    batch = torch.rand(4, 4, 3, 32, 128)
    centers = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.2], [1.3, 1.1]])
    offsets = torch.tensor([[0.0, 0.0], [0.07, 0.0], [0.20, 0.0], [0.45, 0.0]])
    positions_2d = centers[:, None, :] + offsets[None, :, :]
    positions_3d = torch.cat([positions_2d, torch.zeros(4, 4, 1)], dim=-1)

    loss_2d = graded_infonce.graded_infonce_loss(model, batch, positions_2d)
    loss_3d = graded_infonce.graded_infonce_loss(model, batch, positions_3d)
    torch.testing.assert_close(loss_2d, loss_3d)

    loss_2d.backward()
    assert torch.isfinite(loss_2d)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    # Also verify close-negative guard (< 0.55 m) yields finite loss and gradients
    model.zero_grad()
    close_positions = positions_2d.clone()
    close_positions[1, :] = close_positions[0, :] + torch.tensor([0.30, 0.0])
    close_loss = graded_infonce.graded_infonce_loss(model, batch, close_positions)
    close_loss.backward()
    assert torch.isfinite(close_loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    # Verify concentric radial ordering produces lower loss than inverted ordering
    mock = _RadialMockEncoder()
    ordered = torch.zeros(2, 4, 3, 32, 128)
    ordered[0, 0], ordered[0, 1], ordered[0, 2], ordered[0, 3] = 0.0, 0.15, 0.35, 0.65
    ordered[1, 0], ordered[1, 1], ordered[1, 2], ordered[1, 3] = 1.0, 0.85, 0.65, 0.35
    inverted = ordered[:, [0, 3, 2, 1]]
    pos2 = positions_2d[:2]
    assert graded_infonce.graded_infonce_loss(
        mock, ordered, pos2
    ) < graded_infonce.graded_infonce_loss(mock, inverted, pos2)


@pytest.mark.parametrize(
    ("images", "error"),
    [
        ("not-a-tensor", TypeError),
        (torch.zeros(0, 3, 32, 128), ValueError),
        (torch.zeros(2, 3, 32, 64), ValueError),
        (torch.zeros(2, 3, 32, 128, dtype=torch.uint8), TypeError),
        (torch.full((2, 3, 32, 128), float("nan")), ValueError),
        (torch.full((2, 3, 32, 128), -0.01), ValueError),
        (torch.full((2, 3, 32, 128), 1.01), ValueError),
    ],
)
def test_encode_rejects_invalid_observations(images: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        graded_infonce.encode(graded_infonce.build_model(), images)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("batch", "positions", "kwargs", "error"),
    [
        (torch.zeros(1, 4, 3, 32, 128), torch.zeros(1, 4, 2), {}, ValueError),
        (torch.zeros(2, 3, 3, 32, 128), torch.zeros(2, 3, 2), {}, ValueError),
        (torch.zeros(2, 4, 3, 32, 128), torch.zeros(2, 4, 2, dtype=torch.int64), {}, TypeError),
        (torch.zeros(2, 4, 3, 32, 128), torch.zeros(2, 4, 4), {}, ValueError),
        (torch.zeros(2, 4, 3, 32, 128), torch.full((2, 4, 2), float("nan")), {}, ValueError),
        (torch.zeros(2, 4, 3, 32, 128), torch.zeros(2, 4, 2), {"temperature": 0.0}, ValueError),
        (torch.zeros(2, 4, 3, 32, 128), torch.zeros(2, 4, 2), {"margin_12": -0.1}, ValueError),
    ],
)
def test_graded_infonce_loss_rejects_invalid_inputs(
    batch: torch.Tensor,
    positions: torch.Tensor,
    kwargs: dict,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        graded_infonce.graded_infonce_loss(graded_infonce.build_model(), batch, positions, **kwargs)


def test_saved_level2_checkpoints_and_manifest_load_and_score() -> None:
    manifest_path = graded_infonce.MODELS_DIR / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_entry = manifest["models"][graded_infonce.NAME]
    assert model_entry["descriptor_dimension"] == 64
    assert model_entry["descriptor_bytes"] == 256
    assert 30_000 <= model_entry["parameter_count"] <= 50_000
    assert len(model_entry["checkpoints"]) == 3

    rng = np.random.default_rng(17)
    image_a = rng.integers(0, 256, size=(32, 128, 3), dtype=np.uint8)
    image_b = rng.integers(0, 256, size=(32, 128, 3), dtype=np.uint8)

    for seed in (0, 1, 2):
        ckpt_path = graded_infonce.default_checkpoint(seed)
        digest = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        manifest_ckpt = next(c for c in model_entry["checkpoints"] if c["seed"] == seed)
        assert manifest_ckpt["sha256"] == digest

        model, info = graded_infonce.load_checkpoint(seed)
        assert not model.training
        assert info["format_version"] == 1
        assert info["module"] == graded_infonce.NAME
        assert info["seed"] == seed
        assert info["camera_convention"] == CAMERA_CONVENTION
        assert info["descriptor_dim"] == 64
        assert info["threshold"] > 0.0

        scorer = graded_infonce.load_image_scorer(seed)
        assert scorer(image_a, image_a) == pytest.approx(0.0, abs=1e-7)
        dist_ab = scorer(image_a, image_b)
        assert 0.0 < dist_ab <= 4.0
        with pytest.raises(ValueError, match="shape"):
            scorer(image_a[:, :64], image_a)


def test_real_arena_radial_distance_monotonicity_across_catchment_shells() -> None:
    radii = (0.05, 0.20, 0.50, 1.00)
    bearings = (0.0, pi / 2.0, pi, -pi / 2.0)

    with Arena(SimConfig(seed=305, arena_size=8.0, camera_size=32, landmark_count=24)) as arena:
        home_rgb = arena.reset(Pose(0.0, 0.0, 0.0)).rgb.copy()
        shell_views: dict[float, list[np.ndarray]] = {r: [] for r in radii}
        for r in radii:
            for angle in bearings:
                pose = Pose(r * cos(angle), r * sin(angle), 0.0)
                if arena._is_free(pose.x, pose.y):
                    shell_views[r].append(arena.reset(pose).rgb.copy())
        assert all(len(views) >= 3 for views in shell_views.values())

    for seed in (0, 1, 2):
        scorer = graded_infonce.load_image_scorer(seed)
        assert scorer(home_rgb, home_rgb) == pytest.approx(0.0, abs=1e-7)
        mean_distances = [
            float(np.mean([scorer(img, home_rgb) for img in shell_views[r]])) for r in radii
        ]
        assert (
            0.0 < mean_distances[0] < mean_distances[1] < mean_distances[2] < mean_distances[3]
        ), f"Seed {seed} non-monotonic radial curve: {mean_distances}"
        # Single-ray check along East (+x) axis as well
        east_distances = [scorer(shell_views[r][0], home_rgb) for r in radii]
        assert 0.0 < east_distances[0] < east_distances[1] < east_distances[2] < east_distances[3]
