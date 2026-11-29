"""Unit tests for Level 2 appearance perturbations, yaw shifting, PerturbedAgent, and thresholds."""

from __future__ import annotations

import json
from math import pi, radians
from pathlib import Path

import numpy as np
import pytest

from ant_homing.level1.data import _perturb
from ant_homing.level2.conditions import (
    CONDITIONS,
    PerturbedAgent,
    apply_appearance,
    load_calibrated_thresholds,
    shift_panorama_yaw,
)
from ant_homing.simulation import Motion, Observation, Pose, _angle


class _GuardedSensorArena:
    """Test double that forbids evaluator true_pose access and tracks underlying calls."""

    def __init__(self, *, width: int = 32, height: int = 8, with_phase: bool = True) -> None:
        self.height = height
        self.width = width
        self.heading = 0.25
        self.step_calls = 0
        self.observe_calls = 0
        if with_phase:
            self.phase = "outbound"
        grid = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
        self._base_rgb = grid

    @property
    def true_pose(self) -> Pose:
        raise AssertionError("PerturbedAgent accessed evaluator true_pose")

    def observe(self) -> Observation:
        self.observe_calls += 1
        return Observation(
            rgb=self._base_rgb.copy(),
            odometry=Pose(0.1 * self.step_calls, 0.0, self.heading),
            compass_heading=self.heading,
            collision=False,
        )

    def step(self, motion: Motion) -> Observation:
        self.step_calls += 1
        self.heading = _angle(self.heading + motion.turn)
        return self.observe()


@pytest.mark.parametrize("condition", CONDITIONS)
def test_apply_appearance_matches_level1_perturb_without_mutating_input(condition: str) -> None:
    rng_base = np.random.default_rng(1234)
    image = rng_base.integers(0, 256, size=(32, 128, 3), dtype=np.uint8)
    original = image.copy()

    actual = apply_appearance(image, condition, np.random.default_rng(99))
    expected = _perturb(image, condition, np.random.default_rng(99))

    assert np.array_equal(image, original)
    assert actual is not image
    assert actual.dtype == np.uint8
    assert actual.shape == image.shape
    assert np.array_equal(actual, expected)


def test_apply_appearance_supports_minimum_panorama_shape_and_rejects_invalid() -> None:
    tiny = np.zeros((2, 8, 3), dtype=np.uint8) + 120
    for condition in CONDITIONS:
        out = apply_appearance(tiny, condition, np.random.default_rng(7))
        assert out.shape == (2, 8, 3)
        assert out.dtype == np.uint8

    with pytest.raises(ValueError, match="Unknown appearance condition"):
        apply_appearance(tiny, "fog", np.random.default_rng(0))
    with pytest.raises(ValueError, match="uint8"):
        apply_appearance(tiny.astype(np.float32), "clean", np.random.default_rng(0))
    with pytest.raises(ValueError, match="divisible by 4"):
        apply_appearance(np.zeros((4, 10, 3), dtype=np.uint8), "clean", np.random.default_rng(0))
    with pytest.raises(ValueError, match="H >= 2"):
        apply_appearance(np.zeros((1, 8, 3), dtype=np.uint8), "clean", np.random.default_rng(0))
    with pytest.raises(TypeError, match="Generator"):
        apply_appearance(tiny, "clean", 123)  # type: ignore[arg-type]


def test_shift_panorama_yaw_rolls_columns_without_mutation() -> None:
    # 4 distinct views of width 4 (total width = 16)
    image = np.zeros((4, 16, 3), dtype=np.uint8)
    for face in range(4):
        image[:, face * 4 : (face + 1) * 4, :] = (face + 1) * 40
    snapshot = image.copy()

    zero_shift = shift_panorama_yaw(image, 0.0)
    assert zero_shift is not image
    assert np.array_equal(zero_shift, snapshot)

    plus_quarter = shift_panorama_yaw(image, pi / 2.0)
    # shift = round(-(pi/2)/(2*pi) * 16) = -4
    assert np.array_equal(plus_quarter, np.roll(snapshot, shift=-4, axis=1))
    assert np.array_equal(image, snapshot)

    minus_quarter = shift_panorama_yaw(image, -pi / 2.0)
    assert np.array_equal(minus_quarter, np.roll(snapshot, shift=4, axis=1))

    full_turn = shift_panorama_yaw(image, 2.0 * pi)
    assert np.array_equal(full_turn, snapshot)

    with pytest.raises(ValueError, match="finite"):
        shift_panorama_yaw(image, float("nan"))
    with pytest.raises(ValueError, match="finite"):
        shift_panorama_yaw(image, True)  # type: ignore[arg-type]


def test_perturbed_agent_isolates_true_pose_caches_observations_and_delegates_phase() -> None:
    raw_arena = _GuardedSensorArena(with_phase=True)
    agent = PerturbedAgent(
        raw_arena,
        condition="combined",
        compass_std_deg=12.0,
        seed=42,
        per_step=True,
    )
    assert not hasattr(agent, "true_pose")
    assert agent.phase == "outbound"
    agent.phase = "homing"
    assert raw_arena.phase == "homing"
    assert agent.phase == "homing"

    first = agent.observe()
    first_copy = first.rgb.copy()
    # Mutating caller's array must not corrupt PerturbedAgent cache.
    first.rgb[:] = 0
    second = agent.observe()
    assert raw_arena.observe_calls == 1
    assert np.array_equal(second.rgb, first_copy)
    assert second.compass_heading == first.compass_heading

    # Without underlying phase attribute, PerturbedAgent stores phase locally.
    plain_arena = _GuardedSensorArena(with_phase=False)
    plain_agent = PerturbedAgent(plain_arena, condition="clean", seed=0)
    plain_agent.phase = "search"
    assert plain_agent.phase == "search"


def test_perturbed_agent_per_step_vs_episode_level_consistency() -> None:
    per_step_agent = PerturbedAgent(
        _GuardedSensorArena(),
        condition="combined",
        compass_std_deg=10.0,
        seed=77,
        per_step=True,
    )
    episode_agent = PerturbedAgent(
        _GuardedSensorArena(),
        condition="combined",
        compass_std_deg=10.0,
        seed=77,
        per_step=False,
    )

    obs0_step = per_step_agent.observe()
    obs0_ep = episode_agent.observe()
    assert np.array_equal(obs0_step.rgb, obs0_ep.rgb)
    assert obs0_step.compass_heading == pytest.approx(obs0_ep.compass_heading)

    # Zero motion keeps underlying raw RGB and heading constant.
    obs1_step = per_step_agent.step(Motion(0.0, 0.0))
    obs1_ep = episode_agent.step(Motion(0.0, 0.0))

    assert np.array_equal(obs1_ep.rgb, obs0_ep.rgb)
    assert obs1_ep.compass_heading == pytest.approx(obs0_ep.compass_heading)
    assert not np.array_equal(obs1_step.rgb, obs0_step.rgb)
    assert obs1_step.compass_heading != pytest.approx(obs0_step.compass_heading)


def test_perturbed_agent_compass_shift_matches_reported_heading() -> None:
    arena = _GuardedSensorArena(width=64, height=16)
    expected_yaw_err = float(np.random.default_rng(5).normal(0.0, radians(15.0)))
    agent = PerturbedAgent(arena, condition="clean", compass_std_deg=15.0, seed=5, per_step=False)
    obs = agent.observe()
    assert obs.compass_heading == pytest.approx(_angle(arena.heading + expected_yaw_err))
    expected_rgb = shift_panorama_yaw(arena._base_rgb, expected_yaw_err)
    assert np.array_equal(obs.rgb, expected_rgb)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"condition": "rain"},
        {"compass_std_deg": -0.1},
        {"compass_std_deg": float("inf")},
        {"compass_std_deg": True},
        {"seed": -1},
        {"seed": False},
        {"per_step": 1},
    ],
)
def test_perturbed_agent_rejects_invalid_config(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        PerturbedAgent(_GuardedSensorArena(), **kwargs)


def test_load_calibrated_thresholds_converts_normalized_pixels_to_mse(tmp_path: Path) -> None:
    thresholds = load_calibrated_thresholds()
    expected_mse = 9903.9189453125 / 12288.0
    assert thresholds["normalized"] == pytest.approx(expected_mse, rel=1e-12)
    assert thresholds["normalized"] == pytest.approx(0.8059829870859782, rel=1e-12)
    assert thresholds["normalized_pixels"]["mse"] == pytest.approx(expected_mse, rel=1e-12)
    assert thresholds["normalized_pixels"]["raw_l2"] == pytest.approx(9903.9189453125, rel=1e-12)
    assert set(thresholds["infonce"]["seeds"]) == {0, 1, 2}
    assert thresholds["infonce"]["mean"] == pytest.approx(
        np.mean(list(thresholds["infonce"]["seeds"].values()))
    )

    custom_manifest = tmp_path / "manifest.json"
    custom_manifest.write_text(
        json.dumps(
            {
                "image_shape": [32, 128, 3],
                "models": {
                    "normalized_pixels": {"descriptor_dimension": 12288, "threshold": 6144.0},
                    "infonce": {"checkpoints": [{"seed": 0, "threshold": 0.4}]},
                    "graded_infonce": {
                        "checkpoints": [
                            {"seed": 0, "threshold": 0.30},
                            {"seed": 1, "threshold": 0.50},
                        ]
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = load_calibrated_thresholds(custom_manifest)
    assert loaded["normalized"] == pytest.approx(0.5)
    assert loaded["graded_infonce"]["mean"] == pytest.approx(0.40)
    assert loaded["graded_infonce"]["seeds"] == {0: 0.30, 1: 0.50}
