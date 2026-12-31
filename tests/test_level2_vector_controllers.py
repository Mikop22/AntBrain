"""Tests for the azimuthal vector network and the forward-only Level 2 controllers."""

from __future__ import annotations

from math import atan2, cos, degrees, hypot, pi, sin

import numpy as np
import pytest
import torch

from ant_homing.level2 import (
    CONTROLLERS,
    AzimuthalVectorNet,
    analytical_home_vector,
    compute_azimuth_profile,
    default_vector_checkpoint,
    load_vector_checkpoint,
    load_vector_predictor,
    simplex_home,
    tropotaxis_home,
    vector_home,
)
from ant_homing.level2.conditions import PerturbedAgent
from ant_homing.level2.graded_infonce import load_image_scorer
from ant_homing.simulation import Arena, Motion, Observation, Pose, SimConfig, _angle

torch.set_num_threads(1)


class _BowlSensorAgent:
    """Sensor-only agent tracking relative odometry while forbidding true_pose access."""

    def __init__(
        self,
        x: float = 0.35,
        y: float = 0.20,
        heading: float = 0.2,
        *,
        blocked_bearings: tuple[float, ...] = (),
        all_blocked: bool = False,
    ) -> None:
        self.x = x
        self.y = y
        self.odo_x = 0.0
        self.odo_y = 0.0
        self.heading = heading
        self.blocked_bearings = blocked_bearings
        self.all_blocked = all_blocked
        self.actions: list[Motion] = []
        self._collision = False

    @property
    def true_pose(self) -> Pose:
        raise AssertionError("Controller attempted forbidden true_pose access")

    def observe(self) -> Observation:
        rgb = np.zeros((32, 128, 3), dtype=np.uint8)
        return Observation(
            rgb=rgb,
            odometry=Pose(self.odo_x, self.odo_y, self.heading),
            compass_heading=self.heading,
            collision=self._collision,
        )

    def step(self, motion: Motion) -> Observation:
        self.actions.append(motion)
        if len(self.actions) > 400:
            raise AssertionError("Controller exceeded safety action bound")
        new_heading = _angle(self.heading + motion.turn)
        collides = self.all_blocked or any(
            abs(_angle(new_heading - b)) < 0.20 for b in self.blocked_bearings
        )
        self.heading = new_heading
        self._collision = collides
        if not collides:
            dx = motion.forward * cos(new_heading)
            dy = motion.forward * sin(new_heading)
            self.x += dx
            self.y += dy
            self.odo_x += dx
            self.odo_y += dy
        return self.observe()


def test_controllers_tuple_includes_all_five_controllers() -> None:
    assert CONTROLLERS == ("probe4", "klinotaxis", "tropotaxis", "simplex", "vector")


def test_analytical_home_vector_points_toward_home_on_arena_panoramas() -> None:
    errors_deg = []
    with Arena(SimConfig(seed=500, arena_size=6.0, landmark_count=14)) as arena:
        ref_rgb = arena.reset(Pose(0.0, 0.0, 0.0)).rgb
        profile = compute_azimuth_profile(ref_rgb)
        assert profile.shape == (3, 32)
        for angle_deg in (0, 60, 120, 180, -120, -60):
            theta = np.radians(angle_deg)
            cur_rgb = arena.reset(Pose(0.45 * cos(theta), 0.45 * sin(theta), 0.0)).rgb
            vx, vy, r_hat = analytical_home_vector(cur_rgb, ref_rgb)
            assert hypot(vx, vy) == pytest.approx(1.0, abs=1e-6)
            assert 0.05 <= r_hat <= 1.60
            true_vx, true_vy = -cos(theta), -sin(theta)
            cos_sim = np.clip(vx * true_vx + vy * true_vy, -1.0, 1.0)
            errors_deg.append(degrees(np.arccos(cos_sim)))
    assert float(np.median(errors_deg)) < 35.0


def test_azimuthal_vector_net_and_cached_predictor() -> None:
    import hashlib
    import json

    ckpt_path = default_vector_checkpoint(0)
    assert ckpt_path.is_file()
    assert 20_000 <= ckpt_path.stat().st_size <= 80_000

    manifest_path = ckpt_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    vec_entry = manifest["models"]["azimuth_vector"]
    digest = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    assert vec_entry["checkpoints"][0]["sha256"] == digest

    net, _encoder, saved = load_vector_checkpoint(0)
    assert isinstance(net, AzimuthalVectorNet)
    assert sum(p.numel() for p in net.parameters()) == vec_entry["parameter_count"]
    assert saved["val_metrics"]["clean_median_deg"] < 20.0
    assert saved["val_metrics"]["combined_median_deg"] < 30.0

    pred_a = load_vector_predictor(0)
    pred_b = load_vector_predictor(0)
    assert pred_a is pred_b

    with Arena(SimConfig(seed=501, arena_size=6.0, landmark_count=14)) as arena:
        ref_rgb = arena.reset(Pose(0.0, 0.0, 0.0)).rgb
        theta = 0.75
        r_true = 0.50
        cur_rgb = arena.reset(Pose(r_true * cos(theta), r_true * sin(theta), 0.0)).rgb
        bearing_rad, r_hat, dissim = pred_a(cur_rgb, ref_rgb)
        true_bearing = _angle(theta + pi)
        ang_err = abs(degrees(_angle(bearing_rad - true_bearing)))
        assert ang_err < 25.0
        assert 0.20 <= r_hat <= 0.90
        assert dissim > 0.0


def test_tropotaxis_home_forward_only_and_bowl_convergence() -> None:
    ref = np.zeros((32, 128, 3), dtype=np.uint8)
    agent = _BowlSensorAgent(0.32, -0.18, heading=0.4)
    reason = tropotaxis_home(
        agent,
        ref,
        scorer=lambda _cur, _ref: agent.x**2 + agent.y**2,
        step_distance=0.10,
        match_threshold=0.012,
    )
    assert reason == "visual_match"
    assert hypot(agent.x, agent.y) <= 0.11
    assert agent.actions
    assert all(a.forward > 0.0 for a in agent.actions)


def test_tropotaxis_home_stops_after_two_failed_rotational_scans() -> None:
    ref = np.zeros((32, 128, 3), dtype=np.uint8)
    agent = _BowlSensorAgent(0.4, 0.4, heading=0.0)
    reason = tropotaxis_home(
        agent,
        ref,
        scorer=lambda *_: 1.0,
        step_distance=0.10,
        match_threshold=0.0,
    )
    assert reason == "no_visual_improvement"
    assert len(agent.actions) == 8  # 2 rotational scans * (3 arc steps + 1 stride)
    assert all(a.forward > 0.0 for a in agent.actions)


def test_simplex_home_forward_only_and_bowl_convergence() -> None:
    ref = np.zeros((32, 128, 3), dtype=np.uint8)
    agent = _BowlSensorAgent(-0.30, 0.24, heading=-0.5)
    reason = simplex_home(
        agent,
        ref,
        scorer=lambda _cur, _ref: agent.x**2 + agent.y**2,
        step_distance=0.10,
        match_threshold=0.01,
    )
    assert reason == "visual_match"
    assert hypot(agent.x, agent.y) <= 0.10
    assert agent.actions
    assert all(a.forward > 0.0 for a in agent.actions)


def test_simplex_home_flat_landscape_terminates_after_eight_stalled_steps() -> None:
    ref = np.zeros((32, 128, 3), dtype=np.uint8)
    agent = _BowlSensorAgent(0.4, 0.4, heading=0.0)
    reason = simplex_home(
        agent,
        ref,
        scorer=lambda *_: 1.0,
        step_distance=0.10,
        match_threshold=0.0,
    )
    assert reason == "no_visual_improvement"
    assert len(agent.actions) == 8
    assert all(a.forward > 0.0 for a in agent.actions)


def test_vector_home_forward_only_adaptive_steps_and_arena_homing() -> None:
    ref = np.zeros((32, 128, 3), dtype=np.uint8)
    agent = _BowlSensorAgent(0.45, -0.30, heading=1.1)

    def synthetic_predictor(_cur: np.ndarray, _ref: np.ndarray) -> tuple[float, float, float]:
        r = hypot(agent.x, agent.y)
        bearing = atan2(-agent.y, -agent.x)
        return bearing, r, r**2

    reason = vector_home(
        agent,
        ref,
        scorer=lambda _cur, _ref: agent.x**2 + agent.y**2,
        step_distance=0.15,
        match_threshold=0.0025,
        vector_predictor=synthetic_predictor,
    )
    assert reason == "visual_match"
    assert hypot(agent.x, agent.y) <= 0.05
    assert all(a.forward > 0.0 for a in agent.actions)
    # Check adaptive step length slows down near nest
    assert agent.actions[0].forward == pytest.approx(0.15)
    assert agent.actions[-1].forward < 0.10

    # End-to-end PyBullet arena test with PerturbedAgent (no true_pose exposed)
    scorer = load_image_scorer(0)
    with Arena(SimConfig(seed=502, arena_size=6.0, landmark_count=14)) as arena:
        home_rgb = arena.reset(Pose(0.0, 0.0, 0.0)).rgb.copy()
        arena.reset(Pose(0.55, -0.35, 0.4))
        perturbed = PerturbedAgent(arena, condition="combined", compass_std_deg=2.0, seed=7)
        stop = vector_home(
            perturbed,
            home_rgb,
            scorer=scorer,
            step_distance=0.15,
            match_threshold=0.11,
        )
        assert stop in {"visual_match", "no_visual_improvement"}
        assert hypot(arena.true_pose.x, arena.true_pose.y) <= 0.25


@pytest.mark.parametrize("ctrl_fn", [tropotaxis_home, simplex_home, vector_home])
def test_forward_controllers_handle_blocked_invalid_and_bad_params(ctrl_fn) -> None:
    ref = np.zeros((32, 128, 3), dtype=np.uint8)
    trapped = _BowlSensorAgent(all_blocked=True)
    assert (
        ctrl_fn(
            trapped,
            ref,
            scorer=lambda *_: 0.5,
            step_distance=0.10,
            match_threshold=0.0,
            vector_predictor=lambda *_: (0.0, 0.5, 0.5),
        )
        == "blocked"
    )
    assert all(a.forward > 0.0 for a in trapped.actions)

    agent = _BowlSensorAgent()
    assert ctrl_fn(agent, ref, scorer=lambda *_: 0.01, match_threshold=0.05) == "visual_match"
    assert len(agent.actions) == 0
    assert (
        ctrl_fn(agent, ref, scorer=lambda *_: float("nan"), match_threshold=0.0)
        == "invalid_visual_score"
    )
    with pytest.raises(ValueError):
        ctrl_fn(agent, ref, step_distance=0.0)
