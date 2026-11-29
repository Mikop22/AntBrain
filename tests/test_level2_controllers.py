"""Unit tests for Level 2 probe4_home and forward-only klinotaxis_home controllers."""

from __future__ import annotations

from math import cos, hypot, pi, sin

import numpy as np
import pytest
import torch

from ant_homing.level2.controllers import (
    CONTROLLERS,
    _step_forward_with_recovery,
    klinotaxis_home,
    probe4_home,
)
from ant_homing.simulation import Motion, Observation, Pose, _angle

torch.set_num_threads(1)


class _BowlSensorAgent:
    """Sensor-only agent encoding (x, y) into an image for bowl-shaped visual distance."""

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
        self.heading = heading
        self.blocked_bearings = blocked_bearings
        self.all_blocked = all_blocked
        self.actions: list[Motion] = []
        self._collision = False

    @property
    def true_pose(self) -> Pose:
        raise AssertionError("Controller attempted forbidden true_pose access")

    def observe(self) -> Observation:
        # Encode position coordinate into dummy pixels so a custom scorer can read RGB only.
        rgb = np.zeros((8, 32, 3), dtype=np.uint8)
        return Observation(
            rgb=rgb,
            odometry=Pose(self.x, self.y, self.heading),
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
            self.x += motion.forward * cos(new_heading)
            self.y += motion.forward * sin(new_heading)
        return self.observe()


def test_controllers_tuple_exports_expected_names() -> None:
    assert CONTROLLERS == ("probe4", "klinotaxis", "tropotaxis", "simplex", "vector")


def test_probe4_vs_klinotaxis_forward_only_and_sensor_isolation() -> None:
    reference = np.zeros((8, 32, 3), dtype=np.uint8)

    probe_agent = _BowlSensorAgent(0.30, 0.15, heading=0.0)
    probe_reason = probe4_home(
        probe_agent,
        reference,
        scorer=lambda _cur, _ref: probe_agent.x**2 + probe_agent.y**2,
        step_distance=0.15,
        match_threshold=0.005,
    )
    assert probe_reason == "visual_match"
    assert hypot(probe_agent.x, probe_agent.y) <= 0.08
    assert any(a.forward < 0.0 for a in probe_agent.actions)

    klino_agent = _BowlSensorAgent(0.35, -0.20, heading=0.0)
    klino_reason = klinotaxis_home(
        klino_agent,
        reference,
        scorer=lambda _cur, _ref: klino_agent.x**2 + klino_agent.y**2,
        step_distance=0.075,
        match_threshold=0.01,
    )
    assert klino_reason == "visual_match"
    assert hypot(klino_agent.x, klino_agent.y) <= 0.10
    assert klino_agent.actions
    assert all(a.forward > 0.0 for a in klino_agent.actions)


def test_klinotaxis_local_min_stops_after_three_overshoots_near_minimum() -> None:
    reference = np.zeros((8, 32, 3), dtype=np.uint8)
    agent = _BowlSensorAgent(0.30, 0.10, heading=pi / 3.0)
    reason = klinotaxis_home(
        agent,
        reference,
        scorer=lambda _cur, _ref: agent.x**2 + agent.y**2,
        step_distance=0.075,
        match_threshold=0.0,
    )
    assert reason == "no_visual_improvement"
    assert hypot(agent.x, agent.y) < 0.16
    assert all(a.forward > 0.0 for a in agent.actions)


def test_klinotaxis_flat_landscape_terminates_in_six_steps() -> None:
    reference = np.zeros((8, 32, 3), dtype=np.uint8)
    agent = _BowlSensorAgent(0.4, 0.4, heading=0.0)
    reason = klinotaxis_home(
        agent,
        reference,
        scorer=lambda *_: 1.0,
        step_distance=0.075,
        match_threshold=0.0,
    )
    assert reason == "no_visual_improvement"
    assert len(agent.actions) == 6
    assert all(a.forward == pytest.approx(0.075) for a in agent.actions)


def test_step_forward_with_recovery_rotates_ninety_degrees_and_handles_full_block() -> None:
    agent = _BowlSensorAgent(0.0, 0.0, heading=0.0, blocked_bearings=(0.0,))
    obs, used_bearing, ok = _step_forward_with_recovery(agent, 0.075, 0.0)
    assert ok is True
    assert not obs.collision
    assert used_bearing == pytest.approx(pi / 2.0)
    assert len(agent.actions) == 2
    assert all(a.forward == pytest.approx(0.075) for a in agent.actions)

    trapped = _BowlSensorAgent(0.0, 0.0, heading=0.0, all_blocked=True)
    reason = klinotaxis_home(
        trapped,
        np.zeros((8, 32, 3), dtype=np.uint8),
        scorer=lambda *_: 0.5,
        step_distance=0.075,
        match_threshold=0.0,
    )
    assert reason == "blocked"
    assert len(trapped.actions) == 4
    assert all(a.forward > 0.0 for a in trapped.actions)


def test_controllers_handle_immediate_match_and_invalid_scores() -> None:
    ref = np.zeros((8, 32, 3), dtype=np.uint8)
    agent = _BowlSensorAgent()
    assert (
        klinotaxis_home(agent, ref, scorer=lambda *_: 0.02, match_threshold=0.05) == "visual_match"
    )
    assert len(agent.actions) == 0

    assert klinotaxis_home(agent, ref, scorer=lambda *_: float("nan")) == "invalid_visual_score"
    assert probe4_home(agent, ref, scorer=lambda *_: float("inf")) == "invalid_visual_score"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"step_distance": 0.0},
        {"step_distance": -0.1},
        {"step_distance": True},
        {"match_threshold": -0.01},
        {"min_improvement": -1e-5},
        {"step_distance": float("nan")},
    ],
)
def test_controllers_reject_invalid_parameters(kwargs: dict) -> None:
    agent = _BowlSensorAgent()
    ref = np.zeros((8, 32, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        klinotaxis_home(agent, ref, **kwargs)
    with pytest.raises(ValueError):
        probe4_home(agent, ref, **kwargs)
