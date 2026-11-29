"""Unit tests for Level 3 multi-phase return controllers and AgentInterface isolation."""

from __future__ import annotations

from math import cos, hypot, sin
from types import SimpleNamespace

import numpy as np
import pytest

from ant_homing.level3.controllers import (
    coarse_to_fine_return,
    hybrid_handoff_return,
    odometry_return,
    visual_only_return,
)
from ant_homing.simulation import Motion, Pose


def _synthetic_rgb(x: float, y: float) -> np.ndarray:
    """Deterministic HWC uint8 image encoding continuous coordinates without clipping."""
    grid = np.arange(32 * 128 * 3, dtype=np.float32).reshape(32, 128, 3) % 64.0
    grid[:, :, 0] += 96.0 + x * 40.0
    grid[:, :, 1] += 96.0 + y * 40.0
    grid[:, :, 2] += 96.0 - (x - y) * 25.0
    return np.clip(np.rint(grid), 0, 255).astype(np.uint8)


def _decode_xy(rgb: np.ndarray) -> tuple[float, float]:
    base = np.arange(32 * 128 * 3, dtype=np.float32).reshape(32, 128, 3) % 64.0
    dx = float(np.mean(rgb[:, :, 0].astype(np.float32) - base[:, :, 0] - 96.0) / 40.0)
    dy = float(np.mean(rgb[:, :, 1].astype(np.float32) - base[:, :, 1] - 96.0) / 40.0)
    return dx, dy


def _true_distance_sq_scorer(current_rgb: np.ndarray, reference_rgb: np.ndarray) -> float:
    cx, cy = _decode_xy(current_rgb)
    rx, ry = _decode_xy(reference_rgb)
    return float((cx - rx) ** 2 + (cy - ry) ** 2)


class StrictSensorAgent:
    """Actuator fake with optional drift that raises AssertionError on true_pose access."""

    def __init__(
        self,
        x: float = 0.60,
        y: float = 0.30,
        *,
        odom_offset_x: float = 0.0,
        odom_offset_y: float = 0.0,
        collide_after: int | None = None,
    ) -> None:
        self._x = x
        self._y = y
        self._heading = 0.0
        self._odom_x = x + odom_offset_x
        self._odom_y = y + odom_offset_y
        self._collide_after = collide_after
        self.phase = "outbound"
        self.actions: list[Motion] = []
        self.phases_by_step: list[str] = []
        self.events: list[tuple[int, str, object]] = []
        self._collision = False

    @property
    def true_pose(self) -> Pose:
        raise AssertionError("Controller attempted forbidden evaluator true_pose access")

    def true_radius(self) -> float:
        return hypot(self._x, self._y)

    def mark_event(self, key: str, value: object) -> None:
        self.events.append((len(self.actions), key, value))

    def observe(self):
        return SimpleNamespace(
            rgb=_synthetic_rgb(self._x, self._y),
            odometry=Pose(self._odom_x, self._odom_y, self._heading),
            compass_heading=self._heading,
            collision=self._collision,
        )

    def step(self, motion: Motion):
        self._heading += motion.turn
        step_idx = len(self.actions) + 1
        if self._collide_after is not None and step_idx >= self._collide_after:
            self._collision = True
        else:
            self._collision = False
            dx = motion.forward * cos(self._heading)
            dy = motion.forward * sin(self._heading)
            self._x += dx
            self._y += dy
            self._odom_x += dx
            self._odom_y += dy
        self.actions.append(motion)
        self.phases_by_step.append(self.phase)
        if len(self.actions) > 400:
            raise AssertionError("Controller exceeded safety action cap")
        return self.observe()


class MinimalBareAgent:
    """Strict minimal AgentInterface with neither phase nor mark_event attributes."""

    def __init__(self, x: float = 0.30, y: float = 0.0) -> None:
        self._x = x
        self._y = y
        self._heading = 0.0

    @property
    def true_pose(self) -> Pose:
        raise AssertionError("Controller attempted forbidden evaluator true_pose access")

    def observe(self):
        return SimpleNamespace(
            rgb=_synthetic_rgb(self._x, self._y),
            odometry=Pose(self._x, self._y, self._heading),
            compass_heading=self._heading,
            collision=False,
        )

    def step(self, motion: Motion):
        self._heading += motion.turn
        self._x += motion.forward * cos(self._heading)
        self._y += motion.forward * sin(self._heading)
        return self.observe()


def test_odometry_return_reaches_origin_without_true_pose():
    agent = StrictSensorAgent(0.45, -0.30, odom_offset_x=0.20, odom_offset_y=-0.10)
    result = odometry_return(agent, step_distance=0.15, arrival_tolerance=0.05)
    assert result["stop_reason"] == "odometry_arrival"
    assert result["handoff_trigger"] == "none"
    assert result["handoff_odom_radius"] is None
    assert result["odom_steps"] == len(agent.actions) > 0
    assert result["visual_steps"] == 0
    assert all(p == "odometry_return" for p in agent.phases_by_step)
    final_odom = agent.observe().odometry
    assert hypot(final_odom.x, final_odom.y) <= 0.05
    # Drifted odometry stops away from true (0, 0), proving true_pose was not consulted.
    assert agent.true_radius() > 0.15


def test_odometry_return_handles_collision_and_bare_agent():
    blocked = StrictSensorAgent(0.60, 0.0, collide_after=2)
    res_blocked = odometry_return(blocked, step_distance=0.15)
    assert res_blocked["stop_reason"] == "blocked"
    assert res_blocked["handoff_trigger"] == "none"
    assert res_blocked["odom_steps"] == 2

    bare = MinimalBareAgent(0.25, 0.0)
    res_bare = odometry_return(bare, step_distance=0.15, arrival_tolerance=0.05)
    assert res_bare["stop_reason"] == "odometry_arrival"


def test_visual_only_return_probe4_and_klinotaxis():
    home_rgb = _synthetic_rgb(0.0, 0.0)

    probe_agent = StrictSensorAgent(0.30, 0.15)
    res_probe = visual_only_return(
        probe_agent,
        home_rgb,
        scorer=_true_distance_sq_scorer,
        controller="probe4",
        step_distance=0.15,
        match_threshold=0.01,
    )
    assert res_probe["stop_reason"] == "visual_match"
    assert res_probe["handoff_trigger"] == "immediate"
    assert res_probe["odom_steps"] == 0
    assert res_probe["visual_steps"] == len(probe_agent.actions) > 0
    assert any(m.forward < 0 for m in probe_agent.actions)
    assert all(p == "visual_homing" for p in probe_agent.phases_by_step)
    assert probe_agent.events[0][1] == "handoff_event"
    assert probe_agent.events[0][2]["trigger"] == "immediate"
    assert probe_agent.true_radius() <= 0.12

    klino_agent = StrictSensorAgent(0.25, 0.05)
    res_klino = visual_only_return(
        klino_agent,
        home_rgb,
        scorer=_true_distance_sq_scorer,
        controller="klinotaxis",
        step_distance=0.15,
        match_threshold=0.02,
    )
    assert res_klino["stop_reason"] == "visual_match"
    assert res_klino["handoff_trigger"] == "immediate"
    assert all(m.forward > 0 for m in klino_agent.actions)
    # Default step_distance=0.15 is halved to 0.075 for klinotaxis.
    assert all(abs(m.forward - 0.075) < 1e-9 for m in klino_agent.actions)

    with pytest.raises(ValueError, match="controller"):
        visual_only_return(probe_agent, home_rgb, scorer=_true_distance_sq_scorer, controller="bad")


def test_hybrid_handoff_return_odometry_radius_trigger():
    home_rgb = _synthetic_rgb(0.0, 0.0)
    # Start 0.95 m away with 0.22 m odometry drift; dead reckoning brings agent near home,
    # then visual homing corrects the drift!
    agent = StrictSensorAgent(0.80, 0.30, odom_offset_x=-0.18, odom_offset_y=0.12)
    result = hybrid_handoff_return(
        agent,
        home_rgb,
        scorer=_true_distance_sq_scorer,
        handoff_radius=0.35,
        early_handoff_scorer=None,
        step_distance=0.15,
        match_threshold=0.005,
    )
    assert result["stop_reason"] == "visual_match"
    assert result["handoff_trigger"] == "odometry_radius"
    assert result["handoff_odom_radius"] is not None
    assert result["handoff_odom_radius"] <= 0.35
    assert result["odom_steps"] > 0
    assert result["visual_steps"] > 0
    assert agent.true_radius() < 0.08
    odom_n = result["odom_steps"]
    vis_n = result["visual_steps"]
    assert agent.phases_by_step[:odom_n] == ["odometry_return"] * odom_n
    assert agent.phases_by_step[odom_n:] == ["visual_homing"] * vis_n


def test_hybrid_handoff_early_visual_familiarity_and_max_odom_radius_guard():
    home_rgb = _synthetic_rgb(0.0, 0.0)

    # Case 1: Agent is at true (0.15, 0.0), so visual score is 0.0225 <= 0.05, while
    # drifted odometry says r_hat = 0.85 (between 0.35 and 1.20). Should hand off early!
    near_home_agent = StrictSensorAgent(0.15, 0.0, odom_offset_x=0.70, odom_offset_y=0.0)
    res_early = hybrid_handoff_return(
        near_home_agent,
        home_rgb,
        scorer=_true_distance_sq_scorer,
        handoff_radius=0.35,
        early_handoff_scorer=_true_distance_sq_scorer,
        early_handoff_threshold=0.05,
        early_handoff_max_odom_radius=1.20,
        step_distance=0.15,
        match_threshold=0.005,
    )
    assert res_early["handoff_trigger"] == "visual_familiarity"
    assert res_early["odom_steps"] == 0
    assert 0.35 < res_early["handoff_odom_radius"] <= 1.20
    assert near_home_agent.true_radius() < 0.05

    # Case 2: Adversarial watchdog always returns 0.0, but agent starts at r_hat = 1.55 > 1.20.
    # Guard must block early handoff until odometry steps bring r_hat <= 1.20!
    far_agent = StrictSensorAgent(1.55, 0.0)
    watchdog_calls = 0

    def always_familiar(_curr: np.ndarray, _ref: np.ndarray) -> float:
        nonlocal watchdog_calls
        watchdog_calls += 1
        return 0.0

    res_guarded = hybrid_handoff_return(
        far_agent,
        home_rgb,
        scorer=lambda *_: 1.0,  # Stop immediately after handoff via no_visual_improvement
        handoff_radius=0.35,
        early_handoff_scorer=always_familiar,
        early_handoff_threshold=0.10,
        early_handoff_max_odom_radius=1.20,
        step_distance=0.15,
    )
    assert res_guarded["handoff_trigger"] == "visual_familiarity"
    assert res_guarded["odom_steps"] >= 3  # 1.55 -> 1.40 -> 1.25 -> 1.10 (<= 1.20)
    assert watchdog_calls == 1
    assert 0.35 < res_guarded["handoff_odom_radius"] <= 1.20


def test_hybrid_handoff_rejects_nonfinite_watchdog_score():
    home_rgb = _synthetic_rgb(0.0, 0.0)
    agent = StrictSensorAgent(0.80, 0.0)
    res = hybrid_handoff_return(
        agent,
        home_rgb,
        scorer=_true_distance_sq_scorer,
        handoff_radius=0.35,
        early_handoff_scorer=lambda *_: float("nan"),
        early_handoff_threshold=0.5,
        early_handoff_max_odom_radius=1.20,
    )
    assert res["stop_reason"] == "invalid_visual_score"
    assert res["handoff_trigger"] == "none"
    assert res["visual_steps"] == 0


def test_coarse_to_fine_return_phases_and_step_cap():
    home_rgb = _synthetic_rgb(0.0, 0.0)
    agent = StrictSensorAgent(0.75, 0.30, odom_offset_x=-0.15, odom_offset_y=0.10)
    result = coarse_to_fine_return(
        agent,
        home_rgb,
        coarse_scorer=_true_distance_sq_scorer,
        fine_scorer=_true_distance_sq_scorer,
        handoff_radius=0.35,
        early_handoff_threshold=0.08,
        coarse_switch_threshold=0.03,
        max_coarse_steps=36,
        step_distance=0.15,
        fine_step_distance=0.10,
    )
    assert result["stop_reason"] in {"visual_match", "no_visual_improvement"}
    assert result["odom_steps"] > 0
    assert result["coarse_steps"] >= 0
    assert result["fine_steps"] > 0
    assert result["visual_steps"] == result["coarse_steps"] + result["fine_steps"]
    assert result["coarse_switch_reason"] in {"visual_match", "no_visual_improvement"}
    assert agent.true_radius() < 0.06

    event_keys = [ev[1] for ev in agent.events]
    assert "handoff_event" in event_keys
    assert "coarse_switch_event" in event_keys
    distinct_phases = list(dict.fromkeys(agent.phases_by_step))
    assert distinct_phases[0] == "odometry_return"
    assert "fine_homing" in distinct_phases

    # Verify max_coarse_steps cleanly caps Phase 2 without raising _BudgetExhausted.
    capped_agent = StrictSensorAgent(0.45, 0.30, odom_offset_x=-0.20, odom_offset_y=-0.10)
    res_capped = coarse_to_fine_return(
        capped_agent,
        home_rgb,
        coarse_scorer=_true_distance_sq_scorer,
        fine_scorer=_true_distance_sq_scorer,
        handoff_radius=0.35,
        early_handoff_threshold=0.0,
        coarse_switch_threshold=0.0,
        max_coarse_steps=5,
        step_distance=0.15,
        fine_step_distance=0.10,
    )
    assert res_capped["coarse_steps"] == 5
    assert res_capped["coarse_switch_reason"] == "max_coarse_steps"
    assert res_capped["fine_steps"] > 0
    assert capped_agent.true_radius() < 0.06
