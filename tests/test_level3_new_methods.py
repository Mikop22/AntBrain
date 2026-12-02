"""Tests for Level 3 multi-snapshot breadcrumb homing and all 5 local movement controllers."""

from __future__ import annotations

from math import cos, hypot, sin
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ant_homing.level2 import graded_infonce
from ant_homing.level3 import (
    ALL_STRATEGIES,
    STRATEGIES,
    breadcrumb_return,
    evaluate_level3_benchmark,
    run_level3_episode,
)
from ant_homing.level3.controllers import (
    VALID_CONTROLLERS,
    hybrid_handoff_return,
    visual_only_return,
)
from ant_homing.simulation import CAMERA_CONVENTION, Motion, Pose, SimConfig

torch.set_num_threads(1)


def _synthetic_rgb(x: float, y: float) -> np.ndarray:
    """Deterministic HWC uint8 image encoding continuous coordinates without clipping."""
    grid = np.arange(32 * 128 * 3, dtype=np.float32).reshape(32, 128, 3) % 64.0
    grid[:, :, 0] += 96.0 + x * 35.0
    grid[:, :, 1] += 96.0 + y * 35.0
    grid[:, :, 2] += 96.0 - (x - y) * 20.0
    return np.clip(np.rint(grid), 0, 255).astype(np.uint8)


def _decode_xy(rgb: np.ndarray) -> tuple[float, float]:
    base = np.arange(32 * 128 * 3, dtype=np.float32).reshape(32, 128, 3) % 64.0
    dx = float(np.mean(rgb[:, :, 0].astype(np.float32) - base[:, :, 0] - 96.0) / 35.0)
    dy = float(np.mean(rgb[:, :, 1].astype(np.float32) - base[:, :, 1] - 96.0) / 35.0)
    return dx, dy


def _true_distance_sq_scorer(current_rgb: np.ndarray, reference_rgb: np.ndarray) -> float:
    cx, cy = _decode_xy(current_rgb)
    rx, ry = _decode_xy(reference_rgb)
    return float((cx - rx) ** 2 + (cy - ry) ** 2)


class StrictBreadcrumbAgent:
    """Sensor-isolated actuator fake with drift that forbids true_pose access."""

    def __init__(
        self,
        x: float = 1.35,
        y: float = 0.0,
        *,
        odom_offset_x: float = 0.0,
        odom_offset_y: float = 0.0,
    ) -> None:
        self._x = x
        self._y = y
        self._heading = 0.0
        self._odom_x = x + odom_offset_x
        self._odom_y = y + odom_offset_y
        self.phase = "outbound"
        self.actions: list[Motion] = []
        self.phases_by_step: list[str] = []
        self.events: list[tuple[int, str, object]] = []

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
            collision=False,
        )

    def step(self, motion: Motion):
        self._heading += motion.turn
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


def _ensure_graded_checkpoint(tmp_path: Path) -> Path | None:
    default_path = graded_infonce.MODELS_DIR / "graded-infonce-seed-0.pt"
    if default_path.is_file():
        return None
    torch.manual_seed(0)
    model = graded_infonce.build_model()
    ckpt = tmp_path / "graded-infonce-seed-0.pt"
    torch.save(
        {
            "format_version": graded_infonce.FORMAT_VERSION,
            "module": graded_infonce.NAME,
            "seed": 0,
            "epoch": 1,
            "threshold": 0.55,
            "descriptor_dim": graded_infonce.DESCRIPTOR_DIM,
            "image_shape": [32, 128, 3],
            "camera_convention": CAMERA_CONVENTION,
            "state_dict": model.state_dict(),
        },
        ckpt,
    )
    return ckpt


def test_valid_controllers_and_all_strategies_constants():
    assert VALID_CONTROLLERS == ("probe4", "klinotaxis", "tropotaxis", "simplex", "vector")
    assert len(STRATEGIES) == 7
    assert ALL_STRATEGIES == (
        *STRATEGIES,
        "odom_breadcrumbs_graded",
        "odom_learning_walk",
        "odom_lazy_hybrid",
    )


@pytest.mark.parametrize("controller", VALID_CONTROLLERS)
def test_all_five_local_controllers_in_level3_wrappers(controller: str):
    home_rgb = _synthetic_rgb(0.0, 0.0)
    agent = StrictBreadcrumbAgent(0.28, 0.12)
    res = visual_only_return(
        agent,
        home_rgb,
        scorer=_true_distance_sq_scorer,
        controller=controller,
        step_distance=0.15,
        match_threshold=0.015,
    )
    assert res["stop_reason"] in {"visual_match", "no_visual_improvement"}
    assert res["handoff_trigger"] == "immediate"
    assert res["visual_steps"] == len(agent.actions) > 0
    assert agent.true_radius() < 0.20

    hybrid_agent = StrictBreadcrumbAgent(0.60, 0.15, odom_offset_x=-0.10, odom_offset_y=0.05)
    res_hybrid = hybrid_handoff_return(
        hybrid_agent,
        home_rgb,
        scorer=_true_distance_sq_scorer,
        handoff_radius=0.35,
        controller=controller,
        step_distance=0.15,
        match_threshold=0.015,
    )
    assert res_hybrid["handoff_trigger"] == "odometry_radius"
    assert res_hybrid["odom_steps"] > 0
    assert res_hybrid["visual_steps"] > 0
    assert hybrid_agent.true_radius() < 0.18


def test_breadcrumb_return_reanchors_drift_across_intermediate_waypoints():
    breadcrumbs = [
        ((0.0, 0.0), _synthetic_rgb(0.0, 0.0)),
        ((0.45, 0.0), _synthetic_rgb(0.45, 0.0)),
        ((0.90, 0.0), _synthetic_rgb(0.90, 0.0)),
        ((1.35, 0.0), _synthetic_rgb(1.35, 0.0)),
    ]
    # Heavy lateral and longitudinal drift at turnaround (1.35, 0.25)
    agent = StrictBreadcrumbAgent(1.35, 0.25, odom_offset_x=0.30, odom_offset_y=-0.22)
    res = breadcrumb_return(
        agent,
        breadcrumbs,
        scorer=_true_distance_sq_scorer,
        familiar_threshold=0.08,
        handoff_radius=0.30,
        controller="probe4",
        step_distance=0.15,
        waypoint_max_steps=16,
        match_threshold=0.005,
    )
    assert res["stop_reason"] in {"visual_match", "no_visual_improvement"}
    assert res["breadcrumbs_stored"] == 4
    assert res["odom_steps"] > 0
    assert res["coarse_steps"] > 0
    assert res["fine_steps"] > 0
    assert res["visual_steps"] == res["coarse_steps"] + res["fine_steps"]
    assert agent.true_radius() < 0.10
    event_names = [ev[1] for ev in agent.events]
    assert "breadcrumb_event" in event_names
    assert "handoff_event" in event_names


def test_breadcrumb_return_visual_shortcut_to_home():
    breadcrumbs = [
        ((0.0, 0.0), _synthetic_rgb(0.0, 0.0)),
        ((0.45, 0.0), _synthetic_rgb(0.45, 0.0)),
        ((0.90, 0.0), _synthetic_rgb(0.90, 0.0)),
    ]
    # Agent is physically close to home (0.15, 0.0), while drifted odometry claims 0.85 m away
    agent = StrictBreadcrumbAgent(0.15, 0.0, odom_offset_x=0.70, odom_offset_y=0.0)
    res = breadcrumb_return(
        agent,
        breadcrumbs,
        scorer=_true_distance_sq_scorer,
        familiar_threshold=0.05,
        handoff_radius=0.30,
        controller="probe4",
        step_distance=0.15,
        match_threshold=0.005,
    )
    assert res["handoff_trigger"] == "visual_familiarity"
    assert res["odom_steps"] == 0
    assert res["coarse_steps"] == 0
    assert res["fine_steps"] > 0
    assert agent.true_radius() < 0.06


def test_run_level3_episode_with_odom_breadcrumbs_graded(tmp_path: Path):
    graded_ckpt = _ensure_graded_checkpoint(tmp_path)
    config = SimConfig(seed=600)
    result = run_level3_episode(
        config,
        "odom_breadcrumbs_graded",
        noise="heavy",
        noise_seed=11,
        route_seed=0,
        controller="probe4",
        max_steps=110,
        graded_checkpoint=graded_ckpt,
    )
    summary = result["summary"]
    assert summary["strategy"] == "odom_breadcrumbs_graded"
    assert summary["outbound_completed"] is True
    assert summary["homing_started"] is True
    assert 2 <= summary["snapshots"] <= 4
    assert summary["descriptor_bytes"] == 256 * summary["snapshots"]
    assert summary["memory_bytes"] == summary["snapshots"] * result["home_rgb"].nbytes

    report = evaluate_level3_benchmark(
        scenes=(600, 601),
        strategies=("odometry_only", "odom_breadcrumbs_graded"),
        noise_presets=("heavy",),
        conditions=("clean",),
        compass_stds_deg=(0.0,),
        trials_per_scene=1,
        max_steps=90,
    )
    assert set(report["aggregate"]) == {"odometry_only", "odom_breadcrumbs_graded"}
    assert "odom_breadcrumbs_graded" in report["paired_vs_reference"]


def test_execute_learning_walk_and_odom_learning_walk_episode(tmp_path: Path):
    from ant_homing.level2.azimuth_vector import execute_learning_walk

    home_rgb = _synthetic_rgb(0.0, 0.0)
    agent = StrictBreadcrumbAgent(0.0, 0.0)
    predictor, walk_info = execute_learning_walk(agent, home_rgb, loop_radius=0.18)
    assert walk_info["learning_walk_steps"] == 8
    assert walk_info["online_calibrated"] is True
    assert all(p == "learning_walk" for p in agent.phases_by_step)
    bearing, dist_m, dissim = predictor(_synthetic_rgb(0.25, 0.10), home_rgb)
    assert np.isfinite([bearing, dist_m, dissim]).all()

    graded_ckpt = _ensure_graded_checkpoint(tmp_path)
    ep = run_level3_episode(
        SimConfig(seed=604),
        "odom_learning_walk",
        noise="moderate",
        condition="combined",
        compass_std_deg=3.0,
        max_steps=110,
        graded_checkpoint=graded_ckpt,
    )
    assert ep["summary"]["strategy"] == "odom_learning_walk"
    assert ep["summary"]["success"] is True
    assert any(rec["phase"] == "learning_walk" for rec in ep["trajectory"])


def test_lazy_hybrid_return_and_minimal_grid(tmp_path: Path):
    from ant_homing.level3.controllers import lazy_hybrid_return
    from ant_homing.replay import write_minimal_grid

    breadcrumbs = [
        ((0.0, 0.0), _synthetic_rgb(0.0, 0.0)),
        ((0.45, 0.0), _synthetic_rgb(0.45, 0.0)),
        ((0.90, 0.0), _synthetic_rgb(0.90, 0.0)),
    ]
    agent = StrictBreadcrumbAgent(0.90, 0.15)
    res = lazy_hybrid_return(
        agent,
        breadcrumbs,
        scorer=_true_distance_sq_scorer,
        familiar_threshold=0.08,
        handoff_radius=0.25,
        controller="vector",
        step_distance=0.15,
        match_threshold=0.005,
    )
    assert res["stop_reason"] in {"visual_match", "no_visual_improvement"}
    assert res["odom_steps"] > 0
    assert agent.true_radius() < 0.10

    graded_ckpt = _ensure_graded_checkpoint(tmp_path)
    ep = run_level3_episode(
        SimConfig(seed=604),
        "odom_lazy_hybrid",
        noise="heavy",
        condition="combined",
        compass_std_deg=3.0,
        controller="vector",
        max_steps=110,
        graded_checkpoint=graded_ckpt,
        capture_frames=True,
    )
    assert ep["summary"]["strategy"] == "odom_lazy_hybrid"
    assert ep["summary"]["success"] is True

    grid_out = write_minimal_grid({"Scrubland (6m)": ep}, tmp_path / "min_grid", cols=1)
    assert Path(grid_out["gif"]).is_file()
    assert Path(grid_out["png"]).is_file()
    assert Path(grid_out["html"]).is_file()


def test_lazy_hybrid_corridor_reanchor_and_search_spiral():
    from ant_homing.level3.controllers import lazy_hybrid_return

    def _cluttered_catchment_scorer(cur_rgb: np.ndarray, ref_rgb: np.ndarray) -> float:
        # Outside a 0.55 m local catchment radius, perceptual aliasing flattens the gradient
        d2 = _true_distance_sq_scorer(cur_rgb, ref_rgb)
        return float(d2) if d2 <= 0.30 else 0.35

    # Agent thinks it is at (0, 0), but true pose is 1.15 m off due to long-range drift
    breadcrumbs = [
        ((0.0, 0.0), _synthetic_rgb(0.0, 0.0)),
        ((0.45, 0.0), _synthetic_rgb(0.45, 0.0)),
    ]
    drifted_agent = StrictBreadcrumbAgent(1.15, 0.25, odom_offset_x=-1.15, odom_offset_y=-0.25)
    res = lazy_hybrid_return(
        drifted_agent,
        breadcrumbs,
        scorer=_cluttered_catchment_scorer,
        familiar_threshold=0.08,
        handoff_radius=0.25,
        controller="simplex",
        step_distance=0.15,
        match_threshold=0.005,
    )
    assert "search_spiral" in drifted_agent.phases_by_step
    assert res["visual_steps"] > 0
    assert drifted_agent.true_radius() < 0.20
