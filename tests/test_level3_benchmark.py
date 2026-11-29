"""End-to-end tests for Level 3 foraging routes, 7 strategies, benchmark, and replay output."""

from __future__ import annotations

import json
from math import hypot
from pathlib import Path

import numpy as np
import pytest
import torch

from ant_homing.artifacts import write_episode
from ant_homing.level2 import graded_infonce
from ant_homing.level3 import (
    NOISE_PRESETS,
    STRATEGIES,
    evaluate_level3_benchmark,
    experiment,
    generate_foraging_route,
    resolve_noise,
    run_level3_episode,
)
from ant_homing.level3.benchmark import _Level3EpisodeRecorder
from ant_homing.replay import write_replay
from ant_homing.simulation import CAMERA_CONVENTION, Arena, NoiseConfig, Pose, SimConfig

torch.set_num_threads(1)


def _ensure_graded_checkpoint(tmp_path: Path) -> Path | None:
    """Use saved Level 2 checkpoint if present; otherwise create a temporary valid one."""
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


def test_noise_presets_and_strategy_constants():
    assert STRATEGIES == (
        "odometry_only",
        "visual_only_infonce",
        "odom_norm",
        "odom_norm_early",
        "odom_infonce",
        "odom_coarse_fine",
        "odom_graded_infonce",
    )
    assert set(NOISE_PRESETS) == {"none", "mild", "moderate", "heavy"}
    assert NOISE_PRESETS["none"] == NoiseConfig(0.0, 0.0, 0.0, 0.0)
    assert NOISE_PRESETS["mild"] == NoiseConfig(
        distance_std=0.04,
        heading_std=0.03,
        distance_bias=0.06,
        heading_bias=0.015,
    )
    assert NOISE_PRESETS["moderate"] == NoiseConfig(
        distance_std=0.07,
        heading_std=0.05,
        distance_bias=0.10,
        heading_bias=0.025,
    )
    assert NOISE_PRESETS["heavy"] == NoiseConfig(
        distance_std=0.10,
        heading_std=0.07,
        distance_bias=0.14,
        heading_bias=0.035,
    )

    name, cfg = resolve_noise("moderate", noise_seed=42)
    assert name == "moderate"
    assert cfg.seed == 42
    assert cfg.distance_bias == pytest.approx(0.10)

    custom_name, custom_cfg = resolve_noise(NoiseConfig(distance_std=0.02, seed=7))
    assert custom_name == "custom"
    assert custom_cfg.seed == 7

    with pytest.raises(ValueError, match="Unknown noise preset"):
        resolve_noise("extreme")


@pytest.mark.parametrize("cluttered", [False, True])
def test_generate_foraging_route_geometry_and_arena_non_mutation(cluttered: bool):
    config = SimConfig(seed=600, cluttered_interior=cluttered)
    noise = NoiseConfig(distance_std=0.05, heading_std=0.03, seed=9)
    with Arena(config, noise=noise) as arena:
        arena.reset(Pose(0.0, 0.0, 0.0))
        rng_state_before = arena._rng.bit_generator.state
        route_rng = np.random.default_rng(1234)
        route = generate_foraging_route(arena, route_rng)

        # Arena pose, odometry, and noise RNG must not have been mutated.
        assert arena.true_pose == Pose(0.0, 0.0, 0.0)
        assert arena.observe().odometry == Pose(0.0, 0.0, 0.0)
        assert arena._rng.bit_generator.state == rng_state_before

        assert len(route) == 12
        total_forward = sum(m.forward for m in route)
        assert total_forward == pytest.approx(2.40)
        assert all(m.forward == pytest.approx(0.20) for m in route)

        for motion in route:
            obs = arena.step(motion)
            assert not obs.collision
        end_pose = arena.true_pose
        displacement = hypot(end_pose.x, end_pose.y)
        assert 1.35 <= displacement <= 1.85


def test_recorder_forbids_true_pose_access():
    with Arena(SimConfig(seed=600)) as arena:
        recorder = _Level3EpisodeRecorder(arena, arena, max_steps=10, capture_frames=False)
        with pytest.raises(AssertionError, match="true_pose"):
            _ = recorder.true_pose


def test_all_seven_strategies_run_end_to_end(tmp_path: Path):
    graded_ckpt = _ensure_graded_checkpoint(tmp_path)
    config = SimConfig(seed=600)
    summaries: dict[str, dict] = {}

    for strategy in STRATEGIES:
        result = run_level3_episode(
            config,
            strategy,
            noise="moderate",
            noise_seed=11,
            route_seed=0,
            max_steps=90,
            graded_checkpoint=graded_ckpt if strategy == "odom_graded_infonce" else None,
            capture_frames=(strategy == "odom_coarse_fine"),
        )
        summary = result["summary"]
        summaries[strategy] = summary
        trajectory = result["trajectory"]

        assert summary["method"] == strategy
        assert summary["strategy"] == strategy
        assert summary["outbound_completed"] is True
        assert summary["homing_started"] is True
        assert summary["outbound_steps"] == 12
        assert 1.35 <= summary["outbound_displacement_m"] <= 1.85
        assert len(trajectory) == summary["steps"] + 1
        assert result["home_rgb"].shape == (32, 128, 3)
        assert result["final_rgb"].shape == (32, 128, 3)

        phases = {rec["phase"] for rec in trajectory[1:]}
        assert "outbound" in phases

        if strategy == "odometry_only":
            assert summary["handoff_trigger"] == "none"
            assert summary["handoff_step"] is None
            assert summary["snapshots"] == 0
            assert summary["memory_bytes"] == 0
            assert "odometry_return" in phases
        elif strategy == "visual_only_infonce":
            assert summary["handoff_trigger"] == "immediate"
            assert summary["handoff_step"] == 12
            assert summary["odom_steps"] == 0
            assert "visual_homing" in phases
        elif strategy == "odom_coarse_fine":
            assert summary["handoff_trigger"] in {"odometry_radius", "visual_familiarity"}
            assert summary["handoff_step"] is not None
            assert summary["handoff_true_error_m"] is not None
            assert len(result["frames"]) == len(trajectory)
            # Verify write_episode + write_replay compatibility on Level 3 coarse-to-fine run!
            ep_dir = tmp_path / "coarse_fine_replay"
            ep_dir.mkdir()
            write_episode(result, ep_dir)
            write_replay(result, ep_dir)
            assert (ep_dir / "summary.json").is_file()
            assert (ep_dir / "replay.gif").is_file()
            assert (ep_dir / "replay.html").is_file()
        else:
            assert summary["handoff_trigger"] in {"odometry_radius", "visual_familiarity"}
            assert summary["handoff_step"] is not None
            assert summary["handoff_true_error_m"] is not None

    # All 7 strategies share the exact same deterministic outbound trajectory & drift!
    displacements = {round(s["outbound_displacement_m"], 9) for s in summaries.values()}
    drifts = {round(s["outbound_odom_drift_m"], 9) for s in summaries.values()}
    assert len(displacements) == 1
    assert len(drifts) == 1


def test_hybrid_coarse_fine_recovers_from_heavy_odometry_drift():
    config = SimConfig(seed=601)
    odom_ep = run_level3_episode(
        config,
        "odometry_only",
        noise="heavy",
        noise_seed=5,
        route_seed=0,
    )
    hybrid_ep = run_level3_episode(
        config,
        "odom_coarse_fine",
        noise="heavy",
        noise_seed=5,
        route_seed=0,
    )
    assert odom_ep["summary"]["endpoint_error"] > 0.25
    assert hybrid_ep["summary"]["success"] is True
    assert hybrid_ep["summary"]["endpoint_error"] < 0.15
    assert hybrid_ep["summary"]["endpoint_error"] < odom_ep["summary"]["endpoint_error"]


def test_evaluate_level3_benchmark_and_experiment_cli(tmp_path: Path):
    report = evaluate_level3_benchmark(
        scenes=(600, 601),
        strategies=("odometry_only", "odom_norm", "odom_coarse_fine"),
        noise_presets=("none", "heavy"),
        conditions=("clean", "exposure"),
        compass_stds_deg=(0.0, 5.0),
        trials_per_scene=1,
        max_steps=80,
    )
    assert report["scenes"] == [600, 601]
    assert set(report["aggregate"]) == {"odometry_only", "odom_norm", "odom_coarse_fine"}
    assert set(report["by_noise"]) == {"none", "heavy"}
    assert set(report["by_condition"]) == {"clean", "exposure"}
    assert set(report["paired_vs_reference"]) == {"odom_norm", "odom_coarse_fine"}
    for strat in ("odom_norm", "odom_coarse_fine"):
        ci = report["paired_vs_reference"][strat]["success_rate_diff"]["ci95"]
        assert len(ci) == 2
        assert ci[0] <= ci[1]

    out_dir = tmp_path / "exp_out"
    rc = experiment.main(
        [
            "--output",
            str(out_dir),
            "--scenes",
            "600,601",
            "--strategies",
            "odometry_only,odom_coarse_fine",
            "--noise-presets",
            "heavy",
            "--max-steps",
            "80",
        ]
    )
    assert rc == 0
    saved = json.loads((out_dir / "benchmark.json").read_text(encoding="utf-8"))
    assert saved["strategies"] == ["odometry_only", "odom_coarse_fine"]
    assert (out_dir / "summary.md").is_file()
