"""Unit tests for Stage 2B closed-loop homing episodes, benchmark, and CLI."""

from __future__ import annotations

import json
from math import pi
from pathlib import Path

import pytest
import torch

from ant_homing.artifacts import write_episode
from ant_homing.level2 import experiment
from ant_homing.level2.homing import (
    DEFAULT_START_RADII_M,
    DEFAULT_THRESHOLD_SCALE,
    STOP_RULES,
    evaluate_homing_benchmark,
    off_grid_bearing,
    run_homing_episode,
)
from ant_homing.simulation import SimConfig, _angle

torch.set_num_threads(1)


def test_homing_constants_and_off_grid_bearings() -> None:
    assert DEFAULT_START_RADII_M == (0.20, 0.35, 0.50, 0.75, 1.00, 1.25)
    assert STOP_RULES == ("local_min", "threshold")
    assert abs(DEFAULT_THRESHOLD_SCALE - 0.25) < 1e-12

    cardinals = (0.0, pi / 2.0, pi, -pi / 2.0)
    for k in range(4):
        phi = off_grid_bearing(k, 4)
        assert phi == pytest.approx(2.0 * pi * (k + 0.37) / 4.0)
        assert all(abs(_angle(phi - c)) > 0.1 for c in cardinals)

    with pytest.raises(ValueError):
        off_grid_bearing(4, 4)
    with pytest.raises(ValueError):
        off_grid_bearing(0, 0)


def test_run_homing_episode_enforces_forward_only_klinotaxis_and_step_budget(
    tmp_path: Path,
) -> None:
    cfg = SimConfig(seed=500, arena_size=8.0, landmark_count=24)

    klino = run_homing_episode(
        cfg,
        method="infonce",
        controller="klinotaxis",
        stop_rule="threshold",
        start_radius_m=0.25,
        max_steps=40,
        capture_frames=True,
    )
    assert klino["summary"]["reverse_actions"] == 0
    assert all(
        rec["action"]["forward"] > 0.0 for rec in klino["trajectory"] if rec["action"] is not None
    )
    assert len(klino["frames"]) == len(klino["trajectory"])
    assert klino["summary"]["match_threshold"] == pytest.approx(
        DEFAULT_THRESHOLD_SCALE * klino["summary"]["calibrated_threshold"]
    )

    episode_dir = tmp_path / "ep"
    episode_dir.mkdir()
    write_episode(klino, episode_dir)
    assert (episode_dir / "summary.json").is_file()
    assert (episode_dir / "observations.gif").is_file()

    # Tight step limit halts cleanly and is never counted as a successful stop.
    capped = run_homing_episode(
        cfg,
        method="normalized",
        controller="probe4",
        stop_rule="local_min",
        start_radius_m=0.50,
        max_steps=3,
    )
    assert capped["summary"]["steps"] == 3
    assert capped["summary"]["stop_reason"] == "step_limit"
    assert capped["summary"]["success"] is False


def test_run_homing_episode_reproducible_under_combined_and_compass_noise() -> None:
    cfg = SimConfig(seed=501, arena_size=8.0, landmark_count=24)
    kwargs = {
        "method": "normalized",
        "controller": "klinotaxis",
        "stop_rule": "local_min",
        "condition": "combined",
        "compass_std_deg": 6.0,
        "per_step_perturbation": True,
        "perturbation_seed": 19,
        "start_radius_m": 0.35,
        "max_steps": 12,
    }
    first = run_homing_episode(cfg, **kwargs)
    second = run_homing_episode(cfg, **kwargs)
    assert first["trajectory"] == second["trajectory"]
    assert first["summary"]["endpoint_error"] == pytest.approx(second["summary"]["endpoint_error"])


def test_evaluate_homing_benchmark_computes_cells_and_paired_comparisons() -> None:
    report = evaluate_homing_benchmark(
        scene_seeds=(500, 501),
        nests_per_scene=1,
        start_radii_m=(0.20, 0.50),
        bearings_per_radius=2,
        methods=("normalized", "infonce"),
        controllers=("probe4", "klinotaxis"),
        stop_rules=("local_min", "threshold"),
        conditions=("clean",),
        max_steps=24,
        seed=2026,
    )
    assert len(report["cells"]) == 2 * 2 * 2 * 1
    for cell in report["cells"]:
        assert cell["overall"]["episodes"] == 2 * 1 * 2 * 2
        assert len(cell["by_radius"]) == 2
        if cell["controller"] == "klinotaxis":
            assert cell["overall"]["reverse_actions_total"] == 0

    assert "infonce_vs_normalized__probe4__local_min__clean" in report["comparisons"]["methods"]
    assert "klinotaxis_vs_probe4__infonce__threshold__clean" in report["comparisons"]["controllers"]
    assert (
        "threshold_vs_local_min__infonce__klinotaxis__clean" in report["comparisons"]["stop_rules"]
    )


def test_experiment_cli_writes_catchment_and_homing_artifacts(tmp_path: Path) -> None:
    catchment_dir = tmp_path / "catchment_run"
    rc_catch = experiment.main(
        [
            "catchment",
            "--output",
            str(catchment_dir),
            "--scenes",
            "500",
            "--radii",
            "0.20,0.50",
            "--num-bearings",
            "4",
            "--nests-per-scene",
            "1",
            "--methods",
            "normalized",
        ]
    )
    assert rc_catch == 0
    catchment_json = json.loads((catchment_dir / "catchment.json").read_text(encoding="utf-8"))
    assert "provenance" in catchment_json
    assert "normalized" in catchment_json["methods"]
    assert (catchment_dir / "provenance.json").is_file()

    # Non-empty directory must be rejected to protect prior run artifacts.
    with pytest.raises(ValueError, match="not empty"):
        experiment.main(
            [
                "catchment",
                "--output",
                str(catchment_dir),
                "--scenes",
                "500",
                "--radii",
                "0.20",
                "--methods",
                "normalized",
            ]
        )

    homing_dir = tmp_path / "homing_run"
    rc_home = experiment.main(
        [
            "homing",
            "--output",
            str(homing_dir),
            "--scenes",
            "500",
            "--nests-per-scene",
            "1",
            "--radii",
            "0.20",
            "--bearings-per-radius",
            "2",
            "--methods",
            "normalized",
            "--controllers",
            "klinotaxis",
            "--stop-rules",
            "threshold",
            "--max-steps",
            "15",
            "--no-per-step",
        ]
    )
    assert rc_home == 0
    homing_json = json.loads((homing_dir / "homing.json").read_text(encoding="utf-8"))
    assert homing_json["config"]["per_step_perturbation"] is False
    assert len(homing_json["cells"]) == 1
    assert (homing_dir / "provenance.json").is_file()
