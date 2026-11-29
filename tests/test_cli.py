"""Exercise installed entry points and artifact generation, not only argument parsing."""

import json

import numpy as np
import pytest

from ant_homing.artifacts import new_output, trajectory_image
from ant_homing.cli import main


def test_render_cli_produces_observations_and_provenance(tmp_path):
    output = tmp_path / "arena"
    assert main(["render", "--output", str(output), "--seed", "2"]) == 0
    assert (output / "arena.png").stat().st_size > 100
    assert (output / "panorama.png").stat().st_size > 100
    assert json.loads((output / "config.json").read_text())["seed"] == 2
    assert json.loads((output / "provenance.json").read_text())["packages"]["pybullet"]
    assert main(["render", "--output", str(output)]) == 2


def test_demo_cli_saves_complete_episode(tmp_path):
    output = tmp_path / "demo"
    assert main(["demo", "--method", "odometry", "--output", str(output)]) == 0
    summary = json.loads((output / "summary.json").read_text())
    trajectory = json.loads((output / "trajectory.json").read_text())
    assert summary["success"]
    assert summary["endpoint_error"] < 0.05
    assert summary["steps"] == len(trajectory) - 1
    assert (output / "observations.gif").stat().st_size > 100
    assert "trajectory.json" in (output / "index.html").read_text()


def test_output_preserves_existing_files(tmp_path):
    (tmp_path / "important.txt").write_text("keep")
    with pytest.raises(ValueError, match="not empty"):
        new_output(tmp_path)
    assert (tmp_path / "important.txt").read_text() == "keep"


def test_trajectory_image_handles_an_empty_trial():
    image = trajectory_image([], 6.0)
    assert np.asarray(image).shape == (712, 640, 3)


def test_trajectory_aligns_relative_odometry_with_a_nonzero_home():
    records = [
        {"true_pose": {"x": -1.0, "y": -0.5}, "odometry": {"x": 0.0, "y": 0.0}},
        {"true_pose": {"x": -0.7, "y": -0.5}, "odometry": {"x": 0.8, "y": 0.0}},
    ]
    image = trajectory_image(records, 6.0)
    # An estimated position beyond the true endpoint lies on the amber trace,
    # translated into the same world frame as the displaced home.
    assert image.getpixel((292, 366)) == (213, 138, 22)


@pytest.mark.parametrize("settings", [{"unknown": 1}, [], None, {"arena_size": "bad"}])
def test_invalid_config_is_a_concise_error(tmp_path, settings, capsys):
    config = tmp_path / "bad.json"
    config.write_text(json.dumps(settings))
    assert main(["render", "--config", str(config), "--output", str(tmp_path / "out")]) == 2
    assert "Error:" in capsys.readouterr().err


def test_custom_route_and_independent_noise_seed_are_recorded(tmp_path):
    route = tmp_path / "route.json"
    route.write_text('[{"forward": 0.31, "turn": 0.2}]')
    output = tmp_path / "custom"
    assert (
        main(
            [
                "demo",
                "--method",
                "odometry",
                "--noise-seed",
                "23",
                "--route",
                str(route),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    summary = json.loads((output / "summary.json").read_text())
    assert summary["noise"]["seed"] == 23
    assert summary["outbound_route"] == [{"forward": 0.31, "turn": 0.2}]


def test_level3_demo_and_compare_cli_wire_strategies_and_replays(tmp_path):
    demo_out = tmp_path / "l3-demo"
    assert (
        main(
            [
                "demo",
                "--method",
                "odom_coarse_fine",
                "--seed",
                "600",
                "--noise-preset",
                "moderate",
                "--condition",
                "exposure",
                "--max-steps",
                "40",
                "--output",
                str(demo_out),
            ]
        )
        == 0
    )
    summary = json.loads((demo_out / "summary.json").read_text())
    assert summary["strategy"] == "odom_coarse_fine"
    assert summary["condition"] == "exposure"
    assert (demo_out / "replay.gif").stat().st_size > 200
    assert (demo_out / "replay.html").stat().st_size > 200

    comp_out = tmp_path / "l3-compare"
    assert (
        main(
            [
                "compare",
                "--seed",
                "600",
                "--noise-preset",
                "mild",
                "--strategies",
                "odometry_only,odom_infonce",
                "--max-steps",
                "30",
                "--output",
                str(comp_out),
            ]
        )
        == 0
    )
    assert (comp_out / "comparison.gif").stat().st_size > 200
    assert (comp_out / "comparison.html").stat().st_size > 200
    assert (comp_out / "odometry_only" / "replay.gif").stat().st_size > 200
    assert (comp_out / "odom_infonce" / "replay.html").stat().st_size > 200
