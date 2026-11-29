"""Unit tests for Stage 2A catchment-basin sweeps and metrics."""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pytest
import torch

from ant_homing import level2
from ant_homing.level1.data import DEFAULT_SCENES
from ant_homing.level2.catchment import (
    DEFAULT_RADII_M,
    DEFAULT_TEST_SCENES,
    _interpolate_catchment_radius,
    run_catchment_sweep,
)

torch.set_num_threads(1)


def test_default_catchment_constants_are_scene_disjoint_from_level1() -> None:
    assert isinstance(DEFAULT_TEST_SCENES, tuple)
    assert list(DEFAULT_TEST_SCENES) == list(range(500, 512))
    level1_scenes = {s for split in DEFAULT_SCENES.values() for s in split}
    assert not (set(DEFAULT_TEST_SCENES) & level1_scenes)
    assert DEFAULT_RADII_M == (
        0.05,
        0.10,
        0.15,
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.75,
        1.00,
        1.25,
        1.50,
    )


def test_interpolate_catchment_radius_handles_overshoot_zone_and_crossings() -> None:
    radii = (0.05, 0.10, 0.15, 0.30, 0.50, 1.00)
    # 0.05 and 0.10 are < probe_step=0.15 (geometric step overshoot near nest);
    # 0.15..0.50 meet >= 0.75, dropping to 0.55 at 1.00.
    rates = (0.0, 0.50, 1.0, 0.90, 0.80, 0.55)
    r75 = _interpolate_catchment_radius(radii, rates, 0.75, probe_step=0.15)
    # Linear interpolation between (0.50, 0.80) and (1.00, 0.55): 0.50 + (0.05/0.25)*0.50 = 0.60
    assert r75 == pytest.approx(0.60)

    r50 = _interpolate_catchment_radius(radii, rates, 0.50, probe_step=0.15)
    assert r50 == pytest.approx(1.00)
    assert r50 >= r75

    # Never meets threshold anywhere -> 0.0
    assert _interpolate_catchment_radius(radii, (0.0, 0.1, 0.2, 0.2, 0.1, 0.0), 0.75, 0.15) == 0.0


def test_run_catchment_sweep_computes_radial_metrics_and_paired_intervals() -> None:
    report = run_catchment_sweep(
        radii_m=(0.05, 0.20, 0.50, 1.25),
        num_bearings=4,
        nests_per_scene=1,
        probe_step=0.15,
        scene_seeds=(500, 501),
        methods=("normalized", "infonce"),
        condition="clean",
        compass_std_deg=0.0,
        seed=2026,
    )
    assert set(report["methods"]) == {"normalized", "infonce"}
    for method in ("normalized", "infonce"):
        entry = report["methods"][method]
        overall = entry["overall"]
        assert overall["points"] == 2 * 4 * 4
        assert entry["threshold"] > 0.0
        assert overall["mean_normalized_distance"] == pytest.approx(
            overall["mean_distance"] / entry["threshold"]
        )
        assert 0.0 <= overall["familiar_acceptance_rate"] <= 1.0
        assert 0.0 <= overall["probe_improvement_rate"] <= 1.0
        assert -1.0 <= overall["mean_cosine_alignment"] <= 1.0
        assert overall["catchment_radius_r50"] >= overall["catchment_radius_r75"] >= 0.0

        by_radius = entry["by_radius"]
        assert [r["radius_m"] for r in by_radius] == [0.05, 0.20, 0.50, 1.25]
        # Visual dissimilarity grows from 0.05 m near nest out to 1.25 m.
        assert by_radius[0]["mean_distance"] < by_radius[-1]["mean_distance"]

    comp = report["comparisons"]["infonce_vs_normalized"]
    for key in (
        "probe_improvement_rate",
        "mean_cosine_alignment",
        "catchment_radius_r75",
        "catchment_radius_r50",
    ):
        assert comp[key]["scenes"] == 2
        assert len(comp[key]["ci95"]) == 2


def test_run_catchment_sweep_supports_lazy_graded_infonce_and_perturbations(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dummy_ckpt = tmp_path / "graded-seed-0.pt"
    dummy_ckpt.write_bytes(b"graded-test-weights")

    fake_graded = types.ModuleType("ant_homing.level2.graded_infonce")
    fake_graded.default_checkpoint = lambda seed=0: dummy_ckpt  # type: ignore[attr-defined]
    fake_graded.load_image_scorer = lambda _path: (  # type: ignore[attr-defined]
        lambda cur, ref: (
            float(np.mean((cur.astype(np.float32) - ref.astype(np.float32)) ** 2)) / 65025.0
        )
    )
    monkeypatch.setattr(level2, "graded_infonce", fake_graded, raising=False)

    report = run_catchment_sweep(
        radii_m=(0.20, 0.60),
        num_bearings=4,
        nests_per_scene=1,
        scene_seeds=(500,),
        methods=("normalized", "graded_infonce"),
        condition="combined",
        compass_std_deg=5.0,
        cluttered_interior=True,
        seed=99,
    )
    graded_entry = report["methods"]["graded_infonce"]
    assert graded_entry["overall"]["points"] > 0
    assert graded_entry["checkpoint"] == str(dummy_ckpt)
    assert graded_entry["checkpoint_sha256"] is not None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"radii_m": ()},
        {"radii_m": (-0.1, 0.2)},
        {"radii_m": (0.2, 0.2)},
        {"num_bearings": 0},
        {"nests_per_scene": 0},
        {"probe_step": 0.0},
        {"scene_seeds": ()},
        {"methods": ("unknown",)},
        {"condition": "snow"},
        {"compass_std_deg": -1.0},
        {"cluttered_interior": 1},
    ],
)
def test_run_catchment_sweep_validates_inputs(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        run_catchment_sweep(**kwargs)
