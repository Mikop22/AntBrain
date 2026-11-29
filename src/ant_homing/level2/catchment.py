"""Stage 2A static catchment-basin analysis on held-out scenes (500..511).

Evaluates rotational-translational score profiles, 4-direction physical probe
descent rates, negative-gradient cosine alignment toward the nest, and outer
catchment radii (R75 and R50) without online controller confounds.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import cos, hypot, pi, radians, sin
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..level1.evaluation import paired_scene_interval
from ..level1.pixels import encode as encode_pixels
from ..level1.pixels import normalized_image_distance
from ..simulation import Arena, Pose, SimConfig
from .conditions import (
    CONDITIONS,
    apply_appearance,
    load_calibrated_thresholds,
    shift_panorama_yaw,
)

DEFAULT_RADII_M = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 1.00, 1.25, 1.50)
DEFAULT_TEST_SCENES = tuple(range(500, 512))
METHODS = ("normalized", "infonce", "graded_infonce")
PROBE_BEARINGS = (0.0, pi / 2.0, pi, -pi / 2.0)
MIN_IMPROVEMENT = 1e-7


@dataclass(frozen=True)
class MethodBackend:
    """Resolved visual similarity scorer, batch evaluator, and calibrated threshold."""

    method: str
    scorer: Callable[[np.ndarray, np.ndarray], float]
    batch_distances: Callable[[np.ndarray, np.ndarray], np.ndarray]
    threshold: float | None
    checkpoint_path: Path | None
    checkpoint_sha256: str | None
    checkpoint_file_bytes: int


def load_method_backend(
    method: str,
    *,
    model_seed: int = 0,
    checkpoint: str | Path | None = None,
    thresholds: Mapping[str, Any] | None = None,
) -> MethodBackend:
    """Resolve scorer, batched encoder, and calibrated threshold for a Level 1/2 method."""
    if method not in METHODS:
        raise ValueError(f"Unknown visual method: {method!r}")
    if not isinstance(model_seed, int) or isinstance(model_seed, bool) or model_seed < 0:
        raise ValueError("model_seed must be a nonnegative integer")

    calibrated = load_calibrated_thresholds() if thresholds is None else thresholds
    if method == "normalized":
        norm_threshold = float(calibrated["normalized"])

        def _pixel_batch(images: np.ndarray, reference: np.ndarray) -> np.ndarray:
            if len(images) == 0:
                return np.empty(0, dtype=np.float64)
            encoded = encode_pixels(np.concatenate([reference[None], images], axis=0))
            diffs = encoded[1:] - encoded[0]
            return np.mean(diffs * diffs, axis=1, dtype=np.float64)

        return MethodBackend(
            method=method,
            scorer=normalized_image_distance,
            batch_distances=_pixel_batch,
            threshold=norm_threshold,
            checkpoint_path=None,
            checkpoint_sha256=None,
            checkpoint_file_bytes=0,
        )

    if method == "infonce":
        from ..level1 import infonce as neural_module
    else:
        from . import graded_infonce as neural_module  # type: ignore[attr-defined]

    ckpt_path = (
        Path(checkpoint)
        if checkpoint is not None
        else Path(neural_module.default_checkpoint(model_seed))
    )
    ckpt_sha256: str | None = None
    ckpt_bytes = 0
    if ckpt_path.is_file():
        with ckpt_path.open("rb") as handle:
            ckpt_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        ckpt_bytes = ckpt_path.stat().st_size

    scorer = neural_module.load_image_scorer(ckpt_path)
    saved_info: Mapping[str, Any] = {}
    if hasattr(neural_module, "load_checkpoint") and hasattr(neural_module, "encode"):
        model, saved_info = neural_module.load_checkpoint(ckpt_path)
        model.eval()

        def _neural_batch(images: np.ndarray, reference: np.ndarray) -> np.ndarray:
            if len(images) == 0:
                return np.empty(0, dtype=np.float64)
            combined = np.concatenate([reference[None], images], axis=0)
            chunks: list[np.ndarray] = []
            with torch.inference_mode():
                for start in range(0, len(combined), 128):
                    part = combined[start : start + 128].transpose(0, 3, 1, 2)
                    tensor = torch.from_numpy(np.ascontiguousarray(part)).float() / 255.0
                    chunks.append(neural_module.encode(model, tensor).cpu().numpy())
            encoded = np.concatenate(chunks, axis=0)
            diffs = encoded[1:] - encoded[0]
            return np.sum(diffs * diffs, axis=1, dtype=np.float64)

        batch_fn = _neural_batch
    else:

        def _fallback_batch(images: np.ndarray, reference: np.ndarray) -> np.ndarray:
            return np.asarray([scorer(img, reference) for img in images], dtype=np.float64)

        batch_fn = _fallback_batch

    resolved_threshold: float | None = None
    method_entry = calibrated.get(method)
    if checkpoint is None and isinstance(method_entry, Mapping):
        seeds_map = method_entry.get("seeds", {})
        if model_seed in seeds_map:
            resolved_threshold = float(seeds_map[model_seed])
    if resolved_threshold is None and saved_info.get("threshold") is not None:
        resolved_threshold = float(saved_info["threshold"])
    if (
        resolved_threshold is None
        and isinstance(method_entry, Mapping)
        and method_entry.get("mean") is not None
    ):
        resolved_threshold = float(method_entry["mean"])

    return MethodBackend(
        method=method,
        scorer=scorer,
        batch_distances=batch_fn,
        threshold=resolved_threshold,
        checkpoint_path=ckpt_path,
        checkpoint_sha256=ckpt_sha256,
        checkpoint_file_bytes=ckpt_bytes,
    )


def sample_interior_nests(
    arena: Arena,
    count: int,
    rng: np.random.Generator,
    *,
    max_radius: float = 1.50,
    extra_margin: float = 0.20,
    min_spacing: float = 0.50,
) -> list[Pose]:
    """Sample collision-free interior nest locations with margin from walls and obstacles."""
    if count < 1:
        raise ValueError("count must be at least 1")
    half = arena.config.arena_size / 2.0
    wall_limit = max(0.25, half - arena.config.agent_radius - max_radius - extra_margin)
    preferred_radius = min(wall_limit, max(0.60, half * 0.30))
    fallback_radius = max(0.15, half - arena.config.agent_radius - 0.15)
    clearance = min(0.15, max(0.0, extra_margin))

    poses: list[Pose] = []
    for _ in range(count):
        placed = False
        for radius_limit, spacing, check_cardinals, attempts in (
            (preferred_radius, min_spacing, True, 2000),
            (wall_limit, min(0.25, min_spacing), True, 2000),
            (fallback_radius, 0.0, False, 4000),
        ):
            for _attempt in range(attempts):
                r_sample = radius_limit * float(np.sqrt(rng.uniform(0.0, 1.0)))
                angle = float(rng.uniform(-pi, pi))
                fx, fy = r_sample * cos(angle), r_sample * sin(angle)
                if not arena._is_free(fx, fy):
                    continue
                if (
                    check_cardinals
                    and clearance > 0.0
                    and not all(
                        arena._is_free(fx + dx, fy + dy)
                        for dx, dy in (
                            (clearance, 0.0),
                            (-clearance, 0.0),
                            (0.0, clearance),
                            (0.0, -clearance),
                        )
                    )
                ):
                    continue
                if spacing > 0.0 and any(hypot(fx - p.x, fy - p.y) < spacing for p in poses):
                    continue
                poses.append(Pose(fx, fy, 0.0))
                placed = True
                break
            if placed:
                break
        if not placed:
            raise RuntimeError("Could not sample collision-free interior nest pose")
    return poses


def _perturb_view(
    raw_rgb: np.ndarray,
    *,
    condition: str,
    compass_std_deg: float,
    rng: np.random.Generator,
) -> np.ndarray:
    yaw_err = float(rng.normal(0.0, radians(compass_std_deg))) if compass_std_deg > 0.0 else 0.0
    shifted = shift_panorama_yaw(raw_rgb, yaw_err)
    return apply_appearance(shifted, condition, rng)


def _interpolate_catchment_radius(
    radii: Sequence[float],
    rates: Sequence[float | None],
    target: float,
    probe_step: float,
) -> float:
    """Compute largest contiguous outer radius meeting ``rate >= target`` from inner outward."""
    valid = [
        (float(r), float(rate)) for r, rate in zip(radii, rates, strict=True) if rate is not None
    ]
    if not valid:
        return 0.0
    valid_radii = [pair[0] for pair in valid]
    valid_rates = [pair[1] for pair in valid]

    # Radii smaller than probe_step can geometrically overshoot the nest on a fixed-length
    # cardinal step; start the outward scan at the innermost radius >= probe_step when present.
    start_idx = next(
        (i for i, r in enumerate(valid_radii) if r >= probe_step - 1e-9),
        0,
    )
    if valid_rates[start_idx] < target:
        inner_hits = [i for i in range(start_idx) if valid_rates[i] >= target]
        if not inner_hits:
            return 0.0
        idx = inner_hits[-1]
    else:
        idx = start_idx
        while idx + 1 < len(valid_radii) and valid_rates[idx + 1] >= target:
            idx += 1

    if idx == len(valid_radii) - 1:
        return valid_radii[idx]

    r0, r1 = valid_radii[idx], valid_radii[idx + 1]
    y0, y1 = valid_rates[idx], valid_rates[idx + 1]
    if y0 <= y1:
        return r0
    fraction = (y0 - target) / (y0 - y1)
    return float(r0 + fraction * (r1 - r0))


def _summarize_points(
    rows: list[dict[str, Any]],
    *,
    radii: tuple[float, ...],
    threshold: float | None,
    probe_step: float,
) -> dict[str, Any]:
    outer_rows: list[dict[str, Any]] = []
    for r in reversed(radii):
        candidate = [row for row in rows if row["radius_m"] == r]
        if candidate:
            outer_rows = candidate
            break
    outer_mean = float(np.mean([r["distance"] for r in outer_rows])) if outer_rows else 1.0
    norm_scale = (
        float(threshold)
        if threshold is not None and threshold > 0.0
        else (outer_mean if outer_mean > 0.0 else 1.0)
    )

    by_radius: list[dict[str, Any]] = []
    radius_rates: list[float | None] = []
    for r in radii:
        bucket = [row for row in rows if row["radius_m"] == r]
        if not bucket:
            radius_rates.append(None)
            by_radius.append(
                {
                    "radius_m": float(r),
                    "points": 0,
                    "mean_distance": None,
                    "mean_normalized_distance": None,
                    "familiar_acceptance_rate": None,
                    "probe_improvement_rate": None,
                    "mean_cosine_alignment": None,
                }
            )
            continue
        distances = np.asarray([row["distance"] for row in bucket], dtype=np.float64)
        accept = float(np.mean(distances <= threshold)) if threshold is not None else 0.0
        improve_rate = float(np.mean([row["probe_improves"] for row in bucket]))
        cos_align = float(np.mean([row["cosine_alignment"] for row in bucket]))
        mean_dist = float(np.mean(distances))
        radius_rates.append(improve_rate)
        by_radius.append(
            {
                "radius_m": float(r),
                "points": len(bucket),
                "mean_distance": mean_dist,
                "mean_normalized_distance": float(mean_dist / norm_scale),
                "familiar_acceptance_rate": accept,
                "probe_improvement_rate": improve_rate,
                "mean_cosine_alignment": cos_align,
            }
        )

    r75 = _interpolate_catchment_radius(radii, radius_rates, 0.75, probe_step)
    r50 = _interpolate_catchment_radius(radii, radius_rates, 0.50, probe_step)

    if rows:
        all_distances = np.asarray([row["distance"] for row in rows], dtype=np.float64)
        mean_dist_all = float(np.mean(all_distances))
        overall = {
            "points": len(rows),
            "mean_distance": mean_dist_all,
            "mean_normalized_distance": float(mean_dist_all / norm_scale),
            "familiar_acceptance_rate": (
                float(np.mean(all_distances <= threshold)) if threshold is not None else 0.0
            ),
            "probe_improvement_rate": float(np.mean([row["probe_improves"] for row in rows])),
            "mean_cosine_alignment": float(np.mean([row["cosine_alignment"] for row in rows])),
            "catchment_radius_r75": r75,
            "catchment_radius_r50": r50,
        }
    else:
        overall = {
            "points": 0,
            "mean_distance": None,
            "mean_normalized_distance": None,
            "familiar_acceptance_rate": None,
            "probe_improvement_rate": None,
            "mean_cosine_alignment": None,
            "catchment_radius_r75": 0.0,
            "catchment_radius_r50": 0.0,
        }

    return {
        "normalization_scale": norm_scale,
        "overall": overall,
        "by_radius": by_radius,
    }


def run_catchment_sweep(
    radii_m: Sequence[float] = DEFAULT_RADII_M,
    *,
    num_bearings: int = 8,
    nests_per_scene: int = 4,
    probe_step: float = 0.15,
    scene_seeds: Sequence[int] = DEFAULT_TEST_SCENES,
    methods: Sequence[str] = ("normalized", "infonce"),
    condition: str = "clean",
    compass_std_deg: float = 0.0,
    cluttered_interior: bool = False,
    arena_size: float = 8.0,
    camera_size: int = 32,
    landmark_count: int = 24,
    seed: int = 2026,
    model_seed: int = 0,
    checkpoints: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Run Stage 2A radial catchment-basin sweep across held-out scenes."""
    if not radii_m:
        raise ValueError("radii_m must be nonempty")
    raw_radii = [float(r) for r in radii_m]
    if not np.isfinite(raw_radii).all() or min(raw_radii) <= 0.0:
        raise ValueError("radii_m must contain positive finite radii")
    radii = tuple(sorted(raw_radii))
    if len(set(radii)) != len(radii):
        raise ValueError("radii_m must not contain duplicate radii")

    if not isinstance(num_bearings, int) or isinstance(num_bearings, bool) or num_bearings < 1:
        raise ValueError("num_bearings must be a positive integer")
    if (
        not isinstance(nests_per_scene, int)
        or isinstance(nests_per_scene, bool)
        or nests_per_scene < 1
    ):
        raise ValueError("nests_per_scene must be a positive integer")
    if isinstance(probe_step, bool) or not np.isfinite(probe_step) or probe_step <= 0.0:
        raise ValueError("probe_step must be a positive finite number")
    if not scene_seeds:
        raise ValueError("scene_seeds must be nonempty")
    scenes = tuple(int(s) for s in scene_seeds)
    if (
        any(isinstance(s, bool) for s in scene_seeds)
        or min(scenes) < 0
        or len(set(scenes)) != len(scenes)
    ):
        raise ValueError("scene_seeds must be unique nonnegative integers")
    if not methods:
        raise ValueError("methods must be nonempty")
    method_list = tuple(methods)
    if len(set(method_list)) != len(method_list) or any(m not in METHODS for m in method_list):
        raise ValueError(f"methods must be unique values from {METHODS}")
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition!r}")
    if (
        isinstance(compass_std_deg, bool)
        or not np.isfinite(compass_std_deg)
        or compass_std_deg < 0.0
    ):
        raise ValueError("compass_std_deg must be a finite nonnegative number")
    if not isinstance(cluttered_interior, bool):
        raise ValueError("cluttered_interior must be a boolean")  # noqa: TRY004 -- config contract
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(model_seed, int) or isinstance(model_seed, bool) or model_seed < 0:
        raise ValueError("model_seed must be a nonnegative integer")

    thresholds = load_calibrated_thresholds()
    backends = {
        method: load_method_backend(
            method,
            model_seed=model_seed,
            checkpoint=(checkpoints or {}).get(method),
            thresholds=thresholds,
        )
        for method in method_list
    }

    rows_by_method: dict[str, list[dict[str, Any]]] = {method: [] for method in method_list}
    probe_step_f = float(probe_step)

    for scene_seed in scenes:
        sim_config = SimConfig(
            seed=scene_seed,
            arena_size=float(arena_size),
            camera_size=camera_size,
            landmark_count=landmark_count,
            cluttered_interior=cluttered_interior,
        )
        nest_rng = np.random.default_rng(np.random.SeedSequence([seed, scene_seed, 0]))
        obs_rng = np.random.default_rng(np.random.SeedSequence([seed, scene_seed, 1]))

        with Arena(sim_config) as arena:
            nests = sample_interior_nests(
                arena,
                nests_per_scene,
                nest_rng,
                max_radius=max(radii),
                extra_margin=probe_step_f + 0.05,
            )
            for nest_idx, home in enumerate(nests):
                home_rgb = arena.reset(home).rgb.copy()
                images: list[np.ndarray] = []
                point_specs: list[dict[str, Any]] = []

                for r in radii:
                    for b in range(num_bearings):
                        theta = 2.0 * pi * b / num_bearings
                        px = home.x + r * cos(theta)
                        py = home.y + r * sin(theta)
                        if not arena._is_free(px, py):
                            continue
                        center_pose = Pose(px, py, 0.0)
                        raw_center = arena.reset(center_pose).rgb
                        center_rgb = _perturb_view(
                            raw_center,
                            condition=condition,
                            compass_std_deg=float(compass_std_deg),
                            rng=obs_rng,
                        )
                        center_idx = len(images)
                        images.append(center_rgb)

                        probes: list[tuple[int, float, float, int]] = []
                        for p_dir_idx, phi in enumerate(PROBE_BEARINGS):
                            qx = px + probe_step_f * cos(phi)
                            qy = py + probe_step_f * sin(phi)
                            probe_pose = Pose(qx, qy, phi)
                            if arena._segment_collides(center_pose, probe_pose):
                                continue
                            raw_probe = arena.reset(probe_pose).rgb
                            probe_rgb = _perturb_view(
                                raw_probe,
                                condition=condition,
                                compass_std_deg=float(compass_std_deg),
                                rng=obs_rng,
                            )
                            probe_idx = len(images)
                            images.append(probe_rgb)
                            probes.append((p_dir_idx, qx, qy, probe_idx))

                        point_specs.append(
                            {
                                "scene": scene_seed,
                                "nest_index": nest_idx,
                                "radius_m": float(r),
                                "bearing_rad": theta,
                                "px": px,
                                "py": py,
                                "center_idx": center_idx,
                                "probes": probes,
                            }
                        )

                if not images:
                    continue
                stacked_images = np.stack(images, axis=0)
                for method in method_list:
                    backend = backends[method]
                    scores = backend.batch_distances(stacked_images, home_rgb)
                    for spec in point_specs:
                        px = spec["px"]
                        py = spec["py"]
                        d_center = hypot(px - home.x, py - home.y)
                        score_center = float(scores[spec["center_idx"]])

                        best_score = score_center
                        best_probe_pos: tuple[float, float] | None = None
                        probe_map: dict[int, float] = {}
                        for p_dir_idx, qx, qy, p_img_idx in spec["probes"]:
                            p_score = float(scores[p_img_idx])
                            probe_map[p_dir_idx] = p_score
                            if p_score < best_score - MIN_IMPROVEMENT:
                                best_score = p_score
                                best_probe_pos = (qx, qy)

                        probe_improves = (
                            best_probe_pos is not None
                            and hypot(best_probe_pos[0] - home.x, best_probe_pos[1] - home.y)
                            < d_center - 1e-12
                        )

                        if 0 in probe_map and 2 in probe_map:
                            gx = (probe_map[2] - probe_map[0]) / (2.0 * probe_step_f)
                        elif 0 in probe_map:
                            gx = (score_center - probe_map[0]) / probe_step_f
                        elif 2 in probe_map:
                            gx = (probe_map[2] - score_center) / probe_step_f
                        else:
                            gx = 0.0

                        if 1 in probe_map and 3 in probe_map:
                            gy = (probe_map[3] - probe_map[1]) / (2.0 * probe_step_f)
                        elif 1 in probe_map:
                            gy = (score_center - probe_map[1]) / probe_step_f
                        elif 3 in probe_map:
                            gy = (probe_map[3] - score_center) / probe_step_f
                        else:
                            gy = 0.0

                        grad_norm = hypot(gx, gy)
                        tx, ty = home.x - px, home.y - py
                        target_norm = hypot(tx, ty)
                        if grad_norm <= 1e-12 or target_norm <= 1e-12:
                            cosine = 0.0
                        else:
                            cosine = float(
                                np.clip((gx * tx + gy * ty) / (grad_norm * target_norm), -1.0, 1.0)
                            )

                        rows_by_method[method].append(
                            {
                                "scene": spec["scene"],
                                "nest_index": spec["nest_index"],
                                "radius_m": spec["radius_m"],
                                "distance": score_center,
                                "probe_improves": bool(probe_improves),
                                "cosine_alignment": cosine,
                            }
                        )

    method_reports: dict[str, Any] = {}
    scene_metrics: dict[str, dict[str, dict[int, float]]] = {}

    for method in method_list:
        backend = backends[method]
        rows = rows_by_method[method]
        summary = _summarize_points(
            rows,
            radii=radii,
            threshold=backend.threshold,
            probe_step=probe_step_f,
        )
        per_scene: dict[str, Any] = {}
        scene_metrics[method] = {
            "probe_improvement_rate": {},
            "mean_cosine_alignment": {},
            "catchment_radius_r75": {},
            "catchment_radius_r50": {},
        }
        for scene_seed in scenes:
            s_rows = [row for row in rows if row["scene"] == scene_seed]
            s_summary = _summarize_points(
                s_rows,
                radii=radii,
                threshold=backend.threshold,
                probe_step=probe_step_f,
            )
            per_scene[str(scene_seed)] = s_summary["overall"]
            if s_summary["overall"]["points"] > 0:
                for metric_key in scene_metrics[method]:
                    scene_metrics[method][metric_key][scene_seed] = float(
                        s_summary["overall"][metric_key]
                    )

        method_reports[method] = {
            "method": method,
            "threshold": backend.threshold,
            "normalization_scale": summary["normalization_scale"],
            "checkpoint": str(backend.checkpoint_path) if backend.checkpoint_path else None,
            "checkpoint_sha256": backend.checkpoint_sha256,
            "checkpoint_file_bytes": backend.checkpoint_file_bytes,
            "overall": summary["overall"],
            "by_radius": summary["by_radius"],
            "scenes": per_scene,
        }

    comparisons: dict[str, Any] = {}
    for idx_left in range(1, len(method_list)):
        for idx_right in range(idx_left):
            left_m = method_list[idx_left]
            right_m = method_list[idx_right]
            pair_key = f"{left_m}_vs_{right_m}"
            pair_result: dict[str, Any] = {}
            for metric_key in (
                "probe_improvement_rate",
                "mean_cosine_alignment",
                "catchment_radius_r75",
                "catchment_radius_r50",
            ):
                shared = set(scene_metrics[left_m][metric_key]) & set(
                    scene_metrics[right_m][metric_key]
                )
                if shared:
                    pair_result[metric_key] = paired_scene_interval(
                        scene_metrics[left_m][metric_key],
                        scene_metrics[right_m][metric_key],
                        seed=seed,
                    )
            comparisons[pair_key] = pair_result

    return {
        "schema_version": 1,
        "config": {
            "radii_m": list(radii),
            "num_bearings": num_bearings,
            "nests_per_scene": nests_per_scene,
            "probe_step": probe_step_f,
            "scene_seeds": list(scenes),
            "methods": list(method_list),
            "condition": condition,
            "compass_std_deg": float(compass_std_deg),
            "cluttered_interior": cluttered_interior,
            "arena_size": float(arena_size),
            "camera_size": camera_size,
            "landmark_count": landmark_count,
            "seed": seed,
            "model_seed": model_seed,
        },
        "methods": method_reports,
        "comparisons": comparisons,
    }
