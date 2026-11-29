"""Reproducible CLI runner for Level 2 catchment (Stage 2A) and homing (Stage 2B) experiments."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from ..artifacts import new_output, provenance, write_json
from .catchment import DEFAULT_RADII_M, DEFAULT_TEST_SCENES, run_catchment_sweep
from .conditions import CONDITIONS
from .controllers import CONTROLLERS
from .homing import (
    DEFAULT_START_RADII_M,
    DEFAULT_THRESHOLD_SCALE,
    STOP_RULES,
    evaluate_homing_benchmark,
)


def _parse_int_sequence(spec: str) -> tuple[int, ...]:
    values: list[int] = []
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part and not part.startswith("-"):
            bounds = part.split("-", maxsplit=1)
            start, end = int(bounds[0]), int(bounds[1])
            if end < start:
                raise ValueError(f"Invalid integer range: {part!r}")
            values.extend(range(start, end + 1))
        else:
            values.append(int(part))
    if not values:
        raise ValueError("Expected at least one integer value")
    return tuple(values)


def _parse_float_sequence(spec: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in spec.split(",") if item.strip())
    if not values:
        raise ValueError("Expected at least one float value")
    return values


def _parse_str_sequence(spec: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in spec.split(",") if item.strip())
    if not values:
        raise ValueError("Expected at least one name")
    return values


def run_catchment_experiment(output: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Execute a catchment sweep and write structured JSON artifacts to ``output``."""
    torch.set_num_threads(1)
    target = new_output(output)
    runtime_provenance = provenance()
    report = run_catchment_sweep(**kwargs)
    report["created_at_utc"] = datetime.now(UTC).isoformat()
    report["provenance"] = runtime_provenance
    write_json(target / "catchment.json", report)
    write_json(target / "provenance.json", runtime_provenance)
    return report


def run_homing_experiment(output: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Execute a homing benchmark and write structured JSON artifacts to ``output``."""
    torch.set_num_threads(1)
    target = new_output(output)
    runtime_provenance = provenance()
    report = evaluate_homing_benchmark(**kwargs)
    report["created_at_utc"] = datetime.now(UTC).isoformat()
    report["provenance"] = runtime_provenance
    write_json(target / "homing.json", report)
    write_json(target / "provenance.json", runtime_provenance)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    default_scenes = f"{DEFAULT_TEST_SCENES[0]}-{DEFAULT_TEST_SCENES[-1]}"
    default_catchment_radii = ",".join(f"{r:.2f}" for r in DEFAULT_RADII_M)
    default_homing_radii = ",".join(f"{r:.2f}" for r in DEFAULT_START_RADII_M)

    catchment_cmd = sub.add_parser("catchment", help="Run Stage 2A static catchment sweep")
    catchment_cmd.add_argument("--output", type=Path, required=True)
    catchment_cmd.add_argument("--scenes", default=default_scenes)
    catchment_cmd.add_argument("--radii", default=default_catchment_radii)
    catchment_cmd.add_argument("--num-bearings", type=int, default=8)
    catchment_cmd.add_argument("--nests-per-scene", type=int, default=4)
    catchment_cmd.add_argument("--probe-step", type=float, default=0.15)
    catchment_cmd.add_argument("--methods", default="normalized,infonce")
    catchment_cmd.add_argument("--condition", choices=CONDITIONS, default="clean")
    catchment_cmd.add_argument("--compass-std-deg", type=float, default=0.0)
    catchment_cmd.add_argument("--cluttered-interior", action="store_true")
    catchment_cmd.add_argument("--arena-size", type=float, default=8.0)
    catchment_cmd.add_argument("--camera-size", type=int, default=32)
    catchment_cmd.add_argument("--landmark-count", type=int, default=24)
    catchment_cmd.add_argument("--seed", type=int, default=2026)
    catchment_cmd.add_argument("--model-seed", type=int, default=0)

    homing_cmd = sub.add_parser("homing", help="Run Stage 2B closed-loop homing benchmark")
    homing_cmd.add_argument("--output", type=Path, required=True)
    homing_cmd.add_argument("--scenes", default=default_scenes)
    homing_cmd.add_argument("--nests-per-scene", type=int, default=2)
    homing_cmd.add_argument("--radii", default=default_homing_radii)
    homing_cmd.add_argument("--bearings-per-radius", type=int, default=4)
    homing_cmd.add_argument("--methods", default="normalized,infonce")
    homing_cmd.add_argument("--controllers", default=",".join(CONTROLLERS))
    homing_cmd.add_argument("--stop-rules", default=",".join(STOP_RULES))
    homing_cmd.add_argument("--threshold-scale", type=float, default=DEFAULT_THRESHOLD_SCALE)
    homing_cmd.add_argument("--conditions", default="clean")
    homing_cmd.add_argument("--compass-std-deg", type=float, default=0.0)
    homing_cmd.add_argument(
        "--per-step",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    homing_cmd.add_argument("--cluttered-interior", action="store_true")
    homing_cmd.add_argument("--arena-size", type=float, default=8.0)
    homing_cmd.add_argument("--camera-size", type=int, default=32)
    homing_cmd.add_argument("--landmark-count", type=int, default=24)
    homing_cmd.add_argument("--max-steps", type=int, default=160)
    homing_cmd.add_argument("--probe4-step-distance", type=float, default=0.15)
    homing_cmd.add_argument("--klinotaxis-step-distance", type=float, default=0.075)
    homing_cmd.add_argument("--success-radius", type=float, default=0.25)
    homing_cmd.add_argument("--seed", type=int, default=2026)
    homing_cmd.add_argument("--model-seed", type=int, default=0)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "catchment":
        report = run_catchment_experiment(
            args.output,
            radii_m=_parse_float_sequence(args.radii),
            num_bearings=args.num_bearings,
            nests_per_scene=args.nests_per_scene,
            probe_step=args.probe_step,
            scene_seeds=_parse_int_sequence(args.scenes),
            methods=_parse_str_sequence(args.methods),
            condition=args.condition,
            compass_std_deg=args.compass_std_deg,
            cluttered_interior=args.cluttered_interior,
            arena_size=args.arena_size,
            camera_size=args.camera_size,
            landmark_count=args.landmark_count,
            seed=args.seed,
            model_seed=args.model_seed,
        )
        summary_out = {
            m: {
                "r75": report["methods"][m]["overall"]["catchment_radius_r75"],
                "r50": report["methods"][m]["overall"]["catchment_radius_r50"],
                "probe_improvement_rate": report["methods"][m]["overall"]["probe_improvement_rate"],
            }
            for m in report["methods"]
        }
        print(json.dumps(summary_out, indent=2), flush=True)
        return 0

    report = run_homing_experiment(
        args.output,
        scene_seeds=_parse_int_sequence(args.scenes),
        nests_per_scene=args.nests_per_scene,
        start_radii_m=_parse_float_sequence(args.radii),
        bearings_per_radius=args.bearings_per_radius,
        methods=_parse_str_sequence(args.methods),
        controllers=_parse_str_sequence(args.controllers),
        stop_rules=_parse_str_sequence(args.stop_rules),
        threshold_scale=args.threshold_scale,
        conditions=_parse_str_sequence(args.conditions),
        compass_std_deg=args.compass_std_deg,
        per_step_perturbation=args.per_step,
        cluttered_interior=args.cluttered_interior,
        arena_size=args.arena_size,
        camera_size=args.camera_size,
        landmark_count=args.landmark_count,
        max_steps=args.max_steps,
        probe4_step_distance=args.probe4_step_distance,
        klinotaxis_step_distance=args.klinotaxis_step_distance,
        success_radius=args.success_radius,
        seed=args.seed,
        model_seed=args.model_seed,
    )
    summary_out = [
        {
            "method": cell["method"],
            "controller": cell["controller"],
            "stop_rule": cell["stop_rule"],
            "condition": cell["condition"],
            "success_rate": cell["overall"]["success_rate"],
            "median_endpoint_error_m": cell["overall"]["median_endpoint_error_m"],
        }
        for cell in report["cells"]
    ]
    print(json.dumps(summary_out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
