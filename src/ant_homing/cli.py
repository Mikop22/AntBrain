"""Command-line entry points for rendering, foraging showcase, and navigation experiments."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from PIL import Image

from .artifacts import new_output, provenance, write_episode, write_json

LEGACY_METHODS = ("odometry", "normalized", "infonce", "cnn", "hybrid")
LEVEL3_STRATEGIES = (
    "odometry_only",
    "visual_only_infonce",
    "odom_norm",
    "odom_norm_early",
    "odom_infonce",
    "odom_coarse_fine",
    "odom_graded_infonce",
)
ALL_LEVEL3_STRATEGIES = (
    *LEVEL3_STRATEGIES,
    "odom_breadcrumbs_graded",
    "odom_learning_walk",
    "odom_lazy_hybrid",
)
ALL_METHODS = (*LEGACY_METHODS, *ALL_LEVEL3_STRATEGIES)


def _settings(path: str, name: str) -> dict:
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")  # noqa: TRY004 -- external input value
    return value


def _config(args):
    from .simulation import SimConfig

    values = _settings(args.config, "Simulation configuration") if args.config else {}
    if args.seed is not None:
        values["seed"] = args.seed
    if getattr(args, "cluttered_interior", False):
        values["cluttered_interior"] = True
    try:
        return SimConfig(**values)
    except TypeError as error:
        raise ValueError(f"Invalid simulation configuration: {error}") from error


def _noise(args):
    from .level3.benchmark import NOISE_PRESETS
    from .simulation import NoiseConfig

    preset = getattr(args, "noise_preset", None)
    if args.noise and preset:
        raise ValueError("Specify at most one of --noise or --noise-preset")
    if preset:
        base = NOISE_PRESETS[preset]
        return replace(base, seed=args.noise_seed) if args.noise_seed is not None else base
    values = _settings(args.noise, "Noise configuration") if args.noise else {}
    if args.noise_seed is not None:
        values["seed"] = args.noise_seed
    try:
        return NoiseConfig(**values)
    except TypeError as error:
        raise ValueError(f"Invalid noise configuration: {error}") from error


def _parse_route(route_path: str | None):
    from .simulation import Motion

    if not route_path:
        return None
    motions = json.loads(Path(route_path).read_text())
    if not isinstance(motions, list) or not motions:
        raise ValueError("Route must be a nonempty JSON array of motion objects")
    try:
        return [Motion(**motion) for motion in motions]
    except TypeError as error:
        raise ValueError(f"Invalid route motion: {error}") from error


def _episode(args, *, method=None, config=None, capture_frames: bool | None = None):
    selected_method = method or args.method
    sim_config = config if config is not None else _config(args)
    noise_config = _noise(args)
    route = _parse_route(getattr(args, "route", None))
    record_frames = (
        capture_frames if capture_frames is not None else args.command in {"demo", "compare"}
    )

    if selected_method in ALL_LEVEL3_STRATEGIES:
        from .level3.benchmark import run_level3_episode

        return run_level3_episode(
            sim_config,
            strategy=selected_method,
            noise=noise_config,
            route_seed=getattr(args, "route_seed", 0),
            outbound=route,
            condition=getattr(args, "condition", "clean"),
            compass_std_deg=getattr(args, "compass_std_deg", 0.0),
            controller=getattr(args, "controller", "probe4"),
            max_steps=args.max_steps,
            step_distance=args.step_distance,
            success_radius=args.success_radius,
            model_seed=getattr(args, "model_seed", 0),
            checkpoint=getattr(args, "checkpoint", None),
            graded_checkpoint=getattr(args, "graded_checkpoint", None),
            capture_frames=record_frames,
        )

    from .navigation import run_episode

    return run_episode(
        sim_config,
        method=selected_method,
        noise=noise_config,
        max_steps=args.max_steps,
        step_distance=args.step_distance,
        success_radius=args.success_radius,
        checkpoint=args.checkpoint,
        capture_frames=record_frames,
        outbound=route,
    )


def _render(args):
    from .simulation import Arena

    output = new_output(args.output)
    config = _config(args)
    with Arena(config) as arena:
        Image.fromarray(arena.observe().rgb).resize((1024, 256)).save(output / "panorama.png")
        Image.fromarray(arena.render_overhead()).save(output / "arena.png")
    write_json(output / "config.json", asdict(config))
    write_json(output / "provenance.json", provenance())
    return {"output": str(output), "config": asdict(config)}


def _demo(args):
    from .replay import write_replay

    output = new_output(args.output)
    result = _episode(args, capture_frames=True)
    write_episode(result, output)
    write_replay(result, output)
    return {"output": str(output), **result["summary"]}


def _showcase(args):
    from .replay import write_replay
    from .showcase import run_showcase

    output = new_output(args.output)
    food_seed = (
        args.food_seed
        if args.food_seed is not None
        else int(np.random.SeedSequence().generate_state(1)[0])
    )
    result = run_showcase(
        _config(args),
        capture_frames=True,
        food_seed=food_seed,
        search_seed=args.search_seed,
        max_steps=args.max_steps,
    )
    write_episode(result, output)
    write_replay(result, output)
    return {"output": str(output), **result["summary"]}


def _benchmark(args):
    output = new_output(args.output)
    config = _config(args)
    seeds = [int(x) for x in args.seeds.split(",")]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not methods or len(set(seeds)) != len(seeds) or len(set(methods)) != len(methods):
        raise ValueError("Benchmark seeds and methods must not contain duplicates")
    summaries = []
    for seed in seeds:
        for method in methods:
            result = _episode(
                args, method=method, config=replace(config, seed=seed), capture_frames=False
            )
            run_output = output / f"{method}-seed-{seed}"
            run_output.mkdir()
            write_episode(result, run_output)
            summaries.append(result["summary"])
    aggregate = {}
    for method in methods:
        rows = [row for row in summaries if row["method"] == method]
        errors = [row["endpoint_error"] for row in rows]
        aggregate[method] = {
            "episodes": len(rows),
            "successes": sum(row["success"] for row in rows),
            "success_rate": float(np.mean([row["success"] for row in rows])),
            "mean_endpoint_error_m": float(np.mean(errors)),
            "median_endpoint_error_m": float(np.median(errors)),
            "mean_path_length_m": float(np.mean([row["path_length"] for row in rows])),
        }
    report = {
        "description": "Paired environment seeds across selected navigation methods/strategies.",
        "seeds": seeds,
        "methods": methods,
        "aggregate": aggregate,
        "episodes": summaries,
        "provenance": provenance(),
    }
    write_json(output / "benchmark.json", report)
    return {"output": str(output), "aggregate": aggregate}


def _compare(args):
    from .replay import write_replay, write_strategy_comparison

    output = new_output(args.output)
    config = _config(args)
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    if not strategies or len(set(strategies)) != len(strategies):
        raise ValueError("Strategies must be a nonempty list without duplicates")
    unknown = [s for s in strategies if s not in ALL_LEVEL3_STRATEGIES]
    if unknown:
        raise ValueError(f"Unknown Level 3 strategies: {unknown}")
    episodes: dict[str, dict] = {}
    summaries = []
    for strategy in strategies:
        result = _episode(args, method=strategy, config=config, capture_frames=True)
        strategy_dir = output / strategy
        strategy_dir.mkdir()
        write_episode(result, strategy_dir)
        write_replay(result, strategy_dir, max_frames=args.max_frames)
        episodes[strategy] = result
        summaries.append(result["summary"])
    comparison_paths = write_strategy_comparison(
        episodes, output, max_frames=min(args.max_frames, 84)
    )
    report = {
        "scene_seed": config.seed,
        "condition": args.condition,
        "noise_preset": args.noise_preset or ("custom" if args.noise else "none"),
        "compass_std_deg": args.compass_std_deg,
        "strategies": strategies,
        "comparison": comparison_paths,
        "episodes": summaries,
        "provenance": provenance(),
    }
    write_json(output / "comparison.json", report)
    return {
        "output": str(output),
        "comparison": comparison_paths,
        "summary": {
            row["method"]: {
                "success": row["success"],
                "endpoint_error": row["endpoint_error"],
                "steps": row["steps"],
                "handoff_trigger": row.get("handoff_trigger"),
            }
            for row in summaries
        },
    }


def _add_shared_episode_flags(command: argparse.ArgumentParser, *, default_max_steps: int) -> None:
    command.add_argument("--noise", help="JSON object with NoiseConfig fields")
    command.add_argument(
        "--noise-preset",
        choices=["none", "mild", "moderate", "heavy"],
        help="Named Level 3 odometry noise preset",
    )
    command.add_argument("--noise-seed", type=int, help="Noise replicate independent of scene seed")
    command.add_argument("--route", help="JSON array of turn-then-translate motion objects")
    command.add_argument(
        "--route-seed", type=int, default=0, help="Foraging route seed for Level 3 strategies"
    )
    command.add_argument(
        "--condition",
        choices=["clean", "exposure", "occlusion", "combined"],
        default="clean",
        help="Visual appearance condition for Level 3 strategies",
    )
    command.add_argument(
        "--compass-std-deg",
        type=float,
        default=0.0,
        help="Compass heading noise std in degrees for Level 3 strategies",
    )
    command.add_argument(
        "--controller",
        choices=["probe4", "klinotaxis", "tropotaxis", "simplex", "vector"],
        default="probe4",
        help="Local visual homing controller for Level 3 strategies",
    )
    command.add_argument(
        "--cluttered-interior",
        action="store_true",
        help="Allow landmarks inside the inner arena radius (0.65 m)",
    )
    command.add_argument("--max-steps", type=int, default=default_max_steps)
    command.add_argument("--step-distance", type=float, default=0.15)
    command.add_argument("--success-radius", type=float, default=0.25)
    command.add_argument(
        "--model-seed", type=int, default=0, help="Saved checkpoint seed (0, 1, 2)"
    )
    command.add_argument(
        "--checkpoint",
        help="InfoNCE checkpoint path (defaults to models/level1/infonce-seed-<model-seed>.pt)",
    )
    command.add_argument(
        "--graded-checkpoint",
        help="Graded InfoNCE checkpoint path (defaults to models/level2/graded-infonce-seed-<model-seed>.pt)",
    )


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="3D visual-memory navigation research sandbox")
    commands = root.add_subparsers(dest="command", required=True)
    showcase = commands.add_parser(
        "showcase", help="Ideal food pickup and direct homing demonstration"
    )
    showcase.set_defaults(function=_showcase)
    showcase.add_argument("--config", help="JSON object with SimConfig fields")
    showcase.add_argument("--seed", type=int, default=None)
    showcase.add_argument("--food-seed", type=int, help="Reproduce food placement; omitted=random")
    showcase.add_argument(
        "--search-seed", type=int, default=0, help="Search order independent of food"
    )
    showcase.add_argument("--max-steps", type=int, default=2000, help="Total action budget")
    showcase.add_argument("--output", required=True, help="New or empty artifact directory")

    for name, function in (
        ("render", _render),
        ("demo", _demo),
        ("benchmark", _benchmark),
        ("compare", _compare),
    ):
        command = commands.add_parser(name)
        command.set_defaults(function=function)
        command.add_argument("--config", help="JSON object with SimConfig fields")
        command.add_argument("--seed", type=int, default=None)
        command.add_argument("--output", required=True, help="New or empty artifact directory")
        if name == "render":
            command.add_argument("--cluttered-interior", action="store_true")
            continue
        _add_shared_episode_flags(command, default_max_steps=220 if name == "compare" else 160)
        if name == "demo":
            command.add_argument(
                "--method",
                choices=list(ALL_METHODS),
                default="normalized",
            )
        elif name == "benchmark":
            command.add_argument("--seeds", default="0,1,2")
            command.add_argument("--methods", default="odometry,normalized,infonce,hybrid")
        elif name == "compare":
            command.add_argument(
                "--strategies",
                default=",".join(LEVEL3_STRATEGIES),
                help="Comma-separated Level 3 strategies to replay side-by-side",
            )
            command.add_argument(
                "--max-frames",
                type=int,
                default=180,
                help="Cap on displayed replay frames per strategy (transitions always kept)",
            )
    return root


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        report = arguments.function(arguments)
    except (ValueError, FileNotFoundError, FileExistsError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0
