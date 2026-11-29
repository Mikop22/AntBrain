"""CLI experiment runner and report writer for the Level 3 foraging + homing benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import torch

from ..artifacts import new_output, provenance, write_episode, write_json
from ..replay import write_replay
from ..simulation import SimConfig
from .benchmark import (
    DEFAULT_SCENES,
    NOISE_PRESETS,
    STRATEGIES,
    evaluate_level3_benchmark,
    run_level3_episode,
)
from .controllers import VALID_CONTROLLERS


def _format_markdown_report(report: dict) -> str:
    lines = [
        "# Level 3 Full-Loop Foraging & Homing Benchmark",
        "",
        f"- **Scenes**: `{report['scenes']}`",
        f"- **Strategies**: `{', '.join(report['strategies'])}`",
        f"- **Noise presets**: `{', '.join(report['noise_presets'])}`",
        f"- **Appearance conditions**: `{', '.join(report['conditions'])}`",
        f"- **Compass noise (deg std)**: `{report['compass_stds_deg']}`",
        f"- **Controller**: `{report['controller']}`",
        f"- **Trials per scene**: `{report['trials_per_scene']}`",
        "",
        "## Overall Strategy Aggregate",
        "",
        (
            "| Strategy | Episodes | Success Rate | Mean Error (m)"
            " | Median Error (m) | Mean Odom Steps | Mean Visual Steps |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for strat in report["strategies"]:
        row = report["aggregate"][strat]
        sr = f"{100.0 * row['success_rate']:.1f}%" if row["success_rate"] is not None else "n/a"
        mean_err = (
            f"{row['mean_endpoint_error_m']:.3f}"
            if row["mean_endpoint_error_m"] is not None
            else "n/a"
        )
        med_err = (
            f"{row['median_endpoint_error_m']:.3f}"
            if row["median_endpoint_error_m"] is not None
            else "n/a"
        )
        odom_s = f"{row['mean_odom_steps']:.1f}" if row["mean_odom_steps"] is not None else "n/a"
        vis_s = f"{row['mean_visual_steps']:.1f}" if row["mean_visual_steps"] is not None else "n/a"
        lines.append(
            f"| `{strat}` | {row['episodes']} | {sr} | {mean_err}"
            f" | {med_err} | {odom_s} | {vis_s} |"
        )

    if len(report["noise_presets"]) > 1:
        lines.extend(["", "## Success Rate by Odometry Noise Preset", ""])
        header = "| Strategy | " + " | ".join(report["noise_presets"]) + " |"
        sep = "| --- | " + " | ".join("---:" for _ in report["noise_presets"]) + " |"
        lines.extend([header, sep])
        for strat in report["strategies"]:
            cells = []
            for preset in report["noise_presets"]:
                sr_val = report["by_noise"][preset][strat]["success_rate"]
                cells.append(f"{100.0 * sr_val:.1f}%" if sr_val is not None else "n/a")
            lines.append(f"| `{strat}` | " + " | ".join(cells) + " |")

    if report["paired_vs_reference"]:
        lines.extend(
            [
                "",
                "## Paired Scene Bootstrap Differences vs Reference",
                "",
                (
                    "| Strategy | Reference | Mean Success Diff | 95% CI"
                    " | Mean Error Diff (m) | 95% CI |"
                ),
                "| --- | --- | ---: | --- | ---: | --- |",
            ]
        )
        for strat, comp in report["paired_vs_reference"].items():
            s_diff = comp["success_rate_diff"]
            e_diff = comp["endpoint_error_diff_m"]
            s_ci = f"[{s_diff['ci95'][0]:+.3f}, {s_diff['ci95'][1]:+.3f}]"
            e_ci = f"[{e_diff['ci95'][0]:+.3f}, {e_diff['ci95'][1]:+.3f}]"
            lines.append(
                f"| `{strat}` | `{comp['reference_strategy']}` "
                f"| {s_diff['mean_difference']:+.3f} | {s_ci} "
                f"| {e_diff['mean_difference']:+.3f} | {e_ci} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_level3_experiment(
    output: str | Path,
    *,
    scenes: Sequence[int] = DEFAULT_SCENES,
    strategies: Sequence[str] = STRATEGIES,
    noise_presets: Sequence[str] = ("none", "mild", "moderate", "heavy"),
    conditions: Sequence[str] = ("clean",),
    compass_stds_deg: Sequence[float] = (0.0,),
    trials_per_scene: int = 1,
    controller: str = "probe4",
    model_seeds: Sequence[int] = (0,),
    arena_size: float = 6.0,
    landmark_count: int = 14,
    cluttered_interior: bool = False,
    max_steps: int = 220,
    step_distance: float = 0.15,
    fine_step_distance: float = 0.10,
    handoff_radius: float = 0.35,
    success_radius: float = 0.25,
    reference_strategy: str = "odometry_only",
    save_replays: bool = False,
) -> dict:
    """Execute the Level 3 benchmark suite and persist JSON + Markdown artifacts."""
    torch.set_num_threads(1)
    target = new_output(output)
    started_at = datetime.now(UTC).isoformat()
    base_config = SimConfig(
        seed=0,
        arena_size=arena_size,
        landmark_count=landmark_count,
        cluttered_interior=cluttered_interior,
    )
    report = evaluate_level3_benchmark(
        scenes=scenes,
        strategies=strategies,
        noise_presets=noise_presets,
        conditions=conditions,
        compass_stds_deg=compass_stds_deg,
        trials_per_scene=trials_per_scene,
        controller=controller,
        model_seeds=model_seeds,
        base_config=base_config,
        max_steps=max_steps,
        step_distance=step_distance,
        fine_step_distance=fine_step_distance,
        handoff_radius=handoff_radius,
        success_radius=success_radius,
        reference_strategy=reference_strategy,
    )
    report["started_at_utc"] = started_at
    report["completed_at_utc"] = datetime.now(UTC).isoformat()
    report["provenance"] = provenance()

    if save_replays and report["scenes"]:
        demo_scene = int(report["scenes"][0])
        demo_preset = (
            "moderate" if "moderate" in report["noise_presets"] else report["noise_presets"][-1]
        )
        demo_condition = report["conditions"][0]
        demo_compass = float(report["compass_stds_deg"][0])
        replays_dir = target / "replays"
        replays_dir.mkdir(exist_ok=True)
        demo_cfg = SimConfig(
            seed=demo_scene,
            arena_size=arena_size,
            landmark_count=landmark_count,
            cluttered_interior=cluttered_interior,
        )
        for strat in report["strategies"]:
            ep = run_level3_episode(
                demo_cfg,
                strat,
                noise=demo_preset,
                noise_seed=demo_scene,
                route_seed=0,
                condition=demo_condition,
                compass_std_deg=demo_compass,
                controller=controller,
                max_steps=max_steps,
                step_distance=step_distance,
                fine_step_distance=fine_step_distance,
                handoff_radius=handoff_radius,
                success_radius=success_radius,
                model_seed=int(report["model_seeds"][0]),
                capture_frames=True,
            )
            strat_dir = replays_dir / f"{strat}-scene-{demo_scene}"
            strat_dir.mkdir()
            write_episode(ep, strat_dir)
            write_replay(ep, strat_dir)

    write_json(target / "benchmark.json", report)
    (target / "summary.md").write_text(_format_markdown_report(report), encoding="utf-8")
    return report


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    p.add_argument(
        "--scenes",
        default=",".join(str(s) for s in DEFAULT_SCENES),
        help="Comma-separated scene seeds (default: 600..611)",
    )
    p.add_argument(
        "--strategies",
        default=",".join(STRATEGIES),
        help="Comma-separated Level 3 strategies",
    )
    p.add_argument(
        "--noise-presets",
        default=",".join(NOISE_PRESETS),
        help="Comma-separated odometry noise presets",
    )
    p.add_argument(
        "--conditions",
        default="clean",
        help="Comma-separated appearance conditions",
    )
    p.add_argument(
        "--compass-stds-deg",
        default="0.0",
        help="Comma-separated compass heading noise std values in degrees",
    )
    p.add_argument("--trials-per-scene", type=int, default=1)
    p.add_argument("--controller", choices=list(VALID_CONTROLLERS), default="probe4")
    p.add_argument("--model-seeds", default="0", help="Comma-separated neural checkpoint seeds")
    p.add_argument("--arena-size", type=float, default=6.0)
    p.add_argument("--landmark-count", type=int, default=14)
    p.add_argument("--cluttered-interior", action="store_true")
    p.add_argument("--max-steps", type=int, default=220)
    p.add_argument("--step-distance", type=float, default=0.15)
    p.add_argument("--fine-step-distance", type=float, default=0.10)
    p.add_argument("--handoff-radius", type=float, default=0.35)
    p.add_argument("--success-radius", type=float, default=0.25)
    p.add_argument("--reference-strategy", default="odometry_only")
    p.add_argument("--save-replays", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        scenes = [int(x) for x in args.scenes.split(",") if x.strip()]
        strategies = [x.strip() for x in args.strategies.split(",") if x.strip()]
        noise_presets = [x.strip() for x in args.noise_presets.split(",") if x.strip()]
        conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
        compass_stds = [float(x) for x in args.compass_stds_deg.split(",") if x.strip()]
        model_seeds = [int(x) for x in args.model_seeds.split(",") if x.strip()]
        report = run_level3_experiment(
            args.output,
            scenes=scenes,
            strategies=strategies,
            noise_presets=noise_presets,
            conditions=conditions,
            compass_stds_deg=compass_stds,
            trials_per_scene=args.trials_per_scene,
            controller=args.controller,
            model_seeds=model_seeds,
            arena_size=args.arena_size,
            landmark_count=args.landmark_count,
            cluttered_interior=args.cluttered_interior,
            max_steps=args.max_steps,
            step_distance=args.step_distance,
            fine_step_distance=args.fine_step_distance,
            handoff_radius=args.handoff_radius,
            success_radius=args.success_radius,
            reference_strategy=args.reference_strategy,
            save_replays=args.save_replays,
        )
    except (ValueError, TypeError, FileNotFoundError, FileExistsError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "output": str(args.output),
                "aggregate": report["aggregate"],
                "paired_vs_reference": report["paired_vs_reference"],
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
