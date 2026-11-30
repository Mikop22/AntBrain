"""Annotated episode replays with synchronized evaluator and agent views."""

from __future__ import annotations

import base64
import html as html_lib
import io
import json
from collections.abc import Mapping
from itertools import pairwise
from math import cos, hypot, radians, sin, tan
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .simulation import Arena, SimConfig

PHASE_COLORS = {
    "learning_walk": "#db2777",
    "outbound": "#2563eb",
    "odometry_return": "#7c3aed",
    "coarse_homing": "#0891b2",
    "fine_homing": "#059669",
    "visual_homing": "#15916c",
    "homing": "#15916c",
    "returning": "#15916c",
    "delivered": "#15916c",
}


def project_overhead(x: float, y: float, arena_size: float, size: int) -> tuple[float, float]:
    """Project floor coordinates using Arena.render_overhead's perspective camera."""
    scale = size / (2 * tan(radians(32)) * arena_size * 0.95)
    return size / 2 + x * scale, size / 2 - y * scale


def _encode(image: Image.Image) -> str:
    """Encode an HTML replay frame as a compact lossy WebP base64 string."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="WEBP", quality=82, method=6)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _display_indices(records: list[dict], limit: int) -> list[int]:
    """Subsample long routes while preserving phase, handoff, cargo and delivery transitions."""
    stride = max(1, int(np.ceil(len(records) / limit)))
    chosen = set(range(0, len(records), stride)) | {len(records) - 1}
    for index, (previous, current) in enumerate(pairwise(records), start=1):
        if (
            (previous["phase"], previous.get("carrying"))
            != (current["phase"], current.get("carrying"))
            or current.get("handoff_event")
            or current.get("coarse_switch_event")
        ):
            chosen.add(index)
            if index > 0:
                chosen.add(index - 1)
    return sorted(chosen)


def _world_odometry_trail(records: list[dict]) -> list[dict[str, float]]:
    """Translate relative dead-reckoning coordinates into the initial true pose frame."""
    if not records:
        return []
    origin = records[0]
    ox, oy = origin["odometry"]["x"], origin["odometry"]["y"]
    hx, hy = origin["true_pose"]["x"], origin["true_pose"]["y"]
    return [
        {
            "x": float(rec["odometry"]["x"] - ox + hx),
            "y": float(rec["odometry"]["y"] - oy + hy),
            "yaw": float(rec["odometry"].get("yaw", 0.0)),
        }
        for rec in records
    ]


def _handoff_index(records: list[dict], summary: dict) -> int | None:
    for idx, rec in enumerate(records):
        if rec.get("handoff_event"):
            return idx
    step = summary.get("handoff_step")
    if isinstance(step, int) and 0 <= step < len(records):
        return step
    for idx in range(1, len(records)):
        prev_phase = records[idx - 1]["phase"]
        curr_phase = records[idx]["phase"]
        if prev_phase == "odometry_return" and curr_phase in {
            "visual_homing",
            "coarse_homing",
            "fine_homing",
        }:
            return idx
    return None


def _coarse_switch_index(records: list[dict], summary: dict) -> int | None:
    for idx, rec in enumerate(records):
        if rec.get("coarse_switch_event"):
            return idx
    step = summary.get("coarse_switch_step")
    if isinstance(step, int) and 0 <= step < len(records):
        return step
    for idx in range(1, len(records)):
        if records[idx - 1]["phase"] == "coarse_homing" and records[idx]["phase"] == "fine_homing":
            return idx
    return None


def _phase_label(
    records: list[dict],
    index: int,
    summary: dict,
    *,
    handoff_idx: int | None,
    coarse_switch_idx: int | None,
) -> str:
    record = records[index]
    action = record.get("action")
    if index == 0:
        return "Home view stored"
    if index == len(records) - 1:
        return "Finished: " + str(summary["stop_reason"]).replace("_", " ")
    if handoff_idx is not None and index == handoff_idx:
        event = record.get("handoff_event") or {}
        trigger = str(event.get("trigger") or summary.get("handoff_trigger") or "handoff")
        return f"Handoff Point ({trigger.replace('_', ' ')}): switching to visual homing"
    if coarse_switch_idx is not None and index == coarse_switch_idx:
        return "Coarse-to-Fine Switch: starting 0.10 m pixel vernier homing"
    phase = record["phase"]
    reversing = bool(action and action["forward"] < 0)
    if phase == "learning_walk":
        return "Learning Walk (PI -> Vision): calibrating azimuthal home vector"
    if phase == "outbound":
        if summary.get("strategy"):
            return "Outbound Foraging: following meandering route"
        return "Outbound: leaving home"
    if phase == "odometry_return":
        return "Odometry Return: dead-reckoning toward (0, 0)"
    if phase == "coarse_homing":
        return (
            "Coarse Visual Homing (InfoNCE): reversing probe"
            if reversing
            else "Coarse Visual Homing (InfoNCE): probing / advancing"
        )
    if phase == "fine_homing":
        return (
            "Fine Visual Homing (Pixels 0.10 m): reversing probe"
            if reversing
            else "Fine Visual Homing (Pixels 0.10 m): vernier docking"
        )
    if phase == "visual_homing":
        return (
            "Visual Homing: reversing a probe"
            if reversing
            else "Visual Homing: probing / advancing"
        )
    if reversing:
        return "Homing: reversing a probe"
    return "Homing: probing / advancing"


def _draw_diamond(
    draw: ImageDraw.ImageDraw, x: float, y: float, radius: float, fill: str, outline: str = "white"
) -> None:
    pts = [(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)]
    draw.polygon(pts, fill=fill, outline=outline)


def _ant_scale(arena_size: float, tile_size: float) -> float:
    """Compute ant sprite scale proportional to the arena's projected pillar width."""
    px_per_m = tile_size / (2.0 * tan(radians(32)) * arena_size * 0.95)
    # Physical ant body length ~ 0.14 m (~8.5 units in sprite coordinates)
    return float(np.clip(px_per_m * 0.14 / 8.5, 0.36, 0.95))


def _draw_ant(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    yaw: float,
    *,
    scale: float = 0.65,
    step: int = 0,
) -> None:
    """Draw a top-down articulated ant sprite proportional to the physical pillars."""
    c = cos(yaw)
    s = sin(yaw)

    def to_screen(lx: float, ly: float) -> tuple[float, float]:
        return (
            x + (lx * c - ly * s) * scale,
            y - (lx * s + ly * c) * scale,
        )

    # 6 articulated legs with alternating gait swing
    for side in (-1.0, 1.0):
        for row_idx, (bx, tx, ty) in enumerate(
            ((-1.6, -5.0, 4.6), (0.4, 0.4, 5.4), (2.2, 4.8, 4.4))
        ):
            swing = 0.7 * sin(step * 0.9 + (row_idx + (0 if side > 0 else 1)) * 3.14159)
            base_pt = to_screen(bx, side * 1.1)
            knee_pt = to_screen((bx + tx) * 0.5 + swing * 0.4, side * (ty * 0.65))
            foot_pt = to_screen(tx + swing, side * ty)
            draw.line([base_pt, knee_pt, foot_pt], fill="#1c1008", width=1)

    # 2 antennae extending from head
    for side in (-1.0, 1.0):
        h_base = to_screen(4.5, side * 1.0)
        a_mid = to_screen(6.6, side * 2.1)
        a_tip = to_screen(8.2, side * 3.4)
        draw.line([h_base, a_mid, a_tip], fill="#2b1709", width=1)

    # Abdomen (gaster), thorax, and head segments with subtle light halo for contrast
    for lx, r, fill_col in (
        (-4.1, 2.7, "#1f130c"),
        (0.0, 1.8, "#2e190d"),
        (3.5, 2.0, "#3d2010"),
    ):
        sx, sy = to_screen(lx, 0.0)
        rr = max(0.8, r * scale)
        draw.ellipse(
            (sx - rr - 0.5, sy - rr - 0.5, sx + rr + 0.5, sy + rr + 0.5),
            fill="#f8fafc",
        )
    for lx, r, fill_col in (
        (-4.1, 2.7, "#1f130c"),
        (0.0, 1.8, "#2e190d"),
        (3.5, 2.0, "#3d2010"),
    ):
        sx, sy = to_screen(lx, 0.0)
        rr = max(0.8, r * scale)
        draw.ellipse((sx - rr, sy - rr, sx + rr, sy + rr), fill=fill_col)


def _clean_showcase_frame(
    annotated: Image.Image, records: list[dict], index: int, span: float, cx: float, cy: float
) -> Image.Image:
    """Present only the scene, camera views and route; keep provenance in HTML/JSON."""
    image = Image.new("RGB", (1120, 656), "#f4f7fb")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=14)
    draw.text((24, 24), "Arena", font=font, fill="#142b49")
    image.paste(annotated.crop((24, 155, 544, 675)), (24, 52))
    for title, top, source_y in (("Current view", 24, 176), ("Home view", 214, 363)):
        draw.text((580, top), title, font=font, fill="#142b49")
        for panel, label in enumerate(("East", "South", "West", "North")):
            draw.text((580 + panel * 124, top + 26), label, font=small, fill="#596979")
        image.paste(annotated.crop((580, source_y, 1076, source_y + 124)), (580, top + 48))
    draw.text((580, 408), "Route", font=font, fill="#142b49")
    draw.rounded_rectangle((580, 438, 1076, 632), radius=10, fill="white", outline="#cdd8e6")

    def point(pose):
        return 828 + (pose["x"] - cx) * 166 / span, 535 - (pose["y"] - cy) * 166 / span

    for position in range(1, index + 1):
        color = "#15916c" if records[position]["phase"] in {"returning", "delivered"} else "#1766ad"
        draw.line(
            [point(records[position - 1]["true_pose"]), point(records[position]["true_pose"])],
            fill=color,
            width=3,
        )
    for record, color in ((records[0], "#15916c"), (records[index], "#e58b05")):
        x, y = point(record["true_pose"])
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
    return image


def render_replay_composites(
    result: dict, *, max_frames: int | None = None
) -> tuple[list[Image.Image], list[int], list[int]]:
    """Render synchronized composite frames, display step indices, and frame durations (ms).

    ``max_frames`` caps the subsampled display length (phase transitions are always kept).
    """
    frames, records, summary = result["frames"], result["trajectory"], result["summary"]
    if not frames or len(frames) != len(records):
        raise ValueError("Replay requires one camera frame per trajectory record")
    overview_frames = result.get("overview_frames")
    if overview_frames is not None and len(overview_frames) != len(records):
        raise ValueError("Replay requires one overview frame per trajectory record")
    ideal = summary.get("demonstration_mode") == "ideal_foraging"
    level3_mode = bool(summary.get("strategy")) or any(
        rec["phase"] in {"odometry_return", "visual_homing", "coarse_homing", "fine_homing"}
        for rec in records
    )
    config = SimConfig(**summary["config"])
    background = None
    if overview_frames is None:
        with Arena(config) as arena:
            background = Image.fromarray(arena.render_overhead(size=520))
    font = ImageFont.load_default(size=17)
    heading = ImageFont.load_default(size=25)
    small = ImageFont.load_default(size=14)
    home = records[0]["true_pose"]
    trail = [record["true_pose"] for record in records]
    odom_trail = _world_odometry_trail(records)
    handoff_idx = _handoff_index(records, summary)
    coarse_switch_idx = _coarse_switch_index(records, summary)
    if max_frames is not None and max_frames < 2:
        raise ValueError("max_frames must be at least 2")
    indices = _display_indices(records, max_frames or (150 if ideal else 180))
    composites = []
    travelled = 0.0
    distances = [0.0]
    for previous, current in pairwise(trail):
        travelled += hypot(current["x"] - previous["x"], current["y"] - previous["y"])
        distances.append(travelled)
    # Stable bounds across frames include both true and dead-reckoned positions.
    bound_points = trail + ([] if ideal else odom_trail)
    xs = [p["x"] for p in bound_points]
    ys = [p["y"] for p in bound_points]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 0.6) + 0.35
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

    def zoom(p):
        return 828 + (p["x"] - cx) * 195 / span, 655 - (p["y"] - cy) * 195 / span

    for index in indices:
        record, pose = records[index], trail[index]
        odom_pose = odom_trail[index]
        if ideal:
            phase = {
                "outbound": "Foraging: following the outbound route",
                "pickup": "Food found: picking up the object",
                "returning": "Carrying food: following the home vector",
                "delivered": "Food delivered: back at the nest",
            }.get(record["phase"], record["phase"].replace("_", " "))
        else:
            phase = _phase_label(
                records,
                index,
                summary,
                handoff_idx=handoff_idx,
                coarse_switch_idx=coarse_switch_idx,
            )
        image = Image.new("RGB", (1120, 820), "#f4f7fb")
        draw = ImageDraw.Draw(image)
        if ideal:
            title = "AntBrain | Ideal foraging demonstration"
        elif level3_mode:
            title = f"AntBrain | Level 3 Strategy: {summary['method']}"
        else:
            title = "AntBrain | Recorded simulation replay"
        draw.text((24, 18), title, font=heading, fill="#142b49")
        condition = summary.get("condition")
        cond_tag = f"   |   Condition: {condition}" if condition else ""
        status = (
            f"Cargo: {'carrying' if record.get('carrying') else 'delivered' if record['phase'] == 'delivered' else 'not collected'}   |   Travel: {distances[index]:.2f} m"
            if ideal
            else f"Method: {summary['method']}{cond_tag}   |   Travel including probes: {distances[index]:.2f} m"
        )
        draw.text(
            (24, 58),
            f"{phase}    |    action {record['step']} / {summary['steps']}",
            font=font,
            fill="#1766ad",
        )
        draw.text((24, 91), status, font=font, fill="#34475e")
        scene = (
            Image.fromarray(overview_frames[index]).resize((520, 520))
            if overview_frames is not None
            else background
        )
        image.paste(scene, (24, 155))
        draw.text((24, 128), "3D arena - evaluator overview", font=font, fill="#142b49")

        def world_point(p):
            x, y = project_overhead(p["x"], p["y"], config.arena_size, 520)
            return x + 24, y + 155

        if not ideal and index >= 1:
            for position in range(1, index + 1):
                draw.line(
                    [world_point(odom_trail[position - 1]), world_point(odom_trail[position])],
                    fill="#f59e0b",
                    width=2,
                )
        for position in range(1, index + 1):
            rec_phase = records[position]["phase"]
            if ideal:
                color = "#20b885" if rec_phase in {"returning", "delivered"} else "#3e9bff"
            elif level3_mode:
                color = PHASE_COLORS.get(rec_phase, "#3e9bff")
            else:
                color = "#3e9bff"
            draw.line(
                [world_point(trail[position - 1]), world_point(trail[position])],
                fill=color,
                width=3,
            )
        hx, hy = world_point(home)
        px, py = world_point(pose)
        draw.ellipse((hx - 10, hy - 10, hx + 10, hy + 10), outline="#1bd7a0", width=3)
        if not ideal and index >= 1:
            ox, oy = world_point(odom_pose)
            draw.ellipse((ox - 5, oy - 5, ox + 5, oy + 5), outline="#fbbf24", width=2)
        if not ideal and handoff_idx is not None and index >= handoff_idx:
            hpx, hpy = world_point(trail[handoff_idx])
            _draw_diamond(draw, hpx, hpy, 7, fill="#e11d48")
        if not ideal and coarse_switch_idx is not None and index >= coarse_switch_idx:
            csx, csy = world_point(trail[coarse_switch_idx])
            _draw_diamond(draw, csx, csy, 6, fill="#0284c7")
        if overview_frames is None:
            _draw_ant(
                draw,
                px,
                py,
                float(pose.get("yaw", 0.0)),
                scale=_ant_scale(config.arena_size, 520.0),
                step=index,
            )
        if ideal:
            draw.text(
                (hx + 13, hy + 4),
                "Nest",
                font=small,
                fill="#f4fff8",
                stroke_width=1,
                stroke_fill="#23463b",
            )
            food = record.get("food_position")
            if food and record.get("food_detected", True):
                fx, fy = world_point(food)
                draw.ellipse((fx - 9, fy - 9, fx + 9, fy + 9), outline="#ffd34d", width=2)
                if not record.get("carrying"):
                    draw.text(
                        (fx + 12, fy - 8),
                        "Delivered" if record["phase"] == "delivered" else "Food",
                        font=small,
                        fill="#fff9d4",
                        stroke_width=1,
                        stroke_fill="#54420b",
                    )
        draw.text(
            (24, 692),
            "Dark ant: agent   Gold: food   Green ring: nest"
            if ideal
            else "Ant: true agent   Amber: dead-reckoned est.   Green ring: home",
            font=font,
            fill="#34475e",
        )
        draw.text(
            (24, 721),
            "Blue: outbound route   Green: direct return"
            if ideal
            else (
                "Blue: outbound   Purple: odom return   Green/Cyan: visual homing   Red: handoff"
                if level3_mode
                else "Blue: true path (incl. probes)   Amber: dead-reckoned trace"
            ),
            font=small if level3_mode else font,
            fill="#34475e",
        )
        draw.text(
            (24, 754),
            "Scripted outbound; noise-free path integration."
            if ideal
            else "Overview/zoom use true positions for display only.",
            font=small,
            fill="#596979",
        )
        draw.text(
            (24, 777),
            "Engine showcase, not a learned-policy research result."
            if ideal
            else "Camera strip reflects the agent's observed RGB panorama.",
            font=small,
            fill="#596979",
        )
        for panel_title, y, rgb in (
            ("Current agent view", 128, frames[index]),
            ("Stored home view", 315, result["home_rgb"]),
        ):
            draw.text((580, y), panel_title, font=font, fill="#142b49")
            for panel, label in enumerate(("East", "South", "West", "North")):
                draw.text((580 + panel * 124, y + 26), label, font=small, fill="#596979")
            image.paste(
                Image.fromarray(rgb).resize((496, 124), Image.Resampling.NEAREST), (580, y + 48)
            )
        draw.text(
            (580, 510),
            "Trajectory close-up: true vs. dead-reckoned (metres)",
            font=font,
            fill="#142b49",
        )
        draw.rounded_rectangle((580, 540, 1076, 770), radius=10, fill="white", outline="#cdd8e6")
        zhx, zhy = zoom(home)
        tol_px = summary["success_radius"] * 195 / span
        if tol_px >= 4:
            draw.ellipse(
                (zhx - tol_px, zhy - tol_px, zhx + tol_px, zhy + tol_px),
                outline="#bbf7d0",
                width=2,
            )
        if not ideal and index >= 1:
            for position in range(1, index + 1):
                draw.line(
                    [zoom(odom_trail[position - 1]), zoom(odom_trail[position])],
                    fill="#f59e0b",
                    width=2,
                )
            zox, zoy = zoom(odom_pose)
            draw.ellipse((zox - 4, zoy - 4, zox + 4, zoy + 4), outline="#d97706", width=2)
        for position in range(1, index + 1):
            rec_phase = records[position]["phase"]
            if ideal:
                color = "#15916c" if rec_phase in {"returning", "delivered"} else "#1766ad"
            elif level3_mode:
                color = PHASE_COLORS.get(rec_phase, "#1766ad")
            else:
                color = "#1766ad"
            draw.line([zoom(trail[position - 1]), zoom(trail[position])], fill=color, width=3)
        if not ideal and handoff_idx is not None and index >= handoff_idx:
            zhpx, zhpy = zoom(trail[handoff_idx])
            _draw_diamond(draw, zhpx, zhpy, 6, fill="#e11d48")
        if not ideal and coarse_switch_idx is not None and index >= coarse_switch_idx:
            zcsx, zcsy = zoom(trail[coarse_switch_idx])
            _draw_diamond(draw, zcsx, zcsy, 5, fill="#0284c7")
        hx_z, hy_z = zoom(home)
        draw.ellipse((hx_z - 5, hy_z - 5, hx_z + 5, hy_z + 5), fill="#15916c")
        px_z, py_z = zoom(pose)
        _draw_ant(draw, px_z, py_z, float(pose.get("yaw", 0.0)), scale=1.0, step=index)
        error = hypot(pose["x"] - home["x"], pose["y"] - home["y"])
        odom_r = hypot(record["odometry"]["x"], record["odometry"]["y"])
        readout = (
            f"Distance to home: {error:.2f} m"
            if ideal
            else f"True dist: {error:.2f} m   |   Dead-reckoned dist: {odom_r:.2f} m"
        )
        draw.text((592, 550), readout, font=small, fill="#34475e")
        draw.text(
            (592, 745),
            "N: up / E: right | Final success tolerance: " + f"{summary['success_radius']:.2f} m",
            font=small,
            fill="#596979",
        )
        composites.append(
            _clean_showcase_frame(image, records, index, span, cx, cy) if ideal else image
        )
    durations = [100 if ideal else (220 if level3_mode else 350)] * len(composites)
    for position, index in enumerate(indices):
        if (
            ideal
            and records[index]["phase"] in {"pickup", "delivered"}
            and (index == 0 or records[index - 1]["phase"] != records[index]["phase"])
        ):
            durations[position] = 1300
        elif not ideal and (index == handoff_idx or index == coarse_switch_idx):
            durations[position] = 950
    durations[-1] = 2200 if ideal else 1800
    return composites, indices, durations


def write_replay(result: dict, output: Path, *, max_frames: int | None = None) -> None:
    """Create a scrub-able standalone replay and a shareable annotated GIF.

    The overview and distance readouts are evaluator overlays, never observations
    supplied to the controller. Every recorded camera frame is paired with the
    same action record; only very long replays are subsampled for display.
    """
    records, summary = result["trajectory"], result["summary"]
    ideal = summary.get("demonstration_mode") == "ideal_foraging"
    level3_mode = bool(summary.get("strategy")) or any(
        rec["phase"] in {"odometry_return", "visual_homing", "coarse_homing", "fine_homing"}
        for rec in records
    )
    composites, indices, durations = render_replay_composites(result, max_frames=max_frames)
    handoff_idx = _handoff_index(records, summary)
    coarse_switch_idx = _coarse_switch_index(records, summary)
    preview = len(composites) - 1 if level3_mode else 0
    if ideal:
        returning = [
            position
            for position, index in enumerate(indices)
            if records[index]["phase"] == "returning"
        ]
        if returning:
            preview = returning[len(returning) // 3]
    composites[preview].save(output / "replay.png")
    composites[0].save(
        output / "replay.gif",
        save_all=True,
        append_images=composites[1:],
        duration=durations,
        loop=0,
    )
    home = records[0]["true_pose"]
    step_meta = [
        {
            "step": int(records[idx]["step"]),
            "phase": _phase_label(
                records,
                idx,
                summary,
                handoff_idx=handoff_idx,
                coarse_switch_idx=coarse_switch_idx,
            ),
            "raw_phase": str(records[idx]["phase"]),
            "true_err": round(
                hypot(
                    records[idx]["true_pose"]["x"] - home["x"],
                    records[idx]["true_pose"]["y"] - home["y"],
                ),
                3,
            ),
            "odom_err": round(
                hypot(records[idx]["odometry"]["x"], records[idx]["odometry"]["y"]),
                3,
            ),
            "handoff": bool(handoff_idx is not None and idx == handoff_idx),
            "coarse_switch": bool(coarse_switch_idx is not None and idx == coarse_switch_idx),
        }
        for idx in indices
    ]
    data = json.dumps([_encode(frame) for frame in composites])
    meta_json = json.dumps(step_meta)
    base_delay = "100" if ideal else ("220" if level3_mode else "350")
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>AntBrain replay</title>
<style>body{font:16px system-ui;background:#f4f7fb;max-width:1120px;margin:24px auto;padding:0 12px;color:#142b49}img{width:100%;border-radius:8px;box-shadow:0 2px 10px rgba(20,43,73,.08)}nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:10px}input{flex:1;min-width:140px}button,select{font:inherit;padding:6px 12px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;cursor:pointer}button:hover{background:#eef4fb}.jumps{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px;font-size:13px}.jumps button{padding:4px 10px;background:#e8f0fe;border-color:#bfdbfe;color:#1d4ed8}.telemetry{display:flex;gap:18px;flex-wrap:wrap;font-size:14px;background:#fff;border:1px solid #dbe3ee;border-radius:6px;padding:8px 12px;margin-bottom:10px}p{color:#42566e;font-size:14px}</style>
<nav><button id="play">Play</button><button id="back">Previous</button><button id="next">Next</button><input id="seek" aria-label="Replay position" type="range" min="0" value="0"><select id="speed" aria-label="Playback speed"><option value="700">Slow</option><option value="350" selected>Normal</option><option value="150">Fast</option></select></nav>
<div id="jumps" class="jumps"></div>
<div id="telemetry" class="telemetry"></div>
<img id="frame" alt="Synchronized simulation and agent views">
<p>Recorded actions, not a live controller. Pause or drag the slider to inspect a probe. The overhead views are evaluator displays; the agent receives camera images and permitted sensors only.</p>
<script>const frames=FRAME_DATA,durations=DURATION_DATA,meta=META_DATA,baseDelay=BASE_DELAY;let i=0,timer=null;const image=document.getElementById('frame'),seek=document.getElementById('seek'),play=document.getElementById('play'),tel=document.getElementById('telemetry'),jumps=document.getElementById('jumps');seek.max=frames.length-1;
function show(n){i=Math.max(0,Math.min(frames.length-1,n));image.src='data:image/webp;base64,'+frames[i];seek.value=i;const m=meta[i];if(m){tel.textContent=`Step ${m.step} | ${m.phase} | True dist: ${m.true_err.toFixed(2)} m | Dead-reckoned: ${m.odom_err.toFixed(2)} m`}}
function pause(){clearTimeout(timer);timer=null;play.textContent='Play'}
function schedule(){timer=setTimeout(()=>{if(i===frames.length-1){pause();return}show(i+1);schedule()},durations[i]*Number(document.getElementById('speed').value)/baseDelay)}
play.onclick=()=>{if(timer){pause();return}if(i===frames.length-1)show(0);play.textContent='Pause';schedule()};
seek.oninput=()=>{pause();show(Number(seek.value))};document.getElementById('back').onclick=()=>{pause();show(i-1)};document.getElementById('next').onclick=()=>{pause();show(i+1)};document.getElementById('speed').onchange=pause;
const seen=new Set();meta.forEach((m,idx)=>{let label=null;if(idx===0)label='Start';else if(m.handoff)label='Handoff Point';else if(m.coarse_switch)label='Coarse->Fine';else if(m.raw_phase==='odometry_return'&&!seen.has('odom')){seen.add('odom');label='Odometry Return'}else if(idx===meta.length-1)label='Final';if(label&&!seen.has(label)){seen.add(label);const b=document.createElement('button');b.textContent=label;b.onclick=()=>{pause();show(idx)};jumps.appendChild(b)}});
window.addEventListener('keydown',e=>{if(e.key===' '){e.preventDefault();play.click()}else if(e.key==='ArrowLeft'){pause();show(i-1)}else if(e.key==='ArrowRight'){pause();show(i+1)}});
show(0);</script></html>"""
    if ideal:
        page = page.replace('value="350" selected', 'value="100" selected')
        page = page.replace('value="700"', 'value="250"').replace('value="150"', 'value="50"')
        page = page.replace(
            "Pause or drag the slider to inspect a probe.",
            "Food-unknown pillar search with local range/visibility detection and visited-site memory. Scene geometry still supplies ideal obstacle routing; this is not a trained neural policy. Pause or scrub to inspect the search, pickup and delivery.",
        )
    elif level3_mode:
        page = page.replace('value="350" selected', 'value="220" selected')
        page = page.replace('value="700"', 'value="450"').replace('value="150"', 'value="90"')
    page = (
        page.replace("FRAME_DATA", data)
        .replace("DURATION_DATA", json.dumps(durations))
        .replace("META_DATA", meta_json)
        .replace("BASE_DELAY", base_delay)
    )
    (output / "replay.html").write_text(page, encoding="utf-8")


def write_strategy_comparison(
    episodes: Mapping[str, dict],
    output: Path,
    *,
    title: str = "Level 3 Combined Navigation | 7-Strategy Side-by-Side Comparison",
    max_frames: int = 84,
) -> dict[str, str]:
    """Render a synchronized 7-strategy side-by-side GIF, summary PNG, and interactive HTML."""
    if not episodes:
        raise ValueError("Require at least one strategy episode for comparison")
    output.mkdir(parents=True, exist_ok=True)
    names = list(episodes.keys())
    first_result = episodes[names[0]]
    config = SimConfig(**first_result["summary"]["config"])
    with Arena(config) as arena:
        overhead_bg = Image.fromarray(arena.render_overhead(size=256))

    # Build normalized timeline across all strategies up to 90 synchronized frames.
    max_len = max(len(ep["trajectory"]) for ep in episodes.values())
    if max_frames < 2:
        raise ValueError("max_frames must be at least 2")
    num_frames = min(max_len, max_frames)
    progress_grid = np.linspace(0.0, 1.0, num_frames)

    cols = 4
    rows_grid = int(np.ceil((len(names) + 1) / cols))
    tile_w, tile_h = 300, 336
    header_h = 74
    canvas_w = 20 + cols * tile_w + (cols - 1) * 12 + 20
    canvas_h = header_h + rows_grid * tile_h + (rows_grid - 1) * 12 + 20

    heading_font = ImageFont.load_default(size=21)
    title_font = ImageFont.load_default(size=15)
    small_font = ImageFont.load_default(size=12)

    odom_trails = {k: _world_odometry_trail(ep["trajectory"]) for k, ep in episodes.items()}
    handoff_indices = {
        k: _handoff_index(ep["trajectory"], ep["summary"]) for k, ep in episodes.items()
    }
    coarse_indices = {
        k: _coarse_switch_index(ep["trajectory"], ep["summary"]) for k, ep in episodes.items()
    }

    gif_frames: list[Image.Image] = []
    for frac in progress_grid:
        canvas = Image.new("RGB", (canvas_w, canvas_h), "#f1f5f9")
        draw = ImageDraw.Draw(canvas)
        draw.text((20, 14), title, font=heading_font, fill="#0f172a")
        sub = (
            f"Scene seed {config.seed}  |  Condition: {first_result['summary'].get('condition', 'clean')}  |  "
            f"Progress: {round(float(frac) * 100)}%  (Blue=Outbound, Purple=Odom, Cyan/Green=Visual, Amber=Dead-Reckoned, Red=Handoff)"
        )
        draw.text((20, 44), sub, font=small_font, fill="#475569")

        for idx_name, name in enumerate(names):
            ep = episodes[name]
            recs = ep["trajectory"]
            ep_frames = ep["frames"]
            summary = ep["summary"]
            step_idx = min(len(recs) - 1, round(float(frac) * (len(recs) - 1)))
            rec = recs[step_idx]
            pose = rec["true_pose"]
            home = recs[0]["true_pose"]
            r_col = idx_name % cols
            r_row = idx_name // cols
            tx = 20 + r_col * (tile_w + 12)
            ty = header_h + r_row * (tile_h + 12)

            draw.rounded_rectangle(
                (tx, ty, tx + tile_w, ty + tile_h), radius=8, fill="#ffffff", outline="#cbd5e1"
            )
            ok_badge = "PASS" if summary["success"] else "FAIL"
            badge_color = "#059669" if summary["success"] else "#dc2626"
            draw.text((tx + 10, ty + 8), name, font=title_font, fill="#0f172a")
            draw.text((tx + tile_w - 48, ty + 10), ok_badge, font=small_font, fill=badge_color)

            # Overhead 256x200 crop/resize
            tile_scene = overhead_bg.resize((280, 206))
            canvas.paste(tile_scene, (tx + 10, ty + 30))

            def pt(p, _tx=tx, _ty=ty):
                px, py = project_overhead(p["x"], p["y"], config.arena_size, 280)
                return _tx + 10 + px, _ty + 30 + py * (206.0 / 280.0)

            otrail = odom_trails[name]
            for s in range(1, step_idx + 1):
                draw.line([pt(otrail[s - 1]), pt(otrail[s])], fill="#f59e0b", width=2)
            for s in range(1, step_idx + 1):
                c = PHASE_COLORS.get(recs[s]["phase"], "#2563eb")
                draw.line([pt(recs[s - 1]["true_pose"]), pt(recs[s]["true_pose"])], fill=c, width=2)

            hx, hy = pt(home)
            draw.ellipse((hx - 6, hy - 6, hx + 6, hy + 6), outline="#10b981", width=2)
            h_idx = handoff_indices[name]
            if h_idx is not None and step_idx >= h_idx:
                hpx, hpy = pt(recs[h_idx]["true_pose"])
                _draw_diamond(draw, hpx, hpy, 5, fill="#e11d48")
            c_idx = coarse_indices[name]
            if c_idx is not None and step_idx >= c_idx:
                cpx, cpy = pt(recs[c_idx]["true_pose"])
                _draw_diamond(draw, cpx, cpy, 4, fill="#0284c7")
            ax, ay = pt(pose)
            _draw_ant(
                draw,
                ax,
                ay,
                float(pose.get("yaw", 0.0)),
                scale=_ant_scale(config.arena_size, 250.0),
                step=step_idx,
            )

            # Current panorama strip (280x44)
            pano = Image.fromarray(ep_frames[step_idx]).resize((280, 44), Image.Resampling.NEAREST)
            canvas.paste(pano, (tx + 10, ty + 242))

            err = hypot(pose["x"] - home["x"], pose["y"] - home["y"])
            phase_short = rec["phase"].replace("_", " ")
            if h_idx is not None and step_idx == h_idx:
                phase_short = (
                    "HANDOFF (" + str(summary.get("handoff_trigger", "")).replace("_", " ") + ")"
                )
            draw.text(
                (tx + 10, ty + 292),
                f"step {step_idx}/{len(recs) - 1} | {phase_short}",
                font=small_font,
                fill="#334155",
            )
            draw.text(
                (tx + 10, ty + 311),
                f"err: {err:.2f} m (final {summary['endpoint_error']:.2f} m)",
                font=small_font,
                fill="#0f172a",
            )

        # Summary scoreboard card in final grid slot
        s_col = len(names) % cols
        s_row = len(names) // cols
        sx = 20 + s_col * (tile_w + 12)
        sy = header_h + s_row * (tile_h + 12)
        draw.rounded_rectangle(
            (sx, sy, sx + tile_w, sy + tile_h), radius=8, fill="#0f172a", outline="#334155"
        )
        draw.text((sx + 12, sy + 12), "Final Error & Steps", font=title_font, fill="#f8fafc")
        draw.text((sx + 12, sy + 36), "Home Panorama:", font=small_font, fill="#94a3b8")
        home_pano = Image.fromarray(first_result["home_rgb"]).resize(
            (276, 44), Image.Resampling.NEAREST
        )
        canvas.paste(home_pano, (sx + 12, sy + 54))
        for k_i, k_name in enumerate(names):
            s_sum = episodes[k_name]["summary"]
            mark = "OK" if s_sum["success"] else "XX"
            col_txt = "#34d399" if s_sum["success"] else "#f87171"
            line = f"{mark} {k_name[:19]:<19} {s_sum['endpoint_error']:.2f}m ({s_sum['steps']}st)"
            draw.text((sx + 12, sy + 110 + k_i * 29), line, font=small_font, fill=col_txt)

        gif_frames.append(canvas)

    durations = [160] * len(gif_frames)
    durations[-1] = 2000
    gif_path = output / "comparison.gif"
    png_path = output / "comparison.png"
    html_path = output / "comparison.html"
    gif_frames[-1].save(png_path)
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=durations,
        loop=0,
    )

    encoded_frames = json.dumps([_encode(f) for f in gif_frames])
    rows_html = "".join(
        f"<tr><td><b>{html_lib.escape(name)}</b></td>"
        f"<td>{html_lib.escape(str(ep['summary'].get('handoff_trigger', 'n/a')))}</td>"
        f"<td>{ep['summary']['endpoint_error']:.3f} m</td>"
        f"<td>{ep['summary']['steps']}</td>"
        f"<td>{ep['summary']['path_length']:.2f} m</td>"
        f"<td>{'Yes' if ep['summary']['success'] else 'No'}</td></tr>"
        for name, ep in episodes.items()
    )
    comp_html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>{html_lib.escape(title)}</title>
<style>body{{font:15px system-ui;background:#f1f5f9;color:#0f172a;max-width:1280px;margin:20px auto;padding:0 12px}}
nav{{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:10px}}
input{{flex:1;min-width:160px}}button,select{{font:inherit;padding:6px 12px;border-radius:6px;border:1px solid #cbd5e1;background:#fff;cursor:pointer}}
img{{width:100%;border-radius:8px;border:1px solid #cbd5e1;background:#fff}}
table{{width:100%;border-collapse:collapse;background:#fff;margin-top:14px;border-radius:8px;overflow:hidden}}
th,td{{padding:8px 12px;border-bottom:1px solid #e2e8f0;text-align:left;font-size:14px}}th{{background:#e2e8f0}}</style>
<h2 style="margin:0 0 10px">{html_lib.escape(title)}</h2>
<nav><button id="play">Play</button><button id="back">Previous</button><button id="next">Next</button>
<input id="seek" type="range" min="0" value="0">
<select id="speed"><option value="320">Slow</option><option value="160" selected>Normal</option><option value="80">Fast</option></select></nav>
<img id="frame" alt="7-strategy synchronized comparison">
<table><thead><tr><th>Strategy</th><th>Handoff Trigger</th><th>Final Error</th><th>Steps</th><th>Path Length</th><th>Success (&le;0.25 m)</th></tr></thead>
<tbody>{rows_html}</tbody></table>
<script>const frames={encoded_frames};let i=0,timer=null;const img=document.getElementById('frame'),seek=document.getElementById('seek'),play=document.getElementById('play');seek.max=frames.length-1;
function show(n){{i=Math.max(0,Math.min(frames.length-1,n));img.src='data:image/webp;base64,'+frames[i];seek.value=i}}
function pause(){{clearTimeout(timer);timer=null;play.textContent='Play'}}
function step(){{timer=setTimeout(()=>{{if(i===frames.length-1){{pause();return}}show(i+1);step()}},Number(document.getElementById('speed').value))}}
play.onclick=()=>{{if(timer){{pause();return}}if(i===frames.length-1)show(0);play.textContent='Pause';step()}};
seek.oninput=()=>{{pause();show(Number(seek.value))}};
document.getElementById('back').onclick=()=>{{pause();show(i-1)}};
document.getElementById('next').onclick=()=>{{pause();show(i+1)}};
show(frames.length-1);</script></html>"""
    html_path.write_text(comp_html, encoding="utf-8")
    return {
        "gif": str(gif_path),
        "png": str(png_path),
        "html": str(html_path),
    }


def write_minimal_grid(
    episodes: Mapping[str, dict],
    output: Path,
    *,
    cols: int = 2,
    tile_size: int = 340,
    max_frames: int = 68,
) -> dict[str, str]:
    """Render an ultra-minimal, low-text multi-terrain or multi-strategy GIF, PNG, and HTML."""
    if not episodes:
        raise ValueError("Require at least one episode")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    names = list(episodes.keys())

    configs: dict[str, SimConfig] = {}
    backgrounds: dict[str, Image.Image] = {}
    odom_trails: dict[str, list[dict[str, float]]] = {}
    handoff_indices: dict[str, int | None] = {}
    coarse_indices: dict[str, int | None] = {}

    for name, ep in episodes.items():
        cfg = SimConfig(**ep["summary"]["config"])
        configs[name] = cfg
        with Arena(cfg) as arena:
            backgrounds[name] = Image.fromarray(arena.render_overhead(size=tile_size))
        odom_trails[name] = _world_odometry_trail(ep["trajectory"])
        handoff_indices[name] = _handoff_index(ep["trajectory"], ep["summary"])
        coarse_indices[name] = _coarse_switch_index(ep["trajectory"], ep["summary"])

    max_len = max(len(ep["trajectory"]) for ep in episodes.values())
    num_frames = min(max_len, max(2, max_frames))
    progress_grid = np.linspace(0.0, 1.0, num_frames)

    cols = max(1, min(cols, len(names)))
    rows_grid = int(np.ceil(len(names) / cols))
    pano_h = 42
    gap = 10
    pad = 10
    tile_w = tile_size
    tile_h = tile_size + 4 + pano_h
    canvas_w = pad * 2 + cols * tile_w + (cols - 1) * gap
    canvas_h = pad * 2 + rows_grid * tile_h + (rows_grid - 1) * gap

    pill_font = ImageFont.load_default(size=13)
    gif_frames: list[Image.Image] = []

    for frac in progress_grid:
        canvas = Image.new("RGB", (canvas_w, canvas_h), "#0f172a")
        draw = ImageDraw.Draw(canvas)

        for idx_name, name in enumerate(names):
            ep = episodes[name]
            cfg = configs[name]
            recs = ep["trajectory"]
            ep_frames = ep["frames"]
            step_idx = min(len(recs) - 1, round(float(frac) * (len(recs) - 1)))
            rec = recs[step_idx]
            pose = rec["true_pose"]
            home = recs[0]["true_pose"]

            r_col = idx_name % cols
            r_row = idx_name // cols
            tx = pad + r_col * (tile_w + gap)
            ty = pad + r_row * (tile_h + gap)

            canvas.paste(backgrounds[name], (tx, ty))

            def pt(p, _tx=tx, _ty=ty, _asize=cfg.arena_size):
                px, py = project_overhead(p["x"], p["y"], _asize, tile_size)
                return _tx + px, _ty + py

            otrail = odom_trails[name]
            for s in range(1, step_idx + 1):
                draw.line([pt(otrail[s - 1]), pt(otrail[s])], fill="#f59e0b", width=2)
            for s in range(1, step_idx + 1):
                c = PHASE_COLORS.get(recs[s]["phase"], "#2563eb")
                draw.line([pt(recs[s - 1]["true_pose"]), pt(recs[s]["true_pose"])], fill=c, width=2)

            hx, hy = pt(home)
            draw.ellipse((hx - 5, hy - 5, hx + 5, hy + 5), outline="#10b981", width=2)
            h_idx = handoff_indices[name]
            if h_idx is not None and step_idx >= h_idx:
                hpx, hpy = pt(recs[h_idx]["true_pose"])
                _draw_diamond(draw, hpx, hpy, 4, fill="#e11d48")
            c_idx = coarse_indices[name]
            if c_idx is not None and step_idx >= c_idx:
                cpx, cpy = pt(recs[c_idx]["true_pose"])
                _draw_diamond(draw, cpx, cpy, 3, fill="#0284c7")
            ax, ay = pt(pose)
            _draw_ant(
                draw,
                ax,
                ay,
                float(pose.get("yaw", 0.0)),
                scale=_ant_scale(cfg.arena_size, float(tile_size)),
                step=step_idx,
            )

            # Tiny top-left label pill & top-right distance pill
            err = hypot(pose["x"] - home["x"], pose["y"] - home["y"])
            label_w = max(56, len(name) * 8 + 14)
            draw.rounded_rectangle(
                (tx + 8, ty + 8, tx + 8 + label_w, ty + 28),
                radius=5,
                fill="#0f172a",
            )
            draw.text((tx + 14, ty + 10), name, font=pill_font, fill="#f8fafc")

            dist_txt = f"{err:.2f}m"
            dist_col = "#34d399" if err <= 0.25 else "#f8fafc"
            draw.rounded_rectangle(
                (tx + tile_w - 64, ty + 8, tx + tile_w - 8, ty + 28),
                radius=5,
                fill="#0f172a",
            )
            draw.text((tx + tile_w - 58, ty + 10), dist_txt, font=pill_font, fill=dist_col)

            pano = Image.fromarray(ep_frames[step_idx]).resize(
                (tile_w, pano_h), Image.Resampling.NEAREST
            )
            canvas.paste(pano, (tx, ty + tile_size + 4))

        gif_frames.append(canvas)

    durations = [140] * len(gif_frames)
    durations[-1] = 1800
    gif_path = output / "comparison.gif"
    png_path = output / "comparison.png"
    html_path = output / "comparison.html"
    gif_frames[-1].save(png_path)
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=durations,
        loop=0,
    )

    encoded_frames = json.dumps([_encode(f) for f in gif_frames])
    min_html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>AntBrain</title>
<style>body{{font:14px system-ui;background:#0f172a;color:#e2e8f0;max-width:960px;margin:16px auto;padding:0 10px}}
nav{{display:flex;gap:8px;align-items:center;margin-bottom:8px}}
input{{flex:1}}button{{font:inherit;padding:4px 12px;border-radius:5px;border:1px solid #334155;background:#1e293b;color:#f8fafc;cursor:pointer}}
img{{width:100%;border-radius:8px;display:block}}</style>
<nav><button id="play">Play</button><input id="seek" type="range" min="0" value="0"></nav>
<img id="frame" alt="Replay">
<script>const frames={encoded_frames};let i=0,timer=null;const img=document.getElementById('frame'),seek=document.getElementById('seek'),play=document.getElementById('play');seek.max=frames.length-1;
function show(n){{i=Math.max(0,Math.min(frames.length-1,n));img.src='data:image/webp;base64,'+frames[i];seek.value=i}}
function pause(){{clearTimeout(timer);timer=null;play.textContent='Play'}}
function step(){{timer=setTimeout(()=>{{if(i===frames.length-1){{pause();return}}show(i+1);step()}},140)}}
play.onclick=()=>{{if(timer){{pause();return}}if(i===frames.length-1)show(0);play.textContent='Pause';step()}};
seek.oninput=()=>{{pause();show(Number(seek.value))}};
show(frames.length-1);</script></html>"""
    html_path.write_text(min_html, encoding="utf-8")
    return {
        "gif": str(gif_path),
        "png": str(png_path),
        "html": str(html_path),
    }
