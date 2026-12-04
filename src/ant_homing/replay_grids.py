"""Multi-episode comparison grid renderers for GIF, PNG, and standalone HTML."""

from __future__ import annotations

import html as html_lib
import json
from collections.abc import Mapping
from math import hypot
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .replay import (
    PHASE_COLORS,
    _ant_scale,
    _coarse_switch_index,
    _draw_ant,
    _draw_diamond,
    _encode,
    _handoff_index,
    _world_odometry_trail,
    project_overhead,
)
from .simulation import Arena, SimConfig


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

    for name, ep in episodes.items():
        cfg = SimConfig(**ep["summary"]["config"])
        configs[name] = cfg
        with Arena(cfg) as arena:
            backgrounds[name] = Image.fromarray(arena.render_overhead(size=tile_size))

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

            hx, hy = pt(home)
            draw.ellipse((hx - 5, hy - 5, hx + 5, hy + 5), outline="#10b981", width=2)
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
