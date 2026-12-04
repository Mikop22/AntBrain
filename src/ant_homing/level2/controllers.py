"""Visual homing controllers: 4-way probing, klinotaxis, tropotaxis, simplex, and vector.

Controllers interact exclusively through ``AgentInterface`` (``observe()`` and
``step(Motion)``) and never inspect ``true_pose`` or simulator internals.
"""

from __future__ import annotations

from collections.abc import Callable
from math import atan2, cos, hypot, pi, sin
from typing import Any

import numpy as np

from ..level1.pixels import normalized_image_distance
from ..navigation import AgentInterface, ImageScorer, _turn_to, visual_home
from ..simulation import Motion, Observation, _angle

CONTROLLERS = ("probe4", "klinotaxis", "tropotaxis", "simplex", "vector")

VectorPredictor = Callable[[np.ndarray, np.ndarray], tuple[float, float, float]]


def _validate_controller_params(
    step_distance: float,
    match_threshold: float,
    min_improvement: float,
) -> None:
    if (
        isinstance(step_distance, bool)
        or isinstance(match_threshold, bool)
        or isinstance(min_improvement, bool)
        or not np.isfinite([step_distance, match_threshold, min_improvement]).all()
        or step_distance <= 0.0
        or match_threshold < 0.0
        or min_improvement < 0.0
    ):
        raise ValueError(
            "Require positive finite step distance and nonnegative finite score tolerances"
        )


def probe4_home(
    agent: AgentInterface,
    reference: np.ndarray,
    *,
    scorer: ImageScorer = normalized_image_distance,
    step_distance: float = 0.15,
    match_threshold: float = 0.0,
    min_improvement: float = 1e-7,
    **_kwargs: Any,
) -> str:
    """Descend visual dissimilarity via 4-cardinal forward/reverse physical probes."""
    _validate_controller_params(step_distance, match_threshold, min_improvement)
    return visual_home(
        agent,
        reference,
        scorer=scorer,
        step_distance=float(step_distance),
        match_threshold=float(match_threshold),
        min_improvement=float(min_improvement),
    )


def _step_forward_with_recovery(
    agent: AgentInterface,
    step_distance: float,
    bearing: float,
) -> tuple[Observation, float, bool]:
    """Attempt forward motion along ``bearing``, rotating +90 deg up to 3 times on collision."""
    last_obs: Observation | None = None
    for k in range(4):
        candidate_bearing = _angle(bearing + k * (pi / 2.0))
        obs = agent.observe()
        moved = agent.step(
            Motion(float(step_distance), _turn_to(obs.compass_heading, candidate_bearing))
        )
        last_obs = moved
        if not moved.collision:
            return moved, candidate_bearing, True
    assert last_obs is not None
    return last_obs, bearing, False


def klinotaxis_home(
    agent: AgentInterface,
    reference: np.ndarray,
    *,
    scorer: ImageScorer = normalized_image_distance,
    step_distance: float = 0.075,
    match_threshold: float = 0.0,
    min_improvement: float = 1e-7,
    **_kwargs: Any,
) -> str:
    """Descend visual dissimilarity with forward-only weaving and overshoot turns."""
    _validate_controller_params(step_distance, match_threshold, min_improvement)
    obs = agent.observe()
    prev_score = float(scorer(obs.rgb, reference))
    if not np.isfinite(prev_score):
        return "invalid_visual_score"
    if prev_score <= match_threshold:
        return "visual_match"

    best_score = prev_score
    bearing = obs.compass_heading
    weave_sign = 1.0
    stalled_steps = 0
    overshoots_since_best = 0

    while True:
        obs, bearing, ok = _step_forward_with_recovery(agent, float(step_distance), bearing)
        if not ok:
            return "blocked"
        score = float(scorer(obs.rgb, reference))
        if not np.isfinite(score):
            return "invalid_visual_score"
        if score <= match_threshold:
            return "visual_match"

        if score < prev_score - min_improvement:
            if score < best_score - min_improvement:
                best_score = score
                overshoots_since_best = 0
            elif overshoots_since_best >= 3:
                return "no_visual_improvement"
            stalled_steps = 0
            bearing = _angle(bearing + weave_sign * 0.25)
            weave_sign *= -1.0
        else:
            stalled_steps += 1
            if stalled_steps >= 6:
                return "no_visual_improvement"
            if stalled_steps == 1:
                overshoots_since_best += 1
                bearing = _angle(bearing + weave_sign * (0.65 * pi))
            else:
                bearing = _angle(bearing + pi / 2.0)
        prev_score = score


def _is_camera_panorama(image: np.ndarray) -> bool:
    """Return True for rendered 3D arena panoramas (sky brighter than floor), False for synthetic test grids."""
    if image.ndim != 3 or image.shape[0] < 16:
        return False
    return float(image[:4].mean()) - float(image[-6:].mean()) > 15.0


def tropotaxis_home(
    agent: AgentInterface,
    reference: np.ndarray,
    *,
    scorer: ImageScorer = normalized_image_distance,
    step_distance: float = 0.11,
    match_threshold: float = 0.0,
    min_improvement: float = 1e-7,
    vector_predictor: VectorPredictor | None = None,
    **_kwargs: Any,
) -> str:
    """Descend visual dissimilarity via forward-only rotational arc scans and bilateral steering."""
    _validate_controller_params(step_distance, match_threshold, min_improvement)
    step_d = float(step_distance)
    arc_step = max(0.025, 0.50 * step_d)
    fan_step = max(0.03, 0.65 * step_d)

    obs = agent.observe()
    score = float(scorer(obs.rgb, reference))
    if not np.isfinite(score):
        return "invalid_visual_score"
    if score <= match_threshold:
        return "visual_match"

    best_score = score
    initial_score = score
    best_x = float(obs.odometry.x)
    best_y = float(obs.odometry.y)
    bearing = obs.compass_heading
    active_predictor = (
        vector_predictor
        if vector_predictor is not None
        else (_default_vector_predictor_WithFallback() if _is_camera_panorama(reference) else None)
    )
    if active_predictor is not None:
        pred_b, _, _ = active_predictor(obs.rgb, reference)
        if np.isfinite(pred_b):
            bearing = _angle(float(pred_b))

    failed_scans = 0
    need_rotational_scan = True
    last_left_drop = 0.0
    last_right_drop = 0.0
    next_side = 1.0  # +1 for left (+0.38 rad), -1 for right (-0.38 rad)
    prev_score = score

    while True:
        if need_rotational_scan:
            scan_start_best = best_score
            vertices: list[tuple[float, float, float, float]] = [
                (float(obs.odometry.x), float(obs.odometry.y), score, bearing)
            ]
            scan_heading = bearing
            for k in range(3):
                target_h = _angle(scan_heading if k == 0 else (scan_heading + 2.0 * pi / 3.0))
                obs, used_h, ok = _step_forward_with_recovery(agent, arc_step, target_h)
                if not ok:
                    return "blocked"
                scan_heading = used_h
                s_k = float(scorer(obs.rgb, reference))
                if not np.isfinite(s_k):
                    return "invalid_visual_score"
                if s_k < best_score:
                    best_score = s_k
                    best_x = float(obs.odometry.x)
                    best_y = float(obs.odometry.y)
                if s_k <= match_threshold:
                    return "visual_match"
                vertices.append((float(obs.odometry.x), float(obs.odometry.y), s_k, used_h))

            # Estimate downhill direction from the visited triangle vertices (or best vertex)
            pts = np.asarray([[v[0], v[1]] for v in vertices], dtype=np.float64)
            vals = np.asarray([v[2] for v in vertices], dtype=np.float64)
            best_idx = int(np.argmin(vals))

            dx = pts[:-1, 0] - pts[-1, 0]
            dy = pts[:-1, 1] - pts[-1, 1]
            ds = vals[:-1] - vals[-1]
            a_mat = np.column_stack([dx, dy])
            ata = a_mat.T @ a_mat + 1e-5 * np.eye(2)
            grad = np.linalg.solve(ata, a_mat.T @ ds)
            if hypot(float(grad[0]), float(grad[1])) > 1e-8:
                best_heading = _angle(atan2(-float(grad[1]), -float(grad[0])))
            elif best_idx < len(vertices) - 1:
                bx, by, _, bh = vertices[best_idx]
                to_best = hypot(bx - float(obs.odometry.x), by - float(obs.odometry.y))
                if to_best > 1e-5:
                    best_heading = _angle(
                        atan2(by - float(obs.odometry.y), bx - float(obs.odometry.x))
                    )
                else:
                    best_heading = bh
            else:
                best_heading = vertices[best_idx][3]

            stride_d = step_d
            if active_predictor is not None:
                pred_b, r_est, _ = active_predictor(obs.rgb, reference)
                if np.isfinite(pred_b):
                    best_heading = _angle(
                        atan2(
                            0.25 * sin(best_heading) + 0.75 * sin(float(pred_b)),
                            0.25 * cos(best_heading) + 0.75 * cos(float(pred_b)),
                        )
                    )
                    if np.isfinite(r_est):
                        stride_d = min(step_d, max(0.04, 0.60 * float(r_est)))

            # Take one forward stride along the best heading of the scan
            obs, bearing, ok = _step_forward_with_recovery(agent, stride_d, best_heading)
            if not ok:
                return "blocked"
            score = float(scorer(obs.rgb, reference))
            if not np.isfinite(score):
                return "invalid_visual_score"
            if score < best_score:
                best_score = score
                best_x = float(obs.odometry.x)
                best_y = float(obs.odometry.y)
            if score <= match_threshold:
                return "visual_match"

            if best_score < scan_start_best - min_improvement:
                failed_scans = 0
                need_rotational_scan = False
            else:
                failed_scans += 1
                to_best_d = hypot(best_x - float(obs.odometry.x), best_y - float(obs.odometry.y))
                if failed_scans >= 2:
                    if best_score < initial_score - min_improvement and to_best_d > 1e-3:
                        back_h = _angle(
                            atan2(best_y - float(obs.odometry.y), best_x - float(obs.odometry.x))
                        )
                        _step_forward_with_recovery(agent, min(step_d, to_best_d), back_h)
                    return "no_visual_improvement"
                # Re-orient toward best known odometry vertex for the second scan
                if to_best_d > 1e-4:
                    bearing = _angle(
                        atan2(best_y - float(obs.odometry.y), best_x - float(obs.odometry.x))
                    )
                need_rotational_scan = True
            prev_score = score
            continue

        # Smooth forward bilateral tropotaxis arc probe (+0.28 rad vs -0.28 rad on alternating steps)
        arc_step_cur = fan_step
        if active_predictor is not None:
            pred_b, r_est, _ = active_predictor(obs.rgb, reference)
            if np.isfinite(pred_b):
                bearing = _angle(
                    atan2(
                        0.30 * sin(bearing) + 0.70 * sin(float(pred_b)),
                        0.30 * cos(bearing) + 0.70 * cos(float(pred_b)),
                    )
                )
                if np.isfinite(r_est):
                    arc_step_cur = min(fan_step, max(0.04, 0.55 * float(r_est)))
        arc_angle = _angle(bearing + next_side * 0.28)
        obs, used_arc, ok = _step_forward_with_recovery(agent, arc_step_cur, arc_angle)
        if not ok:
            return "blocked"
        score = float(scorer(obs.rgb, reference))
        if not np.isfinite(score):
            return "invalid_visual_score"
        if score < best_score:
            best_score = score
            best_x = float(obs.odometry.x)
            best_y = float(obs.odometry.y)
        if score <= match_threshold:
            return "visual_match"

        drop = prev_score - score
        if next_side > 0:
            last_left_drop = drop
        else:
            last_right_drop = drop
        next_side *= -1.0

        if score < prev_score - min_improvement:
            failed_scans = 0
            # Steer toward whichever bilateral lobe had the steeper visual drop
            bias = 0.16 if last_left_drop >= last_right_drop else -0.16
            bearing = _angle(used_arc + bias)
            prev_score = score
        else:
            need_rotational_scan = True
            prev_score = score


def _fit_simplex_gradient(
    history: list[tuple[float, float, float]],
    max_radius: float = 0.45,
) -> tuple[float, float] | None:
    """Solve 2x2 Tikhonov-regularized WLS plane fit over recent non-collinear vertices."""
    if len(history) < 3:
        return None
    x_ref, y_ref, s_ref = history[-1]
    recent = [
        (x, y, s) for (x, y, s) in history[-5:-1] if hypot(x - x_ref, y - y_ref) <= max_radius
    ]
    if len(recent) < 2:
        recent = history[-4:-1]
    pts = np.asarray(
        [[x - x_ref, y - y_ref, s - s_ref] for (x, y, s) in recent[-3:]],
        dtype=np.float64,
    )
    a_mat = pts[:, :2]
    b_vec = pts[:, 2]
    # Exponentially weight more recent vertices slightly higher
    n_pts = len(pts)
    weights = np.linspace(0.65, 1.0, n_pts, dtype=np.float64)
    aw = a_mat * weights[:, None]
    bw = b_vec * weights
    ata = aw.T @ a_mat + 1e-5 * np.eye(2, dtype=np.float64)
    grad = np.linalg.solve(ata, aw.T @ bw)
    gx, gy = float(grad[0]), float(grad[1])
    if not np.isfinite([gx, gy]).all() or hypot(gx, gy) <= 1e-10:
        return None
    return gx, gy


def simplex_home(
    agent: AgentInterface,
    reference: np.ndarray,
    *,
    scorer: ImageScorer = normalized_image_distance,
    step_distance: float = 0.11,
    match_threshold: float = 0.0,
    min_improvement: float = 1e-7,
    vector_predictor: VectorPredictor | None = None,
    **_kwargs: Any,
) -> str:
    """Descend visual dissimilarity via forward-only 3-point triangular 2D gradient estimation."""
    _validate_controller_params(step_distance, match_threshold, min_improvement)
    step_d = float(step_distance)
    init_step = max(0.03, 0.65 * step_d)

    obs = agent.observe()
    s0 = float(scorer(obs.rgb, reference))
    if not np.isfinite(s0):
        return "invalid_visual_score"
    if s0 <= match_threshold:
        return "visual_match"

    active_predictor = (
        vector_predictor
        if vector_predictor is not None
        else (_default_vector_predictor_WithFallback() if _is_camera_panorama(reference) else None)
    )

    best_score = s0
    history: list[tuple[float, float, float]] = [(float(obs.odometry.x), float(obs.odometry.y), s0)]
    stalled_steps = 0

    # Initial 2 steps: form a well-conditioned triangle (+0 rad then +2*pi/3 turn)
    h1 = obs.compass_heading
    if active_predictor is not None:
        pred_b, _, _ = active_predictor(obs.rgb, reference)
        if np.isfinite(pred_b):
            h1 = _angle(float(pred_b) - 0.30)
    obs, h1, ok = _step_forward_with_recovery(agent, init_step, h1)
    if not ok:
        return "blocked"
    s1 = float(scorer(obs.rgb, reference))
    if not np.isfinite(s1):
        return "invalid_visual_score"
    if s1 < best_score - min_improvement:
        best_score = s1
        stalled_steps = 0
    else:
        stalled_steps += 1
    if s1 <= match_threshold:
        return "visual_match"
    history.append((float(obs.odometry.x), float(obs.odometry.y), s1))

    h2 = _angle(h1 + (0.60 if active_predictor is not None else 2.0 * pi / 3.0))
    obs, h2, ok = _step_forward_with_recovery(agent, init_step, h2)
    if not ok:
        return "blocked"
    s2 = float(scorer(obs.rgb, reference))
    if not np.isfinite(s2):
        return "invalid_visual_score"
    if s2 < best_score - min_improvement:
        best_score = s2
        stalled_steps = 0
    else:
        stalled_steps += 1
    if s2 <= match_threshold:
        return "visual_match"
    history.append((float(obs.odometry.x), float(obs.odometry.y), s2))

    prev_score = s2
    bearing = h2
    dither_sign = 1.0

    while True:
        grad = _fit_simplex_gradient(history, max_radius=max(0.35, 3.5 * step_d))
        cur_x, cur_y, _ = history[-1]
        recent_window = history[-5:]
        best_vertex = min(recent_window, key=lambda v: v[2])
        overall_best = min(history, key=lambda v: v[2])

        if prev_score < history[-2][2] - min_improvement and grad is not None:
            downhill = atan2(-grad[1], -grad[0])
            # Add alternating +-0.26 rad triangle-excitation dither so triples remain 2D full-rank
            bearing = _angle(downhill + dither_sign * 0.26)
            dither_sign *= -1.0
            cur_step = step_d
        else:
            # Overshoot or noisy plateau: Nelder-Mead reflection toward lowest-score recent vertex
            dx_best = best_vertex[0] - cur_x
            dy_best = best_vertex[1] - cur_y
            dist_best = hypot(dx_best, dy_best)
            if dist_best > 1e-5:
                to_best = atan2(dy_best, dx_best)
                offset = (pi / 3.0) * dither_sign if stalled_steps >= 2 else (0.28 * dither_sign)
                bearing = _angle(to_best + offset)
            elif grad is not None:
                downhill = atan2(-grad[1], -grad[0])
                bearing = _angle(downhill + dither_sign * (pi / 3.0))
            else:
                bearing = _angle(bearing + 2.0 * pi / 3.0)
            dither_sign *= -1.0
            cur_step = max(0.03, 0.70 * step_d) if stalled_steps >= 2 else step_d

        if active_predictor is not None:
            pred_b, r_est, _ = active_predictor(obs.rgb, reference)
            if np.isfinite(pred_b):
                bearing = _angle(
                    atan2(
                        0.30 * sin(bearing) + 0.70 * sin(float(pred_b)),
                        0.30 * cos(bearing) + 0.70 * cos(float(pred_b)),
                    )
                )
                if np.isfinite(r_est):
                    cur_step = min(cur_step, max(0.04, 0.55 * float(r_est)))

        obs, bearing, ok = _step_forward_with_recovery(agent, cur_step, bearing)
        if not ok:
            return "blocked"
        score = float(scorer(obs.rgb, reference))
        if not np.isfinite(score):
            return "invalid_visual_score"
        if score <= match_threshold:
            return "visual_match"

        history.append((float(obs.odometry.x), float(obs.odometry.y), score))
        if score < best_score - min_improvement:
            best_score = score
            stalled_steps = 0
        else:
            stalled_steps += 1
            if stalled_steps >= 8:
                to_best_d = hypot(
                    overall_best[0] - float(obs.odometry.x),
                    overall_best[1] - float(obs.odometry.y),
                )
                if best_score < s0 - min_improvement and to_best_d > 1e-3:
                    back_h = _angle(
                        atan2(
                            overall_best[1] - float(obs.odometry.y),
                            overall_best[0] - float(obs.odometry.x),
                        )
                    )
                    _step_forward_with_recovery(agent, min(step_d, to_best_d), back_h)
                return "no_visual_improvement"
        prev_score = score


def _default_vector_predictor_WithFallback() -> VectorPredictor:
    from .azimuth_vector import (
        analytical_home_vector,
        default_vector_checkpoint,
        load_vector_predictor,
    )

    try:
        default_vector_checkpoint(0)
        return load_vector_predictor(0)
    except FileNotFoundError:

        def _analytical_fallback(
            current_rgb: np.ndarray,
            reference_rgb: np.ndarray,
        ) -> tuple[float, float, float]:
            vx, vy, r_hat = analytical_home_vector(current_rgb, reference_rgb)
            return float(atan2(vy, vx)), float(r_hat), float(r_hat)

        return _analytical_fallback


def vector_home(
    agent: AgentInterface,
    reference: np.ndarray,
    *,
    scorer: ImageScorer = normalized_image_distance,
    step_distance: float = 0.15,
    match_threshold: float = 0.0,
    min_improvement: float = 1e-7,
    vector_predictor: VectorPredictor | None = None,
    **_kwargs: Any,
) -> str:
    """Descend visual dissimilarity via 1-shot azimuthal home-vector predictions."""
    _validate_controller_params(step_distance, match_threshold, min_improvement)
    max_step = float(step_distance)

    obs = agent.observe()
    initial_score = float(scorer(obs.rgb, reference))
    if not np.isfinite(initial_score):
        return "invalid_visual_score"
    if initial_score <= match_threshold:
        return "visual_match"

    if vector_predictor is None and not _is_camera_panorama(reference):
        return simplex_home(
            agent,
            reference,
            scorer=scorer,
            step_distance=step_distance,
            match_threshold=match_threshold,
            min_improvement=min_improvement,
        )

    predictor = (
        vector_predictor
        if vector_predictor is not None
        else _default_vector_predictor_WithFallback()
    )

    score = initial_score
    best_score = initial_score
    steps_since_best = 0
    consecutive_worsening = 0
    v_smooth: np.ndarray | None = None
    recent_poses: list[tuple[float, float, float]] = [
        (float(obs.odometry.x), float(obs.odometry.y), score)
    ]

    while True:
        pred_bearing, r_hat, _ = predictor(obs.rgb, reference)
        if not np.isfinite([pred_bearing, r_hat]).all():
            return "invalid_visual_score"

        v_curr = np.asarray([cos(float(pred_bearing)), sin(float(pred_bearing))], dtype=np.float64)
        if v_smooth is None:
            v_smooth = v_curr
        else:
            v_smooth = 0.65 * v_curr + 0.35 * v_smooth
            norm = float(hypot(float(v_smooth[0]), float(v_smooth[1])))
            if norm > 1e-8:
                v_smooth = v_smooth / norm
            else:
                v_smooth = v_curr

        bearing = _angle(atan2(float(v_smooth[1]), float(v_smooth[0])))
        near_nest = (float(r_hat) < 0.25) or (score < 0.65 * initial_score)

        # Corrective step toward the lowest-score odometry offset in the last 3 steps
        # if score worsened for 2 consecutive steps near the nest.
        if consecutive_worsening >= 2 and near_nest and len(recent_poses) >= 2:
            best_recent = min(recent_poses[-4:], key=lambda p: p[2])
            cur_x, cur_y = float(obs.odometry.x), float(obs.odometry.y)
            dx = best_recent[0] - cur_x
            dy = best_recent[1] - cur_y
            dist_to_best = hypot(dx, dy)
            if dist_to_best > 1e-4:
                bearing = _angle(atan2(dy, dx))
                step = min(max_step, max(0.04, min(dist_to_best, 0.55 * float(r_hat))))
            else:
                step = min(max_step, max(0.05, 0.55 * float(r_hat)))
        else:
            step = min(max_step, max(0.05, 0.55 * float(r_hat)))

        prev_score = score
        obs, bearing, ok = _step_forward_with_recovery(agent, step, bearing)
        if not ok:
            return "blocked"

        score = float(scorer(obs.rgb, reference))
        if not np.isfinite(score):
            return "invalid_visual_score"
        if score <= match_threshold:
            return "visual_match"

        recent_poses.append((float(obs.odometry.x), float(obs.odometry.y), score))
        if score < prev_score - min_improvement:
            consecutive_worsening = 0
        else:
            consecutive_worsening += 1

        if score < best_score - min_improvement:
            best_score = score
            steps_since_best = 0
        else:
            steps_since_best += 1
            if steps_since_best >= 5:
                return "no_visual_improvement"
