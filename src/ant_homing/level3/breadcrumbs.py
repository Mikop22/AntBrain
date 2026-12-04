"""Level 3 multi-snapshot breadcrumb homing controller."""

from __future__ import annotations

from collections.abc import Sequence
from math import atan2, cos, hypot, pi, sin

import numpy as np

from ..navigation import AgentInterface, ImageScorer, _turn_to
from ..simulation import Motion
from .controllers import (
    _ActionTracker,
    _CoarseStepCapReached,
    _mark_event,
    _result_dict,
    _run_visual_controller,
    _set_phase,
    _validate_controller,
    _validate_nonnegative,
    _validate_positive,
)


def breadcrumb_return(
    agent: AgentInterface,
    breadcrumbs: Sequence[tuple[tuple[float, float], np.ndarray]],
    *,
    scorer: ImageScorer,
    familiar_threshold: float,
    handoff_radius: float = 0.30,
    controller: str = "probe4",
    step_distance: float = 0.15,
    waypoint_max_steps: int = 24,
    match_threshold: float = 0.0,
) -> dict:
    """Multi-snapshot breadcrumb / route-following homing back along stored route snapshots."""
    _validate_controller(controller)
    _validate_positive(step_distance, "step_distance")
    _validate_nonnegative(familiar_threshold, "familiar_threshold")
    _validate_nonnegative(handoff_radius, "handoff_radius")
    _validate_nonnegative(match_threshold, "match_threshold")
    if isinstance(waypoint_max_steps, bool) or not isinstance(waypoint_max_steps, int):
        raise TypeError("waypoint_max_steps must be an integer")
    if waypoint_max_steps < 1:
        raise ValueError("waypoint_max_steps must be at least 1")
    if not breadcrumbs:
        raise ValueError("breadcrumbs must contain at least the home snapshot at index 0")

    crumb_list = [((float(pos[0]), float(pos[1])), rgb) for pos, rgb in breadcrumbs]
    num_crumbs = len(crumb_list)
    home_rgb = crumb_list[0][1]

    odom_steps = 0
    coarse_steps = 0
    odom_offset_x = 0.0
    odom_offset_y = 0.0
    current_target = num_crumbs - 1
    handoff_trigger = "odometry_radius"
    handoff_r_hat: float | None = None

    def _anchor_and_advance(target_idx: int, *, trigger: str) -> str | None:
        nonlocal coarse_steps, odom_offset_x, odom_offset_y, current_target
        target_pos, target_rgb = crumb_list[target_idx]
        pre_obs = agent.observe()
        pre_score = float(scorer(pre_obs.rgb, target_rgb))
        _mark_event(
            agent,
            "breadcrumb_event",
            {
                "waypoint_index": int(target_idx),
                "trigger": trigger,
                "odom_x": float(pre_obs.odometry.x + odom_offset_x),
                "odom_y": float(pre_obs.odometry.y + odom_offset_y),
            },
        )
        _set_phase(agent, "coarse_homing")
        wp_tracker = _ActionTracker(agent, max_steps=waypoint_max_steps)
        wp_match = max(match_threshold, familiar_threshold * 0.35)
        try:
            wp_reason = _run_visual_controller(
                wp_tracker,
                target_rgb,
                scorer=scorer,
                controller=controller,
                step_distance=step_distance,
                match_threshold=wp_match,
            )
        except _CoarseStepCapReached:
            wp_reason = "max_waypoint_steps"
        coarse_steps += wp_tracker.steps
        if wp_reason in {"invalid_visual_score", "probe_recovery_blocked", "blocked"}:
            return wp_reason
        anchored_obs = agent.observe()
        post_score = float(scorer(anchored_obs.rgb, target_rgb))
        if (
            np.isfinite(post_score)
            and post_score < pre_score - 1e-6
            and (familiar_threshold <= 0.0 or post_score <= familiar_threshold * 0.70)
        ):
            odom_offset_x = target_pos[0] - anchored_obs.odometry.x
            odom_offset_y = target_pos[1] - anchored_obs.odometry.y
        current_target = target_idx - 1
        _set_phase(agent, "odometry_return")
        return None

    _set_phase(agent, "odometry_return")
    visited_waypoints: set[int] = set()
    while True:
        obs = agent.observe()
        eff_x = obs.odometry.x + odom_offset_x
        eff_y = obs.odometry.y + odom_offset_y
        r_hat = hypot(eff_x, eff_y)

        home_score = float(scorer(obs.rgb, home_rgb))
        if not np.isfinite(home_score):
            return _result_dict(
                stop_reason="invalid_visual_score",
                handoff_trigger="none",
                handoff_odom_radius=None,
                odom_steps=odom_steps,
                visual_steps=coarse_steps,
                coarse_steps=coarse_steps,
                fine_steps=0,
                breadcrumbs_stored=num_crumbs,
            )

        if familiar_threshold > 0.0 and home_score <= familiar_threshold and r_hat <= 1.25:
            handoff_trigger = "visual_familiarity"
            handoff_r_hat = float(r_hat)
            break

        if r_hat <= handoff_radius:
            # At dead-reckoned arrival, check if drift left us closer to an intermediate breadcrumb
            if familiar_threshold > 0.0 and home_score > familiar_threshold and current_target >= 1:
                best_j: int | None = None
                best_wp_score = home_score - 0.03
                for j in range(1, current_target + 1):
                    if j in visited_waypoints:
                        continue
                    _, wp_rgb = crumb_list[j]
                    wp_s = float(scorer(obs.rgb, wp_rgb))
                    if not np.isfinite(wp_s):
                        return _result_dict(
                            stop_reason="invalid_visual_score",
                            handoff_trigger="none",
                            handoff_odom_radius=None,
                            odom_steps=odom_steps,
                            visual_steps=coarse_steps,
                            coarse_steps=coarse_steps,
                            fine_steps=0,
                            breadcrumbs_stored=num_crumbs,
                        )
                    if wp_s < best_wp_score and wp_s <= familiar_threshold * 1.05:
                        best_wp_score = wp_s
                        best_j = j
                if best_j is not None:
                    visited_waypoints.add(best_j)
                    err = _anchor_and_advance(best_j, trigger="drift_recovery")
                    if err is not None:
                        return _result_dict(
                            stop_reason=err,
                            handoff_trigger="none",
                            handoff_odom_radius=None,
                            odom_steps=odom_steps,
                            visual_steps=coarse_steps,
                            coarse_steps=coarse_steps,
                            fine_steps=0,
                            breadcrumbs_stored=num_crumbs,
                        )
                    continue

                # Long-range drift fallback: Muller-Wehner expanding search spiral checking W_0..W_K
                if home_score > familiar_threshold * 1.20 and num_crumbs > 4:
                    _set_phase(agent, "coarse_homing")
                    spiral_center_x = float(obs.odometry.x)
                    spiral_center_y = float(obs.odometry.y)
                    found_home = False
                    found_crumb: int | None = None
                    for sp_idx in range(1, 25):
                        sp_r = 0.22 * (sp_idx**0.72)
                        sp_angle = sp_idx * (2.0 * pi / 5.5)
                        tx = spiral_center_x + sp_r * cos(sp_angle)
                        ty = spiral_center_y + sp_r * sin(sp_angle)
                        cur_sp = agent.observe()
                        sdx = tx - float(cur_sp.odometry.x)
                        sdy = ty - float(cur_sp.odometry.y)
                        sh = atan2(sdy, sdx)
                        slen = min(step_distance * 1.35, max(0.08, hypot(sdx, sdy)))
                        sp_obs = agent.step(
                            Motion(float(slen), _turn_to(cur_sp.compass_heading, sh))
                        )
                        coarse_steps += 1
                        if sp_obs.collision:
                            for off in (pi / 2.0, -pi / 2.0, pi):
                                c_now = agent.observe()
                                try_sp = agent.step(
                                    Motion(
                                        float(step_distance),
                                        _turn_to(c_now.compass_heading, sh + off),
                                    )
                                )
                                coarse_steps += 1
                                if not try_sp.collision:
                                    sp_obs = try_sp
                                    break
                        hm_s = float(scorer(sp_obs.rgb, home_rgb))
                        if np.isfinite(hm_s) and hm_s <= familiar_threshold * 1.08:
                            found_home = True
                            break
                        for j in range(1, num_crumbs):
                            if j in visited_waypoints:
                                continue
                            _, wp_rgb = crumb_list[j]
                            wp_s = float(scorer(sp_obs.rgb, wp_rgb))
                            if np.isfinite(wp_s) and wp_s <= familiar_threshold * 0.92:
                                found_crumb = j
                                break
                        if found_crumb is not None:
                            break
                    if found_crumb is not None and not found_home:
                        visited_waypoints.add(found_crumb)
                        err = _anchor_and_advance(found_crumb, trigger="spiral_breadcrumb_capture")
                        if err is not None:
                            return _result_dict(
                                stop_reason=err,
                                handoff_trigger="none",
                                handoff_odom_radius=None,
                                odom_steps=odom_steps,
                                visual_steps=coarse_steps,
                                coarse_steps=coarse_steps,
                                fine_steps=0,
                                breadcrumbs_stored=num_crumbs,
                            )
                        continue
            handoff_trigger = "odometry_radius"
            handoff_r_hat = float(r_hat)
            break

        if familiar_threshold > 0.0 and current_target >= 1:
            shortcut_idx: int | None = None
            for j in range(1, current_target + 1):
                if j in visited_waypoints:
                    continue
                wp_pos, wp_rgb = crumb_list[j]
                wp_dist = hypot(eff_x - wp_pos[0], eff_y - wp_pos[1])
                if (
                    wp_dist <= (0.75 if num_crumbs > 4 else 0.45)
                    and hypot(wp_pos[0], wp_pos[1]) < r_hat
                ):
                    wp_score = float(scorer(obs.rgb, wp_rgb))
                    if not np.isfinite(wp_score):
                        return _result_dict(
                            stop_reason="invalid_visual_score",
                            handoff_trigger="none",
                            handoff_odom_radius=None,
                            odom_steps=odom_steps,
                            visual_steps=coarse_steps,
                            coarse_steps=coarse_steps,
                            fine_steps=0,
                            breadcrumbs_stored=num_crumbs,
                        )
                    thresh_scale = 0.90 if num_crumbs > 4 else 0.75
                    if (
                        wp_score <= familiar_threshold * thresh_scale
                        and wp_score < home_score - 0.03
                    ):
                        shortcut_idx = j
                        break

            if shortcut_idx is not None:
                visited_waypoints.add(shortcut_idx)
                err = _anchor_and_advance(shortcut_idx, trigger="visual_shortcut")
                if err is not None:
                    return _result_dict(
                        stop_reason=err,
                        handoff_trigger="none",
                        handoff_odom_radius=None,
                        odom_steps=odom_steps,
                        visual_steps=coarse_steps,
                        coarse_steps=coarse_steps,
                        fine_steps=0,
                        breadcrumbs_stored=num_crumbs,
                    )
                continue

        # On long routes (num_crumbs > 4), guide return through intermediate breadcrumbs
        # so cumulative drift is reset every ~0.9 m instead of compounding over 6+ metres.
        if num_crumbs > 4 and current_target >= 1:
            while current_target >= 1 and current_target in visited_waypoints:
                current_target -= 1
        if num_crumbs > 4 and current_target >= 1:
            target_pos, _ = crumb_list[current_target]
            dist_to_wp = hypot(eff_x - target_pos[0], eff_y - target_pos[1])
            if dist_to_wp <= 0.30:
                visited_waypoints.add(current_target)
                err = _anchor_and_advance(current_target, trigger="odometry_waypoint")
                if err is not None:
                    return _result_dict(
                        stop_reason=err,
                        handoff_trigger="none",
                        handoff_odom_radius=None,
                        odom_steps=odom_steps,
                        visual_steps=coarse_steps,
                        coarse_steps=coarse_steps,
                        fine_steps=0,
                        breadcrumbs_stored=num_crumbs,
                    )
                continue
            dx = target_pos[0] - eff_x
            dy = target_pos[1] - eff_y
            step_len = min(step_distance, dist_to_wp)
        else:
            dx = -eff_x
            dy = -eff_y
            step_len = min(step_distance, r_hat)

        heading = atan2(dy, dx)
        ref_yaw = (
            obs.odometry.yaw
            if abs(_turn_to(obs.compass_heading, obs.odometry.yaw)) > 0.35
            else obs.compass_heading
        )
        _set_phase(agent, "odometry_return")
        step_obs = agent.step(
            Motion(
                forward=float(step_len),
                turn=_turn_to(ref_yaw, heading),
            )
        )
        odom_steps += 1
        if step_obs.collision:
            recovered = False
            for offset in (pi / 3.0, -pi / 3.0, pi / 2.0, -pi / 2.0):
                cur_obs = agent.observe()
                cur_ref_yaw = (
                    cur_obs.odometry.yaw
                    if abs(_turn_to(cur_obs.compass_heading, cur_obs.odometry.yaw)) > 0.35
                    else cur_obs.compass_heading
                )
                alt_h = heading + offset
                try_obs = agent.step(
                    Motion(
                        forward=float(step_len),
                        turn=_turn_to(cur_ref_yaw, alt_h),
                    )
                )
                odom_steps += 1
                if not try_obs.collision:
                    recovered = True
                    break
            if not recovered:
                return _result_dict(
                    stop_reason="blocked",
                    handoff_trigger="none",
                    handoff_odom_radius=None,
                    odom_steps=odom_steps,
                    visual_steps=coarse_steps,
                    coarse_steps=coarse_steps,
                    fine_steps=0,
                    breadcrumbs_stored=num_crumbs,
                )

    assert handoff_r_hat is not None
    _mark_event(
        agent,
        "handoff_event",
        {"trigger": handoff_trigger, "odom_radius_m": handoff_r_hat},
    )
    _set_phase(agent, "fine_homing" if coarse_steps > 0 else "visual_homing")
    fine_tracker = _ActionTracker(agent)
    fine_reason = _run_visual_controller(
        fine_tracker,
        home_rgb,
        scorer=scorer,
        controller=controller,
        step_distance=step_distance,
        match_threshold=match_threshold,
    )
    fine_steps = fine_tracker.steps
    return _result_dict(
        stop_reason=fine_reason,
        handoff_trigger=handoff_trigger,
        handoff_odom_radius=handoff_r_hat,
        odom_steps=odom_steps,
        visual_steps=coarse_steps + fine_steps,
        coarse_steps=coarse_steps,
        fine_steps=fine_steps,
        coarse_switch_reason="breadcrumb_handoff" if coarse_steps > 0 else None,
        breadcrumbs_stored=num_crumbs,
    )
