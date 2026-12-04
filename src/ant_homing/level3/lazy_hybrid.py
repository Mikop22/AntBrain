"""Level 3 desert-ant lazy hybrid homing controller."""

from __future__ import annotations

from collections.abc import Sequence
from math import atan2, cos, hypot, pi, sin

import numpy as np

from ..navigation import AgentInterface, ImageScorer, _turn_to
from ..simulation import Motion, Observation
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


def lazy_hybrid_return(
    agent: AgentInterface,
    breadcrumbs: Sequence[tuple[tuple[float, float], np.ndarray]],
    *,
    scorer: ImageScorer,
    familiar_threshold: float,
    handoff_radius: float = 0.25,
    controller: str = "vector",
    step_distance: float = 0.15,
    waypoint_max_steps: int = 12,
    match_threshold: float = 0.0,
) -> dict:
    """Desert-ant hybrid navigation combining shortcut beelines, route-corridor re-anchoring, and expanding search spirals.

    1. **Short/Medium Range (`<= 4.2 m` turnaround):** Walks the fast direct Compass-PI
       beeline chord toward ``(0, 0)``, activating inner breadcrumbs only if an obstacle
       blocks the chord.
    2. **Long Range (`> 4.2 m` turnaround):** Follows spaced outbound corridor breadcrumbs
       back through the collision-free foraging corridor, periodically re-anchoring the
       odometry frame whenever ``vector_home`` achieves a pinpoint visual lock on a
       breadcrumb (especially inner nest-approach crumbs ``W_2, W_1``).
    3. **Systematic Expanding Search Spiral (*Cataglyphis* recovery):** If fine visual
       homing at ``(0, 0)`` fails to confirm a true nest match (e.g. due to accumulated
       long-range pedometer drift or occluding pillars), sweeps outward in an Archimedean
       search spiral while monitoring ``home_rgb`` and inner breadcrumbs ``W_1, W_2`` until
       intersecting the nest's visual catchment basin.
    """
    _validate_controller(controller)
    _validate_positive(step_distance, "step_distance")
    _validate_nonnegative(familiar_threshold, "familiar_threshold")
    _validate_nonnegative(handoff_radius, "handoff_radius")
    _validate_nonnegative(match_threshold, "match_threshold")
    if not breadcrumbs:
        raise ValueError("breadcrumbs must contain at least the home snapshot at index 0")

    crumb_list = [((float(pos[0]), float(pos[1])), rgb) for pos, rgb in breadcrumbs]
    num_crumbs = len(crumb_list)
    home_rgb = crumb_list[0][1]

    pinpoint_lock_thresh = familiar_threshold * 1.25
    nest_confirm_thresh = familiar_threshold * 1.65

    odom_steps = 0
    coarse_steps = 0
    fine_steps = 0
    spiral_steps = 0
    odom_offset_x = 0.0
    odom_offset_y = 0.0
    visited_waypoints: set[int] = set()
    handoff_trigger = "odometry_radius"
    handoff_r_hat: float | None = None

    def _eff_xy(obs_in: Observation) -> tuple[float, float]:
        return (
            float(obs_in.odometry.x) + odom_offset_x,
            float(obs_in.odometry.y) + odom_offset_y,
        )

    def _step_chord(
        heading: float, step_len: float, *, count_as_spiral: bool = False
    ) -> tuple[Observation, bool, bool]:
        nonlocal odom_steps, spiral_steps
        obs_now = agent.observe()
        ref_yaw = (
            obs_now.odometry.yaw
            if abs(_turn_to(obs_now.compass_heading, obs_now.odometry.yaw)) > 0.35
            else obs_now.compass_heading
        )
        s_obs = agent.step(
            Motion(
                forward=float(step_len),
                turn=_turn_to(ref_yaw, heading),
            )
        )
        if count_as_spiral:
            spiral_steps += 1
        else:
            odom_steps += 1
        if not s_obs.collision:
            return s_obs, True, False
        for offset in (
            pi / 4.0,
            -pi / 4.0,
            pi / 2.0,
            -pi / 2.0,
            2.0 * pi / 3.0,
            -2.0 * pi / 3.0,
            5.0 * pi / 6.0,
            -5.0 * pi / 6.0,
            pi,
        ):
            c_obs = agent.observe()
            c_yaw = (
                c_obs.odometry.yaw
                if abs(_turn_to(c_obs.compass_heading, c_obs.odometry.yaw)) > 0.35
                else c_obs.compass_heading
            )
            try_obs = agent.step(
                Motion(
                    forward=float(step_len),
                    turn=_turn_to(c_yaw, heading + offset),
                )
            )
            if count_as_spiral:
                spiral_steps += 1
            else:
                odom_steps += 1
            if not try_obs.collision:
                return try_obs, True, True
        return s_obs, False, True

    def _run_tracked_visual(
        ref_rgb: np.ndarray,
        *,
        local_max_steps: int | None = None,
        local_match_thresh: float = match_threshold,
    ) -> tuple[str, int, float, float, float]:
        """Run the local visual controller while recording the lowest-score raw odometry pose."""
        init_obs = agent.observe()
        best_ox = float(init_obs.odometry.x)
        best_oy = float(init_obs.odometry.y)
        best_s = float(scorer(init_obs.rgb, ref_rgb))

        class _BestPoseTracker(_ActionTracker):
            def step(self, motion: Motion) -> Observation:
                nonlocal best_ox, best_oy, best_s
                out = super().step(motion)
                s = float(scorer(out.rgb, ref_rgb))
                if np.isfinite(s) and s < best_s:
                    best_s = s
                    best_ox = float(out.odometry.x)
                    best_oy = float(out.odometry.y)
                return out

        tracker = _BestPoseTracker(agent, max_steps=local_max_steps)
        try:
            reason = _run_visual_controller(
                tracker,
                ref_rgb,
                scorer=scorer,
                controller=controller,
                step_distance=step_distance,
                match_threshold=local_match_thresh,
            )
        except _CoarseStepCapReached:
            reason = "max_waypoint_steps"
        return reason, tracker.steps, best_s, best_ox, best_oy

    def _step_to_raw_odom(target_ox: float, target_oy: float, max_hops: int = 3) -> None:
        nonlocal fine_steps
        for _ in range(max_hops):
            cur = agent.observe()
            dx = target_ox - float(cur.odometry.x)
            dy = target_oy - float(cur.odometry.y)
            rem = hypot(dx, dy)
            if rem <= 0.04:
                break
            ref_yaw = (
                cur.odometry.yaw
                if abs(_turn_to(cur.compass_heading, cur.odometry.yaw)) > 0.35
                else cur.compass_heading
            )
            s_obs = agent.step(
                Motion(
                    forward=float(min(step_distance, rem)),
                    turn=_turn_to(ref_yaw, atan2(dy, dx)),
                )
            )
            fine_steps += 1
            if s_obs.collision:
                break

    def _reanchor_on_breadcrumb(wp_idx: int, trigger: str) -> str | None:
        nonlocal coarse_steps, odom_offset_x, odom_offset_y
        wp_pos, wp_rgb = crumb_list[wp_idx]
        pre_obs = agent.observe()
        ex, ey = _eff_xy(pre_obs)
        _mark_event(
            agent,
            "breadcrumb_event",
            {
                "waypoint_index": int(wp_idx),
                "trigger": trigger,
                "odom_x": float(ex),
                "odom_y": float(ey),
            },
        )
        _set_phase(agent, "coarse_homing")
        wp_reason, steps_used, best_wp_s, best_ox, best_oy = _run_tracked_visual(
            wp_rgb,
            local_max_steps=min(waypoint_max_steps, 7),
            local_match_thresh=max(match_threshold, familiar_threshold * 0.65),
        )
        coarse_steps += steps_used
        if wp_reason in {"invalid_visual_score", "probe_recovery_blocked", "blocked"}:
            return wp_reason
        if (
            familiar_threshold > 0.0
            and np.isfinite(best_wp_s)
            and best_wp_s <= pinpoint_lock_thresh
        ):
            new_off_x = wp_pos[0] - best_ox
            new_off_y = wp_pos[1] - best_oy
            # Guard against perceptual aliasing in high-clutter arenas: incremental drift
            # since the previous anchor cannot exceed 1.75 m.
            if hypot(new_off_x - odom_offset_x, new_off_y - odom_offset_y) <= 1.75:
                odom_offset_x = new_off_x
                odom_offset_y = new_off_y
        _set_phase(agent, "odometry_return")
        return None

    _set_phase(agent, "odometry_return")
    obs0 = agent.observe()
    initial_r_hat = hypot(float(obs0.odometry.x), float(obs0.odometry.y))
    long_range_mode = bool(initial_r_hat > 4.2 and num_crumbs >= 4)
    effective_handoff_radius = min(handoff_radius, 0.25)

    # On long-range excursions (> 4.2 m turnaround), follow corridor waypoints every ~1.65 m
    # and run visual re-anchoring every ~2.75 m plus at inner breadcrumbs W_2, W_1.
    corridor_queue: list[int] = []
    reanchor_set: set[int] = set()
    if long_range_mode:
        last_sched_pos = (float(obs0.odometry.x), float(obs0.odometry.y))
        last_reanchor_pos = last_sched_pos
        for j in range(num_crumbs - 1, 0, -1):
            wpos = crumb_list[j][0]
            d_sched = hypot(wpos[0] - last_sched_pos[0], wpos[1] - last_sched_pos[1])
            if j <= 2 or d_sched >= 1.65:
                corridor_queue.append(j)
                last_sched_pos = wpos
                d_reanc = hypot(wpos[0] - last_reanchor_pos[0], wpos[1] - last_reanchor_pos[1])
                if j <= 2 or d_reanc >= 2.75:
                    reanchor_set.add(j)
                    last_reanchor_pos = wpos

    corridor_target: int | None = corridor_queue.pop(0) if corridor_queue else None
    steps_toward_target = 0
    final_chord_steps = 0

    def _select_inner_corridor_crumb(curr_x: float, curr_y: float, curr_r: float) -> int | None:
        inner = [
            j
            for j in range(1, num_crumbs)
            if j not in visited_waypoints
            and hypot(crumb_list[j][0][0], crumb_list[j][0][1]) < curr_r - 0.05
        ]
        if inner:
            return min(
                inner,
                key=lambda j: hypot(curr_x - crumb_list[j][0][0], curr_y - crumb_list[j][0][1]),
            )
        return None

    while True:
        obs = agent.observe()
        eff_x, eff_y = _eff_xy(obs)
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

        if familiar_threshold > 0.0 and home_score <= pinpoint_lock_thresh and r_hat <= 0.85:
            handoff_trigger = "visual_familiarity"
            handoff_r_hat = float(r_hat)
            break

        if (
            r_hat <= effective_handoff_radius and (not long_range_mode or corridor_target is None)
        ) or (
            corridor_target is None
            and final_chord_steps >= max(16, int(r_hat / step_distance) + 10)
        ):
            handoff_trigger = "odometry_radius"
            handoff_r_hat = float(r_hat)
            break

        if corridor_target is not None:
            final_chord_steps = 0
            wp_pos, wp_rgb = crumb_list[corridor_target]
            dist_wp = hypot(eff_x - wp_pos[0], eff_y - wp_pos[1])
            wp_score_now = (
                float(scorer(obs.rgb, wp_rgb)) if corridor_target in reanchor_set else float("inf")
            )
            stalled_on_wp = steps_toward_target >= 18
            if (
                dist_wp <= 0.25
                or stalled_on_wp
                or (
                    familiar_threshold > 0.0
                    and corridor_target in reanchor_set
                    and wp_score_now <= familiar_threshold * 1.75
                    and dist_wp <= 0.70
                )
            ):
                visited_waypoints.add(corridor_target)
                steps_toward_target = 0
                if (
                    not stalled_on_wp
                    and corridor_target in reanchor_set
                    and familiar_threshold > 0.0
                ):
                    err = _reanchor_on_breadcrumb(corridor_target, "corridor_reanchor")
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
                else:
                    _mark_event(
                        agent,
                        "breadcrumb_event",
                        {
                            "waypoint_index": int(corridor_target),
                            "trigger": "corridor_bypass",
                            "odom_x": float(eff_x),
                            "odom_y": float(eff_y),
                        },
                    )
                if corridor_queue:
                    corridor_target = corridor_queue.pop(0)
                elif not long_range_mode:
                    corridor_target = corridor_target - 1 if corridor_target > 1 else None
                else:
                    corridor_target = None
                continue
            dx = wp_pos[0] - eff_x
            dy = wp_pos[1] - eff_y
            step_len = min(step_distance, dist_wp)
            steps_toward_target += 1
        else:
            dx = -eff_x
            dy = -eff_y
            step_len = min(step_distance, r_hat)
            final_chord_steps += 1

        heading = atan2(dy, dx)
        _, ok, had_collision = _step_chord(heading, step_len)
        if had_collision and num_crumbs > 1 and corridor_target is None:
            corridor_target = _select_inner_corridor_crumb(eff_x, eff_y, r_hat)
            steps_toward_target = 0
        if not ok:
            if r_hat <= 1.25:
                handoff_trigger = "odometry_radius"
                handoff_r_hat = float(r_hat)
                break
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
    handoff_obs = agent.observe()
    handoff_raw_ox = float(handoff_obs.odometry.x)
    handoff_raw_oy = float(handoff_obs.odometry.y)
    _mark_event(
        agent,
        "handoff_event",
        {"trigger": handoff_trigger, "odom_radius_m": handoff_r_hat},
    )
    _set_phase(agent, "fine_homing" if coarse_steps > 0 else "visual_homing")
    fine_reason, f_used, best_home_s, best_home_ox, best_home_oy = _run_tracked_visual(home_rgb)
    fine_steps += f_used

    # Phase 3: Cataglyphis Systematic Expanding Search Spiral if nest was not visually confirmed
    spiral_lock_trigger = familiar_threshold * 1.75
    if (
        familiar_threshold > 0.0
        and best_home_s > nest_confirm_thresh
        and fine_reason not in {"invalid_visual_score", "blocked"}
    ):
        # Return to the dead-reckoned nest origin (0, 0) before starting the centered spiral
        _set_phase(agent, "search_spiral")
        _step_to_raw_odom(handoff_raw_ox, handoff_raw_oy, max_hops=5)
        cx, cy = 0.0, 0.0
        global_best_s = best_home_s
        global_best_ox = best_home_ox
        global_best_oy = best_home_oy
        spiral_locked_crumbs: set[int] = set()
        found_nest = False

        # 7 expanding revolutions (r = 0.42 m -> 3.00 m), 8 polygonal vertices per loop
        for m in range(1, 57):
            theta = m * (pi / 4.0)
            radius = 0.36 + 0.38 * (m / 8.0)
            tx = cx + radius * cos(theta)
            ty = cy + radius * sin(theta)

            for _ in range(6):
                s_obs = agent.observe()
                ex, ey = _eff_xy(s_obs)
                s_home = float(scorer(s_obs.rgb, home_rgb))
                if np.isfinite(s_home) and s_home < global_best_s:
                    global_best_s = s_home
                    global_best_ox = float(s_obs.odometry.x)
                    global_best_oy = float(s_obs.odometry.y)

                # Entered the true nest's inner visual catchment (< 0.35 m) -> lock on!
                if np.isfinite(s_home) and s_home <= spiral_lock_trigger:
                    pre_probe_ox = float(s_obs.odometry.x)
                    pre_probe_oy = float(s_obs.odometry.y)
                    _set_phase(agent, "fine_homing")
                    r_reason, r_used, r_best_s, r_ox, r_oy = _run_tracked_visual(
                        home_rgb, local_max_steps=12
                    )
                    fine_steps += r_used
                    if r_best_s < global_best_s:
                        global_best_s, global_best_ox, global_best_oy = r_best_s, r_ox, r_oy
                    if r_best_s <= nest_confirm_thresh:
                        fine_reason = r_reason
                        found_nest = True
                        break
                    # False alarm: step back onto the spiral track so spiral geometry stays intact
                    _set_phase(agent, "search_spiral")
                    _step_to_raw_odom(pre_probe_ox, pre_probe_oy, max_hops=4)

                # Check inner breadcrumbs W_1, W_2 (expands effective nest catchment 3x)
                reanchored_from_spiral = False
                for j in range(1, min(num_crumbs, 3)):
                    if j in spiral_locked_crumbs:
                        continue
                    s_wp = float(scorer(s_obs.rgb, crumb_list[j][1]))
                    if np.isfinite(s_wp) and s_wp <= spiral_lock_trigger:
                        spiral_locked_crumbs.add(j)
                        pre_wp_ox = float(s_obs.odometry.x)
                        pre_wp_oy = float(s_obs.odometry.y)
                        _set_phase(agent, "coarse_homing")
                        _, w_used, w_best_s, w_ox, w_oy = _run_tracked_visual(
                            crumb_list[j][1],
                            local_max_steps=8,
                            local_match_thresh=max(match_threshold, familiar_threshold * 0.65),
                        )
                        coarse_steps += w_used
                        if w_best_s <= pinpoint_lock_thresh:
                            odom_offset_x = crumb_list[j][0][0] - w_ox
                            odom_offset_y = crumb_list[j][0][1] - w_oy
                            _set_phase(agent, "odometry_return")
                            for _ in range(10):
                                c_now = agent.observe()
                                rx, ry = _eff_xy(c_now)
                                rr = hypot(rx, ry)
                                if rr <= 0.18:
                                    break
                                _, ok_c, _ = _step_chord(atan2(-ry, -rx), min(step_distance, rr))
                                if not ok_c:
                                    break
                            _set_phase(agent, "fine_homing")
                            h_reason, h_used, h_best_s, h_ox, h_oy = _run_tracked_visual(
                                home_rgb, local_max_steps=12
                            )
                            fine_steps += h_used
                            if h_best_s < global_best_s:
                                global_best_s, global_best_ox, global_best_oy = h_best_s, h_ox, h_oy
                            if h_best_s <= nest_confirm_thresh:
                                fine_reason = h_reason
                                found_nest = True
                            else:
                                cx, cy = 0.0, 0.0
                                reanchored_from_spiral = True
                            break
                        _set_phase(agent, "search_spiral")
                        _step_to_raw_odom(pre_wp_ox, pre_wp_oy, max_hops=4)

                if found_nest or reanchored_from_spiral:
                    break

                dist_v = hypot(tx - ex, ty - ey)
                if dist_v <= 0.16:
                    break
                _, ok_s, _ = _step_chord(
                    atan2(ty - ey, tx - ex),
                    min(0.22, dist_v),
                    count_as_spiral=True,
                )
                if not ok_s:
                    break

            if found_nest:
                break

        if not found_nest:
            _set_phase(agent, "fine_homing")
            _step_to_raw_odom(global_best_ox, global_best_oy, max_hops=6)

    total_vis = coarse_steps + fine_steps + spiral_steps
    return _result_dict(
        stop_reason=fine_reason,
        handoff_trigger=handoff_trigger,
        handoff_odom_radius=handoff_r_hat,
        odom_steps=odom_steps,
        visual_steps=total_vis,
        coarse_steps=coarse_steps,
        fine_steps=fine_steps,
        coarse_switch_reason="lazy_breadcrumb_handoff" if coarse_steps > 0 else None,
        breadcrumbs_stored=num_crumbs,
    )
