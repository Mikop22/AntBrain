"""Level 3 multi-phase homing controllers combining path integration and visual homing.

All controllers interact strictly through ``AgentInterface`` (``observe()`` and
``step(motion)``), never consulting evaluator ground-truth poses. Optional
``phase`` and ``mark_event`` hooks allow evaluator recorders to log phase
transitions and handoff events without exposing true coordinates.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import atan2, cos, hypot, pi, sin

import numpy as np

from ..level2 import controllers as _level2_controllers
from ..level2.controllers import klinotaxis_home, probe4_home
from ..navigation import AgentInterface, ImageScorer
from ..simulation import Motion, Observation

VALID_CONTROLLERS = ("probe4", "klinotaxis", "tropotaxis", "simplex", "vector")
HANDOFF_TRIGGERS = (
    "none",
    "immediate",
    "odometry_radius",
    "visual_familiarity",
    "breadcrumb_chain",
)


class _CoarseStepCapReached(Exception):
    """Raised locally when coarse visual homing reaches ``max_coarse_steps``."""


def _turn_to(heading: float, target: float) -> float:
    return float((target - heading + pi) % (2.0 * pi) - pi)


def _set_phase(agent: AgentInterface, phase: str) -> None:
    if hasattr(agent, "phase"):
        agent.phase = phase


def _mark_event(agent: AgentInterface, key: str, value: object) -> None:
    if hasattr(agent, "mark_event"):
        agent.mark_event(key, value)


def _validate_controller(controller: str) -> None:
    if controller not in VALID_CONTROLLERS:
        raise ValueError(f"controller must be one of {VALID_CONTROLLERS}, got {controller!r}")


def _validate_positive(value: float, name: str) -> None:
    if isinstance(value, bool) or not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")


def _validate_nonnegative(value: float, name: str) -> None:
    if isinstance(value, bool) or not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")


class _ActionTracker:
    """Count physical actions executed on ``agent`` with an optional local step cap."""

    def __init__(self, agent: AgentInterface, *, max_steps: int | None = None) -> None:
        self._agent = agent
        self._max_steps = max_steps
        self.steps = 0

    @property
    def phase(self) -> str:
        return str(getattr(self._agent, "phase", ""))

    @phase.setter
    def phase(self, value: str) -> None:
        _set_phase(self._agent, value)

    def mark_event(self, key: str, value: object) -> None:
        _mark_event(self._agent, key, value)

    def observe(self) -> Observation:
        return self._agent.observe()

    def step(self, motion: Motion) -> Observation:
        if self._max_steps is not None and self.steps >= self._max_steps:
            raise _CoarseStepCapReached
        observation = self._agent.step(motion)
        self.steps += 1
        return observation


def _run_visual_controller(
    agent: AgentInterface,
    reference_rgb: np.ndarray,
    *,
    scorer: ImageScorer,
    controller: str,
    step_distance: float,
    match_threshold: float,
    vector_predictor: object | None = None,
) -> str:
    _validate_controller(controller)
    extra_kw = {"vector_predictor": vector_predictor} if vector_predictor is not None else {}
    if controller == "probe4":
        result = probe4_home(
            agent,
            reference_rgb,
            scorer=scorer,
            step_distance=step_distance,
            match_threshold=match_threshold,
        )
    elif controller == "klinotaxis":
        klino_step = step_distance * 0.5 if abs(step_distance - 0.15) < 1e-12 else step_distance
        result = klinotaxis_home(
            agent,
            reference_rgb,
            scorer=scorer,
            step_distance=klino_step,
            match_threshold=match_threshold,
        )
    elif controller == "tropotaxis":
        tropo_fn = getattr(_level2_controllers, "tropotaxis_home", probe4_home)
        result = tropo_fn(
            agent,
            reference_rgb,
            scorer=scorer,
            step_distance=step_distance,
            match_threshold=match_threshold,
            **extra_kw,
        )
    elif controller == "simplex":
        simplex_fn = getattr(_level2_controllers, "simplex_home", probe4_home)
        result = simplex_fn(
            agent,
            reference_rgb,
            scorer=scorer,
            step_distance=step_distance,
            match_threshold=match_threshold,
            **extra_kw,
        )
    elif controller == "vector":
        vector_fn = getattr(_level2_controllers, "vector_home", probe4_home)
        result = vector_fn(
            agent,
            reference_rgb,
            scorer=scorer,
            step_distance=step_distance,
            match_threshold=match_threshold,
            **extra_kw,
        )
    else:
        raise ValueError(f"controller must be one of {VALID_CONTROLLERS}, got {controller!r}")
    return str(result["stop_reason"]) if isinstance(result, dict) else str(result)


def _result_dict(
    *,
    stop_reason: str,
    handoff_trigger: str,
    handoff_odom_radius: float | None,
    odom_steps: int,
    visual_steps: int,
    coarse_steps: int = 0,
    fine_steps: int = 0,
    coarse_switch_reason: str | None = None,
    breadcrumbs_stored: int | None = None,
) -> dict:
    res = {
        "stop_reason": stop_reason,
        "handoff_trigger": handoff_trigger,
        "handoff_odom_radius": handoff_odom_radius,
        "odom_steps": int(odom_steps),
        "visual_steps": int(visual_steps),
        "coarse_steps": int(coarse_steps),
        "fine_steps": int(fine_steps),
        "coarse_switch_reason": coarse_switch_reason,
    }
    if breadcrumbs_stored is not None:
        res["breadcrumbs_stored"] = int(breadcrumbs_stored)
    return res


def _odometry_approach(
    agent: AgentInterface,
    reference_rgb: np.ndarray | None,
    *,
    handoff_radius: float,
    step_distance: float,
    early_handoff_scorer: ImageScorer | None,
    early_handoff_threshold: float,
    early_handoff_max_odom_radius: float,
) -> tuple[str | None, str, float | None, int]:
    """Run dead-reckoning approach until radius handoff, watchdog trigger, or collision."""
    _set_phase(agent, "odometry_return")
    odom_steps = 0
    while True:
        obs = agent.observe()
        r_hat = hypot(obs.odometry.x, obs.odometry.y)
        if r_hat <= handoff_radius:
            return None, "odometry_radius", float(r_hat), odom_steps
        if (
            reference_rgb is not None
            and early_handoff_scorer is not None
            and early_handoff_threshold > 0.0
            and r_hat <= early_handoff_max_odom_radius
        ):
            watch_score = float(early_handoff_scorer(obs.rgb, reference_rgb))
            if not np.isfinite(watch_score):
                return "invalid_visual_score", "none", None, odom_steps
            if watch_score <= early_handoff_threshold:
                return None, "visual_familiarity", float(r_hat), odom_steps
        heading = atan2(-obs.odometry.y, -obs.odometry.x)
        step_len = min(step_distance, r_hat)
        # obs.odometry integrates along obs.odometry.yaw; when long-route heading bias
        # rotates odometry.yaw far from compass_heading, steering odometry.yaw directly
        # guarantees r_hat decreases monotonically to handoff_radius.
        ref_yaw = (
            obs.odometry.yaw
            if abs(_turn_to(obs.compass_heading, obs.odometry.yaw)) > 0.35
            else obs.compass_heading
        )
        step_obs = agent.step(
            Motion(
                forward=step_len,
                turn=_turn_to(ref_yaw, heading),
            )
        )
        odom_steps += 1
        if step_obs.collision:
            recovered = False
            for offset in (pi / 3.0, -pi / 3.0, pi / 2.0, -pi / 2.0):
                cur_obs = agent.observe()
                alt_h = heading + offset
                try_obs = agent.step(
                    Motion(
                        forward=step_len,
                        turn=_turn_to(cur_obs.compass_heading, alt_h),
                    )
                )
                odom_steps += 1
                if not try_obs.collision:
                    recovered = True
                    break
            if not recovered:
                return "blocked", "none", None, odom_steps


def odometry_return(
    agent: AgentInterface,
    *,
    step_distance: float = 0.15,
    arrival_tolerance: float = 0.05,
) -> dict:
    """Return to dead-reckoned ``(0, 0)`` using path integration alone."""
    _validate_positive(step_distance, "step_distance")
    _validate_nonnegative(arrival_tolerance, "arrival_tolerance")
    _set_phase(agent, "odometry_return")
    odom_steps = 0
    while True:
        obs = agent.observe()
        r_hat = hypot(obs.odometry.x, obs.odometry.y)
        if r_hat <= arrival_tolerance:
            return _result_dict(
                stop_reason="odometry_arrival",
                handoff_trigger="none",
                handoff_odom_radius=None,
                odom_steps=odom_steps,
                visual_steps=0,
            )
        heading = atan2(-obs.odometry.y, -obs.odometry.x)
        step_obs = agent.step(
            Motion(
                forward=min(step_distance, r_hat),
                turn=_turn_to(obs.compass_heading, heading),
            )
        )
        odom_steps += 1
        if step_obs.collision:
            return _result_dict(
                stop_reason="blocked",
                handoff_trigger="none",
                handoff_odom_radius=None,
                odom_steps=odom_steps,
                visual_steps=0,
            )


def visual_only_return(
    agent: AgentInterface,
    reference_rgb: np.ndarray,
    *,
    scorer: ImageScorer,
    controller: str = "probe4",
    step_distance: float = 0.15,
    match_threshold: float = 0.0,
) -> dict:
    """Immediately engage visual homing from the turnaround point without odometry."""
    _validate_controller(controller)
    _validate_positive(step_distance, "step_distance")
    _validate_nonnegative(match_threshold, "match_threshold")
    obs = agent.observe()
    r_hat = float(hypot(obs.odometry.x, obs.odometry.y))
    _mark_event(
        agent,
        "handoff_event",
        {"trigger": "immediate", "odom_radius_m": r_hat},
    )
    _set_phase(agent, "visual_homing")
    tracker = _ActionTracker(agent)
    stop_reason = _run_visual_controller(
        tracker,
        reference_rgb,
        scorer=scorer,
        controller=controller,
        step_distance=step_distance,
        match_threshold=match_threshold,
    )
    return _result_dict(
        stop_reason=stop_reason,
        handoff_trigger="immediate",
        handoff_odom_radius=r_hat,
        odom_steps=0,
        visual_steps=tracker.steps,
    )


def hybrid_handoff_return(
    agent: AgentInterface,
    reference_rgb: np.ndarray,
    *,
    scorer: ImageScorer,
    handoff_radius: float = 0.35,
    early_handoff_scorer: ImageScorer | None = None,
    early_handoff_threshold: float = 0.0,
    early_handoff_max_odom_radius: float = 1.20,
    controller: str = "probe4",
    step_distance: float = 0.15,
    match_threshold: float = 0.0,
    vector_predictor: object | None = None,
) -> dict:
    """Follow dead reckoning into the home vicinity, then hand off to visual homing."""
    _validate_controller(controller)
    _validate_positive(step_distance, "step_distance")
    _validate_nonnegative(handoff_radius, "handoff_radius")
    _validate_nonnegative(early_handoff_threshold, "early_handoff_threshold")
    _validate_nonnegative(early_handoff_max_odom_radius, "early_handoff_max_odom_radius")
    _validate_nonnegative(match_threshold, "match_threshold")

    failure, handoff_trigger, r_hat, odom_steps = _odometry_approach(
        agent,
        reference_rgb,
        handoff_radius=handoff_radius,
        step_distance=step_distance,
        early_handoff_scorer=early_handoff_scorer,
        early_handoff_threshold=early_handoff_threshold,
        early_handoff_max_odom_radius=early_handoff_max_odom_radius,
    )
    if failure is not None or r_hat is None:
        return _result_dict(
            stop_reason=failure or "blocked",
            handoff_trigger="none",
            handoff_odom_radius=None,
            odom_steps=odom_steps,
            visual_steps=0,
        )

    _mark_event(
        agent,
        "handoff_event",
        {"trigger": handoff_trigger, "odom_radius_m": r_hat},
    )
    _set_phase(agent, "visual_homing")
    tracker = _ActionTracker(agent)
    stop_reason = _run_visual_controller(
        tracker,
        reference_rgb,
        scorer=scorer,
        controller=controller,
        step_distance=step_distance,
        match_threshold=match_threshold,
        vector_predictor=vector_predictor,
    )
    return _result_dict(
        stop_reason=stop_reason,
        handoff_trigger=handoff_trigger,
        handoff_odom_radius=r_hat,
        odom_steps=odom_steps,
        visual_steps=tracker.steps,
    )


def coarse_to_fine_return(
    agent: AgentInterface,
    reference_rgb: np.ndarray,
    *,
    coarse_scorer: ImageScorer,
    fine_scorer: ImageScorer,
    handoff_radius: float = 0.35,
    early_handoff_threshold: float = 0.0,
    early_handoff_max_odom_radius: float = 1.20,
    coarse_switch_threshold: float = 0.0,
    max_coarse_steps: int = 36,
    controller: str = "probe4",
    step_distance: float = 0.15,
    fine_step_distance: float = 0.10,
) -> dict:
    """Three-phase return: odometry + watchdog, coarse visual descent, fine vernier docking."""
    _validate_controller(controller)
    _validate_positive(step_distance, "step_distance")
    _validate_positive(fine_step_distance, "fine_step_distance")
    _validate_nonnegative(handoff_radius, "handoff_radius")
    _validate_nonnegative(early_handoff_threshold, "early_handoff_threshold")
    _validate_nonnegative(early_handoff_max_odom_radius, "early_handoff_max_odom_radius")
    _validate_nonnegative(coarse_switch_threshold, "coarse_switch_threshold")
    if isinstance(max_coarse_steps, bool) or not isinstance(max_coarse_steps, int):
        raise TypeError("max_coarse_steps must be an integer")
    if max_coarse_steps < 1:
        raise ValueError("max_coarse_steps must be at least 1")

    failure, handoff_trigger, r_hat, odom_steps = _odometry_approach(
        agent,
        reference_rgb,
        handoff_radius=handoff_radius,
        step_distance=step_distance,
        early_handoff_scorer=coarse_scorer if early_handoff_threshold > 0.0 else None,
        early_handoff_threshold=early_handoff_threshold,
        early_handoff_max_odom_radius=early_handoff_max_odom_radius,
    )
    if failure is not None or r_hat is None:
        return _result_dict(
            stop_reason=failure or "blocked",
            handoff_trigger="none",
            handoff_odom_radius=None,
            odom_steps=odom_steps,
            visual_steps=0,
        )

    _mark_event(
        agent,
        "handoff_event",
        {"trigger": handoff_trigger, "odom_radius_m": r_hat},
    )
    _set_phase(agent, "coarse_homing")
    coarse_tracker = _ActionTracker(agent, max_steps=max_coarse_steps)
    try:
        coarse_reason = _run_visual_controller(
            coarse_tracker,
            reference_rgb,
            scorer=coarse_scorer,
            controller=controller,
            step_distance=step_distance,
            match_threshold=coarse_switch_threshold,
        )
    except _CoarseStepCapReached:
        coarse_reason = "max_coarse_steps"

    coarse_steps = coarse_tracker.steps
    if coarse_reason in {"invalid_visual_score", "probe_recovery_blocked", "blocked"}:
        return _result_dict(
            stop_reason=coarse_reason,
            handoff_trigger=handoff_trigger,
            handoff_odom_radius=r_hat,
            odom_steps=odom_steps,
            visual_steps=coarse_steps,
            coarse_steps=coarse_steps,
            fine_steps=0,
            coarse_switch_reason=coarse_reason,
        )

    switch_obs = agent.observe()
    switch_odom_r = float(hypot(switch_obs.odometry.x, switch_obs.odometry.y))
    _mark_event(
        agent,
        "coarse_switch_event",
        {
            "reason": coarse_reason,
            "coarse_steps": coarse_steps,
            "odom_radius_m": switch_odom_r,
        },
    )
    _set_phase(agent, "fine_homing")
    fine_tracker = _ActionTracker(agent)
    fine_reason = _run_visual_controller(
        fine_tracker,
        reference_rgb,
        scorer=fine_scorer,
        controller=controller,
        step_distance=fine_step_distance,
        match_threshold=0.0,
    )
    fine_steps = fine_tracker.steps
    return _result_dict(
        stop_reason=fine_reason,
        handoff_trigger=handoff_trigger,
        handoff_odom_radius=r_hat,
        odom_steps=odom_steps,
        visual_steps=coarse_steps + fine_steps,
        coarse_steps=coarse_steps,
        fine_steps=fine_steps,
        coarse_switch_reason=coarse_reason,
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
    """Fast beeline chord return (Method 6) with lazy breadcrumb recovery (Method 7).

    Walks the direct dead-reckoned chord toward ``(0, 0)`` without detouring
    through intermediate breadcrumbs unless a pillar blocks the direct chord
    or long-range drift leaves the nest unfamiliar at handoff. On sparse or
    distant-horizon terrains (e.g. Salt Pan) where landmarks lie beyond the
    neural training horizon, uses analytical azimuthal horizon matching within
    a tight trust leash around the Compass-PI origin.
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

    odom_steps = 0
    coarse_steps = 0
    visited_waypoints: set[int] = set()
    handoff_trigger = "odometry_radius"
    handoff_r_hat: float | None = None

    def _step_chord(heading: float, step_len: float) -> tuple[Observation, bool, bool]:
        nonlocal odom_steps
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
            odom_steps += 1
            if not try_obs.collision:
                return try_obs, True, True
        return s_obs, False, True

    _set_phase(agent, "odometry_return")
    corridor_target: int | None = None
    effective_handoff_radius = min(handoff_radius, 0.25)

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
        fallback = [j for j in range(1, num_crumbs) if j not in visited_waypoints]
        if fallback:
            return min(
                fallback,
                key=lambda j: hypot(curr_x - crumb_list[j][0][0], curr_y - crumb_list[j][0][1]),
            )
        return None

    while True:
        obs = agent.observe()
        eff_x = float(obs.odometry.x)
        eff_y = float(obs.odometry.y)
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

        if familiar_threshold > 0.0 and home_score <= familiar_threshold * 0.38 and r_hat <= 0.45:
            handoff_trigger = "visual_familiarity"
            handoff_r_hat = float(r_hat)
            break

        if r_hat <= effective_handoff_radius:
            handoff_trigger = "odometry_radius"
            handoff_r_hat = float(r_hat)
            break

        if corridor_target is not None:
            wp_pos, _ = crumb_list[corridor_target]
            dist_wp = hypot(eff_x - wp_pos[0], eff_y - wp_pos[1])
            if dist_wp <= 0.25:
                visited_waypoints.add(corridor_target)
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
                corridor_target = corridor_target - 1 if corridor_target > 1 else None
                continue
            dx = wp_pos[0] - eff_x
            dy = wp_pos[1] - eff_y
            step_len = min(step_distance, dist_wp)
        else:
            dx = -eff_x
            dy = -eff_y
            step_len = min(step_distance, r_hat)

        heading = atan2(dy, dx)
        _, ok, had_collision = _step_chord(heading, step_len)
        if had_collision and num_crumbs > 1 and corridor_target is None:
            corridor_target = _select_inner_corridor_crumb(eff_x, eff_y, r_hat)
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
        coarse_switch_reason="lazy_breadcrumb_handoff" if coarse_steps > 0 else None,
        breadcrumbs_stored=num_crumbs,
    )
