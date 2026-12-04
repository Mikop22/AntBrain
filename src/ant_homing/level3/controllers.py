"""Level 3 multi-phase homing controllers combining path integration and visual homing.

All controllers interact strictly through ``AgentInterface`` (``observe()`` and
``step(motion)``), never consulting evaluator ground-truth poses. Optional
``phase`` and ``mark_event`` hooks allow evaluator recorders to log phase
transitions and handoff events without exposing true coordinates.
"""

from __future__ import annotations

from math import atan2, hypot, pi

import numpy as np

from ..level2 import controllers as _level2_controllers
from ..level2.controllers import klinotaxis_home, probe4_home
from ..navigation import AgentInterface, ImageScorer, _turn_to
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


from .breadcrumbs import breadcrumb_return
from .lazy_hybrid import lazy_hybrid_return

__all__ = [
    "HANDOFF_TRIGGERS",
    "VALID_CONTROLLERS",
    "breadcrumb_return",
    "coarse_to_fine_return",
    "hybrid_handoff_return",
    "lazy_hybrid_return",
    "odometry_return",
    "visual_only_return",
]
