"""Visual homing controllers: 4-way probing vs forward-only klinotaxis.

Controllers interact exclusively through ``AgentInterface`` (``observe()`` and
``step(Motion)``) and never inspect ``true_pose`` or simulator internals.
"""

from __future__ import annotations

from math import pi

import numpy as np

from ..level1.pixels import normalized_image_distance
from ..navigation import AgentInterface, ImageScorer, _turn_to, visual_home
from ..simulation import Motion, Observation, _angle

CONTROLLERS = ("probe4", "klinotaxis")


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
