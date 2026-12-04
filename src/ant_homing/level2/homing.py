"""Stage 2B closed-loop visual homing episodes and held-out benchmark evaluation.

Maintains strict evaluator/controller separation: controllers receive only
``PerturbedAgent`` (which wraps the recorder without ``true_pose``), while ground
truth poses are read solely by the episode recorder and benchmark evaluator.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from math import cos, hypot, pi, sin
from pathlib import Path
from typing import Any

import numpy as np

from ..level1.evaluation import paired_scene_interval
from ..simulation import Arena, Motion, NoiseConfig, Observation, Pose, SimConfig, _angle
from .catchment import (
    DEFAULT_TEST_SCENES,
    METHODS,
    MethodBackend,
    load_method_backend,
    sample_interior_nests,
)
from .conditions import CONDITIONS, PerturbedAgent, load_calibrated_thresholds
from .controllers import (
    CONTROLLERS,
    klinotaxis_home,
    probe4_home,
    simplex_home,
    tropotaxis_home,
    vector_home,
)

DEFAULT_START_RADII_M = (0.20, 0.35, 0.50, 0.75, 1.00, 1.25)
STOP_RULES = ("local_min", "threshold")
DEFAULT_THRESHOLD_SCALE = 0.25
FAILED_STOPS = frozenset(
    {
        "step_limit",
        "blocked",
        "probe_recovery_blocked",
        "invalid_visual_score",
    }
)


def off_grid_bearing(index: int, bearings_per_radius: int) -> float:
    """Return off-grid start bearing ``2*pi*(k + 0.37) / bearings_per_radius``."""
    if (
        not isinstance(bearings_per_radius, int)
        or isinstance(bearings_per_radius, bool)
        or bearings_per_radius < 1
    ):
        raise ValueError("bearings_per_radius must be a positive integer")
    if (
        not isinstance(index, int)
        or isinstance(index, bool)
        or not 0 <= index < bearings_per_radius
    ):
        raise ValueError("index must satisfy 0 <= index < bearings_per_radius")
    return 2.0 * pi * (index + 0.37) / bearings_per_radius


class _BudgetExhausted(Exception):
    pass


class _HomingRecorder:
    """Evaluator wrapper recording ground-truth poses while exposing only AgentInterface."""

    def __init__(self, arena: Arena, max_steps: int) -> None:
        self._arena = arena
        self.max_steps = max_steps
        self.phase = "homing"
        self.trajectory: list[dict[str, Any]] = []
        self.path_length = 0.0
        self.collisions = 0
        self._previous_pose = arena.true_pose
        self._record(arena.observe(), None)

    def observe(self) -> Observation:
        return self._arena.observe()

    def step(self, motion: Motion) -> Observation:
        if len(self.trajectory) - 1 >= self.max_steps:
            raise _BudgetExhausted
        observation = self._arena.step(motion)
        self._record(observation, motion)
        return observation

    def _record(self, observation: Observation, motion: Motion | None) -> None:
        pose = self._arena.true_pose
        self.path_length += hypot(pose.x - self._previous_pose.x, pose.y - self._previous_pose.y)
        self._previous_pose = pose
        self.collisions += int(observation.collision and motion is not None)
        self.trajectory.append(
            {
                "step": len(self.trajectory),
                "phase": self.phase,
                "true_pose": asdict(pose),
                "odometry": asdict(observation.odometry),
                "collision": bool(observation.collision),
                "action": asdict(motion) if motion is not None else None,
            }
        )


class _FrameCapturingAgent:
    """Thin sensor-only proxy recording perturbed RGB frames as delivered to a controller."""

    def __init__(self, agent: PerturbedAgent) -> None:
        self._agent = agent
        self.frames: list[np.ndarray] = [agent.observe().rgb]

    @property
    def phase(self) -> str:
        return self._agent.phase

    @phase.setter
    def phase(self, value: str) -> None:
        self._agent.phase = value

    def observe(self) -> Observation:
        return self._agent.observe()

    def step(self, motion: Motion) -> Observation:
        obs = self._agent.step(motion)
        self.frames.append(obs.rgb.copy())
        return obs


def _resolve_effective_threshold(
    *,
    stop_rule: str,
    threshold_scale: float,
    match_threshold: float | None,
    calibrated_threshold: float | None,
) -> float:
    if match_threshold is not None:
        if (
            isinstance(match_threshold, bool)
            or not np.isfinite(match_threshold)
            or match_threshold < 0.0
        ):
            raise ValueError("match_threshold must be a finite nonnegative number")
        return float(match_threshold)
    if stop_rule == "local_min":
        return 0.0
    if calibrated_threshold is None or calibrated_threshold <= 0.0:
        raise ValueError("stop_rule='threshold' requires a positive calibrated threshold")
    return float(threshold_scale) * float(calibrated_threshold)


def _execute_homing_episode(
    arena: Arena,
    *,
    backend: MethodBackend,
    controller: str,
    stop_rule: str,
    threshold_scale: float,
    effective_threshold: float,
    condition: str,
    compass_std_deg: float,
    per_step_perturbation: bool,
    perturbation_seed: int,
    home: Pose,
    start: Pose,
    max_steps: int,
    step_distance: float,
    success_radius: float,
    capture_frames: bool,
) -> dict[str, Any]:
    arena.reset(home)
    home_rgb = arena.observe().rgb.copy()
    arena.reset(start)

    recorder = _HomingRecorder(arena, max_steps=max_steps)
    perturbed = PerturbedAgent(
        recorder,
        condition=condition,
        compass_std_deg=compass_std_deg,
        seed=perturbation_seed,
        per_step=per_step_perturbation,
    )
    perturbed.phase = "homing"
    frame_proxy = _FrameCapturingAgent(perturbed) if capture_frames else None
    agent_iface: Any = frame_proxy if frame_proxy is not None else perturbed

    stop_reason = "not_started"
    controller_fn = {
        "probe4": probe4_home,
        "klinotaxis": klinotaxis_home,
        "tropotaxis": tropotaxis_home,
        "simplex": simplex_home,
        "vector": vector_home,
    }[controller]
    try:
        stop_reason = controller_fn(
            agent_iface,
            home_rgb,
            scorer=backend.scorer,
            step_distance=step_distance,
            match_threshold=effective_threshold,
        )
    except _BudgetExhausted:
        stop_reason = "step_limit"

    final_pose = arena.true_pose
    initial_distance = hypot(start.x - home.x, start.y - home.y)
    endpoint_error = hypot(final_pose.x - home.x, final_pose.y - home.y)
    min_distance = min(
        hypot(rec["true_pose"]["x"] - home.x, rec["true_pose"]["y"] - home.y)
        for rec in recorder.trajectory
    )
    final_rgb = perturbed.observe().rgb
    goal_within_radius = bool(endpoint_error <= success_radius)
    ever_within_radius = bool(min_distance <= success_radius)
    reverse_actions = sum(
        1
        for rec in recorder.trajectory
        if rec["action"] is not None and rec["action"]["forward"] < 0.0
    )

    summary = {
        "schema_version": 1,
        "method": backend.method,
        "controller": controller,
        "stop_rule": stop_rule,
        "condition": condition,
        "compass_std_deg": float(compass_std_deg),
        "per_step_perturbation": per_step_perturbation,
        "perturbation_seed": perturbation_seed,
        "config": asdict(arena.config),
        "noise": asdict(arena.noise),
        "home_pose": asdict(home),
        "start_pose": asdict(start),
        "initial_distance_m": float(initial_distance),
        "endpoint_error": float(endpoint_error),
        "min_distance_m": float(min_distance),
        "goal_within_radius": goal_within_radius,
        "ever_within_radius": ever_within_radius,
        "success": bool(goal_within_radius and stop_reason not in FAILED_STOPS),
        "success_radius": float(success_radius),
        "stop_reason": stop_reason,
        "steps": len(recorder.trajectory) - 1,
        "max_steps": max_steps,
        "homing_actions": len(recorder.trajectory) - 1,
        "reverse_actions": reverse_actions,
        "path_length": float(recorder.path_length),
        "collisions": recorder.collisions,
        "step_distance": float(step_distance),
        "threshold_scale": float(threshold_scale),
        "calibrated_threshold": backend.threshold,
        "match_threshold": float(effective_threshold),
        "snapshots": 1,
        "memory_bytes": int(home_rgb.nbytes),
        "checkpoint": str(backend.checkpoint_path) if backend.checkpoint_path else None,
        "checkpoint_sha256": backend.checkpoint_sha256,
        "checkpoint_file_bytes": backend.checkpoint_file_bytes,
    }
    return {
        "summary": summary,
        "trajectory": recorder.trajectory,
        "frames": frame_proxy.frames if frame_proxy is not None else [],
        "home_rgb": home_rgb,
        "final_rgb": final_rgb,
    }


def run_homing_episode(
    config: SimConfig,
    *,
    method: str = "normalized",
    controller: str = "probe4",
    stop_rule: str = "local_min",
    threshold_scale: float = DEFAULT_THRESHOLD_SCALE,
    match_threshold: float | None = None,
    condition: str = "clean",
    compass_std_deg: float = 0.0,
    per_step_perturbation: bool = True,
    perturbation_seed: int = 0,
    noise: NoiseConfig | None = None,
    home_pose: Pose | None = None,
    start_pose: Pose | None = None,
    start_radius_m: float = 0.50,
    start_bearing_rad: float = 2.0 * pi * 0.37 / 4.0,
    max_steps: int = 160,
    step_distance: float | None = None,
    success_radius: float = 0.25,
    model_seed: int = 0,
    checkpoint: str | Path | None = None,
    capture_frames: bool = False,
) -> dict[str, Any]:
    """Run one evaluator-isolated Level 2 visual homing episode."""
    if method not in METHODS:
        raise ValueError(f"Unknown visual method: {method!r}")
    if controller not in CONTROLLERS:
        raise ValueError(f"Unknown homing controller: {controller!r}")
    if stop_rule not in STOP_RULES:
        raise ValueError(f"Unknown stop rule: {stop_rule!r}")
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown appearance condition: {condition!r}")
    if (
        isinstance(threshold_scale, bool)
        or not np.isfinite(threshold_scale)
        or threshold_scale <= 0.0
    ):
        raise ValueError("threshold_scale must be a positive finite number")
    if (
        isinstance(compass_std_deg, bool)
        or not np.isfinite(compass_std_deg)
        or compass_std_deg < 0.0
    ):
        raise ValueError("compass_std_deg must be a finite nonnegative number")
    if not isinstance(per_step_perturbation, bool):
        raise ValueError("per_step_perturbation must be a boolean")  # noqa: TRY004 -- contract
    if (
        not isinstance(perturbation_seed, int)
        or isinstance(perturbation_seed, bool)
        or perturbation_seed < 0
    ):
        raise ValueError("perturbation_seed must be a nonnegative integer")
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if isinstance(success_radius, bool) or not np.isfinite(success_radius) or success_radius <= 0.0:
        raise ValueError("success_radius must be a positive finite number")
    if start_pose is None and (
        isinstance(start_radius_m, bool)
        or not np.isfinite([start_radius_m, start_bearing_rad]).all()
        or start_radius_m < 0.0
    ):
        raise ValueError("start_radius_m must be finite nonnegative and start_bearing_rad finite")

    resolved_step = (
        (0.075 if controller == "klinotaxis" else 0.15)
        if step_distance is None
        else float(step_distance)
    )
    if isinstance(step_distance, bool) or not np.isfinite(resolved_step) or resolved_step <= 0.0:
        raise ValueError("step_distance must be a positive finite number")

    backend = load_method_backend(method, model_seed=model_seed, checkpoint=checkpoint)
    effective_threshold = _resolve_effective_threshold(
        stop_rule=stop_rule,
        threshold_scale=float(threshold_scale),
        match_threshold=match_threshold,
        calibrated_threshold=backend.threshold,
    )

    home = home_pose if home_pose is not None else Pose(0.0, 0.0, 0.0)
    start = (
        start_pose
        if start_pose is not None
        else Pose(
            home.x + float(start_radius_m) * cos(float(start_bearing_rad)),
            home.y + float(start_radius_m) * sin(float(start_bearing_rad)),
            _angle(float(start_bearing_rad)),
        )
    )

    with Arena(config, noise=noise) as arena:
        return _execute_homing_episode(
            arena,
            backend=backend,
            controller=controller,
            stop_rule=stop_rule,
            threshold_scale=float(threshold_scale),
            effective_threshold=effective_threshold,
            condition=condition,
            compass_std_deg=float(compass_std_deg),
            per_step_perturbation=per_step_perturbation,
            perturbation_seed=perturbation_seed,
            home=home,
            start=start,
            max_steps=max_steps,
            step_distance=resolved_step,
            success_radius=float(success_radius),
            capture_frames=capture_frames,
        )


def _summarize_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if not episodes:
        return {
            "episodes": 0,
            "success_rate": None,
            "goal_within_radius_rate": None,
            "ever_within_radius_rate": None,
            "mean_endpoint_error_m": None,
            "median_endpoint_error_m": None,
            "p90_endpoint_error_m": None,
            "mean_min_distance_m": None,
            "mean_steps": None,
            "mean_path_length_m": None,
            "mean_collisions": None,
            "reverse_actions_total": 0,
            "stop_reasons": {},
        }
    errors = np.asarray([ep["endpoint_error"] for ep in episodes], dtype=np.float64)
    min_dists = np.asarray([ep["min_distance_m"] for ep in episodes], dtype=np.float64)
    steps = np.asarray([ep["steps"] for ep in episodes], dtype=np.float64)
    paths = np.asarray([ep["path_length"] for ep in episodes], dtype=np.float64)
    collisions = np.asarray([ep["collisions"] for ep in episodes], dtype=np.float64)
    counts = Counter(ep["stop_reason"] for ep in episodes)
    return {
        "episodes": len(episodes),
        "success_rate": float(np.mean([ep["success"] for ep in episodes])),
        "goal_within_radius_rate": float(np.mean([ep["goal_within_radius"] for ep in episodes])),
        "ever_within_radius_rate": float(np.mean([ep["ever_within_radius"] for ep in episodes])),
        "mean_endpoint_error_m": float(np.mean(errors)),
        "median_endpoint_error_m": float(np.median(errors)),
        "p90_endpoint_error_m": float(np.quantile(errors, 0.9)),
        "mean_min_distance_m": float(np.mean(min_dists)),
        "mean_steps": float(np.mean(steps)),
        "mean_path_length_m": float(np.mean(paths)),
        "mean_collisions": float(np.mean(collisions)),
        "reverse_actions_total": int(sum(ep["reverse_actions"] for ep in episodes)),
        "stop_reasons": dict(sorted(counts.items())),
    }


def _controller_step_distance(controller: str, probe4: float, klinotaxis: float) -> float:
    """Step length used by a controller; only klinotaxis takes the shorter weave step."""
    return float(klinotaxis if controller == "klinotaxis" else probe4)


def evaluate_homing_benchmark(
    *,
    scene_seeds: Sequence[int] = DEFAULT_TEST_SCENES,
    nests_per_scene: int = 2,
    start_radii_m: Sequence[float] = DEFAULT_START_RADII_M,
    bearings_per_radius: int = 4,
    methods: Sequence[str] = ("normalized", "infonce"),
    controllers: Sequence[str] = CONTROLLERS,
    stop_rules: Sequence[str] = STOP_RULES,
    threshold_scale: float = DEFAULT_THRESHOLD_SCALE,
    conditions: Sequence[str] = ("clean",),
    compass_std_deg: float = 0.0,
    per_step_perturbation: bool = True,
    cluttered_interior: bool = False,
    arena_size: float = 8.0,
    camera_size: int = 32,
    landmark_count: int = 24,
    max_steps: int = 160,
    probe4_step_distance: float = 0.15,
    klinotaxis_step_distance: float = 0.075,
    success_radius: float = 0.25,
    seed: int = 2026,
    model_seed: int = 0,
    checkpoints: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Run Stage 2B closed-loop homing benchmark across scenes, radii, and controllers."""
    if not scene_seeds:
        raise ValueError("scene_seeds must be nonempty")
    scenes = tuple(int(s) for s in scene_seeds)
    if (
        any(isinstance(s, bool) for s in scene_seeds)
        or min(scenes) < 0
        or len(set(scenes)) != len(scenes)
    ):
        raise ValueError("scene_seeds must be unique nonnegative integers")
    if (
        not isinstance(nests_per_scene, int)
        or isinstance(nests_per_scene, bool)
        or nests_per_scene < 1
    ):
        raise ValueError("nests_per_scene must be a positive integer")
    if not start_radii_m:
        raise ValueError("start_radii_m must be nonempty")
    raw_radii = [float(r) for r in start_radii_m]
    if not np.isfinite(raw_radii).all() or min(raw_radii) <= 0.0:
        raise ValueError("start_radii_m must contain positive finite radii")
    radii = tuple(sorted(raw_radii))
    if len(set(radii)) != len(radii):
        raise ValueError("start_radii_m must not contain duplicate radii")
    if (
        not isinstance(bearings_per_radius, int)
        or isinstance(bearings_per_radius, bool)
        or bearings_per_radius < 1
    ):
        raise ValueError("bearings_per_radius must be a positive integer")
    if not methods or len(set(methods)) != len(methods) or any(m not in METHODS for m in methods):
        raise ValueError(f"methods must be nonempty unique values from {METHODS}")
    if (
        not controllers
        or len(set(controllers)) != len(controllers)
        or any(c not in CONTROLLERS for c in controllers)
    ):
        raise ValueError(f"controllers must be nonempty unique values from {CONTROLLERS}")
    if (
        not stop_rules
        or len(set(stop_rules)) != len(stop_rules)
        or any(r not in STOP_RULES for r in stop_rules)
    ):
        raise ValueError(f"stop_rules must be nonempty unique values from {STOP_RULES}")
    if (
        not conditions
        or len(set(conditions)) != len(conditions)
        or any(c not in CONDITIONS for c in conditions)
    ):
        raise ValueError(f"conditions must be nonempty unique values from {CONDITIONS}")
    if (
        isinstance(threshold_scale, bool)
        or not np.isfinite(threshold_scale)
        or threshold_scale <= 0.0
    ):
        raise ValueError("threshold_scale must be a positive finite number")
    if (
        isinstance(compass_std_deg, bool)
        or not np.isfinite(compass_std_deg)
        or compass_std_deg < 0.0
    ):
        raise ValueError("compass_std_deg must be a finite nonnegative number")
    if not isinstance(per_step_perturbation, bool):
        raise ValueError("per_step_perturbation must be a boolean")  # noqa: TRY004 -- contract
    if not isinstance(cluttered_interior, bool):
        raise ValueError("cluttered_interior must be a boolean")  # noqa: TRY004 -- contract
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if (
        isinstance(probe4_step_distance, bool)
        or isinstance(klinotaxis_step_distance, bool)
        or isinstance(success_radius, bool)
        or not np.isfinite([probe4_step_distance, klinotaxis_step_distance, success_radius]).all()
        or min(probe4_step_distance, klinotaxis_step_distance, success_radius) <= 0.0
    ):
        raise ValueError("Step distances and success_radius must be positive finite numbers")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(model_seed, int) or isinstance(model_seed, bool) or model_seed < 0:
        raise ValueError("model_seed must be a nonnegative integer")

    method_list = tuple(methods)
    controller_list = tuple(controllers)
    stop_rule_list = tuple(stop_rules)
    condition_list = tuple(conditions)

    thresholds = load_calibrated_thresholds()
    backends = {
        m: load_method_backend(
            m,
            model_seed=model_seed,
            checkpoint=(checkpoints or {}).get(m),
            thresholds=thresholds,
        )
        for m in method_list
    }
    effective_thresholds: dict[tuple[str, str], float] = {}
    for m in method_list:
        for sr in stop_rule_list:
            effective_thresholds[(m, sr)] = _resolve_effective_threshold(
                stop_rule=sr,
                threshold_scale=float(threshold_scale),
                match_threshold=None,
                calibrated_threshold=backends[m].threshold,
            )

    cell_keys = [
        (m, ctrl, sr, cond)
        for m in method_list
        for ctrl in controller_list
        for sr in stop_rule_list
        for cond in condition_list
    ]
    episodes_by_cell: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {
        key: [] for key in cell_keys
    }
    skipped_starts = 0

    for scene_seed in scenes:
        sim_config = SimConfig(
            seed=scene_seed,
            arena_size=float(arena_size),
            camera_size=camera_size,
            landmark_count=landmark_count,
            cluttered_interior=cluttered_interior,
        )
        nest_rng = np.random.default_rng(np.random.SeedSequence([seed, scene_seed, 10]))
        with Arena(sim_config) as arena:
            nests = sample_interior_nests(
                arena,
                nests_per_scene,
                nest_rng,
                max_radius=max(radii),
                extra_margin=max(float(probe4_step_distance), float(klinotaxis_step_distance))
                + 0.05,
            )
            for nest_idx, home in enumerate(nests):
                for r_idx, r in enumerate(radii):
                    for b_idx in range(bearings_per_radius):
                        phi = off_grid_bearing(b_idx, bearings_per_radius)
                        sx = home.x + r * cos(phi)
                        sy = home.y + r * sin(phi)
                        if not arena._is_free(sx, sy):
                            skipped_starts += 1
                            continue
                        start = Pose(sx, sy, _angle(phi))
                        p_seed = int(
                            np.random.SeedSequence(
                                [seed, scene_seed, nest_idx, r_idx, b_idx]
                            ).generate_state(1)[0]
                        )
                        for m, ctrl, sr, cond in cell_keys:
                            step_dist = _controller_step_distance(
                                ctrl, probe4_step_distance, klinotaxis_step_distance
                            )
                            ep = _execute_homing_episode(
                                arena,
                                backend=backends[m],
                                controller=ctrl,
                                stop_rule=sr,
                                threshold_scale=float(threshold_scale),
                                effective_threshold=effective_thresholds[(m, sr)],
                                condition=cond,
                                compass_std_deg=float(compass_std_deg),
                                per_step_perturbation=per_step_perturbation,
                                perturbation_seed=p_seed,
                                home=home,
                                start=start,
                                max_steps=max_steps,
                                step_distance=step_dist,
                                success_radius=float(success_radius),
                                capture_frames=False,
                            )
                            ep_summary = dict(ep["summary"])
                            ep_summary["scene"] = scene_seed
                            ep_summary["nest_index"] = nest_idx
                            ep_summary["start_radius_m"] = float(r)
                            ep_summary["start_bearing_rad"] = phi
                            episodes_by_cell[(m, ctrl, sr, cond)].append(ep_summary)

    cells_report: list[dict[str, Any]] = []
    scene_series: dict[tuple[str, str, str, str], dict[str, dict[int, float]]] = {}

    for key in cell_keys:
        m, ctrl, sr, cond = key
        eps = episodes_by_cell[key]
        overall = _summarize_episodes(eps)
        by_radius = [
            {
                "radius_m": float(r),
                **_summarize_episodes([ep for ep in eps if ep["start_radius_m"] == r]),
            }
            for r in radii
        ]
        per_scene: dict[str, Any] = {}
        scene_series[key] = {
            "success_rate": {},
            "mean_endpoint_error_m": {},
            "mean_path_length_m": {},
        }
        for scene_seed in scenes:
            s_eps = [ep for ep in eps if ep["scene"] == scene_seed]
            s_summary = _summarize_episodes(s_eps)
            per_scene[str(scene_seed)] = s_summary
            if s_summary["episodes"] > 0:
                scene_series[key]["success_rate"][scene_seed] = float(s_summary["success_rate"])
                scene_series[key]["mean_endpoint_error_m"][scene_seed] = float(
                    s_summary["mean_endpoint_error_m"]
                )
                scene_series[key]["mean_path_length_m"][scene_seed] = float(
                    s_summary["mean_path_length_m"]
                )

        step_dist = _controller_step_distance(ctrl, probe4_step_distance, klinotaxis_step_distance)
        cells_report.append(
            {
                "method": m,
                "controller": ctrl,
                "stop_rule": sr,
                "condition": cond,
                "step_distance": step_dist,
                "threshold_scale": float(threshold_scale),
                "calibrated_threshold": backends[m].threshold,
                "effective_threshold": effective_thresholds[(m, sr)],
                "checkpoint": str(backends[m].checkpoint_path)
                if backends[m].checkpoint_path
                else None,
                "checkpoint_sha256": backends[m].checkpoint_sha256,
                "overall": overall,
                "by_radius": by_radius,
                "scenes": per_scene,
            }
        )

    method_comparisons: dict[str, Any] = {}
    for ctrl in controller_list:
        for sr in stop_rule_list:
            for cond in condition_list:
                for idx_l in range(1, len(method_list)):
                    for idx_r in range(idx_l):
                        ml, mr = method_list[idx_l], method_list[idx_r]
                        kl = (ml, ctrl, sr, cond)
                        kr = (mr, ctrl, sr, cond)
                        comp_name = f"{ml}_vs_{mr}__{ctrl}__{sr}__{cond}"
                        entry: dict[str, Any] = {}
                        for metric in ("success_rate", "mean_endpoint_error_m"):
                            if set(scene_series[kl][metric]) & set(scene_series[kr][metric]):
                                entry[metric] = paired_scene_interval(
                                    scene_series[kl][metric],
                                    scene_series[kr][metric],
                                    seed=seed,
                                )
                        method_comparisons[comp_name] = entry

    controller_comparisons: dict[str, Any] = {}
    if "klinotaxis" in controller_list and "probe4" in controller_list:
        for m in method_list:
            for sr in stop_rule_list:
                for cond in condition_list:
                    kk = (m, "klinotaxis", sr, cond)
                    kp = (m, "probe4", sr, cond)
                    comp_name = f"klinotaxis_vs_probe4__{m}__{sr}__{cond}"
                    entry = {}
                    for metric in ("success_rate", "mean_endpoint_error_m", "mean_path_length_m"):
                        if set(scene_series[kk][metric]) & set(scene_series[kp][metric]):
                            entry[metric] = paired_scene_interval(
                                scene_series[kk][metric],
                                scene_series[kp][metric],
                                seed=seed,
                            )
                    controller_comparisons[comp_name] = entry

    stop_rule_comparisons: dict[str, Any] = {}
    if "threshold" in stop_rule_list and "local_min" in stop_rule_list:
        for m in method_list:
            for ctrl in controller_list:
                for cond in condition_list:
                    kt = (m, ctrl, "threshold", cond)
                    klm = (m, ctrl, "local_min", cond)
                    comp_name = f"threshold_vs_local_min__{m}__{ctrl}__{cond}"
                    entry = {}
                    for metric in ("success_rate", "mean_endpoint_error_m"):
                        if set(scene_series[kt][metric]) & set(scene_series[klm][metric]):
                            entry[metric] = paired_scene_interval(
                                scene_series[kt][metric],
                                scene_series[klm][metric],
                                seed=seed,
                            )
                    stop_rule_comparisons[comp_name] = entry

    return {
        "schema_version": 1,
        "config": {
            "scene_seeds": list(scenes),
            "nests_per_scene": nests_per_scene,
            "start_radii_m": list(radii),
            "bearings_per_radius": bearings_per_radius,
            "methods": list(method_list),
            "controllers": list(controller_list),
            "stop_rules": list(stop_rule_list),
            "threshold_scale": float(threshold_scale),
            "conditions": list(condition_list),
            "compass_std_deg": float(compass_std_deg),
            "per_step_perturbation": per_step_perturbation,
            "cluttered_interior": cluttered_interior,
            "arena_size": float(arena_size),
            "camera_size": camera_size,
            "landmark_count": landmark_count,
            "max_steps": max_steps,
            "probe4_step_distance": float(probe4_step_distance),
            "klinotaxis_step_distance": float(klinotaxis_step_distance),
            "success_radius": float(success_radius),
            "seed": seed,
            "model_seed": model_seed,
        },
        "skipped_blocked_starts": skipped_starts,
        "cells": cells_report,
        "comparisons": {
            "methods": method_comparisons,
            "controllers": controller_comparisons,
            "stop_rules": stop_rule_comparisons,
        },
    }
