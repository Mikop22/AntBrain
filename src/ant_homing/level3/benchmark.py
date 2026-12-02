"""Level 3 full-loop foraging and homing benchmark with drifting odometry."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import asdict, replace
from functools import lru_cache
from math import acos, cos, hypot, pi, sin
from pathlib import Path

import numpy as np

from ..level1 import infonce
from ..level1.evaluation import paired_scene_interval
from ..level1.pixels import normalized_image_distance
from ..level2.conditions import CONDITIONS, PerturbedAgent, load_calibrated_thresholds
from ..navigation import AgentInterface, ImageScorer, _BudgetExhausted
from ..simulation import Arena, Motion, NoiseConfig, Observation, Pose, SimConfig, _angle
from .controllers import (
    VALID_CONTROLLERS,
    breadcrumb_return,
    coarse_to_fine_return,
    hybrid_handoff_return,
    lazy_hybrid_return,
    odometry_return,
    visual_only_return,
)

DEFAULT_SCENES: tuple[int, ...] = tuple(range(600, 612))

NOISE_PRESETS: dict[str, NoiseConfig] = {
    "none": NoiseConfig(
        distance_std=0.0,
        heading_std=0.0,
        distance_bias=0.0,
        heading_bias=0.0,
    ),
    "mild": NoiseConfig(
        distance_std=0.04,
        heading_std=0.03,
        distance_bias=0.06,
        heading_bias=0.015,
    ),
    "moderate": NoiseConfig(
        distance_std=0.07,
        heading_std=0.05,
        distance_bias=0.10,
        heading_bias=0.025,
    ),
    "heavy": NoiseConfig(
        distance_std=0.10,
        heading_std=0.07,
        distance_bias=0.14,
        heading_bias=0.035,
    ),
}

STRATEGIES: tuple[str, ...] = (
    "odometry_only",
    "visual_only_infonce",
    "odom_norm",
    "odom_norm_early",
    "odom_infonce",
    "odom_coarse_fine",
    "odom_graded_infonce",
)

ALL_STRATEGIES: tuple[str, ...] = (
    *STRATEGIES,
    "odom_breadcrumbs_graded",
    "odom_learning_walk",
    "odom_lazy_hybrid",
)

NEURAL_STRATEGIES: frozenset[str] = frozenset(
    {
        "visual_only_infonce",
        "odom_infonce",
        "odom_coarse_fine",
        "odom_graded_infonce",
        "odom_breadcrumbs_graded",
        "odom_learning_walk",
        "odom_lazy_hybrid",
    }
)


def _turn_to(heading: float, target: float) -> float:
    return float((target - heading + pi) % (2.0 * pi) - pi)


@lru_cache(maxsize=4)
def _calibrated_normalized_mse_threshold(manifest_path: Path | None = None) -> float:
    """Return Level 1's validation-calibrated normalized-pixel MSE threshold."""
    calibrated = load_calibrated_thresholds(manifest_path)
    return float(calibrated["normalized"])


@lru_cache(maxsize=16)
def _cached_neural_bundle(
    module_kind: str,
    resolved_path: str,
    mtime_ns: int,
    file_bytes: int,
) -> tuple[ImageScorer, float, str]:
    del mtime_ns, file_bytes  # Part of cache key to invalidate if file changes.
    path = Path(resolved_path)
    with path.open("rb") as handle:
        sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    if module_kind == "infonce":
        _, info = infonce.load_checkpoint(path)
        scorer = infonce.load_image_scorer(path)
        threshold_val = info.get("threshold")
        if threshold_val is None:
            calibrated = load_calibrated_thresholds()
            seed_val = int(info.get("seed", 0))
            infonce_cal = calibrated["infonce"]
            threshold_val = infonce_cal["seeds"].get(seed_val, infonce_cal["mean"])
        return scorer, float(threshold_val), sha256
    if module_kind == "graded_infonce":
        from ..level2 import graded_infonce

        _, info = graded_infonce.load_checkpoint(path)
        scorer = graded_infonce.load_image_scorer(path)
        threshold_val = info.get("threshold")
        if threshold_val is None:
            calibrated = load_calibrated_thresholds()
            graded_cal = calibrated.get("graded_infonce")
            if graded_cal is not None:
                seed_val = int(info.get("seed", 0))
                threshold_val = graded_cal["seeds"].get(seed_val, graded_cal["mean"])
        threshold = float(threshold_val if threshold_val is not None else 0.58)
        return scorer, threshold, sha256
    raise ValueError(f"Unknown neural module kind: {module_kind}")


def _load_neural_scorer(
    module_kind: str,
    checkpoint: str | Path | None,
    model_seed: int,
) -> tuple[ImageScorer, float, Path, str, int]:
    if checkpoint is not None:
        path = Path(checkpoint)
    elif module_kind == "infonce":
        path = infonce.default_checkpoint(model_seed)
    elif module_kind == "graded_infonce":
        from ..level2 import graded_infonce

        path = graded_infonce.default_checkpoint(model_seed)
    else:
        raise ValueError(f"Unknown neural module kind: {module_kind}")
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    stat = path.stat()
    scorer, threshold, sha256 = _cached_neural_bundle(
        module_kind,
        str(path.resolve()),
        stat.st_mtime_ns,
        stat.st_size,
    )
    return scorer, threshold, path, sha256, int(stat.st_size)


def resolve_noise(
    noise: NoiseConfig | str | None = None,
    *,
    noise_seed: int | None = None,
) -> tuple[str, NoiseConfig]:
    """Resolve a preset name, ``NoiseConfig``, or ``None`` into ``(preset_name, config)``."""
    if noise is None:
        seed = 0 if noise_seed is None else noise_seed
        return "none", replace(NOISE_PRESETS["none"], seed=seed)
    if isinstance(noise, str):
        if noise not in NOISE_PRESETS:
            raise ValueError(
                f"Unknown noise preset {noise!r}; expected one of {tuple(NOISE_PRESETS)}"
            )
        seed = 0 if noise_seed is None else noise_seed
        return noise, replace(NOISE_PRESETS[noise], seed=seed)
    if isinstance(noise, NoiseConfig):
        resolved = replace(noise, seed=noise_seed) if noise_seed is not None else noise
        for preset_name, preset in NOISE_PRESETS.items():
            if (
                abs(resolved.distance_std - preset.distance_std) < 1e-12
                and abs(resolved.heading_std - preset.heading_std) < 1e-12
                and abs(resolved.distance_bias - preset.distance_bias) < 1e-12
                and abs(resolved.heading_bias - preset.heading_bias) < 1e-12
            ):
                return preset_name, resolved
        return "custom", resolved
    raise TypeError("noise must be a preset name, NoiseConfig, or None")


def _make_perturbed_agent(
    arena: Arena,
    *,
    condition: str,
    compass_std_deg: float,
    perturb_seed: int,
    per_step: bool,
) -> AgentInterface:
    return PerturbedAgent(
        arena,
        condition=condition,
        compass_std_deg=compass_std_deg,
        seed=perturb_seed,
        per_step=per_step,
    )


def generate_foraging_route(
    arena: Arena,
    rng: np.random.Generator,
    *,
    home: Pose | None = None,
    num_waypoints: int = 4,
    total_steps: int = 12,
    step_distance: float = 0.20,
    target_displacement_m: float = 1.60,
    displacement_bounds: tuple[float, float] = (1.35, 1.85),
) -> list[Motion]:
    """Sample a collision-free meandering outbound route without mutating ``arena``."""
    if isinstance(num_waypoints, bool) or not isinstance(num_waypoints, int):
        raise TypeError("num_waypoints must be an integer")
    if isinstance(total_steps, bool) or not isinstance(total_steps, int):
        raise TypeError("total_steps must be an integer")
    if num_waypoints < 1 or total_steps < num_waypoints:
        raise ValueError("Require num_waypoints >= 1 and total_steps >= num_waypoints")
    if isinstance(step_distance, bool) or not np.isfinite(step_distance) or step_distance <= 0.0:
        raise ValueError("step_distance must be finite and positive")
    if len(displacement_bounds) != 2:
        raise ValueError("displacement_bounds must be a (min_m, max_m) pair")
    low, high = float(displacement_bounds[0]), float(displacement_bounds[1])
    if (
        not np.isfinite([low, high, target_displacement_m]).all()
        or low < 0.0
        or low > high
        or target_displacement_m < 0.0
    ):
        raise ValueError("Invalid displacement target or bounds")

    start = home if home is not None else arena.true_pose
    base_leg, extra = divmod(total_steps, num_waypoints)
    leg_lengths = [base_leg + (1 if idx < extra else 0) for idx in range(num_waypoints)]

    max_reach = total_steps * step_distance
    ratio = float(np.clip(target_displacement_m / max_reach, 0.05, 0.999))
    meander_angle = acos(ratio)

    candidates: list[tuple[float, list[Motion]]] = []
    for attempt in range(4000):
        base_bearing = float(rng.uniform(-pi, pi))
        initial_sign = 1.0 if rng.uniform() < 0.5 else -1.0
        pose = Pose(start.x, start.y, start.yaw)
        motions: list[Motion] = []
        collided = False

        for leg_idx, leg_steps in enumerate(leg_lengths):
            if attempt < 400:
                sign = initial_sign if leg_idx % 2 == 0 else -initial_sign
                offset = sign * float(rng.normal(meander_angle, 0.22))
                leg_bearing = _angle(base_bearing + offset)
            else:
                leg_bearing = _angle(base_bearing + float(rng.uniform(-2.3, 2.3)))

            for step_in_leg in range(leg_steps):
                jitter = 0.0 if step_in_leg == 0 else float(rng.normal(0.0, 0.06))
                desired_yaw = _angle(leg_bearing + jitter)
                turn = _turn_to(pose.yaw, desired_yaw)
                next_yaw = _angle(pose.yaw + turn)
                next_pose = Pose(
                    pose.x + step_distance * cos(next_yaw),
                    pose.y + step_distance * sin(next_yaw),
                    next_yaw,
                )
                if arena._segment_collides(pose, next_pose):
                    collided = True
                    break
                motions.append(Motion(forward=float(step_distance), turn=turn))
                pose = next_pose
            if collided:
                break

        if collided:
            continue
        displacement = hypot(pose.x - start.x, pose.y - start.y)
        if low <= displacement <= high:
            candidates.append((abs(displacement - target_displacement_m), motions))
            if len(candidates) >= 8:
                break

    if not candidates:
        raise RuntimeError(
            "Could not generate a collision-free foraging route within displacement_bounds"
        )
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


class _Level3EpisodeRecorder:
    """Evaluator-isolated episode recorder exposing only ``AgentInterface`` + phase hooks."""

    def __init__(
        self,
        arena: Arena,
        sensor: AgentInterface,
        *,
        max_steps: int,
        capture_frames: bool,
        compass_pi: bool = False,
    ) -> None:
        self._arena = arena
        self._sensor = sensor
        self.max_steps = max_steps
        self.capture_frames = capture_frames
        self.compass_pi = compass_pi
        self.phase = "outbound"
        self.trajectory: list[dict] = []
        self.frames: list[np.ndarray] = []
        self.path_length = 0.0
        self.collisions = 0
        self._previous_pose = arena.true_pose
        self._odom_zero_x = 0.0
        self._odom_zero_y = 0.0
        self._odom_zero_yaw = 0.0
        initial_obs = self._sensor.observe()
        self._cpi_x = 0.0
        self._cpi_y = 0.0
        self._cpi_scale_sum = 0.0
        self._cpi_scale_count = 0
        self._prev_raw_ox = float(initial_obs.odometry.x)
        self._prev_raw_oy = float(initial_obs.odometry.y)
        self.last_observation = self._shift_obs(initial_obs)
        self.last_rgb = initial_obs.rgb.copy()
        self._record(self.last_observation, None)

    @property
    def true_pose(self) -> Pose:
        raise AssertionError("Controller attempted forbidden evaluator true_pose access")

    def zero_odometry_at_nest(self) -> None:
        """Reset dead-reckoned origin and align odometry yaw to compass when departing the nest."""
        cur = self._sensor.observe()
        self._odom_zero_x = float(cur.odometry.x)
        self._odom_zero_y = float(cur.odometry.y)
        self._odom_zero_yaw = float(_angle(cur.odometry.yaw - cur.compass_heading))
        self._cpi_x = 0.0
        self._cpi_y = 0.0
        self._cpi_scale_sum = 0.0
        self._cpi_scale_count = 0
        self.last_observation = self._shift_obs(cur)

    def _shift_obs(self, obs: Observation) -> Observation:
        if self.compass_pi:
            return Observation(
                rgb=obs.rgb,
                odometry=Pose(self._cpi_x, self._cpi_y, obs.compass_heading),
                compass_heading=obs.compass_heading,
                collision=obs.collision,
            )
        if self._odom_zero_x == 0.0 and self._odom_zero_y == 0.0 and self._odom_zero_yaw == 0.0:
            return obs
        dx = obs.odometry.x - self._odom_zero_x
        dy = obs.odometry.y - self._odom_zero_y
        c = cos(-self._odom_zero_yaw)
        s = sin(-self._odom_zero_yaw)
        return Observation(
            rgb=obs.rgb,
            odometry=Pose(
                c * dx - s * dy,
                s * dx + c * dy,
                _angle(obs.odometry.yaw - self._odom_zero_yaw),
            ),
            compass_heading=obs.compass_heading,
            collision=obs.collision,
        )

    def mark_event(self, key: str, value: object) -> None:
        if self.trajectory:
            self.trajectory[-1][key] = value

    def observe(self) -> Observation:
        obs = self._shift_obs(self._sensor.observe())
        self.last_observation = obs
        return obs

    def step(self, motion: Motion) -> Observation:
        if len(self.trajectory) - 1 >= self.max_steps:
            raise _BudgetExhausted
        raw = self._sensor.step(motion)
        if self.compass_pi:
            odx = float(raw.odometry.x) - self._prev_raw_ox
            ody = float(raw.odometry.y) - self._prev_raw_oy
            self._prev_raw_ox = float(raw.odometry.x)
            self._prev_raw_oy = float(raw.odometry.y)
            ds = (
                0.0
                if raw.collision
                else (odx * cos(raw.odometry.yaw) + ody * sin(raw.odometry.yaw))
            )
            self._cpi_x += ds * cos(raw.compass_heading)
            self._cpi_y += ds * sin(raw.compass_heading)
        obs = self._shift_obs(raw)
        self.last_observation = obs
        self.last_rgb = obs.rgb.copy()
        self._record(obs, motion)
        return obs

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
        if self.capture_frames:
            self.frames.append(observation.rgb.copy())


def run_level3_episode(
    config: SimConfig,
    strategy: str = "odom_coarse_fine",
    *,
    noise: NoiseConfig | str | None = None,
    noise_seed: int | None = None,
    route_seed: int = 0,
    outbound: Sequence[Motion] | None = None,
    condition: str = "clean",
    compass_std_deg: float = 0.0,
    perturb_seed: int | None = None,
    per_step: bool = True,
    controller: str = "probe4",
    max_steps: int = 220,
    step_distance: float = 0.15,
    fine_step_distance: float = 0.10,
    handoff_radius: float = 0.35,
    early_handoff_max_odom_radius: float = 1.20,
    early_norm_scale: float = 0.35,
    early_infonce_scale: float = 0.45,
    early_graded_infonce_scale: float = 0.90,
    coarse_switch_scale: float = 0.25,
    max_coarse_steps: int = 36,
    match_threshold: float = 0.0,
    success_radius: float = 0.25,
    model_seed: int = 0,
    checkpoint: str | Path | None = None,
    graded_checkpoint: str | Path | None = None,
    capture_frames: bool = False,
) -> dict:
    """Execute one full outbound foraging + return homing episode for a Level 3 strategy."""
    if strategy not in ALL_STRATEGIES:
        raise ValueError(f"Unknown Level 3 strategy {strategy!r}; expected one of {ALL_STRATEGIES}")
    if controller not in VALID_CONTROLLERS:
        raise ValueError(
            f"Unknown visual controller {controller!r}; expected one of {VALID_CONTROLLERS}"
        )
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}; expected one of {CONDITIONS}")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if (
        not np.isfinite(
            [
                step_distance,
                fine_step_distance,
                handoff_radius,
                early_handoff_max_odom_radius,
                success_radius,
                match_threshold,
                compass_std_deg,
            ]
        ).all()
        or step_distance <= 0.0
        or fine_step_distance <= 0.0
        or handoff_radius < 0.0
        or early_handoff_max_odom_radius < 0.0
        or success_radius <= 0.0
        or match_threshold < 0.0
        or compass_std_deg < 0.0
    ):
        raise ValueError("Invalid distance, radius, threshold, or compass noise parameter")

    noise_preset, resolved_noise = resolve_noise(noise, noise_seed=noise_seed)
    actual_perturb_seed = (
        int(perturb_seed)
        if perturb_seed is not None
        else int(np.random.SeedSequence([config.seed, route_seed, 3002]).generate_state(1)[0])
    )

    checkpoint_path: Path | None = None
    checkpoint_sha256: str | None = None
    checkpoint_file_bytes = 0
    early_threshold = 0.0
    coarse_switch_threshold = 0.0
    descriptor_bytes = 0
    scorer: ImageScorer = normalized_image_distance

    if strategy == "odometry_only":
        descriptor_bytes = 0
    elif strategy == "odom_norm":
        descriptor_bytes = 49152
    elif strategy == "odom_norm_early":
        descriptor_bytes = 49152
        early_threshold = float(early_norm_scale * _calibrated_normalized_mse_threshold())
    elif strategy in {"visual_only_infonce", "odom_infonce", "odom_coarse_fine"}:
        scorer, tau, checkpoint_path, checkpoint_sha256, checkpoint_file_bytes = (
            _load_neural_scorer("infonce", checkpoint, model_seed)
        )
        if strategy == "visual_only_infonce":
            descriptor_bytes = 256
        elif strategy == "odom_infonce":
            descriptor_bytes = 256
            early_threshold = float(early_infonce_scale * tau)
        else:
            descriptor_bytes = 256 + 49152
            early_threshold = float(early_infonce_scale * tau)
            coarse_switch_threshold = float(coarse_switch_scale * tau)
    elif strategy in {
        "odom_graded_infonce",
        "odom_breadcrumbs_graded",
        "odom_learning_walk",
        "odom_lazy_hybrid",
    }:
        chosen_ckpt = graded_checkpoint if graded_checkpoint is not None else checkpoint
        scorer, tau, checkpoint_path, checkpoint_sha256, checkpoint_file_bytes = (
            _load_neural_scorer("graded_infonce", chosen_ckpt, model_seed)
        )
        descriptor_bytes = 256
        early_threshold = float(early_graded_infonce_scale * tau)

    with Arena(config, noise=resolved_noise) as arena:
        arena.reset(Pose(0.0, 0.0, 0.0))
        home = arena.true_pose
        home_rgb = arena.observe().rgb.copy()

        if outbound is not None:
            route = list(outbound)
        else:
            route_rng = np.random.default_rng(
                np.random.SeedSequence([config.seed, route_seed, 3001])
            )
            route = generate_foraging_route(arena, route_rng, home=home)

        sensor = _make_perturbed_agent(
            arena,
            condition=condition,
            compass_std_deg=compass_std_deg,
            perturb_seed=actual_perturb_seed,
            per_step=per_step,
        )
        recorder = _Level3EpisodeRecorder(
            arena,
            sensor,
            max_steps=max_steps,
            capture_frames=capture_frames,
            compass_pi=(strategy == "odom_lazy_hybrid"),
        )

        stop_reason = "not_started"
        outbound_completed = False
        homing_started = False
        outbound_path_length = 0.0
        outbound_displacement_m = 0.0
        outbound_odom_drift_m = 0.0
        controller_info: dict | None = None
        learning_walk_predictor = None
        breadcrumbs: list[tuple[tuple[float, float], np.ndarray]] = [
            ((0.0, 0.0), home_rgb),
        ]
        last_crumb_odom: tuple[float, float] = (0.0, 0.0)

        try:
            if strategy == "odom_learning_walk":
                from ..level2.azimuth_vector import execute_learning_walk

                learning_walk_predictor, walk_info = execute_learning_walk(
                    recorder,
                    home_rgb,
                    loop_radius=0.18,
                    seed=model_seed,
                    use_pretrained=True,
                )
                recorder.zero_odometry_at_nest()
                recorder.phase = "outbound"
                if route:
                    first_turn = float(
                        (route[0].turn - float(walk_info.get("net_turn_rad", 0.0)) + pi)
                        % (2.0 * pi)
                        - pi
                    )
                    route = [
                        Motion(route[0].forward, first_turn),
                        *route[1:],
                    ]

            pre_outbound_path = recorder.path_length
            max_crumbs = (
                max(4, len(route))
                if strategy == "odom_lazy_hybrid"
                else max(4, (len(route) + 2) // 3)
            )
            for motion in route:
                obs = recorder.step(motion)
                if obs.collision:
                    stop_reason = "outbound_blocked"
                    break
                if (
                    strategy in {"odom_breadcrumbs_graded", "odom_lazy_hybrid"}
                    and len(breadcrumbs) < max_crumbs
                ):
                    odom_xy = (float(obs.odometry.x), float(obs.odometry.y))
                    if (
                        hypot(odom_xy[0] - last_crumb_odom[0], odom_xy[1] - last_crumb_odom[1])
                        >= 0.45
                    ):
                        breadcrumbs.append((odom_xy, arena.observe().rgb.copy()))
                        last_crumb_odom = odom_xy
            else:
                outbound_completed = True
                homing_started = True
                outbound_path_length = recorder.path_length - pre_outbound_path
                turnaround_pose = arena.true_pose
                outbound_displacement_m = hypot(
                    turnaround_pose.x - home.x,
                    turnaround_pose.y - home.y,
                )
                odom_est = recorder.last_observation.odometry
                outbound_odom_drift_m = hypot(
                    (turnaround_pose.x - home.x) - odom_est.x,
                    (turnaround_pose.y - home.y) - odom_est.y,
                )

                if strategy == "odometry_only":
                    controller_info = odometry_return(
                        recorder,
                        step_distance=step_distance,
                        arrival_tolerance=0.05,
                    )
                elif strategy == "visual_only_infonce":
                    controller_info = visual_only_return(
                        recorder,
                        home_rgb,
                        scorer=scorer,
                        controller=controller,
                        step_distance=step_distance,
                        match_threshold=match_threshold,
                    )
                elif strategy in {
                    "odom_norm",
                    "odom_norm_early",
                    "odom_infonce",
                    "odom_graded_infonce",
                    "odom_learning_walk",
                }:
                    early_scorer = None if strategy == "odom_norm" else scorer
                    eff_ctrl = (
                        "vector"
                        if (strategy == "odom_learning_walk" and controller == "probe4")
                        else controller
                    )
                    controller_info = hybrid_handoff_return(
                        recorder,
                        home_rgb,
                        scorer=scorer,
                        handoff_radius=handoff_radius,
                        early_handoff_scorer=early_scorer,
                        early_handoff_threshold=early_threshold,
                        early_handoff_max_odom_radius=early_handoff_max_odom_radius,
                        controller=eff_ctrl,
                        step_distance=step_distance,
                        match_threshold=match_threshold,
                        vector_predictor=learning_walk_predictor,
                    )
                elif strategy == "odom_coarse_fine":
                    controller_info = coarse_to_fine_return(
                        recorder,
                        home_rgb,
                        coarse_scorer=scorer,
                        fine_scorer=normalized_image_distance,
                        handoff_radius=handoff_radius,
                        early_handoff_threshold=early_threshold,
                        early_handoff_max_odom_radius=early_handoff_max_odom_radius,
                        coarse_switch_threshold=coarse_switch_threshold,
                        max_coarse_steps=max_coarse_steps,
                        controller=controller,
                        step_distance=step_distance,
                        fine_step_distance=fine_step_distance,
                    )
                elif strategy == "odom_breadcrumbs_graded":
                    descriptor_bytes = 256 * len(breadcrumbs)
                    controller_info = breadcrumb_return(
                        recorder,
                        breadcrumbs,
                        scorer=scorer,
                        familiar_threshold=early_threshold,
                        handoff_radius=handoff_radius,
                        controller=controller,
                        step_distance=step_distance,
                        match_threshold=match_threshold,
                    )
                elif strategy == "odom_lazy_hybrid":
                    descriptor_bytes = 256 * len(breadcrumbs)
                    eff_ctrl = "vector" if controller == "probe4" else controller
                    controller_info = lazy_hybrid_return(
                        recorder,
                        breadcrumbs,
                        scorer=scorer,
                        familiar_threshold=early_threshold,
                        handoff_radius=handoff_radius,
                        controller=eff_ctrl,
                        step_distance=step_distance,
                        match_threshold=match_threshold,
                    )
                if controller_info is not None:
                    stop_reason = str(controller_info["stop_reason"])
        except _BudgetExhausted:
            stop_reason = "step_limit"
            if not outbound_completed:
                turnaround_pose = arena.true_pose
                outbound_path_length = recorder.path_length
                outbound_displacement_m = hypot(
                    turnaround_pose.x - home.x,
                    turnaround_pose.y - home.y,
                )

        if not outbound_completed and stop_reason == "outbound_blocked":
            turnaround_pose = arena.true_pose
            outbound_path_length = recorder.path_length
            outbound_displacement_m = hypot(
                turnaround_pose.x - home.x,
                turnaround_pose.y - home.y,
            )

        if strategy in {"odom_breadcrumbs_graded", "odom_lazy_hybrid"}:
            descriptor_bytes = 256 * len(breadcrumbs)

        final_pose = arena.true_pose
        endpoint_error = hypot(final_pose.x - home.x, final_pose.y - home.y)
        final_rgb = recorder.last_rgb.copy()

        action_records = recorder.trajectory[1:]
        outbound_steps = sum(1 for rec in action_records if rec["phase"] == "outbound")
        odom_steps = sum(1 for rec in action_records if rec["phase"] == "odometry_return")
        coarse_steps = sum(1 for rec in action_records if rec["phase"] == "coarse_homing")
        fine_steps = sum(1 for rec in action_records if rec["phase"] == "fine_homing")
        visual_steps = sum(
            1
            for rec in action_records
            if rec["phase"] in {"visual_homing", "coarse_homing", "fine_homing", "search_spiral"}
        )
        homing_actions = sum(1 for rec in action_records if rec["phase"] != "outbound")

        handoff_trigger = (
            str(controller_info["handoff_trigger"]) if controller_info is not None else "none"
        )
        handoff_odom_radius: float | None = (
            controller_info["handoff_odom_radius"] if controller_info is not None else None
        )
        handoff_step: int | None = None
        handoff_true_error_m: float | None = None
        for rec in recorder.trajectory:
            if "handoff_event" in rec:
                event = rec["handoff_event"]
                handoff_step = int(rec["step"])
                handoff_trigger = str(event["trigger"])
                handoff_odom_radius = float(event["odom_radius_m"])
                pose_d = rec["true_pose"]
                handoff_true_error_m = float(hypot(pose_d["x"] - home.x, pose_d["y"] - home.y))
                break

        coarse_switch_reason: str | None = (
            controller_info["coarse_switch_reason"] if controller_info is not None else None
        )
        coarse_switch_step: int | None = None
        coarse_switch_true_error_m: float | None = None
        for rec in recorder.trajectory:
            if "coarse_switch_event" in rec:
                event = rec["coarse_switch_event"]
                coarse_switch_step = int(rec["step"])
                coarse_switch_reason = str(event["reason"])
                pose_d = rec["true_pose"]
                coarse_switch_true_error_m = float(
                    hypot(pose_d["x"] - home.x, pose_d["y"] - home.y)
                )
                break

        goal_within_radius = bool(endpoint_error <= success_radius)
        failed_stops = {
            "step_limit",
            "outbound_blocked",
            "blocked",
            "probe_recovery_blocked",
            "invalid_visual_score",
        }
        compass_desc = (
            "perfect compass"
            if compass_std_deg == 0.0
            else f"noisy compass ({compass_std_deg} deg std)"
        )
        assumptions = [
            "planar kinematic motion",
            compass_desc,
            "compass-aligned RGB panorama",
            "ideal odometry" if noise_preset == "none" else f"drifting odometry ({noise_preset})",
        ]
        num_snapshots = (
            0
            if strategy == "odometry_only"
            else (
                len(breadcrumbs)
                if strategy in {"odom_breadcrumbs_graded", "odom_lazy_hybrid"}
                else 1
            )
        )
        summary = {
            "schema_version": 1,
            "level": 3,
            "method": strategy,
            "strategy": strategy,
            "controller": controller,
            "condition": condition,
            "compass_std_deg": float(compass_std_deg),
            "per_step": bool(per_step),
            "perturb_seed": actual_perturb_seed,
            "route_seed": int(route_seed),
            "noise_preset": noise_preset,
            "outbound_route": [asdict(motion) for motion in route],
            "config": asdict(config),
            "noise": asdict(resolved_noise),
            "outbound_completed": outbound_completed,
            "homing_started": homing_started,
            "outbound_steps": outbound_steps,
            "outbound_path_length_m": float(outbound_path_length),
            "outbound_displacement_m": float(outbound_displacement_m),
            "outbound_odom_drift_m": float(outbound_odom_drift_m),
            "goal_within_radius": goal_within_radius,
            "success": bool(
                outbound_completed
                and homing_started
                and goal_within_radius
                and stop_reason not in failed_stops
            ),
            "success_radius": float(success_radius),
            "endpoint_error": float(endpoint_error),
            "stop_reason": stop_reason,
            "steps": len(recorder.trajectory) - 1,
            "max_steps": int(max_steps),
            "homing_actions": homing_actions,
            "odom_steps": odom_steps,
            "visual_steps": visual_steps,
            "coarse_steps": coarse_steps,
            "fine_steps": fine_steps,
            "handoff_trigger": handoff_trigger,
            "handoff_step": handoff_step,
            "handoff_odom_radius": handoff_odom_radius,
            "handoff_true_error_m": handoff_true_error_m,
            "coarse_switch_reason": coarse_switch_reason,
            "coarse_switch_step": coarse_switch_step,
            "coarse_switch_true_error_m": coarse_switch_true_error_m,
            "path_length": float(recorder.path_length),
            "return_path_length_m": float(max(0.0, recorder.path_length - outbound_path_length)),
            "collisions": int(recorder.collisions),
            "snapshots": num_snapshots,
            "memory_bytes": num_snapshots * int(home_rgb.nbytes),
            "descriptor_bytes": descriptor_bytes,
            "memory_scope": "stored RGB snapshot only; excludes controller state and model weights",
            "checkpoint_file_bytes": checkpoint_file_bytes,
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
            "model_seed": int(model_seed) if strategy in NEURAL_STRATEGIES else None,
            "step_distance": float(step_distance),
            "fine_step_distance": float(fine_step_distance),
            "handoff_radius": float(handoff_radius),
            "early_handoff_threshold": float(early_threshold),
            "coarse_switch_threshold": float(coarse_switch_threshold),
            "match_threshold": float(match_threshold),
            "assumptions": assumptions,
        }
        return {
            "summary": summary,
            "trajectory": recorder.trajectory,
            "frames": recorder.frames,
            "home_rgb": home_rgb,
            "final_rgb": final_rgb,
        }


def summarize_episodes(episodes: Sequence[dict]) -> dict:
    """Compute aggregate performance, efficiency, and handoff statistics over episodes."""
    if not episodes:
        return {
            "episodes": 0,
            "successes": 0,
            "success_rate": None,
            "mean_endpoint_error_m": None,
            "median_endpoint_error_m": None,
            "p90_endpoint_error_m": None,
            "mean_steps": None,
            "mean_homing_actions": None,
            "mean_odom_steps": None,
            "mean_visual_steps": None,
            "mean_path_length_m": None,
            "mean_return_path_length_m": None,
            "collision_episodes": 0,
            "mean_handoff_true_error_m": None,
            "handoff_triggers": {},
            "stop_reasons": {},
        }
    errors = np.asarray([row["endpoint_error"] for row in episodes], dtype=np.float64)
    handoff_errors = [
        float(row["handoff_true_error_m"])
        for row in episodes
        if row.get("handoff_true_error_m") is not None
    ]
    triggers: dict[str, int] = {}
    stops: dict[str, int] = {}
    for row in episodes:
        trig = str(row["handoff_trigger"])
        triggers[trig] = triggers.get(trig, 0) + 1
        reason = str(row["stop_reason"])
        stops[reason] = stops.get(reason, 0) + 1
    return {
        "episodes": len(episodes),
        "successes": int(sum(1 for row in episodes if row["success"])),
        "success_rate": float(np.mean([row["success"] for row in episodes])),
        "mean_endpoint_error_m": float(np.mean(errors)),
        "median_endpoint_error_m": float(np.median(errors)),
        "p90_endpoint_error_m": float(np.quantile(errors, 0.9)),
        "mean_steps": float(np.mean([row["steps"] for row in episodes])),
        "mean_homing_actions": float(np.mean([row["homing_actions"] for row in episodes])),
        "mean_odom_steps": float(np.mean([row["odom_steps"] for row in episodes])),
        "mean_visual_steps": float(np.mean([row["visual_steps"] for row in episodes])),
        "mean_path_length_m": float(np.mean([row["path_length"] for row in episodes])),
        "mean_return_path_length_m": float(
            np.mean([row["return_path_length_m"] for row in episodes])
        ),
        "collision_episodes": int(sum(1 for row in episodes if row["collisions"] > 0)),
        "mean_handoff_true_error_m": (float(np.mean(handoff_errors)) if handoff_errors else None),
        "handoff_triggers": triggers,
        "stop_reasons": stops,
    }


def _scene_metric_map(
    episodes: Sequence[dict],
    strategy: str,
    scenes: Sequence[int],
    metric_key: str,
) -> dict[int, float]:
    values: dict[int, float] = {}
    for scene in scenes:
        rows = [
            row
            for row in episodes
            if row["strategy"] == strategy and row["config"]["seed"] == scene
        ]
        if rows:
            values[int(scene)] = float(np.mean([float(row[metric_key]) for row in rows]))
    return values


def evaluate_level3_benchmark(
    *,
    scenes: Sequence[int] = DEFAULT_SCENES,
    strategies: Sequence[str] = STRATEGIES,
    noise_presets: Sequence[str] = ("none", "mild", "moderate", "heavy"),
    conditions: Sequence[str] = ("clean",),
    compass_stds_deg: Sequence[float] = (0.0,),
    trials_per_scene: int = 1,
    controller: str = "probe4",
    model_seeds: Sequence[int] = (0,),
    base_config: SimConfig | None = None,
    max_steps: int = 220,
    step_distance: float = 0.15,
    fine_step_distance: float = 0.10,
    handoff_radius: float = 0.35,
    success_radius: float = 0.25,
    reference_strategy: str = "odometry_only",
) -> dict:
    """Run a paired multi-scene Level 3 benchmark across strategies and conditions."""
    scene_list = [int(s) for s in scenes]
    strategy_list = list(strategies)
    noise_list = list(noise_presets)
    condition_list = list(conditions)
    compass_list = [float(c) for c in compass_stds_deg]
    seed_list = [int(s) for s in model_seeds]

    if not scene_list or len(set(scene_list)) != len(scene_list) or min(scene_list) < 0:
        raise ValueError("scenes must be a nonempty sequence of unique nonnegative integers")
    if not strategy_list or len(set(strategy_list)) != len(strategy_list):
        raise ValueError("strategies must be nonempty and unique")
    for strat in strategy_list:
        if strat not in ALL_STRATEGIES:
            raise ValueError(f"Unknown strategy {strat!r}")
    if not noise_list or len(set(noise_list)) != len(noise_list):
        raise ValueError("noise_presets must be nonempty and unique")
    for preset in noise_list:
        if preset not in NOISE_PRESETS:
            raise ValueError(f"Unknown noise preset {preset!r}")
    if not condition_list or len(set(condition_list)) != len(condition_list):
        raise ValueError("conditions must be nonempty and unique")
    for cond in condition_list:
        if cond not in CONDITIONS:
            raise ValueError(f"Unknown condition {cond!r}")
    if not compass_list or any(not np.isfinite(c) or c < 0.0 for c in compass_list):
        raise ValueError("compass_stds_deg must contain finite nonnegative values")
    if (
        isinstance(trials_per_scene, bool)
        or not isinstance(trials_per_scene, int)
        or trials_per_scene < 1
    ):
        raise ValueError("trials_per_scene must be a positive integer")
    if not seed_list or len(set(seed_list)) != len(seed_list) or min(seed_list) < 0:
        raise ValueError("model_seeds must be nonempty unique nonnegative integers")

    template_config = base_config or SimConfig()
    routes_by_scene_trial: dict[tuple[int, int], list[Motion]] = {}
    for scene in scene_list:
        scene_cfg = replace(template_config, seed=scene)
        with Arena(scene_cfg) as arena:
            arena.reset(Pose(0.0, 0.0, 0.0))
            for trial in range(trials_per_scene):
                route_rng = np.random.default_rng(np.random.SeedSequence([scene, trial, 3001]))
                routes_by_scene_trial[(scene, trial)] = generate_foraging_route(
                    arena,
                    route_rng,
                    home=Pose(0.0, 0.0, 0.0),
                )

    episodes: list[dict] = []
    for scene in scene_list:
        scene_cfg = replace(template_config, seed=scene)
        for trial in range(trials_per_scene):
            route = routes_by_scene_trial[(scene, trial)]
            noise_seed = int(np.random.SeedSequence([scene, trial, 3003]).generate_state(1)[0])
            perturb_seed = int(np.random.SeedSequence([scene, trial, 3002]).generate_state(1)[0])
            for preset in noise_list:
                for cond in condition_list:
                    for compass_std in compass_list:
                        for strat in strategy_list:
                            active_seeds = seed_list if strat in NEURAL_STRATEGIES else [0]
                            for m_seed in active_seeds:
                                ep = run_level3_episode(
                                    scene_cfg,
                                    strat,
                                    noise=preset,
                                    noise_seed=noise_seed,
                                    route_seed=trial,
                                    outbound=route,
                                    condition=cond,
                                    compass_std_deg=compass_std,
                                    perturb_seed=perturb_seed,
                                    controller=controller,
                                    max_steps=max_steps,
                                    step_distance=step_distance,
                                    fine_step_distance=fine_step_distance,
                                    handoff_radius=handoff_radius,
                                    success_radius=success_radius,
                                    model_seed=m_seed,
                                    capture_frames=False,
                                )
                                episodes.append(ep["summary"])

    aggregate = {
        strat: summarize_episodes([row for row in episodes if row["strategy"] == strat])
        for strat in strategy_list
    }
    by_noise = {
        preset: {
            strat: summarize_episodes(
                [
                    row
                    for row in episodes
                    if row["noise_preset"] == preset and row["strategy"] == strat
                ]
            )
            for strat in strategy_list
        }
        for preset in noise_list
    }
    by_condition = {
        cond: {
            strat: summarize_episodes(
                [row for row in episodes if row["condition"] == cond and row["strategy"] == strat]
            )
            for strat in strategy_list
        }
        for cond in condition_list
    }
    by_compass_std_deg = {
        f"{compass_std:g}": {
            strat: summarize_episodes(
                [
                    row
                    for row in episodes
                    if abs(row["compass_std_deg"] - compass_std) < 1e-12
                    and row["strategy"] == strat
                ]
            )
            for strat in strategy_list
        }
        for compass_std in compass_list
    }
    per_scene = {
        str(scene): {
            strat: summarize_episodes(
                [
                    row
                    for row in episodes
                    if row["config"]["seed"] == scene and row["strategy"] == strat
                ]
            )
            for strat in strategy_list
        }
        for scene in scene_list
    }

    ref = reference_strategy if reference_strategy in strategy_list else strategy_list[0]
    ref_success = _scene_metric_map(episodes, ref, scene_list, "success")
    ref_error = _scene_metric_map(episodes, ref, scene_list, "endpoint_error")
    paired_vs_reference: dict[str, dict] = {}
    for strat in strategy_list:
        if strat == ref:
            continue
        strat_success = _scene_metric_map(episodes, strat, scene_list, "success")
        strat_error = _scene_metric_map(episodes, strat, scene_list, "endpoint_error")
        paired_vs_reference[strat] = {
            "reference_strategy": ref,
            "success_rate_diff": paired_scene_interval(strat_success, ref_success),
            "endpoint_error_diff_m": paired_scene_interval(strat_error, ref_error),
        }

    return {
        "level": 3,
        "scenes": scene_list,
        "strategies": strategy_list,
        "noise_presets": noise_list,
        "conditions": condition_list,
        "compass_stds_deg": compass_list,
        "trials_per_scene": trials_per_scene,
        "controller": controller,
        "model_seeds": seed_list,
        "base_config": asdict(template_config),
        "aggregate": aggregate,
        "by_noise": by_noise,
        "by_condition": by_condition,
        "by_compass_std_deg": by_compass_std_deg,
        "scenes_summary": per_scene,
        "paired_vs_reference": paired_vs_reference,
        "episodes": episodes,
    }
