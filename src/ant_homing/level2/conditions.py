"""Visual appearance perturbations, compass yaw error, and calibrated thresholds.

Level 2 isolates observation perturbations behind ``PerturbedAgent`` so that
navigation controllers receive only ``Observation`` values without ground-truth
poses or noise realizations.
"""

from __future__ import annotations

import copy
import json
from math import pi, radians
from pathlib import Path
from typing import Any

import numpy as np

from ..navigation import AgentInterface
from ..simulation import Motion, Observation, _angle

CONDITIONS = ("clean", "exposure", "occlusion", "combined")
DEFAULT_LEVEL1_MANIFEST = (
    Path(__file__).resolve().parents[3] / "models" / "level1" / "manifest.json"
)
DEFAULT_LEVEL2_MANIFEST = (
    Path(__file__).resolve().parents[3] / "models" / "level2" / "manifest.json"
)


def _validate_panorama(image: np.ndarray, *, require_four_views: bool = True) -> None:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
    ):
        raise ValueError("Expected a uint8 RGB image with shape (H, W, 3)")
    height, width = image.shape[:2]
    if require_four_views:
        if height < 2 or width < 8 or width % 4 != 0:
            raise ValueError("Expected RGB panorama with H >= 2, W >= 8, and W divisible by 4")
    elif height < 1 or width < 1:
        raise ValueError("Expected nonempty RGB image with H >= 1 and W >= 1")


def apply_appearance(
    image: np.ndarray,
    condition: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply a Level 1/2 sensor appearance perturbation without mutating ``image``."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown appearance condition: {condition!r}")
    _validate_panorama(image, require_four_views=True)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if condition == "clean":
        return image.copy()

    pixels = image.astype(np.float32)
    if condition in {"exposure", "combined"}:
        gain = rng.uniform(0.55, 1.45)
        contrast = rng.uniform(0.75, 1.25)
        channel_gain = rng.uniform(0.80, 1.20, (1, 1, 3))
        pixels = ((pixels - 127.5) * contrast + 127.5) * gain * channel_gain
        pixels += rng.normal(0.0, 2.5, image.shape)
    if condition in {"occlusion", "combined"}:
        height, width = image.shape[:2]
        face_width = width // 4
        for face in rng.choice(4, size=int(rng.integers(1, 3)), replace=False):
            patch_height = int(rng.integers(max(2, height // 3), max(3, height * 3 // 4)))
            patch_width = int(rng.integers(max(2, face_width // 3), max(3, face_width * 3 // 4)))
            y = int(rng.integers(0, height - patch_height + 1))
            x = int(face) * face_width + int(rng.integers(0, face_width - patch_width + 1))
            color = rng.uniform(20, 210, 3)
            pixels[y : y + patch_height, x : x + patch_width] = color
    return np.clip(np.rint(pixels), 0, 255).astype(np.uint8)


def shift_panorama_yaw(image: np.ndarray, yaw_error_rad: float) -> np.ndarray:
    """Circularly roll a compass-aligned panorama horizontally by ``yaw_error_rad``."""
    _validate_panorama(image, require_four_views=False)
    if (
        isinstance(yaw_error_rad, bool)
        or not isinstance(yaw_error_rad, (int, float, np.integer, np.floating))
        or not np.isfinite(yaw_error_rad)
    ):
        raise ValueError("yaw_error_rad must be a finite real number")
    width = int(image.shape[1])
    shift = round(-float(yaw_error_rad) / (2.0 * pi) * width)
    return np.roll(image, shift=shift, axis=1)


class PerturbedAgent:
    """Sensor-perturbing wrapper around an ``AgentInterface`` without true-pose access."""

    def __init__(
        self,
        arena: AgentInterface,
        condition: str = "clean",
        compass_std_deg: float = 0.0,
        seed: int = 0,
        per_step: bool = True,
    ) -> None:
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown appearance condition: {condition!r}")
        if (
            isinstance(compass_std_deg, bool)
            or not isinstance(compass_std_deg, (int, float, np.integer, np.floating))
            or not np.isfinite(compass_std_deg)
            or float(compass_std_deg) < 0.0
        ):
            raise ValueError("compass_std_deg must be a finite nonnegative number")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not isinstance(per_step, bool):
            raise ValueError("per_step must be a boolean")  # noqa: TRY004 -- config contract

        self._arena: Any = arena
        self.condition = condition
        self.compass_std_deg = float(compass_std_deg)
        self.seed = seed
        self.per_step = per_step
        self._phase = "outbound"
        self._rng = np.random.default_rng(seed)

        initial_raw = self._arena.observe()
        yaw_error = self._draw_yaw_error()
        self._fixed_yaw_error = yaw_error
        self._fixed_appearance_state: dict[str, Any] | None = None
        if not self.per_step:
            self._fixed_appearance_state = copy.deepcopy(self._rng.bit_generator.state)
        self._cached = self._perturb_observation(initial_raw, yaw_error, self._rng)

    @property
    def phase(self) -> str:
        if hasattr(self._arena, "phase"):
            return str(self._arena.phase)
        return self._phase

    @phase.setter
    def phase(self, value: str) -> None:
        if hasattr(self._arena, "phase"):
            self._arena.phase = value
        else:
            self._phase = value

    def _draw_yaw_error(self) -> float:
        if self.compass_std_deg <= 0.0:
            return 0.0
        return float(self._rng.normal(0.0, radians(self.compass_std_deg)))

    def _perturb_observation(
        self,
        raw: Observation,
        yaw_error: float,
        rng: np.random.Generator,
    ) -> Observation:
        shifted = shift_panorama_yaw(raw.rgb, yaw_error)
        perturbed_rgb = apply_appearance(shifted, self.condition, rng)
        return Observation(
            rgb=perturbed_rgb,
            odometry=raw.odometry,
            compass_heading=_angle(raw.compass_heading + yaw_error),
            collision=bool(raw.collision),
        )

    def observe(self) -> Observation:
        return Observation(
            rgb=self._cached.rgb.copy(),
            odometry=self._cached.odometry,
            compass_heading=self._cached.compass_heading,
            collision=self._cached.collision,
        )

    def step(self, motion: Motion) -> Observation:
        raw = self._arena.step(motion)
        if self.per_step:
            yaw_error = self._draw_yaw_error()
            self._cached = self._perturb_observation(raw, yaw_error, self._rng)
        else:
            assert self._fixed_appearance_state is not None
            episode_rng = np.random.default_rng()
            episode_rng.bit_generator.state = copy.deepcopy(self._fixed_appearance_state)
            self._cached = self._perturb_observation(raw, self._fixed_yaw_error, episode_rng)
        return self.observe()


def _extract_seeded_thresholds(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    seeds = {
        int(entry["seed"]): float(entry["threshold"])
        for entry in entries
        if "seed" in entry and entry.get("threshold") is not None
    }
    if not seeds:
        return None
    return {
        "mean": float(np.mean(list(seeds.values()))),
        "seeds": seeds,
    }


def load_calibrated_thresholds(manifest_path: str | Path | None = None) -> dict[str, Any]:
    """Load validation-calibrated thresholds in scorer-native distance units."""
    path = DEFAULT_LEVEL1_MANIFEST if manifest_path is None else Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    models = manifest.get("models", {})
    if "normalized_pixels" not in models or "infonce" not in models:
        raise ValueError(f"Manifest {path} is missing required Level 1 model thresholds")

    norm_entry = models["normalized_pixels"]
    raw_l2 = float(norm_entry["threshold"])
    image_shape = manifest.get("image_shape", [32, 128, 3])
    dimension = int(norm_entry.get("descriptor_dimension") or np.prod(image_shape))
    if dimension <= 0:
        raise ValueError("Invalid normalized_pixels descriptor dimension")
    mse = raw_l2 / float(dimension)

    infonce_summary = _extract_seeded_thresholds(models["infonce"].get("checkpoints", []))
    if infonce_summary is None:
        raise ValueError(f"Manifest {path} has no calibrated InfoNCE checkpoints")

    result: dict[str, Any] = {
        "normalized": mse,
        "normalized_pixels": {
            "mse": mse,
            "raw_l2": raw_l2,
        },
        "infonce": infonce_summary,
    }

    if "graded_infonce" in models:
        graded_summary = _extract_seeded_thresholds(models["graded_infonce"].get("checkpoints", []))
        if graded_summary is not None:
            result["graded_infonce"] = graded_summary
    elif manifest_path is None and DEFAULT_LEVEL2_MANIFEST.is_file():
        l2_manifest = json.loads(DEFAULT_LEVEL2_MANIFEST.read_text(encoding="utf-8"))
        l2_entries = (
            l2_manifest.get("models", {}).get("graded_infonce", {}).get("checkpoints")
            or l2_manifest.get("checkpoints")
            or l2_manifest.get("runs")
            or []
        )
        graded_summary = _extract_seeded_thresholds(l2_entries)
        if graded_summary is not None:
            result["graded_infonce"] = graded_summary

    return result
