"""Level 2 catchment-basin analysis, forward-only klinotaxis, and closed-loop homing."""

from __future__ import annotations

import importlib
from typing import Any

from . import catchment, conditions, controllers, homing
from .catchment import DEFAULT_RADII_M, DEFAULT_TEST_SCENES, run_catchment_sweep
from .conditions import (
    CONDITIONS,
    PerturbedAgent,
    apply_appearance,
    load_calibrated_thresholds,
    shift_panorama_yaw,
)
from .controllers import CONTROLLERS, klinotaxis_home, probe4_home
from .homing import (
    DEFAULT_START_RADII_M,
    DEFAULT_THRESHOLD_SCALE,
    STOP_RULES,
    evaluate_homing_benchmark,
    off_grid_bearing,
    run_homing_episode,
)

__all__ = [
    "CONDITIONS",
    "CONTROLLERS",
    "DEFAULT_RADII_M",
    "DEFAULT_START_RADII_M",
    "DEFAULT_TEST_SCENES",
    "DEFAULT_THRESHOLD_SCALE",
    "STOP_RULES",
    "PerturbedAgent",
    "apply_appearance",
    "catchment",
    "conditions",
    "controllers",
    "evaluate_homing_benchmark",
    "homing",
    "klinotaxis_home",
    "load_calibrated_thresholds",
    "off_grid_bearing",
    "probe4_home",
    "run_catchment_sweep",
    "run_homing_episode",
    "shift_panorama_yaw",
]


def __getattr__(name: str) -> Any:
    if name == "graded_infonce":
        return importlib.import_module(".graded_infonce", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
