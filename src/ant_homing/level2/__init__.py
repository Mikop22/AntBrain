"""Level 2 catchment-basin analysis, forward-only controllers, and closed-loop homing."""

from __future__ import annotations

import importlib
from typing import Any

from . import azimuth_vector, catchment, conditions, controllers, homing
from .azimuth_vector import (
    AzimuthalVectorNet,
    analytical_home_vector,
    collect_learning_walk_pairs,
    compute_azimuth_profile,
    default_vector_checkpoint,
    execute_learning_walk,
    load_vector_checkpoint,
    load_vector_predictor,
)
from .catchment import DEFAULT_RADII_M, DEFAULT_TEST_SCENES, run_catchment_sweep
from .conditions import (
    CONDITIONS,
    PerturbedAgent,
    apply_appearance,
    load_calibrated_thresholds,
    shift_panorama_yaw,
)
from .controllers import (
    CONTROLLERS,
    klinotaxis_home,
    probe4_home,
    simplex_home,
    tropotaxis_home,
    vector_home,
)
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
    "AzimuthalVectorNet",
    "PerturbedAgent",
    "analytical_home_vector",
    "apply_appearance",
    "azimuth_vector",
    "catchment",
    "collect_learning_walk_pairs",
    "compute_azimuth_profile",
    "conditions",
    "controllers",
    "default_vector_checkpoint",
    "evaluate_homing_benchmark",
    "execute_learning_walk",
    "homing",
    "klinotaxis_home",
    "load_calibrated_thresholds",
    "load_vector_checkpoint",
    "load_vector_predictor",
    "off_grid_bearing",
    "probe4_home",
    "run_catchment_sweep",
    "run_homing_episode",
    "shift_panorama_yaw",
    "simplex_home",
    "tropotaxis_home",
    "vector_home",
]


def __getattr__(name: str) -> Any:
    if name == "graded_infonce":
        return importlib.import_module(".graded_infonce", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
