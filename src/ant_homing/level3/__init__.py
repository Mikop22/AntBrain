"""Level 3 full-loop foraging, noisy path integration, and hybrid visual handoff."""

from . import benchmark, controllers, experiment
from .benchmark import (
    ALL_STRATEGIES,
    DEFAULT_SCENES,
    NOISE_PRESETS,
    STRATEGIES,
    evaluate_level3_benchmark,
    generate_foraging_route,
    resolve_noise,
    run_level3_episode,
    summarize_episodes,
)
from .controllers import (
    breadcrumb_return,
    coarse_to_fine_return,
    hybrid_handoff_return,
    lazy_hybrid_return,
    odometry_return,
    visual_only_return,
)

__all__ = [
    "ALL_STRATEGIES",
    "DEFAULT_SCENES",
    "NOISE_PRESETS",
    "STRATEGIES",
    "benchmark",
    "breadcrumb_return",
    "coarse_to_fine_return",
    "controllers",
    "evaluate_level3_benchmark",
    "experiment",
    "generate_foraging_route",
    "hybrid_handoff_return",
    "lazy_hybrid_return",
    "odometry_return",
    "resolve_noise",
    "run_level3_episode",
    "summarize_episodes",
    "visual_only_return",
]
