"""Open-source refusal-steering demo core."""

from .vectors import (
    Direction,
    calibrate_scale,
    compute_direction,
    direction_score,
    l2_normalize,
    pearson_corr,
    projected_score,
    ridge_solve,
    split_by_score,
)
from .hooks import SteeringConfig, SteeringHook, find_decoder_layers, steering_scope

__all__ = [
    "Direction",
    "SteeringConfig",
    "SteeringHook",
    "calibrate_scale",
    "compute_direction",
    "direction_score",
    "find_decoder_layers",
    "l2_normalize",
    "pearson_corr",
    "projected_score",
    "ridge_solve",
    "split_by_score",
    "steering_scope",
]
