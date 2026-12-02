"""Loading of a Vector-IL planner checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import torch
from torch import Tensor
from .vector_transformer import VectorPlannerConfig, VectorTrajectoryPlanner

CHECKPOINT_SCHEMA = "worldflowtest.vector_il_planner"


CHECKPOINT_VERSION = 1


def load_vector_planner_checkpoint(
    checkpoint: str | Path, *, device: str | torch.device = "cpu"
) -> dict[str, Any]:
    path = Path(checkpoint).expanduser().resolve(strict=True)
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location=device)
    if not isinstance(payload, dict) or set(payload) != {
        "checkpoint_metadata", "model_config", "state_dict", "tracker_config", "training", "data_identity"
    }:
        raise ValueError("vector IL checkpoint keys mismatch")
    metadata = payload["checkpoint_metadata"]
    if not isinstance(metadata, Mapping) or metadata != {
        "schema": CHECKPOINT_SCHEMA,
        "version": CHECKPOINT_VERSION,
        "model_type": "vector_transformer_il_planner",
        "role": "planner_second",
        "frozen": True,
        "supports_explicit_plan": True,
        "weight_lineage": "independent_from_attack_and_world_model_weights",
    }:
        raise ValueError("vector IL checkpoint metadata mismatch")
    config = VectorPlannerConfig.from_mapping(payload["model_config"])
    model = VectorTrajectoryPlanner(config)
    state = payload["state_dict"]
    if not isinstance(state, Mapping) or not all(
        isinstance(value, Tensor) and bool(torch.isfinite(value).all()) for value in state.values()
    ):
        raise ValueError("vector IL checkpoint state_dict is invalid")
    model.load_state_dict(state, strict=True)
    tracker = payload["tracker_config"]
    if not isinstance(tracker, Mapping) or tracker.get("controller") not in {
        "pure_pursuit_plus_speed_feedback_v1",
        "route_projected_pure_pursuit_plus_speed_feedback_v2",
    }:
        raise ValueError("vector IL tracker contract mismatch")
    return payload


__all__ = ['load_vector_planner_checkpoint']
