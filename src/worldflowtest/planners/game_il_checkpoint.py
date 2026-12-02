"""Loading of a Game-IL planner checkpoint."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
import torch
from torch import Tensor
from .interactive_game_transformer import InteractiveGamePlannerConfig, InteractiveGameTransformer

CHECKPOINT_SCHEMA = "worldflowtest.interactive_game_il_planner"


CHECKPOINT_VERSION = 1


def load_game_planner_checkpoint(
    checkpoint: str | Path, *, device: str | torch.device = "cpu"
) -> dict[str, Any]:
    path = Path(checkpoint).expanduser().resolve(strict=True)
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location=device)
    expected = {"checkpoint_metadata", "model_config", "state_dict", "tracker_config", "training", "data_identity"}
    if not isinstance(payload, dict) or set(payload) != expected:
        raise ValueError("game IL checkpoint keys mismatch")
    metadata = payload["checkpoint_metadata"]
    if not isinstance(metadata, Mapping) or metadata != {
        "schema": CHECKPOINT_SCHEMA,
        "version": CHECKPOINT_VERSION,
        "model_type": "hierarchical_interactive_game_transformer_il_planner",
        "role": "planner_game",
        "frozen": True,
        "supports_explicit_plan": True,
        "weight_lineage": "independent_from_attack_world_model_and_other_vuts",
        "method_scope": "gameformer_inspired_not_a_gameformer_reimplementation",
    }:
        raise ValueError("game IL checkpoint metadata mismatch")
    config = InteractiveGamePlannerConfig.from_mapping(payload["model_config"])
    model = InteractiveGameTransformer(config)
    state = payload["state_dict"]
    if not isinstance(state, Mapping) or not all(
        isinstance(value, Tensor) and bool(torch.isfinite(value).all())
        for value in state.values()
    ):
        raise ValueError("game IL checkpoint state_dict is invalid")
    model.load_state_dict(state, strict=True)
    tracker = payload["tracker_config"]
    if not isinstance(tracker, Mapping) or tracker.get("controller") != "route_projected_game_aware_pure_pursuit_v1":
        raise ValueError("game IL tracker contract mismatch")
    return payload


__all__ = ['load_game_planner_checkpoint']
