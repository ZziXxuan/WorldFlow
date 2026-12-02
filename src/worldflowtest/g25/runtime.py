"""Strict loading and deployment helpers for WorldFlow-G25."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import torch

from ..g8.dynamics import G8DynamicsConfig
from ..g9.model import (
    G21_CHECKPOINT_SCHEMA,
    PlannerConditionedSetFlowWorldModelG9,
    WorldFlowG9Config,
    g9_game_contract,
    g9_taxonomy_contract,
)
from .actor_set import (
    G25_CHECKPOINT_SCHEMA,
    G25ActorSetConfig,
    PlannerConditionedActorSetWorldModelG25,
)


def load_worldflow_g25_checkpoint(
    path: str | Path, device: torch.device | str
) -> tuple[PlannerConditionedActorSetWorldModelG25, dict[str, Any]]:
    """Load one self-contained train-only G25 actor-set world model."""

    source = Path(path).expanduser().resolve(strict=True)
    payload = torch.load(source, map_location=device, weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("G25 checkpoint payload must be a mapping")
    if payload.get("schema") != G25_CHECKPOINT_SCHEMA:
        raise ValueError("unsupported WorldFlow-G25 checkpoint schema")
    for key in (
        "model_state_dict",
        "base_model_config",
        "dynamics_config",
        "actor_set_config",
        "architecture_contract",
        "base_taxonomy",
        "base_game_contract",
    ):
        if key not in payload:
            raise ValueError(f"G25 checkpoint lacks {key}")
    if (
        payload.get("validation_split_accessed") is not False
        or payload.get("sealed_test_accessed") is not False
        or payload.get("scientific_claims_allowed") is not False
    ):
        raise ValueError("G25 runtime accepts only train-only development checkpoints")
    raw_base = payload["base_model_config"]
    raw_dynamics = payload["dynamics_config"]
    raw_actor_set = payload["actor_set_config"]
    if not all(isinstance(value, dict) for value in (raw_base, raw_dynamics, raw_actor_set)):
        raise TypeError("G25 checkpoint configs must be mappings")
    base_config = WorldFlowG9Config(**raw_base)
    if not base_config.variable_horizon_flow:
        raise ValueError("G25 requires the variable-horizon G21 base contract")
    if payload.get("base_training_schema") != G21_CHECKPOINT_SCHEMA:
        raise ValueError("G25 base training schema differs from its model contract")
    if payload["base_taxonomy"] != g9_taxonomy_contract(base_config):
        raise ValueError("G25 base taxonomy differs from runtime")
    if payload["base_game_contract"] != g9_game_contract(base_config):
        raise ValueError("G25 base game contract differs from runtime")
    base = PlannerConditionedSetFlowWorldModelG9(
        base_config, G8DynamicsConfig(**raw_dynamics)
    ).to(device)
    model = PlannerConditionedActorSetWorldModelG25(
        base, G25ActorSetConfig(**raw_actor_set)
    ).to(device)
    if payload["architecture_contract"] != model.architecture_contract():
        raise ValueError("G25 architecture contract differs from runtime")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model, cast(dict[str, Any], payload)


__all__ = ["load_worldflow_g25_checkpoint"]
