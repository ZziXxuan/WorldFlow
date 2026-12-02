"""Strict runtime for one native WorldFlow-G9 eight-candidate round.

G9 does not generate a large bank and rank it after generation.  The network
emits one coupled slot for every collision direction.  Learned predictions are
carried only as diagnostics; a native simulator remains the event authority.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor

from ..g8.collision_geometry import G8_CONTACT_DIRECTIONS
from ..g8.dynamics import G8DynamicsConfig, g8_control_targets_from_trajectory
from ..g8.guidance import G8GuidanceConfig, G8GuidanceResult, refine_g8_flow_candidates
from ..g8.model import G8WorldContext
from .model import (
    G21_CHECKPOINT_SCHEMA,
    G9AttackPortfolio,
    PlannerConditionedSetFlowWorldModelG9,
    WorldFlowG9Config,
    g9_game_contract,
    g9_taxonomy_contract,
)


@dataclass(frozen=True)
class G9NativeRound:
    """Exactly one jointly generated native execution round."""

    portfolio: G9AttackPortfolio
    predictions: dict[str, Tensor]
    best_response: G8GuidanceResult | None = None

    @property
    def trajectories(self) -> Tensor:
        return self.portfolio.trajectories

    @property
    def requested_directions(self) -> Tensor:
        return self.portfolio.conditions.direction_targets

    @property
    def attack_mechanisms(self) -> Tensor:
        return self.portfolio.conditions.mechanism_probability.argmax(dim=-1)


def load_worldflow_g9_checkpoint(
    path: str | Path, device: torch.device | str
) -> tuple[PlannerConditionedSetFlowWorldModelG9, dict[str, Any]]:
    """Load only a train-only G9 checkpoint matching the runtime taxonomy."""

    source = Path(path).expanduser().resolve(strict=True)
    payload = torch.load(source, map_location=device, weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("G9 checkpoint payload must be a mapping")
    schema = payload.get("schema")
    if schema not in {
        PlannerConditionedSetFlowWorldModelG9.CHECKPOINT_SCHEMA,
        G21_CHECKPOINT_SCHEMA,
    }:
        raise ValueError("unsupported WorldFlow-G9 checkpoint schema")
    model_config = payload.get("model_config")
    if not isinstance(model_config, dict):
        raise TypeError("G9 checkpoint model config must be a mapping")
    parsed_config = WorldFlowG9Config(**model_config)
    if (schema == G21_CHECKPOINT_SCHEMA) != parsed_config.variable_horizon_flow:
        raise ValueError("checkpoint schema and variable-horizon contract disagree")
    if payload.get("taxonomy") != g9_taxonomy_contract(parsed_config):
        raise ValueError("G9 checkpoint taxonomy differs from the runtime")
    if payload.get("game_contract") != g9_game_contract(parsed_config):
        raise ValueError("G9 checkpoint game contract differs from the runtime")
    if (
        payload.get("validation_split_accessed") is not False
        or payload.get("sealed_test_accessed") is not False
        or payload.get("scientific_claims_allowed") is not False
    ):
        raise ValueError("G9 runtime accepts only train-only development checkpoints")
    for key in ("model_config", "dynamics_config", "model_state_dict"):
        if key not in payload:
            raise ValueError(f"G9 checkpoint lacks {key}")
    model = PlannerConditionedSetFlowWorldModelG9(
        parsed_config,
        G8DynamicsConfig(**payload["dynamics_config"]),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model, cast(dict[str, Any], payload)


@torch.no_grad()
def generate_g9_native_round(
    model: PlannerConditionedSetFlowWorldModelG9,
    context: G8WorldContext,
    *,
    ego_size_m: Tensor,
    attacker_size_m: Tensor,
    integration_steps: int = 8,
    target_contact_steps: Tensor | None = None,
    discovered_direction_mask: Tensor | None = None,
    slot_condition_residual: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> G9NativeRound:
    """Generate all eight coupled slots without ranking or post-hoc selection."""

    desired_ttc_seconds = None
    if target_contact_steps is not None:
        expected_steps = (context.batch_size, len(G8_CONTACT_DIRECTIONS))
        if (
            tuple(target_contact_steps.shape) != expected_steps
            or target_contact_steps.device != context.condition.device
        ):
            raise ValueError(
                "G9 target contact steps must have shape [B,8] on the context device"
            )
        if target_contact_steps.dtype == torch.bool or target_contact_steps.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise TypeError("G9 target contact steps must be an integer tensor")
        if torch.any((target_contact_steps < 1) | (target_contact_steps > model.config.horizon)):
            raise ValueError("G9 target contact steps lie outside the model horizon")
        desired_ttc_seconds = target_contact_steps.to(
            dtype=context.condition.dtype
        ) * model.dynamics.dt_seconds
    portfolio = model.sample_attack_set(
        context,
        integration_steps=integration_steps,
        method="heun",
        desired_ttc_seconds=desired_ttc_seconds,
        slot_condition_residual=slot_condition_residual,
        generator=generator,
    )
    if model.config.coverage_outcome_expert_routing:
        if discovered_direction_mask is None:
            discovered_direction_mask = torch.zeros(
                (context.batch_size, len(G8_CONTACT_DIRECTIONS)),
                device=context.condition.device,
                dtype=torch.bool,
            )
        portfolio = model.route_portfolio_by_uncovered_outcome_utility(
            context,
            portfolio,
            ego_size_m=ego_size_m,
            attacker_size_m=attacker_size_m,
            discovered_direction_mask=discovered_direction_mask,
        )
    expected = (
        context.batch_size,
        len(G8_CONTACT_DIRECTIONS),
        model.config.horizon,
        4,
    )
    if tuple(portfolio.trajectories.shape) != expected:
        raise RuntimeError(f"G9 portfolio shape differs from {expected}")
    directions = portfolio.conditions.direction_targets
    canonical = torch.arange(
        len(G8_CONTACT_DIRECTIONS), device=directions.device
    )[None].expand(context.batch_size, -1)
    if not torch.equal(directions, canonical):
        raise RuntimeError("G9 portfolio does not contain exactly one canonical direction slot")
    predictions = model.predict_outcomes(
        context,
        portfolio.trajectories,
        ego_size_m=ego_size_m,
        attacker_size_m=attacker_size_m,
        time_mask=portfolio.conditions.temporal_mask,
    )
    required_shapes = {
        "collision_probability": directions.shape,
        "collision_direction_probability": (*directions.shape, len(G8_CONTACT_DIRECTIONS)),
        "ttc_mean_s": directions.shape,
        "validity_probability": directions.shape,
        "offroad_probability": directions.shape,
        "response_uncertainty": directions.shape,
    }
    for key, shape in required_shapes.items():
        value = predictions.get(key)
        if value is None or tuple(value.shape) != tuple(shape):
            raise RuntimeError(f"G9 prediction {key} does not have shape {tuple(shape)}")
        if not torch.isfinite(value).all():
            raise RuntimeError(f"G9 prediction {key} contains non-finite values")
    return G9NativeRound(portfolio=portfolio, predictions=predictions)


def refine_g9_native_round(
    model: PlannerConditionedSetFlowWorldModelG9,
    context: G8WorldContext,
    native_round: G9NativeRound,
    *,
    ego_size_m: Tensor,
    attacker_size_m: Tensor,
    steps: int = 32,
    execution_validity_weight: float = 0.0,
    target_contact_steps: Tensor | None = None,
) -> G9NativeRound:
    """Compute a prediction-only best response for every slot, without ranking.

    Set-Flow supplies the jointly coordinated initial portfolio.  This solve
    keeps the model frozen and updates all eight physical control sequences in
    parallel against its planner-response branch.  Each final slot retains its
    original requested direction and is still subject to the native hard guard.
    """

    if native_round.best_response is not None:
        raise ValueError("G9 native round has already been refined")
    guidance = refine_g8_flow_candidates(
        model,  # type: ignore[arg-type]
        context,
        native_round.trajectories,
        native_round.requested_directions,
        ego_size_m=ego_size_m,
        attacker_size_m=attacker_size_m,
        target_contact_steps=target_contact_steps,
        config=G8GuidanceConfig(
            steps=steps,
            execution_validity_weight=execution_validity_weight,
            collision_weight=2.0 if target_contact_steps is not None else 4.0,
            target_contact_weight=32.0 if target_contact_steps is not None else 0.0,
            target_position_weight=8.0 if target_contact_steps is not None else 0.0,
            pretarget_collision_weight=(12.0 if target_contact_steps is not None else 3.0),
        ),
    )
    batch, slots, horizon, _ = guidance.candidates.shape
    anchors = context.attacker_anchor[:, None].expand(-1, slots, -1).reshape(-1, 4)
    controls = g8_control_targets_from_trajectory(
        anchors,
        guidance.candidates.reshape(-1, horizon, 4),
        config=model.dynamics,
    ).reshape(batch, slots, horizon, 2)
    portfolio = replace(
        native_round.portfolio,
        trajectories=guidance.candidates,
        control_logits=controls,
    )
    predictions = model.predict_outcomes(
        context,
        guidance.candidates,
        ego_size_m=ego_size_m,
        attacker_size_m=attacker_size_m,
        time_mask=portfolio.conditions.temporal_mask,
    )
    return G9NativeRound(
        portfolio=portfolio,
        predictions=predictions,
        best_response=guidance,
    )


__all__ = [
    "G9NativeRound",
    "generate_g9_native_round",
    "load_worldflow_g9_checkpoint",
    "refine_g9_native_round",
]
