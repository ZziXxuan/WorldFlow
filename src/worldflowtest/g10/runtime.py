"""G10 runtime stages layered on the trained G9 set-flow world model."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from ..g8.dynamics import g8_control_targets_from_trajectory
from ..g8.guidance import (
    G8GuidanceConfig,
    G8GuidanceResult,
    refine_g8_flow_candidates,
)
from ..g8.model import G8WorldContext
from ..g9.model import PlannerConditionedSetFlowWorldModelG9
from ..g9.runtime import G9NativeRound


@dataclass(frozen=True)
class G10NominalContactRound:
    """A G9 portfolio after exact contact guidance against the nominal planner."""

    native_round: G9NativeRound
    guidance: G8GuidanceResult
    temporal_guidance: G8GuidanceResult
    searched_contact_steps: Tensor
    selected_contact_steps: Tensor


def _select_temporal_tensor(value: Tensor, selected: Tensor, *, temporal_count: int) -> Tensor:
    batch, directions = selected.shape
    tail = tuple(value.shape[2:])
    grouped = value.reshape(batch, directions, temporal_count, *tail)
    gather_index = selected[..., None]
    for _ in tail:
        gather_index = gather_index.unsqueeze(-1)
    gather_index = gather_index.expand(batch, directions, 1, *tail)
    return grouped.gather(2, gather_index).squeeze(2)


def _select_temporal_guidance(
    guidance: G8GuidanceResult,
    selected: Tensor,
    *,
    temporal_count: int,
) -> G8GuidanceResult:
    def take(value: Tensor) -> Tensor:
        return _select_temporal_tensor(value, selected, temporal_count=temporal_count)

    return G8GuidanceResult(
        initial_candidates=take(guidance.initial_candidates),
        candidates=take(guidance.candidates),
        accepted=take(guidance.accepted),
        initial_late_collision_margin_m=take(guidance.initial_late_collision_margin_m),
        final_late_collision_margin_m=take(guidance.final_late_collision_margin_m),
        initial_target_collision_margin_m=take(guidance.initial_target_collision_margin_m),
        final_target_collision_margin_m=take(guidance.final_target_collision_margin_m),
        initial_target_position_error_m=take(guidance.initial_target_position_error_m),
        final_target_position_error_m=take(guidance.final_target_position_error_m),
        initial_requested_direction_probability=take(
            guidance.initial_requested_direction_probability
        ),
        final_requested_direction_probability=take(
            guidance.final_requested_direction_probability
        ),
        final_minimum_road_clearance_m=take(guidance.final_minimum_road_clearance_m),
        final_road_query_complete=take(guidance.final_road_query_complete),
        final_pretarget_collision_margin_m=take(
            guidance.final_pretarget_collision_margin_m
        ),
        initial_execution_validity_probability=take(
            guidance.initial_execution_validity_probability
        ),
        final_execution_validity_probability=take(
            guidance.final_execution_validity_probability
        ),
        objective_history=guidance.objective_history,
    )


def guide_g10_against_nominal_planner(
    model: PlannerConditionedSetFlowWorldModelG9,
    context: G8WorldContext,
    native_round: G9NativeRound,
    *,
    ego_size_m: Tensor,
    attacker_size_m: Tensor,
    target_contact_steps: Tensor,
    steps: int = 32,
) -> G10NominalContactRound:
    """Warm-start the game with exact geometry against the native nominal path.

    This is not an outcome oracle. ``context.planner_probe`` was measured before
    any attack, so the stage cannot see whether a proposed trajectory succeeds.
    Its role is to prevent early multi-actor acquisition from depending on an
    out-of-distribution learned response model before G10 replay exists.
    """

    if native_round.best_response is not None:
        raise ValueError("nominal guidance requires an unrefined G9 round")
    if target_contact_steps.ndim not in {2, 3}:
        raise ValueError("G10 target contact steps must have shape [B,8] or [B,8,J]")
    if tuple(target_contact_steps.shape[:2]) != tuple(native_round.requested_directions.shape):
        raise ValueError("G10 target contact steps must align with the eight-direction set")
    temporal_count = 1 if target_contact_steps.ndim == 2 else int(target_contact_steps.shape[2])
    if temporal_count <= 0:
        raise ValueError("G10 temporal contact set cannot be empty")
    batch, directions, horizon, state_dim = native_round.trajectories.shape
    expanded_seeds = (
        native_round.trajectories[:, :, None]
        .expand(-1, -1, temporal_count, -1, -1)
        .reshape(batch, directions * temporal_count, horizon, state_dim)
    )
    expanded_directions = (
        native_round.requested_directions[:, :, None]
        .expand(-1, -1, temporal_count)
        .reshape(batch, directions * temporal_count)
    )
    expanded_contact_steps = target_contact_steps.reshape(
        batch, directions * temporal_count
    )
    all_guidance = refine_g8_flow_candidates(
        model,  # type: ignore[arg-type]
        context,
        expanded_seeds,
        expanded_directions,
        ego_size_m=ego_size_m,
        attacker_size_m=attacker_size_m,
        target_contact_steps=expanded_contact_steps,
        config=G8GuidanceConfig(
            steps=steps,
            learning_rate=0.12,
            maximum_control_logit_residual=8.0,
            collision_weight=2.0,
            target_contact_weight=48.0,
            target_position_weight=12.0,
            direction_weight=20.0,
            pretarget_collision_weight=12.0,
            road_weight=64.0,
            flow_prior_weight=0.005,
            response_source="nominal_probe",
            optimization_start="flow",
        ),
    )
    utility = all_guidance.final_target_collision_margin_m - (
        0.05 * all_guidance.final_target_position_error_m
    )
    accepted_utility = utility.masked_fill(~all_guidance.accepted, -torch.inf)
    grouped_accepted = accepted_utility.reshape(batch, directions, temporal_count)
    grouped_any = all_guidance.accepted.reshape(batch, directions, temporal_count).any(dim=-1)
    best_accepted = grouped_accepted.argmax(dim=-1)
    best_available = utility.reshape(batch, directions, temporal_count).argmax(dim=-1)
    selected = torch.where(grouped_any, best_accepted, best_available)
    guidance = _select_temporal_guidance(
        all_guidance,
        selected,
        temporal_count=temporal_count,
    )
    searched_steps = target_contact_steps.reshape(batch, directions, temporal_count)
    selected_steps = searched_steps.gather(-1, selected[..., None])[..., 0]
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
    )
    return G10NominalContactRound(
        native_round=G9NativeRound(
            portfolio=portfolio,
            predictions=predictions,
            best_response=None,
        ),
        guidance=guidance,
        temporal_guidance=all_guidance,
        searched_contact_steps=searched_steps,
        selected_contact_steps=selected_steps,
    )


def apply_g10_temporal_hard_guard(
    model: PlannerConditionedSetFlowWorldModelG9,
    context: G8WorldContext,
    contact_round: G10NominalContactRound,
    *,
    candidate_valid: Tensor,
    ego_size_m: Tensor,
    attacker_size_m: Tensor,
) -> G10NominalContactRound:
    """Resolve contact time after applying the outcome-blind native hard guard."""

    all_guidance = contact_round.temporal_guidance
    if tuple(candidate_valid.shape) != tuple(all_guidance.accepted.shape):
        raise ValueError("G10 temporal hard guard must align with all contact candidates")
    if candidate_valid.dtype != torch.bool or candidate_valid.device != all_guidance.accepted.device:
        raise ValueError("G10 temporal hard guard must be boolean on the guidance device")
    batch, directions, temporal_count = contact_round.searched_contact_steps.shape
    valid = candidate_valid.reshape(batch, directions, temporal_count)
    accepted = all_guidance.accepted.reshape(batch, directions, temporal_count)
    preferred = valid & accepted
    eligible = torch.where(preferred.any(dim=-1, keepdim=True), preferred, valid)
    utility = (
        all_guidance.final_target_collision_margin_m
        - 0.05 * all_guidance.final_target_position_error_m
    ).reshape(batch, directions, temporal_count)
    guarded_utility = utility.masked_fill(~eligible, -torch.inf)
    selected = torch.where(
        eligible.any(dim=-1),
        guarded_utility.argmax(dim=-1),
        utility.argmax(dim=-1),
    )
    guidance = _select_temporal_guidance(
        all_guidance,
        selected,
        temporal_count=temporal_count,
    )
    selected_steps = contact_round.searched_contact_steps.gather(
        -1, selected[..., None]
    )[..., 0]
    batch, slots, horizon, _ = guidance.candidates.shape
    anchors = context.attacker_anchor[:, None].expand(-1, slots, -1).reshape(-1, 4)
    controls = g8_control_targets_from_trajectory(
        anchors,
        guidance.candidates.reshape(-1, horizon, 4),
        config=model.dynamics,
    ).reshape(batch, slots, horizon, 2)
    portfolio = replace(
        contact_round.native_round.portfolio,
        trajectories=guidance.candidates,
        control_logits=controls,
    )
    predictions = model.predict_outcomes(
        context,
        guidance.candidates,
        ego_size_m=ego_size_m,
        attacker_size_m=attacker_size_m,
    )
    return G10NominalContactRound(
        native_round=G9NativeRound(
            portfolio=portfolio,
            predictions=predictions,
            best_response=None,
        ),
        guidance=guidance,
        temporal_guidance=all_guidance,
        searched_contact_steps=contact_round.searched_contact_steps,
        selected_contact_steps=selected_steps,
    )


__all__ = [
    "G10NominalContactRound",
    "apply_g10_temporal_hard_guard",
    "guide_g10_against_nominal_planner",
]
