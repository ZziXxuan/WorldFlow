"""Factual Flow conditions and explicit measured-boundary training support.

Rows and native labels are never removed or rewritten. Successful control
imitation has a different support mask from response/outcome supervision.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from ..g8.dynamics import (
    G8DynamicsConfig,
    g8_control_targets_from_trajectory,
    g8_motion_measurements,
    integrate_g8_control_logits,
)

TRAINING_CONTRACT = "native_row_ttc_measured_boundary_cost_to_k8_v1"


def remaining_coverage_targets(covered: Tensor) -> tuple[int, ...]:
    if covered.shape != (8,) or covered.dtype != torch.bool:
        raise ValueError("covered must be boolean [8]")
    return tuple(range(int(covered.sum()) + 1, 9))


def sample_coverage_state(*, generator: torch.Generator, device: torch.device) -> Tensor:
    # Include seven-discovered states: the last missing mode is a training task.
    count = int(torch.randint(0, 8, (), generator=generator, device=device))
    covered = torch.zeros(8, dtype=torch.bool, device=device)
    covered[torch.randperm(8, generator=generator, device=device)[:count]] = True
    return covered


@torch.no_grad()
def boundary_support(
    anchor: Tensor,
    longitudinal: Tensor,
    lateral: Tensor,
    dynamics: G8DynamicsConfig,
    speed_cap: Tensor | None = None,
) -> Tensor:
    """Ask the production integrator about each *actual* first-control interval.

    A single incompatible actor must not invalidate every other actor in a set.
    This precomputed mask does not change history or fabricate successful paths.
    """
    supported = []
    for row in range(len(anchor)):
        try:
            integrate_g8_control_logits(
                anchor[row : row + 1],
                longitudinal[row : row + 1],
                lateral[row : row + 1],
                anchor.new_zeros((1, 1, 2)),
                config=dynamics,
                scene_speed_cap_mps=None if speed_cap is None else speed_cap[row : row + 1],
            )
        except ValueError as error:
            if "cannot satisfy" not in str(error) and "physical ceiling" not in str(error):
                raise
            supported.append(False)
        else:
            supported.append(True)
    return torch.tensor(supported, dtype=torch.bool, device=anchor.device)


def measured_history_boundary(
    data: Mapping[str, Tensor],
    dynamics: G8DynamicsConfig,
) -> tuple[Tensor, Tensor, Tensor]:
    history, mask = data["attacker_history"], data["attacker_history_mask"]
    if history.ndim != 3 or history.shape[-1] != 4 or mask.shape != history.shape[:2]:
        raise ValueError("history and mask must be [N,H,4] and [N,H]")
    if mask.dtype != torch.bool or bool((mask.sum(-1) < 2).any()):
        raise ValueError("each factual history needs two valid states")
    steps = torch.arange(history.shape[1], device=history.device).expand_as(mask)
    last = torch.where(mask, steps, -1).amax(-1)
    prior = torch.where(mask & (steps < last[:, None]), steps, -1).amax(-1)
    rows = torch.arange(len(history), device=history.device)
    anchor, previous = history[rows, last].float(), history[rows, prior].float()
    elapsed = (last - prior).float() * dynamics.dt_seconds
    longitudinal = (anchor[:, 2] - previous[:, 2]) / elapsed
    yaw = torch.atan2(
        torch.sin(anchor[:, 3] - previous[:, 3]), torch.cos(anchor[:, 3] - previous[:, 3])
    )
    lateral = 0.5 * (anchor[:, 2] + previous[:, 2]) * yaw / elapsed
    return anchor, longitudinal, lateral


@torch.no_grad()
def training_support(
    data: Mapping[str, Tensor],
    dynamics: G8DynamicsConfig,
    minimum_response_s: float = 0.8,
) -> dict[str, Tensor]:
    anchor, longitudinal, lateral = measured_history_boundary(data, dynamics)
    initial = boundary_support(anchor, longitudinal, lateral, dynamics)
    future = data["attack_future"].float()
    observed = data["attack_future_mask"] & data["ego_future_mask"]
    measured = g8_motion_measurements(
        anchor,
        future,
        previous_longitudinal_acceleration_mps2=longitudinal,
        previous_lateral_acceleration_mps2=lateral,
        dt_seconds=dynamics.dt_seconds,
    )
    s = dynamics.control_limit_safety_factor
    # Float32 finite-difference tolerances, not changes to the physical envelope.
    acc_atol, jerk_atol, yaw_atol = 0.002, 0.002, 0.0002
    controls = (
        (measured.longitudinal_acceleration_mps2 <= dynamics.max_acceleration_mps2 * s + acc_atol)
        & (
            measured.longitudinal_acceleration_mps2
            >= -dynamics.max_deceleration_mps2 * s - acc_atol
        )
        & (
            measured.longitudinal_jerk_mps3.abs()
            <= dynamics.max_longitudinal_jerk_mps3 * s + jerk_atol
        )
        & (
            measured.lateral_acceleration_mps2.abs()
            <= dynamics.max_lateral_acceleration_mps2 * s + acc_atol
        )
        & (measured.lateral_jerk_mps3.abs() <= dynamics.max_lateral_jerk_mps3 * s + jerk_atol)
        & (measured.yaw_rate_rps.abs() <= dynamics.low_speed_max_yaw_rate_rps * s + yaw_atol)
        & (future[..., 2] >= 0)
        & (future[..., 2] <= dynamics.absolute_max_speed_mps + 1e-5)
        & torch.isfinite(future).all(-1)
    )
    positive = (
        (data["collision_target"] > 0.5)
        & data["collision_mask"]
        & data["collision_direction_mask"]
        & data["collision_direction_reliable"]
        & (data["execution_valid_target"] > 0.5)
        & data["execution_valid_mask"]
        & data["offroad_mask"]
        & (data["offroad_target"] <= 0.5)
        & data["ttc_mask"]
        & (data["ttc_target_s"] >= minimum_response_s)
        & (data["ttc_target_s"] <= observed.sum(-1) * dynamics.dt_seconds + 1e-5)
    )
    return {
        "generation_boundary_supported": initial,
        "native_positive_flow_target": positive,
        "flow_supervision_supported": positive & initial & (controls | ~observed).all(-1),
    }


def factual_flow_loss(
    model: Any,
    data: Mapping[str, Tensor],
    context: Any,
    packet: Any,
    covered: Tensor,
    generator: torch.Generator,
    budget: int,
) -> tuple[Tensor, Tensor]:
    """Fit real row/actor/direction/TTC pairs, independently of approximate edges."""
    from .model import index_context

    candidates = [r for r in packet.rows if bool(data["flow_supervision_supported"][r])]
    zero = model.set_flow.output[-1].weight.sum() * 0
    if not candidates:
        return zero, zero
    # One factual sample per actor/direction, with its OWN context (not another
    # row used as that actor's representative). All samples remain in the data.
    order = torch.randperm(len(candidates), generator=generator, device=context.condition.device)
    selected: dict[tuple[str, int], int] = {}
    for position in order.tolist():
        row = candidates[position]
        key = (packet.actor_by_row[row], int(data["collision_direction_target"][row]))
        selected.setdefault(key, row)
    rows = torch.tensor(list(selected.values()), device=context.condition.device)
    ctx = index_context(context, rows)
    directions = data["collision_direction_target"][rows].long()
    actual_ttc = data["ttc_target_s"][rows].float()
    predicted = model.bound_conditions(ctx, directions, covered, budget)
    conditions = model.bound_conditions(ctx, directions, covered, budget, ttc=actual_ttc)
    target = g8_control_targets_from_trajectory(
        ctx.attacker_anchor,
        data["attack_future"][rows],
        config=model.dynamics,
    )
    temporal = data["attack_future_mask"][rows] & data["ego_future_mask"][rows]
    time = torch.rand((), generator=generator, device=rows.device)
    noise = torch.randn(target.shape, generator=generator, device=rows.device)
    state = model.state_embedding(covered, budget)
    loss = zero
    for expert, field in enumerate((model.set_flow, model.repair_set_flow)):
        residual = target - (conditions.control_prior_logits[:, 0] if expert else 0)
        point = (1 - time) * noise + time * residual
        velocity = field.bound(point, time, ctx.condition, conditions, state)
        error = (velocity - (residual - noise)).float().square().mean(-1)
        loss = loss + torch.where(temporal, error, 0.0).sum() / temporal.sum().clamp_min(1)
    # Observed TTC conditions the factual flow; the inference TTC head learns
    # that same observed target rather than moving the factual label itself.
    ttc_loss = F.smooth_l1_loss(predicted.desired_ttc_seconds[:, 0].float(), actual_ttc)
    return loss / 2, ttc_loss
