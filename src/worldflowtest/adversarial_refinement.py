"""Differentiable GPU refinement of realistic Flow-Matching attack seeds.

The refiner optimizes bounded acceleration and yaw-rate residuals rather than
free Cartesian waypoints.  Every intermediate trajectory is integrated from
the live tester state with acceleration, jerk, speed, and yaw-rate limits.
Flow remains the proposal prior; refinement only searches the local reachable
neighbourhood for a higher planner-response OBB collision margin while
penalizing road departure and deviation from the generated seed.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Real

import torch
import torch.nn.functional as F
from torch import Tensor

from .drivable_sdf import CachedDrivableSDF, query_sdf_footprints
from .gpu_feasibility import (
    GPUFeasibilityConfig,
    evaluate_anchored_gpu_feasibility,
)
from .vehicle_geometry import aligned_obb_sat

EgoResponsePredictor = Callable[[Tensor], Tensor]


@dataclass(frozen=True)
class AdversarialRefinementConfig:
    """Numerical and physical contract for local Flow-seed refinement."""

    steps: int = 32
    learning_rate: float = 0.10
    max_speed_mps: float = 44.0
    max_acceleration_mps2: float = 6.5
    max_deceleration_mps2: float = 9.0
    max_jerk_mps3: float = 14.0
    max_yaw_rate_rps: float = 1.1
    max_lateral_acceleration_mps2: float = 8.0
    max_lateral_jerk_mps3: float = 20.0
    control_limit_safety_factor: float = 0.995
    max_acceleration_residual_mps2: float = 4.0
    max_yaw_rate_residual_rps: float = 0.7
    collision_soft_temperature_m: float = 0.20
    time_softmax_temperature_m: float = 0.20
    minimum_attacker_road_clearance_m: float = 0.10
    road_soft_temperature_m: float = 0.20
    road_penalty_weight: float = 8.0
    collision_objective_weight: float = 4.0
    flow_prior_weight: float = 0.005
    plausibility_weight: float = 0.01
    kinematic_barrier_weight: float = 8.0
    kinematic_barrier_temperature: float = 0.20
    minimum_margin_improvement_m: float = 0.10
    gradient_clip_norm: float = 10.0

    def __post_init__(self) -> None:
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps <= 0:
            raise ValueError("steps must be a positive integer")
        values = {
            name: value
            for name, value in vars(self).items()
            if name != "steps"
        }
        if not all(
            isinstance(value, Real)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            for value in values.values()
        ):
            raise TypeError("all refinement values must be finite real numbers")
        positive = set(values).difference({"minimum_margin_improvement_m"})
        if any(float(values[name]) <= 0.0 for name in positive):
            raise ValueError("refinement scales, limits, and weights must be positive")
        if self.minimum_margin_improvement_m < 0.0:
            raise ValueError("minimum_margin_improvement_m must be non-negative")
        if self.minimum_attacker_road_clearance_m < 0.0:
            raise ValueError("minimum_attacker_road_clearance_m must be non-negative")
        if not 0.0 < self.control_limit_safety_factor <= 1.0:
            raise ValueError("control_limit_safety_factor must lie in (0,1]")


@dataclass(frozen=True)
class AdversarialRefinementResult:
    """Refined candidates and same-device audit evidence."""

    candidates: Tensor
    refined_candidates: Tensor
    accepted: Tensor
    initial_soft_collision_margin_m: Tensor
    refined_soft_collision_margin_m: Tensor
    final_soft_collision_margin_m: Tensor
    refined_minimum_road_clearance_m: Tensor
    refined_kinematically_valid: Tensor
    refined_feasibility_reason_codes: Tensor
    refined_onroad: Tensor
    objective_history: tuple[float, ...]


def _validate_inputs(
    flow_candidates: Tensor,
    anchor_state: Tensor,
    dt: float,
    geometry: CachedDrivableSDF,
) -> None:
    if not isinstance(flow_candidates, Tensor):
        raise TypeError("flow_candidates must be a torch.Tensor")
    if flow_candidates.ndim != 3 or flow_candidates.shape[-1] != 4:
        raise ValueError("flow_candidates must have shape [K,T,4]")
    if not flow_candidates.is_floating_point() or not torch.isfinite(flow_candidates).all():
        raise ValueError("flow_candidates must contain finite floating-point states")
    if not isinstance(anchor_state, Tensor) or tuple(anchor_state.shape) != (4,):
        raise ValueError("anchor_state must be a tensor with shape [4]")
    if anchor_state.device != flow_candidates.device or not anchor_state.is_floating_point():
        raise ValueError("anchor_state and flow_candidates must share device/float type")
    if not torch.isfinite(anchor_state).all():
        raise ValueError("anchor_state must contain finite values")
    if not isinstance(dt, Real) or isinstance(dt, bool) or not math.isfinite(float(dt)) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not isinstance(geometry, CachedDrivableSDF) or geometry.batch_size != 1:
        raise ValueError("drivable_sdf must contain exactly one scene")
    if geometry.device != flow_candidates.device:
        raise ValueError("drivable_sdf and candidates must share a device")


def _base_controls(
    candidates: Tensor,
    anchor: Tensor,
    *,
    dt: float,
    config: AdversarialRefinementConfig,
) -> tuple[Tensor, Tensor]:
    previous_speed = torch.cat(
        (anchor[2].expand(candidates.shape[0], 1), candidates[:, :-1, 2]), dim=1
    )
    acceleration = ((candidates[..., 2] - previous_speed) / dt).clamp(
        -config.max_deceleration_mps2, config.max_acceleration_mps2
    )
    previous_yaw = torch.cat(
        (anchor[3].expand(candidates.shape[0], 1), candidates[:, :-1, 3]), dim=1
    )
    yaw_delta = candidates[..., 3] - previous_yaw
    yaw_rate = (torch.atan2(yaw_delta.sin(), yaw_delta.cos()) / dt).clamp(
        -config.max_yaw_rate_rps, config.max_yaw_rate_rps
    )
    return acceleration, yaw_rate


def _integrate_controls(
    anchor: Tensor,
    base_acceleration: Tensor,
    base_yaw_rate: Tensor,
    acceleration_residual: Tensor,
    yaw_rate_residual: Tensor,
    *,
    previous_acceleration: float,
    dt: float,
    config: AdversarialRefinementConfig,
) -> Tensor:
    count, horizon = base_acceleration.shape
    position = anchor[:2].expand(count, -1)
    speed = anchor[2].expand(count)
    yaw = anchor[3].expand(count)
    acceleration_limit = (
        config.max_acceleration_mps2 * config.control_limit_safety_factor
    )
    deceleration_limit = (
        config.max_deceleration_mps2 * config.control_limit_safety_factor
    )
    yaw_rate_limit = config.max_yaw_rate_rps * config.control_limit_safety_factor
    lateral_acceleration_limit = (
        config.max_lateral_acceleration_mps2 * config.control_limit_safety_factor
    )
    speed_limit = config.max_speed_mps * config.control_limit_safety_factor
    acceleration = torch.full_like(speed, float(previous_acceleration)).clamp(
        -deceleration_limit, acceleration_limit
    )
    states: list[Tensor] = []
    maximum_jerk_step = (
        config.max_jerk_mps3 * config.control_limit_safety_factor * dt
    )
    maximum_lateral_jerk_step = (
        config.max_lateral_jerk_mps3 * config.control_limit_safety_factor * dt
    )
    # The Flow projector uses the same zero-lateral-acceleration anchor.  Keep
    # refinement's first control interval inside that frozen physical contract
    # instead of leaving the anchor-to-first-state jerk unconstrained.
    previous_lateral_acceleration = torch.zeros_like(speed)
    for step in range(horizon):
        desired_acceleration = (
            base_acceleration[:, step]
            + config.max_acceleration_residual_mps2
            * torch.tanh(acceleration_residual[:, step])
        ).clamp(-deceleration_limit, acceleration_limit)
        next_acceleration = torch.maximum(
            torch.minimum(desired_acceleration, acceleration + maximum_jerk_step),
            acceleration - maximum_jerk_step,
        )
        next_speed = (speed + next_acceleration * dt).clamp(0.0, speed_limit)
        desired_yaw_rate = (
            base_yaw_rate[:, step]
            + config.max_yaw_rate_residual_rps * torch.tanh(yaw_rate_residual[:, step])
        ).clamp(-yaw_rate_limit, yaw_rate_limit)
        midpoint_speed = 0.5 * (speed + next_speed)
        lateral_acceleration = (midpoint_speed * desired_yaw_rate).clamp(
            -lateral_acceleration_limit,
            lateral_acceleration_limit,
        )
        lateral_acceleration = torch.maximum(
            torch.minimum(
                lateral_acceleration,
                previous_lateral_acceleration + maximum_lateral_jerk_step,
            ),
            previous_lateral_acceleration - maximum_lateral_jerk_step,
        )
        yaw_rate = torch.where(
            midpoint_speed > 1e-6,
            lateral_acceleration / midpoint_speed.clamp_min(1e-6),
            torch.zeros_like(lateral_acceleration),
        )
        next_yaw_unwrapped = yaw + yaw_rate * dt
        next_yaw = torch.atan2(next_yaw_unwrapped.sin(), next_yaw_unwrapped.cos())
        midpoint_yaw = yaw + 0.5 * yaw_rate * dt
        distance = 0.5 * (speed + next_speed) * dt
        next_position = position + torch.stack(
            (distance * midpoint_yaw.cos(), distance * midpoint_yaw.sin()), dim=-1
        )
        states.append(
            torch.cat((next_position, next_speed[:, None], next_yaw[:, None]), dim=-1)
        )
        position = next_position
        speed = next_speed
        yaw = next_yaw
        acceleration = next_acceleration
        previous_lateral_acceleration = lateral_acceleration
    return torch.stack(states, dim=1)


def _collision_utility(
    candidates: Tensor,
    ego_response: Tensor,
    *,
    ego_size_m: Tensor,
    attacker_size_m: Tensor,
    config: AdversarialRefinementConfig,
) -> Tensor:
    if tuple(ego_response.shape) != tuple(candidates.shape):
        raise ValueError("ego response predictor must return [K,T,4]")
    obb = aligned_obb_sat(
        ego_response[None, None],
        candidates[None],
        ego_length=ego_size_m[0],
        ego_width=ego_size_m[1],
        attack_length=attacker_size_m[0],
        attack_width=attacker_size_m[1],
        soft_temperature=config.collision_soft_temperature_m,
    )
    margins = obb.soft_collision_margin_m if hasattr(obb, "soft_collision_margin_m") else obb.soft_collision_margin
    margins = margins[0, 0]
    tau = config.time_softmax_temperature_m
    return tau * torch.logsumexp(margins / tau, dim=-1)


def _flow_prior_cost(candidates: Tensor, seeds: Tensor) -> Tensor:
    position = ((candidates[..., :2] - seeds[..., :2]) / 5.0).square().mean(dim=(-1, -2))
    speed = ((candidates[..., 2] - seeds[..., 2]) / 5.0).square().mean(dim=-1)
    yaw_delta = candidates[..., 3] - seeds[..., 3]
    yaw = (torch.atan2(yaw_delta.sin(), yaw_delta.cos()) / 0.5).square().mean(dim=-1)
    return (position + speed + yaw) / 3.0


def _kinematic_barrier_cost(
    candidates: Tensor,
    *,
    dt: float,
    config: AdversarialRefinementConfig,
) -> Tensor:
    """Smoothly repel trajectories from the interior hard-control limits."""

    speed = candidates[..., 2]
    acceleration = torch.diff(speed, dim=-1) / dt
    jerk = torch.diff(acceleration, dim=-1) / dt
    yaw_delta = torch.diff(candidates[..., 3], dim=-1)
    yaw_rate = torch.atan2(yaw_delta.sin(), yaw_delta.cos()) / dt
    midpoint_speed = 0.5 * (speed[..., :-1] + speed[..., 1:])
    lateral_acceleration = midpoint_speed * yaw_rate
    lateral_jerk = torch.diff(lateral_acceleration, dim=-1) / dt
    temperature = config.kinematic_barrier_temperature
    safety = config.control_limit_safety_factor

    def upper(values: Tensor, limit: float) -> Tensor:
        if values.shape[-1] == 0:
            return torch.zeros(
                values.shape[:-1], device=values.device, dtype=values.dtype
            )
        violation = F.softplus((values.abs() - limit * safety) / temperature)
        return (violation * temperature).square().mean(dim=-1)

    acceleration_high = F.softplus(
        (acceleration - config.max_acceleration_mps2 * safety) / temperature
    ) * temperature
    deceleration_high = F.softplus(
        (-acceleration - config.max_deceleration_mps2 * safety) / temperature
    ) * temperature
    acceleration_cost = (
        acceleration_high.square() + deceleration_high.square()
    ).mean(dim=-1)
    jerk_cost = upper(jerk, config.max_jerk_mps3)
    yaw_rate_cost = upper(yaw_rate, config.max_yaw_rate_rps)
    lateral_acceleration_cost = upper(
        lateral_acceleration, config.max_lateral_acceleration_mps2
    )
    lateral_jerk_cost = upper(lateral_jerk, config.max_lateral_jerk_mps3)
    speed_high = F.softplus(
        (speed - config.max_speed_mps * safety) / temperature
    ) * temperature
    speed_low = F.softplus(-speed / temperature) * temperature
    speed_cost = (speed_high.square() + speed_low.square()).mean(dim=-1)
    return (
        acceleration_cost
        + jerk_cost
        + yaw_rate_cost
        + lateral_acceleration_cost
        + lateral_jerk_cost
        + speed_cost
    ) / 6.0


def refine_flow_candidates(
    flow_candidates: Tensor,
    *,
    anchor_state: Tensor,
    previous_acceleration_mps2: float,
    dt: float,
    ego_response_predictor: EgoResponsePredictor,
    drivable_sdf: CachedDrivableSDF,
    ego_size_m: Tensor,
    attacker_size_m: Tensor,
    config: AdversarialRefinementConfig | None = None,
) -> AdversarialRefinementResult:
    """Locally optimize Flow seeds and retain only safe, improved refinements."""

    cfg = config or AdversarialRefinementConfig()
    _validate_inputs(flow_candidates, anchor_state, dt, drivable_sdf)
    for value, name in ((ego_size_m, "ego_size_m"), (attacker_size_m, "attacker_size_m")):
        if not isinstance(value, Tensor) or tuple(value.shape) != (2,):
            raise ValueError(f"{name} must have shape [2]")
        if value.device != flow_candidates.device or not torch.all(torch.isfinite(value) & (value > 0)):
            raise ValueError(f"{name} must contain finite positive values on the candidate device")
    if not callable(ego_response_predictor):
        raise TypeError("ego_response_predictor must be callable")
    if not math.isfinite(float(previous_acceleration_mps2)):
        raise ValueError("previous_acceleration_mps2 must be finite")

    seeds = flow_candidates.detach().float()
    anchor = anchor_state.detach().float()
    base_acceleration, base_yaw_rate = _base_controls(seeds, anchor, dt=dt, config=cfg)
    acceleration_residual = torch.zeros_like(base_acceleration, requires_grad=True)
    yaw_rate_residual = torch.zeros_like(base_yaw_rate, requires_grad=True)
    optimizer = torch.optim.Adam(
        (acceleration_residual, yaw_rate_residual), lr=cfg.learning_rate
    )
    feasibility_config = GPUFeasibilityConfig(
        max_speed_mps=cfg.max_speed_mps,
        max_acceleration_mps2=cfg.max_acceleration_mps2,
        max_deceleration_mps2=cfg.max_deceleration_mps2,
        max_jerk_mps3=cfg.max_jerk_mps3,
        max_yaw_rate_rps=cfg.max_yaw_rate_rps,
        max_lateral_acceleration_mps2=cfg.max_lateral_acceleration_mps2,
        max_lateral_jerk_mps3=cfg.max_lateral_jerk_mps3,
    )
    clipped_previous_acceleration = max(
        -cfg.max_deceleration_mps2 * cfg.control_limit_safety_factor,
        min(
            cfg.max_acceleration_mps2 * cfg.control_limit_safety_factor,
            float(previous_acceleration_mps2),
        ),
    )

    with torch.no_grad():
        initial_ego = ego_response_predictor(seeds)
        initial_utility = _collision_utility(
            seeds,
            initial_ego,
            ego_size_m=ego_size_m,
            attacker_size_m=attacker_size_m,
            config=cfg,
        )

    history: list[float] = []
    for _ in range(cfg.steps):
        optimizer.zero_grad(set_to_none=True)
        candidates = _integrate_controls(
            anchor,
            base_acceleration,
            base_yaw_rate,
            acceleration_residual,
            yaw_rate_residual,
            previous_acceleration=previous_acceleration_mps2,
            dt=float(dt),
            config=cfg,
        )
        ego_response = ego_response_predictor(candidates)
        collision_utility = _collision_utility(
            candidates,
            ego_response,
            ego_size_m=ego_size_m,
            attacker_size_m=attacker_size_m,
            config=cfg,
        )
        road = query_sdf_footprints(
            drivable_sdf,
            candidates[None],
            length_m=attacker_size_m[0],
            width_m=attacker_size_m[1],
        )
        # An SDF coverage miss is unknown, not an infinitely severe road
        # violation.  The old ``-inf`` sentinel made one uncovered candidate
        # poison the mean objective for an entire 512-candidate bank.  Give
        # unknown samples zero road-gradient here; the final ``road.valid``
        # mask still rejects them from the refinement acceptance decision and
        # native MetaDrive evidence remains the off-road authority.
        road_distance = torch.where(
            road.valid,
            road.minimum_signed_distance_m,
            torch.full_like(
                road.minimum_signed_distance_m,
                cfg.minimum_attacker_road_clearance_m
                + 20.0 * cfg.road_soft_temperature_m,
            ),
        )
        road_shortfall = F.softplus(
            (
                cfg.minimum_attacker_road_clearance_m
                - road_distance[0]
            )
            / cfg.road_soft_temperature_m
        ) * cfg.road_soft_temperature_m
        road_cost = road_shortfall.square().mean(dim=-1)
        feasibility = evaluate_anchored_gpu_feasibility(
            candidates[None],
            float(dt),
            anchor_states=anchor,
            previous_acceleration_mps2=clipped_previous_acceleration,
            config=feasibility_config,
        )
        prior_cost = _flow_prior_cost(candidates, seeds)
        kinematic_barrier = _kinematic_barrier_cost(
            candidates, dt=float(dt), config=cfg
        )
        per_candidate_loss = (
            -cfg.collision_objective_weight * collision_utility
            + cfg.road_penalty_weight * road_cost
            + cfg.flow_prior_weight * prior_cost
            + cfg.plausibility_weight * feasibility.cost[0]
            + cfg.kinematic_barrier_weight * kinematic_barrier
        )
        loss = per_candidate_loss.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("adversarial refinement objective became non-finite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            (acceleration_residual, yaw_rate_residual), cfg.gradient_clip_norm
        )
        optimizer.step()
        history.append(float(loss.detach().cpu()))

    with torch.no_grad():
        refined = _integrate_controls(
            anchor,
            base_acceleration,
            base_yaw_rate,
            acceleration_residual,
            yaw_rate_residual,
            previous_acceleration=previous_acceleration_mps2,
            dt=float(dt),
            config=cfg,
        )
        refined_ego = ego_response_predictor(refined)
        refined_utility = _collision_utility(
            refined,
            refined_ego,
            ego_size_m=ego_size_m,
            attacker_size_m=attacker_size_m,
            config=cfg,
        )
        road = query_sdf_footprints(
            drivable_sdf,
            refined[None],
            length_m=attacker_size_m[0],
            width_m=attacker_size_m[1],
        )
        minimum_clearance = road.minimum_signed_distance_m[0].amin(dim=-1)
        onroad = road.valid[0].all(dim=-1) & (
            minimum_clearance >= -cfg.minimum_attacker_road_clearance_m
        )
        feasibility = evaluate_anchored_gpu_feasibility(
            refined[None],
            float(dt),
            anchor_states=anchor,
            previous_acceleration_mps2=clipped_previous_acceleration,
            config=feasibility_config,
        )
        improvement = refined_utility - initial_utility
        accepted = (
            feasibility.valid[0]
            & onroad
            & torch.isfinite(refined).all(dim=(-1, -2))
            & (improvement >= cfg.minimum_margin_improvement_m)
        )
        final = torch.where(accepted[:, None, None], refined, seeds)
        final_utility = torch.where(accepted, refined_utility, initial_utility)

    return AdversarialRefinementResult(
        candidates=final,
        refined_candidates=refined,
        accepted=accepted,
        initial_soft_collision_margin_m=initial_utility,
        refined_soft_collision_margin_m=refined_utility,
        final_soft_collision_margin_m=final_utility,
        refined_minimum_road_clearance_m=minimum_clearance,
        refined_kinematically_valid=feasibility.valid[0],
        refined_feasibility_reason_codes=feasibility.reason_codes[0],
        refined_onroad=onroad,
        objective_history=tuple(history),
    )


__all__ = [
    "AdversarialRefinementConfig",
    "AdversarialRefinementResult",
    "EgoResponsePredictor",
    "refine_flow_candidates",
]
