"""Road-first recovery for external-domain Flow candidate trajectories.

Flow Matching supplies diverse attack priors, but a domain shift from the
training map to nuPlan/nuScenes can place much of a sampled trajectory outside
the local drivable union.  Collision-seeking refinement cannot repair that
reliably when road loss is averaged over time.  This module first optimizes
absolute, jerk-limited controls against a worst-step footprint road barrier,
then exposes a strict hard feasibility mask.  It does not use planner failures
or attack outcomes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import torch
import torch.nn.functional as F
from torch import Tensor

from .adversarial_refinement import AdversarialRefinementConfig, _base_controls
from .drivable_sdf import CachedDrivableSDF, query_sdf_footprints
from .gpu_feasibility import GPUFeasibilityConfig, evaluate_anchored_gpu_feasibility
from .viable_control_integration import integrate_anchored_viable_controls


@dataclass(frozen=True)
class RoadFeasibleRecoveryConfig:
    """Outcome-blind optimizer settings for one candidate bank."""

    steps: int = 80
    learning_rate: float = 0.08
    road_barrier_weight: float = 256.0
    worst_step_weight: float = 1.0
    flow_prior_weight: float = 0.002
    control_smoothness_weight: float = 0.002
    gradient_clip_norm_per_candidate: float = 10.0
    invalid_coverage_shortfall_m: float = 8.0

    def __post_init__(self) -> None:
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps <= 0:
            raise ValueError("steps must be a positive integer")
        for name, value in vars(self).items():
            if name == "steps":
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class RoadFeasibleRecoveryResult:
    """Recovered trajectories and strict before/after evidence."""

    candidates: Tensor
    original_onroad: Tensor
    original_minimum_clearance_m: Tensor
    recovered_onroad: Tensor
    recovered_minimum_clearance_m: Tensor
    recovered_kinematically_valid: Tensor
    recovered_feasibility_reason_codes: Tensor
    objective_history: tuple[float, ...]


def _validate(
    candidates: Tensor,
    anchor: Tensor,
    previous_acceleration_mps2: float,
    dt: float,
    sdf: CachedDrivableSDF,
    attacker_size_m: Tensor,
) -> None:
    if not isinstance(candidates, Tensor) or candidates.ndim != 3:
        raise ValueError("candidates must have shape [K,T,4]")
    if candidates.shape[-1] != 4 or not candidates.is_floating_point():
        raise ValueError("candidates must be floating point [K,T,4]")
    if not torch.isfinite(candidates).all():
        raise ValueError("candidates must be finite")
    if not isinstance(anchor, Tensor) or tuple(anchor.shape) != (4,):
        raise ValueError("anchor must have shape [4]")
    if anchor.device != candidates.device or not anchor.is_floating_point():
        raise ValueError("anchor and candidates must share device/float type")
    if not isinstance(attacker_size_m, Tensor) or tuple(attacker_size_m.shape) != (2,):
        raise ValueError("attacker_size_m must have shape [2]")
    if attacker_size_m.device != candidates.device or not torch.all(
        torch.isfinite(attacker_size_m) & (attacker_size_m > 0)
    ):
        raise ValueError("attacker dimensions must be finite and positive")
    if not isinstance(sdf, CachedDrivableSDF) or sdf.batch_size != 1:
        raise ValueError("drivable_sdf must contain exactly one scene")
    if sdf.device != candidates.device:
        raise ValueError("drivable_sdf and candidates must share a device")
    for name, value in (
        ("previous_acceleration_mps2", previous_acceleration_mps2),
        ("dt", dt),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"{name} must be finite")
    if dt <= 0.0:
        raise ValueError("dt must be positive")


def _feasibility_config(config: AdversarialRefinementConfig) -> GPUFeasibilityConfig:
    return GPUFeasibilityConfig(
        max_speed_mps=config.max_speed_mps,
        max_acceleration_mps2=config.max_acceleration_mps2,
        max_deceleration_mps2=config.max_deceleration_mps2,
        max_jerk_mps3=config.max_jerk_mps3,
        max_yaw_rate_rps=config.max_yaw_rate_rps,
        max_lateral_acceleration_mps2=config.max_lateral_acceleration_mps2,
        max_lateral_jerk_mps3=config.max_lateral_jerk_mps3,
    )


def _road_evidence(
    candidates: Tensor,
    *,
    sdf: CachedDrivableSDF,
    attacker_size_m: Tensor,
    minimum_clearance_m: float,
) -> tuple[Tensor, Tensor, Tensor]:
    road = query_sdf_footprints(
        sdf,
        candidates[None],
        length_m=attacker_size_m[0],
        width_m=attacker_size_m[1],
    )
    clearance = road.minimum_signed_distance_m[0].amin(dim=-1)
    onroad = road.valid[0].all(dim=-1) & (clearance >= -minimum_clearance_m)
    return onroad, clearance, road.valid[0]


def _candidatewise_clip(
    acceleration_logits: Tensor, yaw_rate_logits: Tensor, maximum_norm: float
) -> None:
    gradients = (acceleration_logits.grad, yaw_rate_logits.grad)
    if any(value is None for value in gradients):
        raise RuntimeError("road recovery gradients are missing")
    acceleration_gradient = gradients[0]
    yaw_gradient = gradients[1]
    assert acceleration_gradient is not None and yaw_gradient is not None
    norm = torch.sqrt(
        acceleration_gradient.square().sum(dim=-1)
        + yaw_gradient.square().sum(dim=-1)
    ).clamp_min(1.0e-12)
    scale = (float(maximum_norm) / norm).clamp(max=1.0)
    acceleration_gradient.mul_(scale[:, None])
    yaw_gradient.mul_(scale[:, None])


def recover_road_feasible_candidates(
    flow_candidates: Tensor,
    *,
    anchor_state: Tensor,
    previous_acceleration_mps2: float,
    dt: float,
    drivable_sdf: CachedDrivableSDF,
    attacker_size_m: Tensor,
    physical_config: AdversarialRefinementConfig,
    recovery_config: RoadFeasibleRecoveryConfig | None = None,
) -> RoadFeasibleRecoveryResult:
    """Recover a diverse Flow bank using absolute viable controls.

    The optimization objective is soft and differentiable, but promotion is
    not: ``recovered_onroad`` requires every 3x3 footprint query at every step
    to be covered and inside the frozen clearance tolerance, and physical
    validity comes from the independent hard GPU feasibility evaluator.
    """

    cfg = recovery_config or RoadFeasibleRecoveryConfig()
    _validate(
        flow_candidates,
        anchor_state,
        previous_acceleration_mps2,
        dt,
        drivable_sdf,
        attacker_size_m,
    )
    if not isinstance(physical_config, AdversarialRefinementConfig):
        raise TypeError("physical_config must be AdversarialRefinementConfig")

    seeds = flow_candidates.detach().float()
    anchor = anchor_state.detach().float()
    original_onroad, original_clearance, _ = _road_evidence(
        seeds,
        sdf=drivable_sdf,
        attacker_size_m=attacker_size_m,
        minimum_clearance_m=physical_config.minimum_attacker_road_clearance_m,
    )
    base_acceleration, base_yaw_rate = _base_controls(
        seeds, anchor, dt=float(dt), config=physical_config
    )
    acceleration_scale = physical_config.max_acceleration_mps2
    yaw_rate_scale = physical_config.max_yaw_rate_rps
    acceleration_logits = torch.atanh(
        (base_acceleration / acceleration_scale).clamp(-0.95, 0.95)
    ).detach()
    yaw_rate_logits = torch.atanh(
        (base_yaw_rate / yaw_rate_scale).clamp(-0.95, 0.95)
    ).detach()
    acceleration_logits.requires_grad_(True)
    yaw_rate_logits.requires_grad_(True)
    optimizer = torch.optim.Adam(
        (acceleration_logits, yaw_rate_logits), lr=cfg.learning_rate
    )
    absolute_control_config = AdversarialRefinementConfig(
        **{
            **vars(physical_config),
            "max_acceleration_residual_mps2": acceleration_scale,
            "max_yaw_rate_residual_rps": yaw_rate_scale,
        }
    )
    zeros = torch.zeros_like(base_acceleration)
    history: list[float] = []
    for _ in range(cfg.steps):
        optimizer.zero_grad(set_to_none=True)
        candidates = integrate_anchored_viable_controls(
            anchor,
            zeros,
            zeros,
            acceleration_logits,
            yaw_rate_logits,
            previous_acceleration=previous_acceleration_mps2,
            dt=float(dt),
            config=absolute_control_config,
        )
        road = query_sdf_footprints(
            drivable_sdf,
            candidates[None],
            length_m=attacker_size_m[0],
            width_m=attacker_size_m[1],
        )
        minimum_distance = road.minimum_signed_distance_m[0]
        fail_closed_distance = torch.where(
            road.valid[0],
            minimum_distance,
            torch.full_like(
                minimum_distance,
                physical_config.minimum_attacker_road_clearance_m
                - cfg.invalid_coverage_shortfall_m,
            ),
        )
        temperature = physical_config.road_soft_temperature_m
        shortfall = F.softplus(
            (
                physical_config.minimum_attacker_road_clearance_m
                - fail_closed_distance
            )
            / temperature
        ) * temperature
        mean_barrier = shortfall.square().mean(dim=-1)
        worst_barrier = temperature * torch.logsumexp(
            shortfall / temperature, dim=-1
        )
        flow_prior = (
            (candidates[..., :2] - seeds[..., :2]).square().mean(dim=(-1, -2))
            + 0.1 * (candidates[..., 2] - seeds[..., 2]).square().mean(dim=-1)
            + 0.1
            * (
                torch.atan2(
                    torch.sin(candidates[..., 3] - seeds[..., 3]),
                    torch.cos(candidates[..., 3] - seeds[..., 3]),
                )
                .square()
                .mean(dim=-1)
            )
        )
        acceleration = acceleration_scale * torch.tanh(acceleration_logits)
        yaw_rate = yaw_rate_scale * torch.tanh(yaw_rate_logits)
        smoothness = (
            torch.diff(acceleration, dim=-1).square().mean(dim=-1)
            + torch.diff(yaw_rate, dim=-1).square().mean(dim=-1)
        )
        per_candidate = (
            cfg.road_barrier_weight
            * (mean_barrier + cfg.worst_step_weight * worst_barrier.square())
            + cfg.flow_prior_weight * flow_prior
            + cfg.control_smoothness_weight * smoothness
        )
        loss = per_candidate.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("road recovery objective became non-finite")
        loss.backward()
        _candidatewise_clip(
            acceleration_logits,
            yaw_rate_logits,
            cfg.gradient_clip_norm_per_candidate,
        )
        optimizer.step()
        history.append(float(loss.detach().cpu()))

    with torch.no_grad():
        recovered = integrate_anchored_viable_controls(
            anchor,
            zeros,
            zeros,
            acceleration_logits,
            yaw_rate_logits,
            previous_acceleration=previous_acceleration_mps2,
            dt=float(dt),
            config=absolute_control_config,
        )
        recovered_onroad, recovered_clearance, _ = _road_evidence(
            recovered,
            sdf=drivable_sdf,
            attacker_size_m=attacker_size_m,
            minimum_clearance_m=physical_config.minimum_attacker_road_clearance_m,
        )
        clipped_previous_acceleration = max(
            -physical_config.max_deceleration_mps2
            * physical_config.control_limit_safety_factor,
            min(
                physical_config.max_acceleration_mps2
                * physical_config.control_limit_safety_factor,
                float(previous_acceleration_mps2),
            ),
        )
        feasibility = evaluate_anchored_gpu_feasibility(
            recovered[None],
            float(dt),
            anchor_states=anchor,
            previous_acceleration_mps2=clipped_previous_acceleration,
            config=_feasibility_config(physical_config),
        )
    return RoadFeasibleRecoveryResult(
        candidates=recovered,
        original_onroad=original_onroad,
        original_minimum_clearance_m=original_clearance,
        recovered_onroad=recovered_onroad,
        recovered_minimum_clearance_m=recovered_clearance,
        recovered_kinematically_valid=feasibility.valid[0],
        recovered_feasibility_reason_codes=feasibility.reason_codes[0],
        objective_history=tuple(history),
    )


__all__ = [
    "RoadFeasibleRecoveryConfig",
    "RoadFeasibleRecoveryResult",
    "recover_road_feasible_candidates",
]
