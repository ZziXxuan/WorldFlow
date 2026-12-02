"""Vectorized kinematic feasibility checks for batched test trajectories.

The public entry point, :func:`evaluate_gpu_feasibility`, accepts candidate
states shaped ``[batch, candidate, time, 4]`` in ``[x, y, speed, yaw]`` order.
Every calculation stays on the candidates' device.  Hard masks are intended
for candidate rejection; the separate plausibility cost remains differentiable
and can therefore also be used as a training or ranking signal.

This module deliberately implements only vector kinematics.  Drivable-area
membership still requires an explicitly defined map/raster convention and is
not silently approximated by this fast path.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntFlag
from numbers import Real

import torch
from torch import Tensor


class FeasibilityReason(IntFlag):
    """Stable bit assignments for auditable candidate rejection reasons."""

    NONE = 0
    EMPTY_TRAJECTORY = 1 << 0
    NON_PREFIX_TIME_MASK = 1 << 1
    NON_FINITE_STATE = 1 << 2
    SPEED_BOUND = 1 << 3
    ACCELERATION_BOUND = 1 << 4
    JERK_BOUND = 1 << 5
    YAW_RATE_BOUND = 1 << 6
    LATERAL_ACCELERATION_BOUND = 1 << 7
    LATERAL_JERK_BOUND = 1 << 8
    CURVATURE_BOUND = 1 << 9


@dataclass(frozen=True)
class GPUFeasibilityConfig:
    """Kinematic limits and train-split motion scales for the fast path."""

    min_speed_mps: float = 0.0
    max_speed_mps: float = 45.0
    max_acceleration_mps2: float = 7.0
    max_deceleration_mps2: float = 9.0
    max_jerk_mps3: float = 15.0
    max_yaw_rate_rps: float = 1.2
    max_lateral_acceleration_mps2: float = 8.0
    # Absolute rejection guard. The Flow projector uses a stricter 20 m/s^3
    # interior limit so discretization cannot sit directly on this boundary.
    max_lateral_jerk_mps3: float = 30.0
    acceleration_scale: float = 2.5
    jerk_scale: float = 5.0
    yaw_rate_scale: float = 0.35
    lateral_speed_scale: float = 1.5
    # Minimum turning radius in metres. ``None`` keeps the historical behaviour
    # of bounding yaw rate and lateral acceleration separately, which admits a
    # near-stationary pivot: at 0.1 m/s a 0.78 rad/s yaw costs only 0.08 m/s^2
    # of lateral acceleration. A radius bounds heading change by distance
    # travelled instead, which is the constraint a wheeled vehicle actually has.
    minimum_turning_radius_m: float | None = None

    def __post_init__(self) -> None:
        values = {
            "min_speed_mps": self.min_speed_mps,
            "max_speed_mps": self.max_speed_mps,
            "max_acceleration_mps2": self.max_acceleration_mps2,
            "max_deceleration_mps2": self.max_deceleration_mps2,
            "max_jerk_mps3": self.max_jerk_mps3,
            "max_yaw_rate_rps": self.max_yaw_rate_rps,
            "max_lateral_acceleration_mps2": self.max_lateral_acceleration_mps2,
            "max_lateral_jerk_mps3": self.max_lateral_jerk_mps3,
            "acceleration_scale": self.acceleration_scale,
            "jerk_scale": self.jerk_scale,
            "yaw_rate_scale": self.yaw_rate_scale,
            "lateral_speed_scale": self.lateral_speed_scale,
        }
        if not all(
            isinstance(value, Real)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            for value in values.values()
        ):
            raise TypeError("all feasibility configuration values must be finite real numbers")
        if self.min_speed_mps < 0.0:
            raise ValueError("min_speed_mps must be non-negative")
        if self.max_speed_mps < self.min_speed_mps:
            raise ValueError("max_speed_mps must be greater than or equal to min_speed_mps")
        positive = (
            "max_acceleration_mps2",
            "max_deceleration_mps2",
            "max_jerk_mps3",
            "max_yaw_rate_rps",
            "max_lateral_acceleration_mps2",
            "max_lateral_jerk_mps3",
            "acceleration_scale",
            "jerk_scale",
            "yaw_rate_scale",
            "lateral_speed_scale",
        )
        if any(float(getattr(self, name)) <= 0.0 for name in positive):
            raise ValueError("kinematic limits and plausibility scales must be positive")
        radius = self.minimum_turning_radius_m
        if radius is not None and (
            isinstance(radius, bool)
            or not isinstance(radius, Real)
            or not math.isfinite(float(radius))
            or float(radius) <= 0.0
        ):
            raise ValueError("minimum_turning_radius_m must be a positive finite number")


@dataclass(frozen=True)
class GPUFeasibilityResult:
    """Per-candidate feasibility, cost, rule masks, and rejection bit fields."""

    valid: Tensor
    cost: Tensor
    reason_codes: Tensor
    nonempty_valid: Tensor
    prefix_time_mask_valid: Tensor
    finite_state_valid: Tensor
    speed_valid: Tensor
    acceleration_valid: Tensor
    jerk_valid: Tensor
    yaw_rate_valid: Tensor
    lateral_acceleration_valid: Tensor
    lateral_jerk_valid: Tensor
    curvature_valid: Tensor

    @property
    def plausibility_cost(self) -> Tensor:
        """Alias that makes the soft cost's role explicit at call sites."""

        return self.cost

    @property
    def rule_valid(self) -> Mapping[str, Tensor]:
        """Return named hard-rule masks, each shaped ``[batch, candidate]``."""

        return {
            "nonempty": self.nonempty_valid,
            "prefix_time_mask": self.prefix_time_mask_valid,
            "finite_state": self.finite_state_valid,
            "speed": self.speed_valid,
            "acceleration": self.acceleration_valid,
            "jerk": self.jerk_valid,
            "yaw_rate": self.yaw_rate_valid,
            "lateral_acceleration": self.lateral_acceleration_valid,
            "lateral_jerk": self.lateral_jerk_valid,
            "curvature": self.curvature_valid,
        }

    def has_reason(self, reason: FeasibilityReason) -> Tensor:
        """Return a boolean mask for one or more reason bits."""

        code = int(reason)
        if code <= 0:
            raise ValueError("reason must contain at least one rejection bit")
        return torch.bitwise_and(self.reason_codes, code).ne(0)

    def as_dict(self) -> Mapping[str, object]:
        """Expose a logging-friendly mapping without detaching device tensors."""

        return {
            "valid": self.valid,
            "cost": self.cost,
            "reason_codes": self.reason_codes,
            "rule_valid": self.rule_valid,
        }


def _checked_time_mask(candidates: Tensor, time_mask: Tensor | None) -> Tensor:
    shape = tuple(candidates.shape[:3])
    if time_mask is None:
        return torch.ones(shape, dtype=torch.bool, device=candidates.device)
    if not isinstance(time_mask, Tensor):
        raise TypeError("time_mask must be a torch.Tensor")
    if tuple(time_mask.shape) != shape:
        raise ValueError(f"time_mask must have shape {shape}, got {tuple(time_mask.shape)}")
    if time_mask.dtype != torch.bool:
        raise TypeError("time_mask must have boolean dtype")
    if time_mask.device != candidates.device:
        raise ValueError("time_mask and candidate_trajectories must share a device")
    return time_mask


def _interval_dt(candidates: Tensor, dt: float | Tensor) -> Tensor:
    batch_size, candidate_count, horizon = candidates.shape[:3]
    target_shape = (batch_size, candidate_count, max(horizon - 1, 0))
    compute_dtype = (
        torch.float32
        if candidates.dtype in {torch.float16, torch.bfloat16}
        else candidates.dtype
    )
    if isinstance(dt, Tensor):
        if dt.device != candidates.device:
            raise ValueError("dt and candidate_trajectories must share a device")
        if not dt.is_floating_point():
            raise TypeError("tensor dt must have a floating-point dtype")
        interval_dt = dt.to(dtype=compute_dtype)
    elif isinstance(dt, Real) and not isinstance(dt, bool):
        interval_dt = torch.as_tensor(dt, dtype=compute_dtype, device=candidates.device)
    else:
        raise TypeError("dt must be a positive real number or floating-point tensor")

    # A [B,K] tensor naturally denotes one constant step size per candidate.
    if interval_dt.ndim == 2 and tuple(interval_dt.shape) == target_shape[:2]:
        interval_dt = interval_dt.unsqueeze(-1)
    try:
        interval_dt = torch.broadcast_to(interval_dt, target_shape)
    except RuntimeError as error:
        raise ValueError(
            "dt must be scalar or broadcastable to [batch, candidate, time-1]"
        ) from error
    if interval_dt.numel() and not bool(
        torch.all(torch.isfinite(interval_dt) & interval_dt.gt(0.0))
    ):
        raise ValueError("dt values must be finite and strictly positive")
    return interval_dt


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    weights = mask.to(dtype=values.dtype)
    return (values * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1.0)


def _masked_upper_bound(values: Tensor, mask: Tensor, maximum: float) -> Tensor:
    return (values.abs().le(maximum) | ~mask).all(dim=-1)


def _curvature_valid(
    safe_states: Tensor,
    wrapped_yaw_delta: Tensor,
    pair_mask: Tensor,
    minimum_turning_radius_m: float | None,
) -> Tensor:
    """Bound heading change by the distance actually travelled.

    A wheeled vehicle cannot rotate without translating, so every interval must
    satisfy ``|dyaw| * R_min <= distance``. Separate yaw-rate and lateral
    acceleration bounds do not imply this: both stay small when the vehicle is
    nearly stopped, which is exactly where an unphysical pivot hides.
    """

    if minimum_turning_radius_m is None:
        return torch.ones(
            pair_mask.shape[:-1], dtype=torch.bool, device=pair_mask.device
        )
    step_distance = (
        safe_states[..., 1:, :2] - safe_states[..., :-1, :2]
    ).norm(dim=-1)
    required = wrapped_yaw_delta.abs() * float(minimum_turning_radius_m)
    return ((required - step_distance).le(1.0e-6) | ~pair_mask).all(dim=-1)


def _add_reason(codes: Tensor, valid: Tensor, reason: FeasibilityReason) -> Tensor:
    return torch.bitwise_or(codes, (~valid).to(torch.int64) * int(reason))


def evaluate_gpu_feasibility(
    candidate_trajectories: Tensor,
    dt: float | Tensor,
    *,
    time_mask: Tensor | None = None,
    config: GPUFeasibilityConfig | None = None,
) -> GPUFeasibilityResult:
    """Evaluate ``[B,K,T,4]`` candidate trajectories without leaving their device.

    ``dt`` may be a scalar, ``[T-1]``, ``[B,K]``, or any floating tensor
    broadcastable to ``[B,K,T-1]``.  A supplied ``time_mask`` must describe a
    non-empty prefix for every candidate.  Masked padding may contain arbitrary
    values, including NaNs, without affecting either the rules or soft cost.

    For variable ``dt``, jerk uses the elapsed time between adjacent
    acceleration midpoints: ``0.5 * (dt[i] + dt[i+1])``.
    """

    if not isinstance(candidate_trajectories, Tensor):
        raise TypeError("candidate_trajectories must be a torch.Tensor")
    if candidate_trajectories.ndim != 4 or candidate_trajectories.shape[-1] != 4:
        raise ValueError(
            "candidate_trajectories must have shape [batch, candidate, time, 4]"
        )
    if not candidate_trajectories.is_floating_point():
        raise TypeError("candidate_trajectories must have a floating-point dtype")

    cfg = config or GPUFeasibilityConfig()
    mask = _checked_time_mask(candidate_trajectories, time_mask)
    interval_dt = _interval_dt(candidate_trajectories, dt)
    compute_dtype = interval_dt.dtype
    states = candidate_trajectories.to(dtype=compute_dtype)
    # Isolate hard non-finite rejection from the soft signal and the remaining
    # rules.  Invalid components contribute zero to cost and zero gradient.
    safe_states = torch.nan_to_num(states, nan=0.0, posinf=0.0, neginf=0.0)

    nonempty_valid = mask.any(dim=-1)
    false_to_true = (~mask[..., :-1]) & mask[..., 1:]
    prefix_time_mask_valid = ~false_to_true.any(dim=-1)
    finite_components = torch.isfinite(states)
    finite_state_valid = (finite_components | ~mask.unsqueeze(-1)).all(dim=(-1, -2))

    speed = safe_states[..., 2]
    speed_in_bounds = speed.ge(cfg.min_speed_mps) & speed.le(cfg.max_speed_mps)
    speed_valid = (speed_in_bounds | ~mask).all(dim=-1)

    pair_mask = mask[..., :-1] & mask[..., 1:]
    acceleration = (speed[..., 1:] - speed[..., :-1]) / interval_dt
    yaw_delta = safe_states[..., 1:, 3] - safe_states[..., :-1, 3]
    wrapped_yaw_delta = torch.atan2(torch.sin(yaw_delta), torch.cos(yaw_delta))
    yaw_rate = wrapped_yaw_delta / interval_dt
    acceleration_valid = (
        (
            acceleration.le(cfg.max_acceleration_mps2)
            & acceleration.ge(-cfg.max_deceleration_mps2)
        )
        | ~pair_mask
    ).all(dim=-1)
    yaw_rate_valid = _masked_upper_bound(yaw_rate, pair_mask, cfg.max_yaw_rate_rps)
    midpoint_speed = 0.5 * (speed[..., :-1] + speed[..., 1:])
    lateral_acceleration = midpoint_speed * yaw_rate
    lateral_acceleration_valid = _masked_upper_bound(
        lateral_acceleration,
        pair_mask,
        cfg.max_lateral_acceleration_mps2,
    )

    triple_mask = mask[..., :-2] & mask[..., 1:-1] & mask[..., 2:]
    jerk_dt = 0.5 * (interval_dt[..., :-1] + interval_dt[..., 1:])
    jerk = (acceleration[..., 1:] - acceleration[..., :-1]) / jerk_dt
    jerk_valid = _masked_upper_bound(jerk, triple_mask, cfg.max_jerk_mps3)
    lateral_jerk = (
        lateral_acceleration[..., 1:] - lateral_acceleration[..., :-1]
    ) / jerk_dt
    lateral_jerk_valid = _masked_upper_bound(
        lateral_jerk, triple_mask, cfg.max_lateral_jerk_mps3
    )
    curvature_valid = _curvature_valid(
        safe_states, wrapped_yaw_delta, pair_mask, cfg.minimum_turning_radius_m
    )

    acceleration_cost = _masked_mean(
        (acceleration / cfg.acceleration_scale).square(), pair_mask
    )
    jerk_cost = _masked_mean((jerk / cfg.jerk_scale).square(), triple_mask)
    yaw_rate_cost = _masked_mean(
        (yaw_rate / cfg.yaw_rate_scale).square(), pair_mask
    )
    lateral_speed = speed * torch.sin(safe_states[..., 3])
    lateral_cost = _masked_mean(
        (lateral_speed / cfg.lateral_speed_scale).square(), mask
    )
    cost = (acceleration_cost + jerk_cost + yaw_rate_cost + lateral_cost) / 4.0

    rule_masks = (
        nonempty_valid,
        prefix_time_mask_valid,
        finite_state_valid,
        speed_valid,
        acceleration_valid,
        jerk_valid,
        yaw_rate_valid,
        lateral_acceleration_valid,
        lateral_jerk_valid,
        curvature_valid,
    )
    valid = torch.stack(rule_masks, dim=-1).all(dim=-1)
    reason_codes = torch.zeros(valid.shape, dtype=torch.int64, device=valid.device)
    reason_codes = _add_reason(
        reason_codes, nonempty_valid, FeasibilityReason.EMPTY_TRAJECTORY
    )
    reason_codes = _add_reason(
        reason_codes,
        prefix_time_mask_valid,
        FeasibilityReason.NON_PREFIX_TIME_MASK,
    )
    reason_codes = _add_reason(
        reason_codes, finite_state_valid, FeasibilityReason.NON_FINITE_STATE
    )
    reason_codes = _add_reason(reason_codes, speed_valid, FeasibilityReason.SPEED_BOUND)
    reason_codes = _add_reason(
        reason_codes, acceleration_valid, FeasibilityReason.ACCELERATION_BOUND
    )
    reason_codes = _add_reason(reason_codes, jerk_valid, FeasibilityReason.JERK_BOUND)
    reason_codes = _add_reason(
        reason_codes, yaw_rate_valid, FeasibilityReason.YAW_RATE_BOUND
    )
    reason_codes = _add_reason(
        reason_codes,
        lateral_acceleration_valid,
        FeasibilityReason.LATERAL_ACCELERATION_BOUND,
    )
    reason_codes = _add_reason(
        reason_codes, curvature_valid, FeasibilityReason.CURVATURE_BOUND
    )
    reason_codes = _add_reason(
        reason_codes,
        lateral_jerk_valid,
        FeasibilityReason.LATERAL_JERK_BOUND,
    )

    return GPUFeasibilityResult(
        valid=valid,
        cost=cost,
        reason_codes=reason_codes,
        nonempty_valid=nonempty_valid,
        prefix_time_mask_valid=prefix_time_mask_valid,
        finite_state_valid=finite_state_valid,
        speed_valid=speed_valid,
        acceleration_valid=acceleration_valid,
        jerk_valid=jerk_valid,
        yaw_rate_valid=yaw_rate_valid,
        lateral_acceleration_valid=lateral_acceleration_valid,
        lateral_jerk_valid=lateral_jerk_valid,
        curvature_valid=curvature_valid,
    )


def evaluate_anchored_gpu_feasibility(
    candidate_trajectories: Tensor,
    dt: float | Tensor,
    *,
    anchor_states: Tensor,
    previous_acceleration_mps2: float | Tensor,
    previous_lateral_acceleration_mps2: float | Tensor = 0.0,
    time_mask: Tensor | None = None,
    config: GPUFeasibilityConfig | None = None,
) -> GPUFeasibilityResult:
    """Check the complete history-to-candidate kinematic boundary.

    The ordinary fast path deliberately treats the first candidate state as
    its temporal origin.  That is appropriate for independent trajectory
    tensors, but it misses acceleration and jerk at an intervention boundary.
    This stricter entry point prepends the observed anchor and also checks the
    jerk from the supplied pre-anchor acceleration to the first generated
    control interval.  The same rule is applied to lateral acceleration, whose
    pre-anchor value defaults to zero to match the Flow projector contract.

    ``dt`` is intentionally scalar here: a frozen candidate bank has one
    simulator step size, and accepting an ambiguous per-interval tensor would
    weaken the audit contract.
    """

    if not isinstance(candidate_trajectories, Tensor):
        raise TypeError("candidate_trajectories must be a torch.Tensor")
    if candidate_trajectories.ndim != 4 or candidate_trajectories.shape[-1] != 4:
        raise ValueError(
            "candidate_trajectories must have shape [batch, candidate, time, 4]"
        )
    if isinstance(dt, Tensor):
        if dt.ndim != 0:
            raise ValueError("anchored feasibility requires one scalar dt")
        if dt.device != candidate_trajectories.device or not dt.is_floating_point():
            raise TypeError("scalar dt must be floating point on the candidate device")
        scalar_dt = dt.to(dtype=candidate_trajectories.dtype)
    elif isinstance(dt, Real) and not isinstance(dt, bool):
        scalar_dt = torch.as_tensor(
            float(dt),
            device=candidate_trajectories.device,
            dtype=candidate_trajectories.dtype,
        )
    else:
        raise TypeError("dt must be a positive real number or scalar tensor")
    if not bool(torch.isfinite(scalar_dt) & scalar_dt.gt(0.0)):
        raise ValueError("dt must be finite and strictly positive")

    batch_size, candidate_count, horizon = candidate_trajectories.shape[:3]
    if not isinstance(anchor_states, Tensor):
        raise TypeError("anchor_states must be a torch.Tensor")
    if anchor_states.device != candidate_trajectories.device:
        raise ValueError("anchor_states and candidates must share a device")
    if not anchor_states.is_floating_point():
        raise TypeError("anchor_states must have floating-point dtype")
    anchor = anchor_states.to(dtype=candidate_trajectories.dtype)
    if tuple(anchor.shape) == (4,):
        anchor = anchor.view(1, 1, 4)
    elif tuple(anchor.shape) == (batch_size, 4):
        anchor = anchor[:, None, :]
    elif tuple(anchor.shape) != (batch_size, candidate_count, 4):
        raise ValueError(
            "anchor_states must have shape [4], [batch,4], or [batch,candidate,4]"
        )
    try:
        anchor = torch.broadcast_to(anchor, (batch_size, candidate_count, 4))
    except RuntimeError as error:
        raise ValueError("anchor_states cannot broadcast across candidates") from error

    original_mask = _checked_time_mask(candidate_trajectories, time_mask)
    original_nonempty = original_mask.any(dim=-1)
    original_prefix = ~((~original_mask[..., :-1]) & original_mask[..., 1:]).any(
        dim=-1
    )
    extended = torch.cat((anchor.unsqueeze(-2), candidate_trajectories), dim=-2)
    anchor_mask = torch.ones(
        (batch_size, candidate_count, 1),
        dtype=torch.bool,
        device=candidate_trajectories.device,
    )
    extended_result = evaluate_gpu_feasibility(
        extended,
        scalar_dt,
        time_mask=torch.cat((anchor_mask, original_mask), dim=-1),
        config=config,
    )
    cfg = config or GPUFeasibilityConfig()

    def boundary_value(value: float | Tensor, name: str) -> Tensor:
        if isinstance(value, Tensor):
            if value.device != candidate_trajectories.device:
                raise ValueError(f"{name} and candidates must share a device")
            if not value.is_floating_point():
                raise TypeError(f"{name} must have floating-point dtype")
            result = value.to(dtype=candidate_trajectories.dtype)
        elif isinstance(value, Real) and not isinstance(value, bool):
            result = torch.as_tensor(
                float(value),
                device=candidate_trajectories.device,
                dtype=candidate_trajectories.dtype,
            )
        else:
            raise TypeError(f"{name} must be a finite real number or tensor")
        if tuple(result.shape) == (batch_size,):
            result = result[:, None]
        try:
            result = torch.broadcast_to(result, (batch_size, candidate_count))
        except RuntimeError as error:
            raise ValueError(f"{name} cannot broadcast to [batch,candidate]") from error
        return result

    previous_acceleration = boundary_value(
        previous_acceleration_mps2, "previous_acceleration_mps2"
    )
    previous_lateral_acceleration = boundary_value(
        previous_lateral_acceleration_mps2,
        "previous_lateral_acceleration_mps2",
    )
    boundary_finite = (
        torch.isfinite(previous_acceleration)
        & torch.isfinite(previous_lateral_acceleration)
    )
    if horizon:
        first_active = original_mask[..., 0]
        first = candidate_trajectories[..., 0, :]
        boundary_acceleration = (first[..., 2] - anchor[..., 2]) / scalar_dt
        yaw_delta = first[..., 3] - anchor[..., 3]
        boundary_yaw_rate = torch.atan2(yaw_delta.sin(), yaw_delta.cos()) / scalar_dt
        midpoint_speed = 0.5 * (first[..., 2] + anchor[..., 2])
        boundary_lateral_acceleration = midpoint_speed * boundary_yaw_rate
        first_jerk_valid = (
            (boundary_acceleration - previous_acceleration).abs()
            <= cfg.max_jerk_mps3 * scalar_dt
        ) | ~first_active
        first_lateral_jerk_valid = (
            (
                boundary_lateral_acceleration - previous_lateral_acceleration
            ).abs()
            <= cfg.max_lateral_jerk_mps3 * scalar_dt
        ) | ~first_active
    else:
        first_jerk_valid = torch.ones_like(original_nonempty)
        first_lateral_jerk_valid = torch.ones_like(original_nonempty)

    finite_state_valid = extended_result.finite_state_valid & boundary_finite
    jerk_valid = extended_result.jerk_valid & first_jerk_valid & boundary_finite
    lateral_jerk_valid = (
        extended_result.lateral_jerk_valid
        & first_lateral_jerk_valid
        & boundary_finite
    )
    rules = {
        "nonempty": original_nonempty,
        "prefix_time_mask": original_prefix,
        "finite_state": finite_state_valid,
        "speed": extended_result.speed_valid,
        "acceleration": extended_result.acceleration_valid,
        "jerk": jerk_valid,
        "yaw_rate": extended_result.yaw_rate_valid,
        "lateral_acceleration": extended_result.lateral_acceleration_valid,
        "lateral_jerk": lateral_jerk_valid,
        "curvature": extended_result.curvature_valid,
    }
    valid = torch.stack(tuple(rules.values()), dim=-1).all(dim=-1)
    reason_codes = torch.zeros(valid.shape, dtype=torch.int64, device=valid.device)
    reasons = (
        ("nonempty", FeasibilityReason.EMPTY_TRAJECTORY),
        ("prefix_time_mask", FeasibilityReason.NON_PREFIX_TIME_MASK),
        ("finite_state", FeasibilityReason.NON_FINITE_STATE),
        ("speed", FeasibilityReason.SPEED_BOUND),
        ("acceleration", FeasibilityReason.ACCELERATION_BOUND),
        ("jerk", FeasibilityReason.JERK_BOUND),
        ("yaw_rate", FeasibilityReason.YAW_RATE_BOUND),
        ("lateral_acceleration", FeasibilityReason.LATERAL_ACCELERATION_BOUND),
        ("lateral_jerk", FeasibilityReason.LATERAL_JERK_BOUND),
        ("curvature", FeasibilityReason.CURVATURE_BOUND),
    )
    for name, reason in reasons:
        reason_codes = _add_reason(reason_codes, rules[name], reason)
    return GPUFeasibilityResult(
        valid=valid,
        cost=extended_result.cost,
        reason_codes=reason_codes,
        nonempty_valid=rules["nonempty"],
        prefix_time_mask_valid=rules["prefix_time_mask"],
        finite_state_valid=rules["finite_state"],
        speed_valid=rules["speed"],
        acceleration_valid=rules["acceleration"],
        jerk_valid=rules["jerk"],
        yaw_rate_valid=rules["yaw_rate"],
        lateral_acceleration_valid=rules["lateral_acceleration"],
        lateral_jerk_valid=rules["lateral_jerk"],
        curvature_valid=rules["curvature"],
    )


__all__ = [
    "FeasibilityReason",
    "GPUFeasibilityConfig",
    "GPUFeasibilityResult",
    "evaluate_anchored_gpu_feasibility",
    "evaluate_gpu_feasibility",
]
