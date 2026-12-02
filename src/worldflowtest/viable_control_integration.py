"""Differentiable control integration with a complete stopping envelope.

The one-step viability inequality used by the earlier projector is necessary
but not sufficient when a trajectory brakes to rest over several intervals.
This module computes the complete discrete jerk-limited stopping envelope at
every interval.  It therefore never has to release braking faster than the
jerk limit merely to prevent a negative speed on a later interval.
"""

from __future__ import annotations

import math
from numbers import Real

import torch
from torch import Tensor

from .adversarial_refinement import AdversarialRefinementConfig


def _minimum_viable_acceleration(
    speed: Tensor,
    lower: Tensor,
    upper: Tensor,
    *,
    deceleration_limit: float,
    jerk_step: float,
    dt: float,
    numerical_margin: float,
) -> Tensor:
    """Return the lowest acceleration with a jerk-limited route back to zero.

    For an acceleration in jerk band ``n``, the future braking controls form
    an arithmetic series.  Enumerating the at-most-seven physical bands gives
    the exact discrete stopping envelope without per-candidate iteration.
    """

    level_count = math.ceil(deceleration_limit / jerk_step)
    infinity = torch.full_like(speed, torch.inf)
    best = infinity
    for level in range(level_count):
        segment_lower = torch.maximum(
            lower, torch.full_like(lower, -(level + 1) * jerk_step)
        )
        segment_upper = upper
        if level:
            segment_upper = torch.minimum(
                segment_upper, torch.full_like(upper, -level * jerk_step)
            )
        requirement = (
            (numerical_margin - speed) / dt
            - jerk_step * level * (level + 1) / 2.0
        ) / (level + 1)
        candidate = torch.maximum(segment_lower, requirement)
        feasible = candidate <= segment_upper
        best = torch.minimum(best, torch.where(feasible, candidate, infinity))
    # A missing segment means the incoming state was already outside the
    # controlled-invariant set. Returning the least aggressive admissible
    # control is deterministic and lets the strict downstream audit reject it.
    return torch.where(torch.isfinite(best), best, upper)


def _complete_speed_viability_interval(
    speed: Tensor,
    lower: Tensor,
    upper: Tensor,
    *,
    speed_limit: float,
    deceleration_limit: float,
    acceleration_limit: float,
    jerk_limit: float,
    dt: float,
) -> tuple[Tensor, Tensor]:
    """Tighten an acceleration interval using full jerk-limited recovery."""

    jerk_step = jerk_limit * dt
    # Float32 round-off at an exact stop can otherwise appear as a tiny
    # negative speed to a deliberately strict feasibility audit.
    numerical_margin = max(
        1.0e-5,
        16.0 * torch.finfo(speed.dtype).eps * max(1.0, speed_limit),
    )

    viable_lower = _minimum_viable_acceleration(
        speed,
        lower,
        upper,
        deceleration_limit=deceleration_limit,
        jerk_step=jerk_step,
        dt=dt,
        numerical_margin=numerical_margin,
    )
    # The speed ceiling is the identical problem in headroom coordinates with
    # acceleration sign reversed.
    minimum_reverse_acceleration = _minimum_viable_acceleration(
        speed_limit - speed,
        -upper,
        -viable_lower,
        deceleration_limit=acceleration_limit,
        jerk_step=jerk_step,
        dt=dt,
        numerical_margin=numerical_margin,
    )
    viable_upper = -minimum_reverse_acceleration
    return viable_lower, viable_upper


def integrate_anchored_viable_controls(
    anchor: Tensor,
    base_acceleration: Tensor,
    base_yaw_rate: Tensor,
    acceleration_residual: Tensor,
    yaw_rate_residual: Tensor,
    *,
    previous_acceleration: float,
    previous_lateral_acceleration: float = 0.0,
    dt: float,
    config: AdversarialRefinementConfig,
) -> Tensor:
    """Integrate ``[K,T]`` controls inside the complete viable speed set."""

    if not isinstance(anchor, Tensor) or tuple(anchor.shape) != (4,):
        raise ValueError("anchor must have shape [4]")
    controls = (
        base_acceleration,
        base_yaw_rate,
        acceleration_residual,
        yaw_rate_residual,
    )
    if any(not isinstance(value, Tensor) or value.ndim != 2 for value in controls):
        raise ValueError("control tensors must have shape [K,T]")
    shape = tuple(base_acceleration.shape)
    if any(tuple(value.shape) != shape for value in controls[1:]):
        raise ValueError("all control tensors must share shape [K,T]")
    if any(value.device != anchor.device for value in controls):
        raise ValueError("anchor and controls must share one device")
    if any(not value.is_floating_point() for value in (anchor, *controls)):
        raise TypeError("anchor and control tensors must be floating point")
    if any(not torch.isfinite(value).all() for value in (anchor, *controls)):
        raise ValueError("anchor and control tensors must be finite")
    if (
        isinstance(previous_acceleration, bool)
        or not isinstance(previous_acceleration, Real)
        or not math.isfinite(float(previous_acceleration))
    ):
        raise TypeError("previous_acceleration must be a finite real number")
    if (
        isinstance(previous_lateral_acceleration, bool)
        or not isinstance(previous_lateral_acceleration, Real)
        or not math.isfinite(float(previous_lateral_acceleration))
    ):
        raise TypeError(
            "previous_lateral_acceleration must be a finite real number"
        )
    if (
        isinstance(dt, bool)
        or not isinstance(dt, Real)
        or not math.isfinite(float(dt))
        or float(dt) <= 0.0
    ):
        raise ValueError("dt must be a finite positive real number")
    if not isinstance(config, AdversarialRefinementConfig):
        raise TypeError("config must be an AdversarialRefinementConfig")

    count, horizon = map(int, shape)
    if count <= 0 or horizon <= 0:
        raise ValueError("control tensors must be non-empty")
    step_seconds = float(dt)
    position = anchor[:2].expand(count, -1)
    speed = anchor[2].expand(count)
    yaw = anchor[3].expand(count)
    safety = config.control_limit_safety_factor
    acceleration_limit = config.max_acceleration_mps2 * safety
    deceleration_limit = config.max_deceleration_mps2 * safety
    jerk_limit = config.max_jerk_mps3 * safety
    yaw_rate_limit_scalar = config.max_yaw_rate_rps * safety
    lateral_acceleration_limit = config.max_lateral_acceleration_mps2 * safety
    lateral_jerk_limit = config.max_lateral_jerk_mps3 * safety
    speed_limit = config.max_speed_mps * safety
    acceleration = torch.full_like(speed, float(previous_acceleration)).clamp(
        -deceleration_limit,
        acceleration_limit,
    )
    lateral_acceleration = torch.full_like(
        speed, float(previous_lateral_acceleration)
    ).clamp(-lateral_acceleration_limit, lateral_acceleration_limit)
    maximum_jerk_step = jerk_limit * step_seconds
    maximum_lateral_jerk_step = lateral_jerk_limit * step_seconds
    states: list[Tensor] = []
    for step in range(horizon):
        desired_acceleration = (
            base_acceleration[:, step]
            + config.max_acceleration_residual_mps2
            * torch.tanh(acceleration_residual[:, step])
        ).clamp(-deceleration_limit, acceleration_limit)
        lower = torch.maximum(
            torch.full_like(speed, -deceleration_limit),
            acceleration - maximum_jerk_step,
        )
        upper = torch.minimum(
            torch.full_like(speed, acceleration_limit),
            acceleration + maximum_jerk_step,
        )
        lower, upper = _complete_speed_viability_interval(
            speed,
            lower,
            upper,
            speed_limit=speed_limit,
            deceleration_limit=deceleration_limit,
            acceleration_limit=acceleration_limit,
            jerk_limit=jerk_limit,
            dt=step_seconds,
        )
        next_acceleration = torch.maximum(
            torch.minimum(desired_acceleration, upper), lower
        )
        next_speed = speed + next_acceleration * step_seconds

        desired_yaw_rate = (
            base_yaw_rate[:, step]
            + config.max_yaw_rate_residual_rps
            * torch.tanh(yaw_rate_residual[:, step])
        ).clamp(-yaw_rate_limit_scalar, yaw_rate_limit_scalar)
        midpoint_speed = 0.5 * (speed + next_speed)
        speed_coupled_limit = lateral_acceleration_limit / midpoint_speed.clamp_min(0.5)
        yaw_rate_limit = torch.minimum(
            torch.full_like(speed_coupled_limit, yaw_rate_limit_scalar),
            speed_coupled_limit,
        )
        desired_yaw_rate = torch.maximum(
            torch.minimum(desired_yaw_rate, yaw_rate_limit), -yaw_rate_limit
        )
        desired_lateral_acceleration = midpoint_speed * desired_yaw_rate
        current_lateral_limit = midpoint_speed * yaw_rate_limit
        lateral_lower = torch.maximum(
            -current_lateral_limit,
            lateral_acceleration - maximum_lateral_jerk_step,
        )
        lateral_upper = torch.minimum(
            current_lateral_limit,
            lateral_acceleration + maximum_lateral_jerk_step,
        )
        next_lateral_acceleration = torch.maximum(
            torch.minimum(desired_lateral_acceleration, lateral_upper),
            lateral_lower,
        )
        yaw_rate = next_lateral_acceleration / midpoint_speed.clamp_min(0.5)
        next_yaw_unwrapped = yaw + yaw_rate * step_seconds
        next_yaw = torch.atan2(next_yaw_unwrapped.sin(), next_yaw_unwrapped.cos())
        midpoint_yaw = yaw + 0.5 * yaw_rate * step_seconds
        distance = 0.5 * (speed + next_speed) * step_seconds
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
        lateral_acceleration = next_lateral_acceleration
    return torch.stack(states, dim=1)


def integrate_batched_anchored_viable_controls(
    anchors: Tensor,
    base_acceleration: Tensor,
    base_yaw_rate: Tensor,
    acceleration_residual: Tensor,
    yaw_rate_residual: Tensor,
    *,
    previous_acceleration: Tensor,
    previous_lateral_acceleration: Tensor | None = None,
    dt: float,
    config: AdversarialRefinementConfig,
) -> Tensor:
    """Vectorized ``[B,K,T]`` form of the complete viable integrator."""

    if not isinstance(anchors, Tensor) or anchors.ndim != 2 or anchors.shape[-1] != 4:
        raise ValueError("anchors must have shape [B,4]")
    controls = (
        base_acceleration,
        base_yaw_rate,
        acceleration_residual,
        yaw_rate_residual,
    )
    if any(not isinstance(value, Tensor) or value.ndim != 3 for value in controls):
        raise ValueError("batched control tensors must have shape [B,K,T]")
    shape = tuple(base_acceleration.shape)
    if any(tuple(value.shape) != shape for value in controls[1:]):
        raise ValueError("all batched control tensors must share shape [B,K,T]")
    batch, count, horizon = map(int, shape)
    if batch <= 0 or count <= 0 or horizon <= 0:
        raise ValueError("batched control tensors must be non-empty")
    if tuple(anchors.shape) != (batch, 4):
        raise ValueError("anchors and batched controls have different batch sizes")
    if tuple(previous_acceleration.shape) != (batch,):
        raise ValueError("previous_acceleration must have shape [B]")
    if previous_lateral_acceleration is None:
        previous_lateral_acceleration = torch.zeros_like(previous_acceleration)
    if tuple(previous_lateral_acceleration.shape) != (batch,):
        raise ValueError("previous_lateral_acceleration must have shape [B]")
    tensors = (
        anchors,
        *controls,
        previous_acceleration,
        previous_lateral_acceleration,
    )
    if any(value.device != anchors.device for value in tensors):
        raise ValueError("batched anchors and controls must share one device")
    if any(not value.is_floating_point() for value in tensors):
        raise TypeError("batched anchors and controls must be floating point")
    if any(not torch.isfinite(value).all() for value in tensors):
        raise ValueError("batched anchors and controls must be finite")
    if (
        isinstance(dt, bool)
        or not isinstance(dt, Real)
        or not math.isfinite(float(dt))
        or float(dt) <= 0.0
    ):
        raise ValueError("dt must be a finite positive real number")
    if not isinstance(config, AdversarialRefinementConfig):
        raise TypeError("config must be an AdversarialRefinementConfig")

    step_seconds = float(dt)
    position = anchors[:, None, :2].expand(-1, count, -1)
    speed = anchors[:, None, 2].expand(-1, count)
    yaw = anchors[:, None, 3].expand(-1, count)
    safety = config.control_limit_safety_factor
    acceleration_limit = config.max_acceleration_mps2 * safety
    deceleration_limit = config.max_deceleration_mps2 * safety
    jerk_limit = config.max_jerk_mps3 * safety
    yaw_rate_limit_scalar = config.max_yaw_rate_rps * safety
    lateral_acceleration_limit = config.max_lateral_acceleration_mps2 * safety
    lateral_jerk_limit = config.max_lateral_jerk_mps3 * safety
    speed_limit = config.max_speed_mps * safety
    acceleration = previous_acceleration[:, None].expand(-1, count).clamp(
        -deceleration_limit, acceleration_limit
    )
    lateral_acceleration = previous_lateral_acceleration[:, None].expand(
        -1, count
    ).clamp(-lateral_acceleration_limit, lateral_acceleration_limit)
    maximum_jerk_step = jerk_limit * step_seconds
    maximum_lateral_jerk_step = lateral_jerk_limit * step_seconds
    states: list[Tensor] = []
    for step in range(horizon):
        desired_acceleration = (
            base_acceleration[..., step]
            + config.max_acceleration_residual_mps2
            * torch.tanh(acceleration_residual[..., step])
        ).clamp(-deceleration_limit, acceleration_limit)
        lower = torch.maximum(
            torch.full_like(speed, -deceleration_limit),
            acceleration - maximum_jerk_step,
        )
        upper = torch.minimum(
            torch.full_like(speed, acceleration_limit),
            acceleration + maximum_jerk_step,
        )
        lower, upper = _complete_speed_viability_interval(
            speed,
            lower,
            upper,
            speed_limit=speed_limit,
            deceleration_limit=deceleration_limit,
            acceleration_limit=acceleration_limit,
            jerk_limit=jerk_limit,
            dt=step_seconds,
        )
        next_acceleration = torch.maximum(
            torch.minimum(desired_acceleration, upper), lower
        )
        next_speed = speed + next_acceleration * step_seconds

        desired_yaw_rate = (
            base_yaw_rate[..., step]
            + config.max_yaw_rate_residual_rps
            * torch.tanh(yaw_rate_residual[..., step])
        ).clamp(-yaw_rate_limit_scalar, yaw_rate_limit_scalar)
        midpoint_speed = 0.5 * (speed + next_speed)
        speed_coupled_limit = lateral_acceleration_limit / midpoint_speed.clamp_min(0.5)
        yaw_rate_limit = torch.minimum(
            torch.full_like(speed_coupled_limit, yaw_rate_limit_scalar),
            speed_coupled_limit,
        )
        desired_yaw_rate = torch.maximum(
            torch.minimum(desired_yaw_rate, yaw_rate_limit), -yaw_rate_limit
        )
        desired_lateral_acceleration = midpoint_speed * desired_yaw_rate
        current_lateral_limit = midpoint_speed * yaw_rate_limit
        lateral_lower = torch.maximum(
            -current_lateral_limit,
            lateral_acceleration - maximum_lateral_jerk_step,
        )
        lateral_upper = torch.minimum(
            current_lateral_limit,
            lateral_acceleration + maximum_lateral_jerk_step,
        )
        next_lateral_acceleration = torch.maximum(
            torch.minimum(desired_lateral_acceleration, lateral_upper), lateral_lower
        )
        next_yaw_rate = next_lateral_acceleration / midpoint_speed.clamp_min(0.5)
        next_yaw_unwrapped = yaw + next_yaw_rate * step_seconds
        next_yaw = torch.atan2(next_yaw_unwrapped.sin(), next_yaw_unwrapped.cos())
        midpoint_yaw = yaw + 0.5 * next_yaw_rate * step_seconds
        distance = 0.5 * (speed + next_speed) * step_seconds
        next_position = position + torch.stack(
            (distance * midpoint_yaw.cos(), distance * midpoint_yaw.sin()), dim=-1
        )
        states.append(
            torch.cat((next_position, next_speed[..., None], next_yaw[..., None]), dim=-1)
        )
        position = next_position
        speed = next_speed
        yaw = next_yaw
        acceleration = next_acceleration
        lateral_acceleration = next_lateral_acceleration
    return torch.stack(states, dim=2)


__all__ = [
    "integrate_anchored_viable_controls",
    "integrate_batched_anchored_viable_controls",
]
