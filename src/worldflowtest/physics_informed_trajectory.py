"""Collision-aware discrete vehicle-physics diagnostics and training loss.

This is deliberately a physics-informed regularizer, not a claim that the
planner world model solves a governing PDE.  It applies a midpoint/trapezoidal
unicycle consistency equation before native collision contact and reports
comfort/dynamic-limit excesses separately.
"""

from __future__ import annotations

from typing import Any


def _torch() -> Any:
    try:
        import torch
    except ImportError as error:  # pragma: no cover - model environment only
        raise RuntimeError("physics-informed trajectory losses require PyTorch") from error
    return torch


def _masked_mean(value: Any, mask: Any, sample_weight: Any | None = None) -> Any:
    expanded = mask
    while expanded.ndim < value.ndim:
        expanded = expanded.unsqueeze(-1)
    weights = expanded.to(dtype=value.dtype).expand_as(value)
    if sample_weight is not None:
        row_weight = sample_weight.to(dtype=value.dtype).reshape(
            (value.shape[0],) + (1,) * (value.ndim - 1)
        )
        weights = weights * row_weight
    return (value * weights).sum() / weights.sum().clamp_min(1.0)


def vehicle_kinematic_diagnostics(
    states: Any,
    mask: Any,
    *,
    dt_seconds: float,
    collision_time_index: Any | None = None,
) -> dict[str, Any]:
    """Return discrete physical residuals for ``[..., T, (x,y,v,yaw)]``.

    If a collision time is supplied, every transition whose destination is at
    or after first contact is excluded.  Impact discontinuities therefore do
    not teach the smooth free-motion model false physics.
    """

    torch = _torch()
    if not isinstance(states, torch.Tensor) or states.ndim < 2:
        raise TypeError("states must be a torch tensor with a time axis")
    if states.shape[-1] != 4 or states.shape[-2] < 2:
        raise ValueError("states must have shape [...,T,4] with T >= 2")
    if not states.is_floating_point() or not torch.all(torch.isfinite(states)):
        raise ValueError("states must be finite floating point")
    expected_mask_shape = states.shape[:-1]
    if not isinstance(mask, torch.Tensor) or tuple(mask.shape) != tuple(
        expected_mask_shape
    ):
        raise ValueError("mask must have shape [...,T]")
    if mask.dtype != torch.bool or mask.device != states.device:
        raise ValueError("mask must be boolean and share the states device")
    if not isinstance(dt_seconds, (int, float)) or not 0.0 < float(dt_seconds):
        raise ValueError("dt_seconds must be positive")

    value = states.float()
    dt = float(dt_seconds)
    transition_mask = mask[..., :-1] & mask[..., 1:]
    if collision_time_index is not None:
        if not isinstance(collision_time_index, torch.Tensor) or tuple(
            collision_time_index.shape
        ) != tuple(states.shape[:-2]):
            raise ValueError("collision_time_index must have shape [...]")
        if collision_time_index.device != states.device:
            raise ValueError("collision_time_index and states must share a device")
        if collision_time_index.dtype == torch.bool or collision_time_index.is_floating_point():
            raise TypeError("collision_time_index must have integer dtype")
        destination = torch.arange(
            1, states.shape[-2], device=states.device, dtype=collision_time_index.dtype
        )
        event = collision_time_index[..., None]
        pre_collision = (event < 0) | (destination < event)
        transition_mask = transition_mask & pre_collision

    left = value[..., :-1, :]
    right = value[..., 1:, :]
    left_velocity = torch.stack(
        (left[..., 2] * torch.cos(left[..., 3]), left[..., 2] * torch.sin(left[..., 3])),
        dim=-1,
    )
    right_velocity = torch.stack(
        (
            right[..., 2] * torch.cos(right[..., 3]),
            right[..., 2] * torch.sin(right[..., 3]),
        ),
        dim=-1,
    )
    expected_displacement = 0.5 * dt * (left_velocity + right_velocity)
    position_residual_m = right[..., :2] - left[..., :2] - expected_displacement
    acceleration_mps2 = (right[..., 2] - left[..., 2]) / dt
    yaw_delta = torch.atan2(
        torch.sin(right[..., 3] - left[..., 3]),
        torch.cos(right[..., 3] - left[..., 3]),
    )
    yaw_rate_rps = yaw_delta / dt
    lateral_acceleration_mps2 = 0.5 * (left[..., 2] + right[..., 2]) * yaw_rate_rps
    jerk_mps3 = (acceleration_mps2[..., 1:] - acceleration_mps2[..., :-1]) / dt
    jerk_mask = transition_mask[..., 1:] & transition_mask[..., :-1]
    return {
        "position_residual_m": position_residual_m,
        "position_residual_norm_m": torch.linalg.vector_norm(position_residual_m, dim=-1),
        "acceleration_mps2": acceleration_mps2,
        "yaw_rate_rps": yaw_rate_rps,
        "lateral_acceleration_mps2": lateral_acceleration_mps2,
        "jerk_mps3": jerk_mps3,
        "transition_mask": transition_mask,
        "jerk_mask": jerk_mask,
    }


def physics_informed_trajectory_loss(
    states: Any,
    mask: Any,
    *,
    dt_seconds: float,
    collision_time_index: Any | None = None,
    sample_weight: Any | None = None,
    position_scale_m: float = 0.25,
    maximum_acceleration_mps2: float = 6.5,
    maximum_deceleration_mps2: float = 9.0,
    maximum_jerk_mps3: float = 14.0,
    maximum_yaw_rate_rps: float = 1.1,
    maximum_lateral_acceleration_mps2: float = 8.0,
    kinematic_weight: float = 1.0,
    limit_weight: float = 0.0,
) -> dict[str, Any]:
    """Return a differentiable dimensionless physics-informed loss.

    The kinematic term is a robust penalty on one-step displacement residual.
    Dynamic bounds are soft diagnostics/regularizers, not simulator truth.
    """

    torch = _torch()
    from torch.nn import functional

    positive = {
        "position_scale_m": position_scale_m,
        "maximum_acceleration_mps2": maximum_acceleration_mps2,
        "maximum_deceleration_mps2": maximum_deceleration_mps2,
        "maximum_jerk_mps3": maximum_jerk_mps3,
        "maximum_yaw_rate_rps": maximum_yaw_rate_rps,
        "maximum_lateral_acceleration_mps2": maximum_lateral_acceleration_mps2,
    }
    if any(not isinstance(value, (int, float)) or float(value) <= 0.0 for value in positive.values()):
        raise ValueError("physics scales and limits must be positive")
    if any(
        not isinstance(value, (int, float)) or float(value) < 0.0
        for value in (kinematic_weight, limit_weight)
    ):
        raise ValueError("physics loss weights must be non-negative")
    if sample_weight is not None:
        if (
            not isinstance(sample_weight, torch.Tensor)
            or states.ndim < 3
            or tuple(sample_weight.shape) != (states.shape[0],)
        ):
            raise ValueError("sample_weight must have shape [B]")
        if (
            not sample_weight.is_floating_point()
            or sample_weight.device != states.device
            or not torch.all(torch.isfinite(sample_weight))
            or torch.any(sample_weight <= 0.0)
        ):
            raise ValueError(
                "sample_weight must be finite, positive, floating point, and co-located"
            )
    diagnostics = vehicle_kinematic_diagnostics(
        states,
        mask,
        dt_seconds=dt_seconds,
        collision_time_index=collision_time_index,
    )
    transition_mask = diagnostics["transition_mask"]
    scaled_position = diagnostics["position_residual_m"] / float(position_scale_m)
    kinematic_elementwise = functional.smooth_l1_loss(
        scaled_position,
        torch.zeros_like(scaled_position),
        reduction="none",
        beta=1.0,
    )
    kinematic = _masked_mean(
        kinematic_elementwise, transition_mask, sample_weight
    )

    acceleration = diagnostics["acceleration_mps2"]
    acceleration_excess = (
        torch.relu(acceleration - float(maximum_acceleration_mps2))
        / float(maximum_acceleration_mps2)
        + torch.relu(-float(maximum_deceleration_mps2) - acceleration)
        / float(maximum_deceleration_mps2)
    )
    yaw_excess = torch.relu(
        torch.abs(diagnostics["yaw_rate_rps"]) - float(maximum_yaw_rate_rps)
    ) / float(maximum_yaw_rate_rps)
    lateral_excess = torch.relu(
        torch.abs(diagnostics["lateral_acceleration_mps2"])
        - float(maximum_lateral_acceleration_mps2)
    ) / float(maximum_lateral_acceleration_mps2)
    jerk_excess = torch.relu(
        torch.abs(diagnostics["jerk_mps3"]) - float(maximum_jerk_mps3)
    ) / float(maximum_jerk_mps3)
    limit = (
        _masked_mean(acceleration_excess.square(), transition_mask, sample_weight)
        + _masked_mean(yaw_excess.square(), transition_mask, sample_weight)
        + _masked_mean(lateral_excess.square(), transition_mask, sample_weight)
        + _masked_mean(jerk_excess.square(), diagnostics["jerk_mask"], sample_weight)
    )
    total = float(kinematic_weight) * kinematic + float(limit_weight) * limit
    return {
        "loss": total,
        "kinematic_consistency": kinematic,
        "dynamic_limit_excess": limit,
        "valid_transitions": transition_mask.sum(),
        "valid_jerk_steps": diagnostics["jerk_mask"].sum(),
    }


__all__ = [
    "physics_informed_trajectory_loss",
    "vehicle_kinematic_diagnostics",
]
