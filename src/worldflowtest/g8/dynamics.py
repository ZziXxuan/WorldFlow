"""Speed-coupled, control-space vehicle dynamics for WorldFlow-G8."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from numbers import Real

import torch
from torch import Tensor


@dataclass(frozen=True)
class G8DynamicsConfig:
    """Initial hard envelope; dataset realism is calibrated separately.

    Flow outputs desired longitudinal and lateral acceleration.  Yaw rate is
    derived from lateral acceleration and speed, so a constant yaw-rate limit
    can never imply impossible high-speed lateral acceleration.
    """

    dt_seconds: float = 0.1
    absolute_max_speed_mps: float = 40.0
    max_acceleration_mps2: float = 3.5
    max_deceleration_mps2: float = 8.0
    max_longitudinal_jerk_mps3: float = 10.0
    max_lateral_acceleration_mps2: float = 4.0
    max_lateral_jerk_mps3: float = 8.0
    low_speed_max_yaw_rate_rps: float = 0.8
    control_limit_safety_factor: float = 0.98
    # Optional curvature bound matching the native hard guard's minimum turning
    # radius. ``None`` keeps the historical envelope, whose low-speed yaw-rate
    # cap admits radii down to ~1.3 m that the guard then rejects.
    minimum_turning_radius_m: float | None = None

    def __post_init__(self) -> None:
        values = asdict(self)
        radius = values.pop("minimum_turning_radius_m")
        if radius is not None and (
            isinstance(radius, bool)
            or not isinstance(radius, Real)
            or not math.isfinite(float(radius))
            or float(radius) <= 0.0
        ):
            raise ValueError("minimum_turning_radius_m must be a positive finite number")
        if any(
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or float(value) <= 0.0
            for value in values.values()
        ):
            raise ValueError("G8 dynamics limits must be finite and positive")
        if not 0.0 < self.control_limit_safety_factor < 1.0:
            raise ValueError("control_limit_safety_factor must lie in (0,1)")


@dataclass(frozen=True)
class G8MotionMeasurements:
    longitudinal_acceleration_mps2: Tensor
    longitudinal_jerk_mps3: Tensor
    yaw_rate_rps: Tensor
    lateral_acceleration_mps2: Tensor
    lateral_jerk_mps3: Tensor


def _validate_anchor_controls(
    anchor: Tensor,
    previous_longitudinal_acceleration_mps2: Tensor,
    previous_lateral_acceleration_mps2: Tensor,
    control_logits: Tensor,
) -> int:
    if anchor.ndim != 2 or anchor.shape[-1] != 4:
        raise ValueError("anchor must have shape [B,4]")
    if control_logits.ndim != 3 or control_logits.shape[0] != anchor.shape[0]:
        raise ValueError("control_logits must have shape [B,T,2]")
    if control_logits.shape[-1] != 2 or control_logits.shape[1] <= 0:
        raise ValueError("control_logits must contain non-empty [a_long,a_lat] steps")
    batch = int(anchor.shape[0])
    for value, name in (
        (previous_longitudinal_acceleration_mps2, "previous longitudinal acceleration"),
        (previous_lateral_acceleration_mps2, "previous lateral acceleration"),
    ):
        if tuple(value.shape) != (batch,):
            raise ValueError(f"{name} must have shape [B]")
    tensors = (
        anchor,
        previous_longitudinal_acceleration_mps2,
        previous_lateral_acceleration_mps2,
        control_logits,
    )
    if any(value.device != anchor.device for value in tensors):
        raise ValueError("G8 dynamics tensors must share one device")
    if any(not value.is_floating_point() for value in tensors):
        raise TypeError("G8 dynamics tensors must be floating point")
    if any(not torch.isfinite(value).all() for value in tensors):
        raise ValueError("G8 dynamics tensors must be finite")
    if torch.any(anchor[:, 2] < 0.0):
        raise ValueError("anchor speed cannot be negative")
    return batch


def _speed_cap(
    anchor: Tensor,
    requested: Tensor | None,
    config: G8DynamicsConfig,
) -> Tensor:
    # ``absolute_max_speed_mps`` is an exact state ceiling.  The safety factor
    # applies to commanded acceleration and jerk, not to the meaning of this
    # named bound.
    absolute = config.absolute_max_speed_mps
    if torch.any(anchor[:, 2] > absolute + 1.0e-5):
        raise ValueError("anchor speed exceeds the G8 absolute physical ceiling")
    if requested is None:
        return torch.full_like(anchor[:, 2], absolute)
    if tuple(requested.shape) != (anchor.shape[0],):
        raise ValueError("scene_speed_cap_mps must have shape [B]")
    if requested.device != anchor.device or not requested.is_floating_point():
        raise ValueError("scene_speed_cap_mps must be floating point on anchor device")
    if not torch.isfinite(requested).all() or torch.any(requested <= 0.0):
        raise ValueError("scene_speed_cap_mps must be finite and positive")
    # A real anchor may already be slightly above a local statistical envelope;
    # do not create an instantaneous speed discontinuity.  It may only maintain
    # or decelerate from that observed state.
    return torch.minimum(
        torch.maximum(requested, anchor[:, 2]),
        torch.full_like(requested, absolute),
    )


def _maximum_viable_positive_acceleration(
    speed: Tensor,
    speed_cap: Tensor,
    *,
    acceleration_max: float,
    jerk_step: float,
    dt: float,
) -> Tensor:
    """Largest acceleration whose jerk-limited stopping ramp stays below cap."""

    headroom = (speed_cap - speed).clamp_min(0.0)
    best = torch.zeros_like(speed)
    ramp_steps = math.ceil(acceleration_max / jerk_step) + 1
    for count in range(1, ramp_steps + 1):
        lower = (count - 1) * jerk_step
        upper = min(count * jerk_step, acceleration_max)
        candidate = (headroom / dt + jerk_step * count * (count - 1) / 2.0) / count
        candidate = candidate.clamp(min=0.0, max=upper)
        candidate = torch.where(candidate + 1.0e-7 >= lower, candidate, torch.zeros_like(candidate))
        best = torch.maximum(best, candidate)
    return best


def _minimum_viable_negative_acceleration(
    speed: Tensor,
    *,
    deceleration_max: float,
    jerk_step: float,
    dt: float,
) -> Tensor:
    """Most negative acceleration that can jerk-ramp to zero before stopping."""

    best_magnitude = torch.zeros_like(speed)
    ramp_steps = math.ceil(deceleration_max / jerk_step) + 1
    for count in range(1, ramp_steps + 1):
        lower = (count - 1) * jerk_step
        upper = min(count * jerk_step, deceleration_max)
        candidate = (speed / dt + jerk_step * count * (count - 1) / 2.0) / count
        candidate = candidate.clamp(min=0.0, max=upper)
        candidate = torch.where(candidate + 1.0e-7 >= lower, candidate, torch.zeros_like(candidate))
        best_magnitude = torch.maximum(best_magnitude, candidate)
    return -best_magnitude


def project_g8_anchor_accelerations(
    anchor: Tensor,
    previous_longitudinal_acceleration_mps2: Tensor,
    previous_lateral_acceleration_mps2: Tensor,
    *,
    config: G8DynamicsConfig | None = None,
    scene_speed_cap_mps: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Explicit estimate projection; never use to rewrite an execution boundary.

    Retained for offline estimation compatibility. Native integration must use
    measured history and reject an empty first-control interval instead.
    """

    cfg = config or G8DynamicsConfig()
    dummy = anchor.new_zeros((anchor.shape[0], 1, 2))
    _validate_anchor_controls(
        anchor,
        previous_longitudinal_acceleration_mps2,
        previous_lateral_acceleration_mps2,
        dummy,
    )
    safety = cfg.control_limit_safety_factor
    jerk_step = cfg.max_longitudinal_jerk_mps3 * safety * cfg.dt_seconds
    speed_cap = _speed_cap(anchor, scene_speed_cap_mps, cfg)
    minimum_longitudinal = _minimum_viable_negative_acceleration(
        anchor[:, 2],
        deceleration_max=cfg.max_deceleration_mps2 * safety,
        jerk_step=jerk_step,
        dt=cfg.dt_seconds,
    )
    maximum_longitudinal = _maximum_viable_positive_acceleration(
        anchor[:, 2],
        speed_cap,
        acceleration_max=cfg.max_acceleration_mps2 * safety,
        jerk_step=jerk_step,
        dt=cfg.dt_seconds,
    )
    longitudinal = torch.maximum(
        torch.minimum(previous_longitudinal_acceleration_mps2, maximum_longitudinal),
        minimum_longitudinal,
    )
    lateral_bound = torch.minimum(
        torch.full_like(anchor[:, 2], cfg.max_lateral_acceleration_mps2 * safety),
        anchor[:, 2] * (cfg.low_speed_max_yaw_rate_rps * safety),
    )
    lateral = previous_lateral_acceleration_mps2.clamp(-lateral_bound, lateral_bound)
    return longitudinal, lateral


def g8_anchor_has_feasible_first_interval(
    anchor: Tensor,
    previous_longitudinal_acceleration_mps2: Tensor,
    previous_lateral_acceleration_mps2: Tensor,
    *,
    config: G8DynamicsConfig | None = None,
    scene_speed_cap_mps: Tensor | None = None,
) -> Tensor:
    """Identify measured boundaries that admit at least one physical command.

    This does not project or rewrite measured history.  It exposes the exact
    domain of the hard dynamics so impossible acquisition rows can remain
    available to response/outcome supervision without giving the generator a
    contradictory target it can never execute.
    """

    cfg = config or G8DynamicsConfig()
    dummy = anchor.new_zeros((anchor.shape[0], 1, 2))
    _validate_anchor_controls(
        anchor,
        previous_longitudinal_acceleration_mps2,
        previous_lateral_acceleration_mps2,
        dummy,
    )
    safety = cfg.control_limit_safety_factor
    dt = cfg.dt_seconds
    speed_cap = _speed_cap(anchor, scene_speed_cap_mps, cfg)
    longitudinal_jerk_step = cfg.max_longitudinal_jerk_mps3 * safety * dt
    lateral_jerk_step = cfg.max_lateral_jerk_mps3 * safety * dt
    yaw_rate_max = cfg.low_speed_max_yaw_rate_rps * safety
    lower_longitudinal = torch.maximum(
        torch.full_like(anchor[:, 2], -cfg.max_deceleration_mps2 * safety),
        previous_longitudinal_acceleration_mps2 - longitudinal_jerk_step,
    )
    upper_longitudinal = torch.minimum(
        torch.full_like(anchor[:, 2], cfg.max_acceleration_mps2 * safety),
        previous_longitudinal_acceleration_mps2 + longitudinal_jerk_step,
    )
    lower_longitudinal = torch.maximum(
        lower_longitudinal,
        _minimum_viable_negative_acceleration(
            anchor[:, 2],
            deceleration_max=cfg.max_deceleration_mps2 * safety,
            jerk_step=longitudinal_jerk_step,
            dt=dt,
        ),
    )
    upper_longitudinal = torch.minimum(
        upper_longitudinal,
        _maximum_viable_positive_acceleration(
            anchor[:, 2],
            speed_cap,
            acceleration_max=cfg.max_acceleration_mps2 * safety,
            jerk_step=longitudinal_jerk_step,
            dt=dt,
        ),
    )
    lower_longitudinal = torch.maximum(lower_longitudinal, -anchor[:, 2] / dt)
    minimum_midpoint_speed = (
        previous_lateral_acceleration_mps2.abs() - lateral_jerk_step
    ).clamp_min(0.0) / yaw_rate_max
    lower_longitudinal = torch.maximum(
        lower_longitudinal,
        2.0 * (minimum_midpoint_speed - anchor[:, 2]) / dt,
    )
    upper_longitudinal = torch.minimum(
        upper_longitudinal,
        (speed_cap - anchor[:, 2]) / dt,
    )
    longitudinal_feasible = lower_longitudinal <= upper_longitudinal + 1.0e-4
    # The largest feasible next speed gives the widest speed-coupled lateral
    # interval; if that interval is empty, no other longitudinal command can
    # repair the boundary.
    next_speed = (
        anchor[:, 2] + torch.minimum(lower_longitudinal, upper_longitudinal) * dt
    ).clamp_min(0.0)
    maximum_next_speed = (
        anchor[:, 2] + upper_longitudinal * dt
    ).clamp_min(0.0)
    midpoint_speed = 0.5 * (
        anchor[:, 2] + torch.maximum(next_speed, maximum_next_speed)
    )
    lateral_bound = torch.minimum(
        torch.full_like(midpoint_speed, cfg.max_lateral_acceleration_mps2 * safety),
        midpoint_speed * yaw_rate_max,
    )
    lower_lateral = torch.maximum(
        -lateral_bound,
        previous_lateral_acceleration_mps2 - lateral_jerk_step,
    )
    upper_lateral = torch.minimum(
        lateral_bound,
        previous_lateral_acceleration_mps2 + lateral_jerk_step,
    )
    return longitudinal_feasible & (lower_lateral <= upper_lateral + 1.0e-4)


def integrate_g8_control_logits(
    anchor: Tensor,
    previous_longitudinal_acceleration_mps2: Tensor,
    previous_lateral_acceleration_mps2: Tensor,
    control_logits: Tensor,
    *,
    config: G8DynamicsConfig | None = None,
    scene_speed_cap_mps: Tensor | None = None,
) -> Tensor:
    """Integrate bounded ``[a_long,a_lat]`` commands into ``[x,y,v,yaw]``."""

    cfg = config or G8DynamicsConfig()
    _validate_anchor_controls(
        anchor,
        previous_longitudinal_acceleration_mps2,
        previous_lateral_acceleration_mps2,
        control_logits,
    )
    dt = cfg.dt_seconds
    safety = cfg.control_limit_safety_factor
    acceleration_max = cfg.max_acceleration_mps2 * safety
    deceleration_max = cfg.max_deceleration_mps2 * safety
    longitudinal_jerk_step = cfg.max_longitudinal_jerk_mps3 * safety * dt
    lateral_max = cfg.max_lateral_acceleration_mps2 * safety
    lateral_jerk_step = cfg.max_lateral_jerk_mps3 * safety * dt
    yaw_rate_max = cfg.low_speed_max_yaw_rate_rps * safety
    speed_max = _speed_cap(anchor, scene_speed_cap_mps, cfg)

    position = anchor[:, :2]
    speed = anchor[:, 2]
    yaw = anchor[:, 3]
    # The intervention cannot change the past. Intersect the desired first
    # command with the jerk interval around the actual measured history.
    acceleration = previous_longitudinal_acceleration_mps2
    lateral_acceleration = previous_lateral_acceleration_mps2
    unit = torch.tanh(control_logits)
    states: list[Tensor] = []
    for step in range(control_logits.shape[1]):
        desired_longitudinal = torch.where(
            unit[:, step, 0] >= 0.0,
            unit[:, step, 0] * acceleration_max,
            unit[:, step, 0] * deceleration_max,
        )
        lower_longitudinal = torch.maximum(
            torch.full_like(acceleration, -deceleration_max),
            acceleration - longitudinal_jerk_step,
        )
        upper_longitudinal = torch.minimum(
            torch.full_like(acceleration, acceleration_max),
            acceleration + longitudinal_jerk_step,
        )
        viable_positive = _maximum_viable_positive_acceleration(
            speed,
            speed_max,
            acceleration_max=acceleration_max,
            jerk_step=longitudinal_jerk_step,
            dt=dt,
        )
        viable_negative = _minimum_viable_negative_acceleration(
            speed,
            deceleration_max=deceleration_max,
            jerk_step=longitudinal_jerk_step,
            dt=dt,
        )
        lower_longitudinal = torch.maximum(lower_longitudinal, viable_negative)
        upper_longitudinal = torch.minimum(upper_longitudinal, viable_positive)
        lower_longitudinal = torch.maximum(lower_longitudinal, -speed / dt)
        # Preserve enough midpoint speed to unwind the measured lateral
        # acceleration within its jerk limit and the speed-coupled yaw bound.
        minimum_midpoint_speed = (
            lateral_acceleration.abs() - lateral_jerk_step
        ).clamp_min(0.0) / yaw_rate_max
        lower_longitudinal = torch.maximum(
            lower_longitudinal, 2.0 * (minimum_midpoint_speed - speed) / dt
        )
        upper_longitudinal = torch.minimum(upper_longitudinal, (speed_max - speed) / dt)
        if torch.any(lower_longitudinal > upper_longitudinal + 1.0e-4):
            raise ValueError(
                "anchor/control state cannot satisfy speed, acceleration and jerk bounds"
            )
        # The two bisection envelopes can cross by a few float32 ulps. Use the
        # speed-feasible upper point in that numerical-only interval.
        lower_longitudinal = torch.minimum(lower_longitudinal, upper_longitudinal)
        next_acceleration = torch.maximum(
            torch.minimum(desired_longitudinal, upper_longitudinal),
            lower_longitudinal,
        )
        next_speed = (speed + next_acceleration * dt).clamp_min(0.0)
        next_speed = torch.minimum(next_speed, speed_max)
        midpoint_speed = 0.5 * (speed + next_speed)

        desired_lateral = unit[:, step, 1] * lateral_max
        speed_coupled_lateral_max = torch.minimum(
            torch.full_like(midpoint_speed, lateral_max),
            midpoint_speed * yaw_rate_max,
        )
        if cfg.minimum_turning_radius_m is not None:
            # |dyaw| = |a_lat| dt / v_mid <= v_mid dt / R, i.e. heading changes
            # only by distance travelled; the guard's radius is inflated by the
            # safety factor so float error cannot sit on its boundary.
            speed_coupled_lateral_max = torch.minimum(
                speed_coupled_lateral_max,
                midpoint_speed.square() * safety / cfg.minimum_turning_radius_m,
            )
        lower_lateral = torch.maximum(
            -speed_coupled_lateral_max,
            lateral_acceleration - lateral_jerk_step,
        )
        upper_lateral = torch.minimum(
            speed_coupled_lateral_max,
            lateral_acceleration + lateral_jerk_step,
        )
        if cfg.minimum_turning_radius_m is not None:
            # Curvature is a hard physical bound; where the jerk interval cannot
            # reach it the curvature cap wins (the guard's lateral-jerk limit is
            # far looser than this envelope's).
            lower_lateral = lower_lateral.clamp(-speed_coupled_lateral_max, speed_coupled_lateral_max)
            upper_lateral = upper_lateral.clamp(-speed_coupled_lateral_max, speed_coupled_lateral_max)
        elif torch.any(lower_lateral > upper_lateral + 1.0e-4):
            raise ValueError("anchor/control state cannot satisfy lateral acceleration and jerk bounds")
        lower_lateral = torch.minimum(lower_lateral, upper_lateral)
        next_lateral = torch.maximum(torch.minimum(desired_lateral, upper_lateral), lower_lateral)
        yaw_rate = next_lateral / midpoint_speed.clamp_min(1.0e-6)
        midpoint_yaw = yaw + 0.5 * yaw_rate * dt
        next_yaw_unwrapped = yaw + yaw_rate * dt
        next_yaw = torch.atan2(next_yaw_unwrapped.sin(), next_yaw_unwrapped.cos())
        distance = midpoint_speed * dt
        next_position = position + torch.stack(
            (distance * midpoint_yaw.cos(), distance * midpoint_yaw.sin()), dim=-1
        )
        states.append(torch.cat((next_position, next_speed[:, None], next_yaw[:, None]), dim=-1))
        position = next_position
        speed = next_speed
        yaw = next_yaw
        acceleration = next_acceleration
        lateral_acceleration = next_lateral
    return torch.stack(states, dim=1)


def g8_control_targets_from_trajectory(
    anchor: Tensor,
    trajectory: Tensor,
    *,
    config: G8DynamicsConfig | None = None,
) -> Tensor:
    """Invert a physical trace to finite Flow targets in acceleration space."""

    cfg = config or G8DynamicsConfig()
    if anchor.ndim != 2 or anchor.shape[-1] != 4:
        raise ValueError("anchor must have shape [B,4]")
    if trajectory.ndim != 3 or trajectory.shape[0] != anchor.shape[0] or trajectory.shape[-1] != 4:
        raise ValueError("trajectory must have shape [B,T,4]")
    if anchor.device != trajectory.device or anchor.dtype != trajectory.dtype:
        raise ValueError("anchor and trajectory must share device and dtype")
    previous_speed = torch.cat((anchor[:, None, 2], trajectory[:, :-1, 2]), dim=1)
    previous_yaw = torch.cat((anchor[:, None, 3], trajectory[:, :-1, 3]), dim=1)
    longitudinal = (trajectory[..., 2] - previous_speed) / cfg.dt_seconds
    yaw_delta = torch.atan2(
        torch.sin(trajectory[..., 3] - previous_yaw),
        torch.cos(trajectory[..., 3] - previous_yaw),
    )
    midpoint_speed = 0.5 * (previous_speed + trajectory[..., 2])
    lateral = midpoint_speed * yaw_delta / cfg.dt_seconds
    safety = cfg.control_limit_safety_factor
    longitudinal_unit = torch.where(
        longitudinal >= 0.0,
        longitudinal / (cfg.max_acceleration_mps2 * safety),
        longitudinal / (cfg.max_deceleration_mps2 * safety),
    )
    lateral_unit = lateral / (cfg.max_lateral_acceleration_mps2 * safety)
    return torch.atanh(torch.stack((longitudinal_unit, lateral_unit), dim=-1).clamp(-0.995, 0.995))


def g8_motion_measurements(
    anchor: Tensor,
    trajectory: Tensor,
    *,
    previous_longitudinal_acceleration_mps2: Tensor,
    previous_lateral_acceleration_mps2: Tensor,
    dt_seconds: float = 0.1,
) -> G8MotionMeasurements:
    """Measure the exact quantities constrained by the G8 integrator."""

    if trajectory.ndim != 3 or tuple(anchor.shape) != (trajectory.shape[0], 4):
        raise ValueError("anchor/trajectory shapes must be [B,4] and [B,T,4]")
    previous_speed = torch.cat((anchor[:, None, 2], trajectory[:, :-1, 2]), dim=1)
    previous_yaw = torch.cat((anchor[:, None, 3], trajectory[:, :-1, 3]), dim=1)
    longitudinal = (trajectory[..., 2] - previous_speed) / dt_seconds
    longitudinal_jerk = (
        torch.diff(
            torch.cat((previous_longitudinal_acceleration_mps2[:, None], longitudinal), dim=1),
            dim=1,
        )
        / dt_seconds
    )
    yaw_rate = (
        torch.atan2(
            torch.sin(trajectory[..., 3] - previous_yaw),
            torch.cos(trajectory[..., 3] - previous_yaw),
        )
        / dt_seconds
    )
    lateral = 0.5 * (previous_speed + trajectory[..., 2]) * yaw_rate
    lateral_jerk = (
        torch.diff(
            torch.cat((previous_lateral_acceleration_mps2[:, None], lateral), dim=1),
            dim=1,
        )
        / dt_seconds
    )
    return G8MotionMeasurements(
        longitudinal_acceleration_mps2=longitudinal,
        longitudinal_jerk_mps3=longitudinal_jerk,
        yaw_rate_rps=yaw_rate,
        lateral_acceleration_mps2=lateral,
        lateral_jerk_mps3=lateral_jerk,
    )


__all__ = [
    "G8DynamicsConfig",
    "G8MotionMeasurements",
    "g8_anchor_has_feasible_first_interval",
    "g8_control_targets_from_trajectory",
    "g8_motion_measurements",
    "integrate_g8_control_logits",
    "project_g8_anchor_accelerations",
]
