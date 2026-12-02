"""Eight-direction collision geometry for WorldFlow-G8.

Attack mechanism and event time are deliberately not part of the collision
class.  A class describes only the first exact ego--attacker OBB contact in
the ego frame.  Continuous time-to-collision remains a separate quantity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import torch
from torch import Tensor

from ..vehicle_geometry import aligned_obb_sat

G8_CONTACT_DIRECTIONS = (
    "front",
    "front_left",
    "left",
    "rear_left",
    "rear",
    "rear_right",
    "right",
    "front_right",
)


@dataclass(frozen=True)
class G8CollisionGeometry:
    """Exact-contact and closest-approach descriptors over leading dimensions."""

    collision: Tensor
    first_contact_step: Tensor
    time_to_first_contact_s: Tensor
    first_contact_direction: Tensor
    direction_boundary_margin_rad: Tensor
    direction_reliable: Tensor
    closest_approach_step: Tensor
    closest_approach_direction: Tensor
    maximum_collision_margin_m: Tensor
    collision_margin_by_step_m: Tensor


def _wrapped_angle(value: Tensor) -> Tensor:
    return torch.atan2(value.sin(), value.cos())


def g8_direction_from_local_relative(
    longitudinal: Tensor,
    lateral: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Quantize an ego-frame relative vector into eight 45-degree sectors.

    Returns the direction index, angular margin to the nearest class boundary,
    and a reliability flag.  The deterministic class is always available;
    reliability makes boundary/near-zero ambiguity explicit instead of hiding
    it through data filtering.
    """

    if longitudinal.shape != lateral.shape:
        raise ValueError("longitudinal and lateral tensors must share shape")
    if not longitudinal.is_floating_point() or not lateral.is_floating_point():
        raise TypeError("relative coordinates must be floating point")
    if longitudinal.device != lateral.device:
        raise ValueError("relative coordinates must share one device")
    if not torch.isfinite(longitudinal).all() or not torch.isfinite(lateral).all():
        raise ValueError("relative coordinates must be finite")
    angle = torch.atan2(lateral, longitudinal)
    sector_width = math.pi / 4.0
    direction = torch.remainder(
        torch.floor((angle + 0.5 * sector_width) / sector_width).long(),
        len(G8_CONTACT_DIRECTIONS),
    )
    center = direction.to(dtype=angle.dtype) * sector_width
    residual = _wrapped_angle(angle - center).abs()
    boundary_margin = (0.5 * sector_width - residual).clamp_min(0.0)
    radius = torch.hypot(longitudinal, lateral)
    reliable = (radius > 1.0e-4) & (boundary_margin > math.radians(2.0))
    return direction, boundary_margin, reliable


def g8_direction_geometry_logits(
    longitudinal: Tensor,
    lateral: Tensor,
    *,
    temperature: float = 0.25,
) -> Tensor:
    """Return differentiable eight-way bearing evidence."""

    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, Real)
        or not math.isfinite(float(temperature))
        or float(temperature) <= 0.0
    ):
        raise ValueError("direction temperature must be finite and positive")
    if longitudinal.shape != lateral.shape:
        raise ValueError("longitudinal and lateral tensors must share shape")
    if not longitudinal.is_floating_point() or not lateral.is_floating_point():
        raise TypeError("relative coordinates must be floating point")
    angle = torch.atan2(lateral, longitudinal)
    centers = torch.arange(
        len(G8_CONTACT_DIRECTIONS),
        device=angle.device,
        dtype=angle.dtype,
    ) * (math.pi / 4.0)
    return torch.cos(angle[..., None] - centers) / float(temperature)


def g8_first_contact_weights(
    collision_margin_by_step_m: Tensor,
    *,
    temperature_m: float,
    fallback_mass: float = 1.0e-3,
) -> Tensor:
    """Return a differentiable distribution over the first contact step.

    The native taxonomy labels the direction at first OBB contact. Using the
    deepest-overlap step instead can train a requested rear contact into a
    front/side label after the two vehicles have crossed. This hazard form is
    shared by training and runtime guidance so both optimize the same event.
    """

    if not collision_margin_by_step_m.is_floating_point():
        raise TypeError("collision margins must be floating point")
    if collision_margin_by_step_m.ndim < 1 or collision_margin_by_step_m.shape[-1] <= 0:
        raise ValueError("collision margins must contain a time dimension")
    if (
        torch.isnan(collision_margin_by_step_m).any()
        or torch.isposinf(collision_margin_by_step_m).any()
    ):
        raise ValueError("collision margins cannot contain NaN or positive infinity")
    if torch.isneginf(collision_margin_by_step_m).all(dim=-1).any():
        raise ValueError("every margin row must contain an admissible time step")
    for name, value in (
        ("temperature_m", temperature_m),
        ("fallback_mass", fallback_mass),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError(f"{name} must be finite and positive")
    contact_probability = torch.sigmoid(
        collision_margin_by_step_m.float() / float(temperature_m)
    )
    survival_before = torch.cumprod(
        torch.cat(
            (
                torch.ones_like(contact_probability[..., :1]),
                1.0 - contact_probability[..., :-1],
            ),
            dim=-1,
        ),
        dim=-1,
    )
    first_contact_mass = survival_before * contact_probability
    fallback = float(fallback_mass) * torch.softmax(
        collision_margin_by_step_m.float() / float(temperature_m), dim=-1
    )
    weights = first_contact_mass + fallback
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)


def _vehicle_sizes(
    value: Tensor | tuple[float, float],
    *,
    leading: tuple[int, ...],
    reference: Tensor,
    name: str,
) -> Tensor:
    size = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    if size.shape == (2,):
        size = size.expand(*leading, 2)
    if tuple(size.shape) != (*leading, 2):
        raise ValueError(f"{name} must have shape [*leading,2]")
    if not torch.isfinite(size).all() or torch.any(size <= 0.0):
        raise ValueError(f"{name} must contain finite positive dimensions")
    return size


def g8_collision_geometry(
    ego_states: Tensor,
    attacker_states: Tensor,
    *,
    ego_size_m: Tensor | tuple[float, float] = (4.8, 2.0),
    attacker_size_m: Tensor | tuple[float, float] = (4.8, 2.0),
    time_mask: Tensor | None = None,
    dt_seconds: float = 0.1,
) -> G8CollisionGeometry:
    """Describe first exact contact and closest approach for ``[...,T,4]``."""

    if ego_states.shape != attacker_states.shape:
        raise ValueError("ego and attacker trajectories must share shape")
    if ego_states.ndim < 2 or ego_states.shape[-1] != 4:
        raise ValueError("trajectories must have shape [...,T,4]")
    if not ego_states.is_floating_point() or not attacker_states.is_floating_point():
        raise TypeError("trajectories must be floating point")
    if ego_states.device != attacker_states.device:
        raise ValueError("trajectories must share one device")
    if (
        isinstance(dt_seconds, bool)
        or not isinstance(dt_seconds, Real)
        or not math.isfinite(float(dt_seconds))
        or float(dt_seconds) <= 0.0
    ):
        raise ValueError("dt_seconds must be finite and positive")
    leading = tuple(ego_states.shape[:-2])
    horizon = int(ego_states.shape[-2])
    if horizon <= 0:
        raise ValueError("trajectories must contain at least one future step")
    if time_mask is None:
        mask = torch.ones((*leading, horizon), dtype=torch.bool, device=ego_states.device)
    else:
        if tuple(time_mask.shape) != (*leading, horizon) or time_mask.dtype != torch.bool:
            raise ValueError("time_mask must be boolean with shape [...,T]")
        if time_mask.device != ego_states.device:
            raise ValueError("time_mask and trajectories must share one device")
        mask = time_mask
    flat_count = math.prod(leading) if leading else 1
    ego = ego_states.reshape(flat_count, horizon, 4)
    attacker = attacker_states.reshape(flat_count, horizon, 4)
    flat_mask = mask.reshape(flat_count, horizon)
    ego_size = _vehicle_sizes(
        ego_size_m, leading=leading, reference=ego_states, name="ego_size_m"
    ).reshape(flat_count, 2)
    attacker_size = _vehicle_sizes(
        attacker_size_m,
        leading=leading,
        reference=attacker_states,
        name="attacker_size_m",
    ).reshape(flat_count, 2)
    geometry = aligned_obb_sat(
        ego[:, None, None],
        attacker[:, None],
        ego_length=ego_size[:, 0],
        ego_width=ego_size[:, 1],
        attack_length=attacker_size[:, 0],
        attack_width=attacker_size[:, 1],
        ego_mask=flat_mask[:, None, None],
        attack_mask=flat_mask[:, None],
    )
    collisions = geometry.collision[:, 0, 0]
    any_collision = collisions.any(dim=-1)
    first = collisions.long().argmax(dim=-1)
    first_or_zero = torch.where(any_collision, first, torch.zeros_like(first))
    margins = geometry.collision_margin[:, 0, 0]
    closest = margins.argmax(dim=-1)
    rows = torch.arange(flat_count, device=ego_states.device)

    def direction_at(step: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        ego_step = ego[rows, step]
        attacker_step = attacker[rows, step]
        relative = attacker_step[:, :2] - ego_step[:, :2]
        cosine = ego_step[:, 3].cos()
        sine = ego_step[:, 3].sin()
        longitudinal = relative[:, 0] * cosine + relative[:, 1] * sine
        lateral = -relative[:, 0] * sine + relative[:, 1] * cosine
        # Vehicle-shape normalization prevents long vehicles from collapsing
        # diagonal contacts into only front/rear classes.
        longitudinal = longitudinal / (0.5 * (ego_size[:, 0] + attacker_size[:, 0]))
        lateral = lateral / (0.5 * (ego_size[:, 1] + attacker_size[:, 1]))
        return g8_direction_from_local_relative(longitudinal, lateral)

    first_direction, boundary_margin, reliable = direction_at(first_or_zero)
    closest_direction, _closest_margin, _closest_reliable = direction_at(closest)
    first_direction = torch.where(
        any_collision, first_direction, torch.full_like(first_direction, -1)
    )
    boundary_margin = torch.where(any_collision, boundary_margin, torch.zeros_like(boundary_margin))
    reliable = reliable & any_collision
    ttc = (first.to(dtype=ego_states.dtype) + 1.0) * float(dt_seconds)
    ttc = torch.where(any_collision, ttc, torch.full_like(ttc, torch.inf))

    def restore(value: Tensor) -> Tensor:
        return value.reshape(leading)

    return G8CollisionGeometry(
        collision=restore(any_collision),
        first_contact_step=restore(torch.where(any_collision, first, torch.full_like(first, -1))),
        time_to_first_contact_s=restore(ttc),
        first_contact_direction=restore(first_direction),
        direction_boundary_margin_rad=restore(boundary_margin),
        direction_reliable=restore(reliable),
        closest_approach_step=restore(closest),
        closest_approach_direction=restore(closest_direction),
        maximum_collision_margin_m=restore(margins[rows, closest]),
        collision_margin_by_step_m=margins.reshape((*leading, horizon)),
    )


__all__ = [
    "G8_CONTACT_DIRECTIONS",
    "G8CollisionGeometry",
    "g8_collision_geometry",
    "g8_direction_from_local_relative",
    "g8_direction_geometry_logits",
    "g8_first_contact_weights",
]
