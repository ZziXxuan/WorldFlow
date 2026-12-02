"""Device-resident vectorized vehicle geometry for candidate screening.

States use ``[..., 4] == [x, y, speed, yaw]`` with yaw in radians.  The main
entry point aligns planner-conditioned ego predictions ``[B,P,K,T,4]`` with
attack candidates ``[B,K,T,4]`` and evaluates all four separating axes without
Python loops over batch, planner, candidate, or time.

SAT margins are screening geometry, not verified simulator collision events.
A positive ``separation_margin`` proves the boxes are disjoint; zero is contact;
a negative value is penetration on every candidate separating axis.  The
corresponding ``collision_margin`` has the opposite sign.  Invalid samples are
assigned ``+inf`` separation and ``-inf`` collision margins so masked reductions
remain safe.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any

import torch
from torch import Tensor

_FLOAT_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}


def _validate_states(states: Tensor, name: str, rank: int | None = None) -> None:
    if not isinstance(states, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if rank is not None and states.ndim != rank:
        raise ValueError(f"{name} must have rank {rank}, got {tuple(states.shape)}")
    if states.ndim < 1 or states.shape[-1] != 4:
        raise ValueError(f"{name} must end in [x,y,speed,yaw], got {tuple(states.shape)}")
    if states.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"{name} must have floating dtype, got {states.dtype}")


def _compute_dtype(*tensors: Tensor) -> torch.dtype:
    dtype = tensors[0].dtype
    for tensor in tensors[1:]:
        dtype = torch.promote_types(dtype, tensor.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


def _as_dimension(
    value: Tensor | Real,
    *,
    target_shape: tuple[int, ...],
    reference: Tensor,
    name: str,
    shared_planner_shape: tuple[int, ...] | None = None,
) -> Tensor:
    if isinstance(value, bool) or not isinstance(value, (Tensor, Real)):
        raise TypeError(f"{name} must be a real scalar or torch.Tensor")
    if isinstance(value, Tensor):
        if value.device != reference.device:
            raise ValueError(f"{name} must be on {reference.device}, got {value.device}")
        if value.dtype not in _FLOAT_DTYPES:
            raise TypeError(f"{name} must have floating dtype, got {value.dtype}")
        dimension = value.to(dtype=reference.dtype)
    else:
        scalar = float(value)
        if not math.isfinite(scalar) or scalar <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
        dimension = torch.as_tensor(scalar, device=reference.device, dtype=reference.dtype)

    if dimension.ndim > len(target_shape):
        raise ValueError(
            f"{name} shape {tuple(dimension.shape)} cannot broadcast to {target_shape}"
        )
    if shared_planner_shape is not None and tuple(dimension.shape) == shared_planner_shape:
        dimension = dimension.unsqueeze(1)

    # Vehicle dimensions most often describe the leftmost axes: [B], [B,P],
    # or [B,K,T].  Prefer that convention, while still accepting explicit
    # standard-broadcast shapes such as [1,1,K,1].
    if dimension.ndim and all(
        source in (1, target)
        for source, target in zip(dimension.shape, target_shape)
    ):
        prefix = dimension.reshape(
            tuple(dimension.shape) + (1,) * (len(target_shape) - dimension.ndim)
        )
        try:
            return torch.broadcast_to(prefix, target_shape)
        except RuntimeError:
            pass
    try:
        return torch.broadcast_to(dimension, target_shape)
    except RuntimeError as error:
        raise ValueError(
            f"{name} shape {tuple(dimension.shape)} cannot broadcast to {target_shape}"
        ) from error


def _as_mask(
    mask: Tensor | None,
    *,
    target_shape: tuple[int, ...],
    reference: Tensor,
    name: str,
    shared_planner_shape: tuple[int, ...] | None = None,
) -> Tensor:
    if mask is None:
        return torch.ones(target_shape, dtype=torch.bool, device=reference.device)
    if not isinstance(mask, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor or None")
    if mask.dtype != torch.bool:
        raise TypeError(f"{name} must have boolean dtype")
    if mask.device != reference.device:
        raise ValueError(f"{name} must be on {reference.device}, got {mask.device}")
    if mask.ndim > len(target_shape):
        raise ValueError(f"{name} shape {tuple(mask.shape)} cannot broadcast to {target_shape}")
    value = mask
    if shared_planner_shape is not None and tuple(value.shape) == shared_planner_shape:
        value = value.unsqueeze(1)
    if value.ndim and all(
        source in (1, target) for source, target in zip(value.shape, target_shape)
    ):
        prefix = value.reshape(tuple(value.shape) + (1,) * (len(target_shape) - value.ndim))
        try:
            return torch.broadcast_to(prefix, target_shape)
        except RuntimeError:
            pass
    try:
        return torch.broadcast_to(value, target_shape)
    except RuntimeError as error:
        raise ValueError(
            f"{name} shape {tuple(mask.shape)} cannot broadcast to {target_shape}"
        ) from error


def oriented_box_corners(
    states: Tensor,
    length: Tensor | Real,
    width: Tensor | Real,
) -> Tensor:
    """Generate counter-clockwise-oriented OBB corners entirely on device.

    ``length`` and ``width`` may be scalars or tensors broadcastable over the
    leading state dimensions.  Prefix shapes such as ``[B]`` and ``[B,P]`` are
    expanded over the remaining axes.  Half and BF16 inputs are computed and
    returned in FP32; FP64 inputs remain FP64.
    """

    _validate_states(states, "states")
    dtype = _compute_dtype(states)
    values = states.to(dtype=dtype)
    leading_shape = tuple(values.shape[:-1])
    box_length = _as_dimension(
        length,
        target_shape=leading_shape,
        reference=values,
        name="length",
    )
    box_width = _as_dimension(
        width,
        target_shape=leading_shape,
        reference=values,
        name="width",
    )

    yaw = values[..., 3]
    cosine = torch.cos(yaw)
    sine = torch.sin(yaw)
    longitudinal = torch.stack((cosine, sine), dim=-1)
    lateral = torch.stack((-sine, cosine), dim=-1)
    signs = values.new_tensor(
        ((1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0))
    )
    offsets = (
        signs[:, 0] * (0.5 * box_length).unsqueeze(-1)
    ).unsqueeze(-1) * longitudinal.unsqueeze(-2)
    offsets = offsets + (
        signs[:, 1] * (0.5 * box_width).unsqueeze(-1)
    ).unsqueeze(-1) * lateral.unsqueeze(-2)
    return values[..., :2].unsqueeze(-2) + offsets


def _axes_from_yaw(yaw: Tensor) -> Tensor:
    cosine = torch.cos(yaw)
    sine = torch.sin(yaw)
    longitudinal = torch.stack((cosine, sine), dim=-1)
    lateral = torch.stack((-sine, cosine), dim=-1)
    return torch.stack((longitudinal, lateral), dim=-2)


def _projected_radius(
    box_axes: Tensor,
    projection_axes: Tensor,
    length: Tensor,
    width: Tensor,
) -> Tensor:
    longitudinal_dot = torch.sum(
        projection_axes * box_axes[..., 0, :].unsqueeze(-2), dim=-1
    ).abs()
    lateral_dot = torch.sum(
        projection_axes * box_axes[..., 1, :].unsqueeze(-2), dim=-1
    ).abs()
    return (
        0.5 * length.unsqueeze(-1) * longitudinal_dot
        + 0.5 * width.unsqueeze(-1) * lateral_dot
    )


def _point_segment_distances(points: Tensor, polygon: Tensor) -> Tensor:
    """Return all vertex-to-edge distances for equal leading dimensions."""

    segment_start = polygon
    segment_end = torch.roll(polygon, shifts=-1, dims=-2)
    point = points.unsqueeze(-2)
    start = segment_start.unsqueeze(-3)
    vector = (segment_end - segment_start).unsqueeze(-3)
    relative = point - start
    denominator = torch.sum(vector * vector, dim=-1).clamp_min(
        torch.finfo(points.dtype).eps
    )
    fraction = (torch.sum(relative * vector, dim=-1) / denominator).clamp(0.0, 1.0)
    closest = start + fraction.unsqueeze(-1) * vector
    return torch.linalg.vector_norm(point - closest, dim=-1)


def _polygon_minimum_distance(
    first_corners: Tensor,
    second_corners: Tensor,
    collision: Tensor,
) -> Tensor:
    first_to_second = _point_segment_distances(first_corners, second_corners)
    second_to_first = _point_segment_distances(second_corners, first_corners)
    distance = torch.minimum(
        first_to_second.amin(dim=(-2, -1)),
        second_to_first.amin(dim=(-2, -1)),
    )
    return torch.where(collision, torch.zeros_like(distance), distance)


@dataclass(frozen=True)
class AlignedOBBResult:
    """Per-timestep geometry for ``[B,P,K,T]`` planner/candidate pairs."""

    collision: Tensor
    valid_mask: Tensor
    separation_margin: Tensor
    collision_margin: Tensor
    soft_collision_margin: Tensor
    minimum_distance: Tensor | None = None
    axis_separation: Tensor | None = None

    def __post_init__(self) -> None:
        expected = tuple(self.collision.shape)
        for name in (
            "valid_mask",
            "separation_margin",
            "collision_margin",
            "soft_collision_margin",
        ):
            tensor = getattr(self, name)
            if tuple(tensor.shape) != expected:
                raise ValueError(f"{name} shape must match collision shape")
        if self.minimum_distance is not None and tuple(self.minimum_distance.shape) != expected:
            raise ValueError("minimum_distance shape must match collision shape")
        if self.axis_separation is not None and tuple(self.axis_separation.shape) != (
            *expected,
            4,
        ):
            raise ValueError("axis_separation must have shape [B,P,K,T,4]")

    @property
    def any_collision(self) -> Tensor:
        """Whether each ``[B,P,K]`` trajectory contains a valid collision."""

        return self.collision.any(dim=-1)

    @property
    def minimum_separation(self) -> Tensor:
        """Minimum valid hard SAT separation over time for each trajectory."""

        return self.separation_margin.amin(dim=-1)

    @property
    def maximum_collision_margin(self) -> Tensor:
        """Maximum valid collision margin over time for each trajectory."""

        return self.collision_margin.amax(dim=-1)


def aligned_obb_sat(
    ego_states: Tensor,
    attack_states: Tensor,
    *,
    ego_length: Tensor | Real = 4.8,
    ego_width: Tensor | Real = 2.0,
    attack_length: Tensor | Real = 4.8,
    attack_width: Tensor | Real = 2.0,
    ego_mask: Tensor | None = None,
    attack_mask: Tensor | None = None,
    valid_mask: Tensor | None = None,
    contact_tolerance: float = 0.0,
    soft_temperature: float = 0.05,
    compute_minimum_distance: bool = False,
    return_axis_separation: bool = False,
) -> AlignedOBBResult:
    """Evaluate aligned ego/attack OBB geometry in one vectorized operation.

    Parameters
    ----------
    ego_states:
        Planner-conditioned predictions with shape ``[B,P,K,T,4]``.
    attack_states:
        Candidate trajectories with shape ``[B,K,T,4]``.  They are expanded as
        a view across planners, not materialized by a CPU or NumPy round trip.
    masks:
        Boolean validity masks.  ``attack_mask`` has shape broadcastable to
        ``[B,K,T]``.  Ego and joint masks broadcast to ``[B,P,K,T]`` and also
        accept ``[B,K,T]`` to share validity across planners.
    contact_tolerance:
        Non-negative safety padding in metres.  A pair collides when its hard
        SAT separation is no greater than this value.
    soft_temperature:
        Positive temperature for ``-tau*logsumexp(axis_gap/tau)``.  This is a
        conservative differentiable approximation to the collision margin.
    compute_minimum_distance:
        Additionally compute exact Euclidean polygon distance (zero on overlap)
        through vectorized vertex-to-edge distances.  This costs more memory
        than SAT and is therefore opt-in.
    """

    _validate_states(ego_states, "ego_states", rank=5)
    _validate_states(attack_states, "attack_states", rank=4)
    if ego_states.device != attack_states.device:
        raise ValueError("ego_states and attack_states must share a device")
    batch_size, planner_count, candidate_count, horizon, _ = ego_states.shape
    if tuple(attack_states.shape[:3]) != (batch_size, candidate_count, horizon):
        raise ValueError(
            "attack_states must match ego batch, candidate, and time dimensions; "
            f"got ego {tuple(ego_states.shape)} and attack {tuple(attack_states.shape)}"
        )
    if (
        isinstance(contact_tolerance, bool)
        or not isinstance(contact_tolerance, Real)
        or not math.isfinite(float(contact_tolerance))
        or float(contact_tolerance) < 0.0
    ):
        raise ValueError("contact_tolerance must be finite and non-negative")
    if (
        isinstance(soft_temperature, bool)
        or not isinstance(soft_temperature, Real)
        or not math.isfinite(float(soft_temperature))
        or float(soft_temperature) <= 0.0
    ):
        raise ValueError("soft_temperature must be finite and positive")

    dtype = _compute_dtype(ego_states, attack_states)
    ego = ego_states.to(dtype=dtype)
    attack = attack_states.to(dtype=dtype)
    target_shape = (batch_size, planner_count, candidate_count, horizon)
    attack_shape = (batch_size, candidate_count, horizon)

    ego_valid = _as_mask(
        ego_mask,
        target_shape=target_shape,
        reference=ego,
        name="ego_mask",
        shared_planner_shape=attack_shape,
    )
    attack_valid_base = _as_mask(
        attack_mask,
        target_shape=attack_shape,
        reference=attack,
        name="attack_mask",
    )
    joint_valid = _as_mask(
        valid_mask,
        target_shape=target_shape,
        reference=ego,
        name="valid_mask",
        shared_planner_shape=attack_shape,
    )
    pair_valid = ego_valid & attack_valid_base.unsqueeze(1) & joint_valid

    # Prevent padded NaNs from contaminating batched trigonometry.  A valid
    # state is still required to be finite by the caller's data contract.
    ego = torch.where(pair_valid.unsqueeze(-1), ego, torch.zeros_like(ego))
    attack_used = pair_valid.any(dim=1)
    attack = torch.where(attack_used.unsqueeze(-1), attack, torch.zeros_like(attack))

    ego_l = _as_dimension(
        ego_length,
        target_shape=target_shape,
        reference=ego,
        name="ego_length",
        shared_planner_shape=attack_shape,
    )
    ego_w = _as_dimension(
        ego_width,
        target_shape=target_shape,
        reference=ego,
        name="ego_width",
        shared_planner_shape=attack_shape,
    )
    attack_l_base = _as_dimension(
        attack_length,
        target_shape=attack_shape,
        reference=attack,
        name="attack_length",
    )
    attack_w_base = _as_dimension(
        attack_width,
        target_shape=attack_shape,
        reference=attack,
        name="attack_width",
    )
    attack_l = attack_l_base.unsqueeze(1).expand(target_shape)
    attack_w = attack_w_base.unsqueeze(1).expand(target_shape)

    ego_axes = _axes_from_yaw(ego[..., 3])
    attack_axes_base = _axes_from_yaw(attack[..., 3])
    attack_axes = attack_axes_base.unsqueeze(1).expand(*target_shape, 2, 2)
    projection_axes = torch.cat((ego_axes, attack_axes), dim=-2)

    center_delta = attack[..., :2].unsqueeze(1) - ego[..., :2]
    projected_centers = torch.sum(
        center_delta.unsqueeze(-2) * projection_axes, dim=-1
    ).abs()
    ego_radius = _projected_radius(ego_axes, projection_axes, ego_l, ego_w)
    attack_radius = _projected_radius(
        attack_axes, projection_axes, attack_l, attack_w
    )
    axis_separation = projected_centers - ego_radius - attack_radius
    hard_separation = axis_separation.amax(dim=-1)
    tolerance = hard_separation.new_tensor(float(contact_tolerance))
    collision = (hard_separation <= tolerance) & pair_valid
    collision_margin = tolerance - hard_separation
    temperature = hard_separation.new_tensor(float(soft_temperature))
    soft_separation = temperature * torch.logsumexp(
        axis_separation / temperature, dim=-1
    )
    soft_collision_margin = tolerance - soft_separation

    positive_infinity = torch.full_like(hard_separation, torch.inf)
    negative_infinity = torch.full_like(hard_separation, -torch.inf)
    separation_output = torch.where(pair_valid, hard_separation, positive_infinity)
    collision_output = torch.where(pair_valid, collision_margin, negative_infinity)
    soft_output = torch.where(pair_valid, soft_collision_margin, negative_infinity)

    minimum_distance: Tensor | None = None
    if compute_minimum_distance:
        ego_corners = oriented_box_corners(ego, ego_l, ego_w)
        attack_corners_base = oriented_box_corners(
            attack, attack_l_base, attack_w_base
        )
        attack_corners = attack_corners_base.unsqueeze(1).expand(
            *target_shape, 4, 2
        )
        geometric_overlap = hard_separation <= 0.0
        minimum_distance = _polygon_minimum_distance(
            ego_corners, attack_corners, geometric_overlap
        )
        minimum_distance = torch.where(
            pair_valid, minimum_distance, positive_infinity
        )

    axes_output = None
    if return_axis_separation:
        axes_output = torch.where(
            pair_valid.unsqueeze(-1),
            axis_separation,
            torch.full_like(axis_separation, torch.inf),
        )
    return AlignedOBBResult(
        collision=collision,
        valid_mask=pair_valid,
        separation_margin=separation_output,
        collision_margin=collision_output,
        soft_collision_margin=soft_output,
        minimum_distance=minimum_distance,
        axis_separation=axes_output,
    )


def aligned_obb_risk(*args: Any, **kwargs: Any) -> AlignedOBBResult:
    """Readable alias for :func:`aligned_obb_sat`."""

    return aligned_obb_sat(*args, **kwargs)


__all__ = [
    "AlignedOBBResult",
    "aligned_obb_risk",
    "aligned_obb_sat",
    "oriented_box_corners",
]
