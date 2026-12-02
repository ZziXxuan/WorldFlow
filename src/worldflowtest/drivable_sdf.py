"""Cached GPU signed-distance fields for fast drivable-area screening.

The polygon representation in :mod:`worldflowtest.map_geometry` is the
topology/audit authority.  This module is its runtime acceleration layer: an
upstream, explicitly semantic road union is rasterized once, and candidate
footprints query the cached texture with ``torch.grid_sample``.  A positive
value is inside the drivable union, zero is its boundary, and a negative value
is outside.

Queries outside raster coverage are *unknown*, not verified off-road events.
They therefore return ``offroad=True`` together with ``valid=False`` so a
scientific caller can fail closed without promoting missing map coverage to a
failure label.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import torch
import torch.nn.functional as F
from torch import Tensor

_FLOAT_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}


def _float_tensor(value: Tensor, name: str, rank: int) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.ndim != rank:
        raise ValueError(f"{name} must have rank {rank}, got {tuple(value.shape)}")
    if value.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"{name} must have floating dtype")
    return value.float() if value.dtype in {torch.float16, torch.bfloat16} else value


def _batch_scalar(
    value: Tensor | Real,
    *,
    batch_size: int,
    reference: Tensor,
    name: str,
) -> Tensor:
    if isinstance(value, bool) or not isinstance(value, (Tensor, Real)):
        raise TypeError(f"{name} must be a real scalar or torch.Tensor")
    if isinstance(value, Tensor):
        if value.device != reference.device:
            raise ValueError(f"{name} and grid must share a device")
        if value.dtype not in _FLOAT_DTYPES:
            raise TypeError(f"{name} must have floating dtype")
        result = value.to(dtype=reference.dtype)
        if result.ndim == 0:
            result = result.expand(batch_size)
        elif tuple(result.shape) != (batch_size,):
            raise ValueError(f"{name} must be scalar or shape [{batch_size}]")
    else:
        result = torch.full(
            (batch_size,), float(value), dtype=reference.dtype, device=reference.device
        )
    if not torch.isfinite(result).all() or torch.any(result <= 0.0):
        raise ValueError(f"{name} must contain finite positive values")
    return result


@dataclass(frozen=True)
class CachedDrivableSDF:
    """One batch of cached local-frame signed-distance textures.

    ``grid`` has shape ``[B,1,H,W]``. ``origin_xy[b]`` is the local metric
    coordinate of pixel ``grid[b,0,0,0]`` and ``resolution_m[b]`` is the equal
    x/y pixel spacing.  Each valid row must cover the complete testing region;
    coverage misses remain visible through query validity masks.
    """

    grid: Tensor
    origin_xy: Tensor
    resolution_m: Tensor
    geometry_valid: Tensor
    source: str

    def __post_init__(self) -> None:
        if self.grid.ndim != 4 or self.grid.shape[1] != 1:
            raise ValueError("grid must have shape [B,1,H,W]")
        if self.grid.shape[-2] < 2 or self.grid.shape[-1] < 2:
            raise ValueError("grid height and width must both be at least two")
        batch_size = int(self.grid.shape[0])
        if tuple(self.origin_xy.shape) != (batch_size, 2):
            raise ValueError(f"origin_xy must have shape [{batch_size},2]")
        if tuple(self.resolution_m.shape) != (batch_size,):
            raise ValueError(f"resolution_m must have shape [{batch_size}]")
        if tuple(self.geometry_valid.shape) != (batch_size,):
            raise ValueError(f"geometry_valid must have shape [{batch_size}]")
        if self.geometry_valid.dtype != torch.bool:
            raise TypeError("geometry_valid must have boolean dtype")
        tensors = (self.origin_xy, self.resolution_m, self.geometry_valid)
        if any(value.device != self.grid.device for value in tensors):
            raise ValueError("all SDF tensors must share a device")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must be a non-empty string")

    @property
    def batch_size(self) -> int:
        return int(self.grid.shape[0])

    @property
    def device(self) -> torch.device:
        return self.grid.device

    @property
    def height(self) -> int:
        return int(self.grid.shape[-2])

    @property
    def width(self) -> int:
        return int(self.grid.shape[-1])

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> CachedDrivableSDF:
        """Move a built texture without rebuilding or re-rasterizing it."""

        return CachedDrivableSDF(
            grid=self.grid.to(device=device, non_blocking=non_blocking),
            origin_xy=self.origin_xy.to(device=device, non_blocking=non_blocking),
            resolution_m=self.resolution_m.to(device=device, non_blocking=non_blocking),
            geometry_valid=self.geometry_valid.to(device=device, non_blocking=non_blocking),
            source=self.source,
        )


@dataclass(frozen=True)
class SDFPointQuery:
    """Signed distance and independent evidence validity for point queries."""

    signed_distance_m: Tensor
    offroad: Tensor
    valid: Tensor

    @property
    def onroad(self) -> Tensor:
        return self.valid & ~self.offroad


@dataclass(frozen=True)
class SDFFootprintQuery:
    """Minimum sampled footprint clearance for each queried vehicle pose."""

    minimum_signed_distance_m: Tensor
    offroad: Tensor
    valid: Tensor

    @property
    def onroad(self) -> Tensor:
        return self.valid & ~self.offroad


def build_cached_drivable_sdf(
    grid: Tensor,
    origin_xy: Tensor,
    resolution_m: Tensor | Real,
    *,
    geometry_valid: Tensor | None = None,
    source: str = "explicit_drivable_sdf",
) -> CachedDrivableSDF:
    """Validate and cache an explicitly sourced signed-distance raster."""

    checked = _float_tensor(grid, "grid", 3)
    checked = checked[:, None]
    origin = _float_tensor(origin_xy, "origin_xy", 2).to(dtype=checked.dtype)
    batch_size = int(checked.shape[0])
    if tuple(origin.shape) != (batch_size, 2):
        raise ValueError(f"origin_xy must have shape [{batch_size},2]")
    if origin.device != checked.device:
        raise ValueError("origin_xy and grid must share a device")
    resolution = _batch_scalar(
        resolution_m,
        batch_size=batch_size,
        reference=checked,
        name="resolution_m",
    )
    if geometry_valid is None:
        valid = torch.ones(batch_size, dtype=torch.bool, device=checked.device)
    else:
        if not isinstance(geometry_valid, Tensor):
            raise TypeError("geometry_valid must be a torch.Tensor")
        if tuple(geometry_valid.shape) != (batch_size,):
            raise ValueError(f"geometry_valid must have shape [{batch_size}]")
        if geometry_valid.dtype != torch.bool:
            raise TypeError("geometry_valid must have boolean dtype")
        if geometry_valid.device != checked.device:
            raise ValueError("geometry_valid and grid must share a device")
        valid = geometry_valid
    finite_rows = torch.isfinite(checked).all(dim=(1, 2, 3)) & torch.isfinite(origin).all(dim=1)
    if torch.any(valid & ~finite_rows):
        raise ValueError("valid SDF rows must contain only finite grid/origin values")
    safe_grid = torch.nan_to_num(checked, nan=-torch.inf, posinf=-torch.inf, neginf=-torch.inf)
    safe_origin = torch.nan_to_num(origin, nan=0.0, posinf=0.0, neginf=0.0)
    return CachedDrivableSDF(
        grid=safe_grid,
        origin_xy=safe_origin,
        resolution_m=resolution,
        geometry_valid=valid & finite_rows,
        source=source.strip(),
    )


def query_sdf_points(geometry: CachedDrivableSDF, points: Tensor) -> SDFPointQuery:
    """Bilinearly query local points ``[B,...,2]`` in one texture operation."""

    if not isinstance(geometry, CachedDrivableSDF):
        raise TypeError("geometry must be CachedDrivableSDF")
    if not isinstance(points, Tensor):
        raise TypeError("points must be a torch.Tensor")
    if points.ndim < 2 or points.shape[-1] != 2:
        raise ValueError("points must have shape [B,...,2]")
    if int(points.shape[0]) != geometry.batch_size:
        raise ValueError("points and geometry must have the same batch size")
    if points.dtype not in _FLOAT_DTYPES:
        raise TypeError("points must have floating dtype")
    if points.device != geometry.device:
        raise ValueError("points and geometry must share a device")
    query_shape = tuple(int(size) for size in points.shape[1:-1])
    flat = points.reshape(geometry.batch_size, -1, 2).to(dtype=geometry.grid.dtype)
    finite = torch.isfinite(flat).all(dim=-1)
    safe = torch.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
    pixel = (safe - geometry.origin_xy[:, None]) / geometry.resolution_m[:, None, None]
    x = pixel[..., 0]
    y = pixel[..., 1]
    coverage = (x >= 0.0) & (x <= geometry.width - 1) & (y >= 0.0) & (
        y <= geometry.height - 1
    )
    normalized_x = 2.0 * x / float(geometry.width - 1) - 1.0
    normalized_y = 2.0 * y / float(geometry.height - 1) - 1.0
    sample_grid = torch.stack((normalized_x, normalized_y), dim=-1)[:, None]
    sampled = F.grid_sample(
        geometry.grid,
        sample_grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[:, 0, 0]
    valid = finite & coverage & geometry.geometry_valid[:, None]
    signed_distance = torch.where(valid, sampled, torch.full_like(sampled, -torch.inf))
    offroad = (signed_distance < 0.0) | ~valid
    return SDFPointQuery(
        signed_distance_m=signed_distance.reshape((geometry.batch_size, *query_shape)),
        offroad=offroad.reshape((geometry.batch_size, *query_shape)),
        valid=valid.reshape((geometry.batch_size, *query_shape)),
    )


def _checked_dimension(value: Tensor | Real, reference: Tensor, name: str) -> Tensor:
    leading_shape = tuple(int(size) for size in reference.shape[:-1])
    if isinstance(value, bool) or not isinstance(value, (Tensor, Real)):
        raise TypeError(f"{name} must be a real scalar or torch.Tensor")
    if isinstance(value, Tensor):
        if value.device != reference.device:
            raise ValueError(f"{name} and states must share a device")
        if value.dtype not in _FLOAT_DTYPES:
            raise TypeError(f"{name} must have floating dtype")
        dimension = value.to(dtype=reference.dtype)
        if dimension.ndim and dimension.shape[0] == leading_shape[0]:
            dimension = dimension.reshape(
                *dimension.shape, *((1,) * (len(leading_shape) - dimension.ndim))
            )
        try:
            dimension = torch.broadcast_to(dimension, leading_shape)
        except RuntimeError as error:
            raise ValueError(f"{name} cannot broadcast to {leading_shape}") from error
    else:
        scalar = float(value)
        if not math.isfinite(scalar) or scalar <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
        dimension = torch.full(leading_shape, scalar, device=reference.device, dtype=reference.dtype)
    if not torch.isfinite(dimension).all() or torch.any(dimension <= 0.0):
        raise ValueError(f"{name} must contain finite positive values")
    return dimension


def query_sdf_footprints(
    geometry: CachedDrivableSDF,
    states: Tensor,
    *,
    length_m: Tensor | Real,
    width_m: Tensor | Real,
    boundary_tolerance_m: float = 0.0,
) -> SDFFootprintQuery:
    """Query a 3x3 lattice over every oriented rectangular footprint.

    Nine samples (corners, edge midpoints, and centre) provide a conservative
    fast raster query while keeping the operation independent of the number of
    source lane polygons.  ``minimum_signed_distance_m`` is a continuous
    screening margin; only MetaDrive observations may become failure labels.
    """

    if not isinstance(states, Tensor):
        raise TypeError("states must be a torch.Tensor")
    if states.ndim < 2 or states.shape[-1] not in {3, 4}:
        raise ValueError("states must have shape [B,...,3] or [B,...,4]")
    if int(states.shape[0]) != geometry.batch_size:
        raise ValueError("states and geometry must have the same batch size")
    if states.dtype not in _FLOAT_DTYPES:
        raise TypeError("states must have floating dtype")
    if states.device != geometry.device:
        raise ValueError("states and geometry must share a device")
    if (
        isinstance(boundary_tolerance_m, bool)
        or not isinstance(boundary_tolerance_m, Real)
        or not math.isfinite(float(boundary_tolerance_m))
        or float(boundary_tolerance_m) < 0.0
    ):
        raise ValueError("boundary_tolerance_m must be finite and non-negative")
    values = states.float() if states.dtype in {torch.float16, torch.bfloat16} else states
    length = _checked_dimension(length_m, values, "length_m")
    width = _checked_dimension(width_m, values, "width_m")
    yaw = values[..., 2] if values.shape[-1] == 3 else values[..., 3]
    lattice = values.new_tensor(
        [
            [-0.5, -0.5],
            [-0.5, 0.0],
            [-0.5, 0.5],
            [0.0, -0.5],
            [0.0, 0.0],
            [0.0, 0.5],
            [0.5, -0.5],
            [0.5, 0.0],
            [0.5, 0.5],
        ]
    )
    local_x = length[..., None] * lattice[:, 0]
    local_y = width[..., None] * lattice[:, 1]
    cosine = torch.cos(yaw)[..., None]
    sine = torch.sin(yaw)[..., None]
    offset_x = cosine * local_x - sine * local_y
    offset_y = sine * local_x + cosine * local_y
    samples = values[..., :2, None] + torch.stack((offset_x, offset_y), dim=-2)
    # The expression above constructs [...,2,S]; transpose to [...,S,2].
    samples = samples.transpose(-1, -2)
    point_query = query_sdf_points(geometry, samples)
    minimum = point_query.signed_distance_m.amin(dim=-1)
    valid = point_query.valid.all(dim=-1)
    offroad = (minimum < -float(boundary_tolerance_m)) | ~valid
    return SDFFootprintQuery(
        minimum_signed_distance_m=minimum,
        offroad=offroad,
        valid=valid,
    )


__all__ = [
    "CachedDrivableSDF",
    "SDFFootprintQuery",
    "SDFPointQuery",
    "build_cached_drivable_sdf",
    "query_sdf_footprints",
    "query_sdf_points",
]
