"""Rasterize audited lane polygons into a fast ego-local signed-distance grid."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from numbers import Real

import numpy as np
from numpy.typing import NDArray

from .road_geometry import (
    ROAD_GEOMETRY_FIXED_WIDTH_FALLBACK_SOURCE,
    ROAD_GEOMETRY_SOURCE,
    RoadGeometry,
)

ROAD_SDF_SOURCE = "scenarionet_lane_width_union_sdf"
ROAD_SDF_FIXED_WIDTH_FALLBACK_SOURCE = (
    "scenarionet_lane_width_fixed_missing_width_fallback_union_sdf"
)
_ROAD_SDF_SOURCE_BY_GEOMETRY_SOURCE = {
    ROAD_GEOMETRY_SOURCE: ROAD_SDF_SOURCE,
    ROAD_GEOMETRY_FIXED_WIDTH_FALLBACK_SOURCE: ROAD_SDF_FIXED_WIDTH_FALLBACK_SOURCE,
}


@dataclass(frozen=True)
class RoadSDFConfig:
    """Fixed local raster support shared by offline and simulator builders."""

    x_min_m: float = -60.0
    x_max_m: float = 150.0
    y_min_m: float = -80.0
    y_max_m: float = 80.0
    resolution_m: float = 0.5

    def __post_init__(self) -> None:
        for name in ("x_min_m", "x_max_m", "y_min_m", "y_max_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(
                float(value)
            ):
                raise ValueError(f"{name} must be a finite real number")
        if self.x_max_m <= self.x_min_m or self.y_max_m <= self.y_min_m:
            raise ValueError("SDF maximum bounds must be larger than minimum bounds")
        if (
            isinstance(self.resolution_m, bool)
            or not isinstance(self.resolution_m, Real)
            or not math.isfinite(float(self.resolution_m))
            or float(self.resolution_m) <= 0.0
        ):
            raise ValueError("resolution_m must be a finite positive real number")
        for span in (
            self.x_max_m - self.x_min_m,
            self.y_max_m - self.y_min_m,
        ):
            pixels = span / float(self.resolution_m)
            if not math.isclose(pixels, round(pixels), abs_tol=1e-8):
                raise ValueError("SDF bounds must be integer multiples of resolution_m")

    @property
    def width(self) -> int:
        return round((self.x_max_m - self.x_min_m) / self.resolution_m) + 1

    @property
    def height(self) -> int:
        return round((self.y_max_m - self.y_min_m) / self.resolution_m) + 1


@dataclass(frozen=True)
class RoadSDF:
    """One fixed-shape signed-distance raster with source provenance."""

    grid: NDArray[np.float32]
    origin_xy: NDArray[np.float32]
    resolution_m: float
    geometry_valid: bool
    source: str
    polygon_sha256: str

    def __post_init__(self) -> None:
        grid = np.asarray(self.grid, dtype=np.float32)
        origin = np.asarray(self.origin_xy, dtype=np.float32)
        if grid.ndim != 2 or min(grid.shape) < 2:
            raise ValueError("grid must be a two-dimensional raster")
        if origin.shape != (2,) or not np.all(np.isfinite(origin)):
            raise ValueError("origin_xy must be a finite [2] vector")
        if not np.all(np.isfinite(grid)):
            raise ValueError("grid must contain only finite signed distances")
        if not math.isfinite(float(self.resolution_m)) or self.resolution_m <= 0.0:
            raise ValueError("resolution_m must be finite and positive")
        if self.source not in _ROAD_SDF_SOURCE_BY_GEOMETRY_SOURCE.values():
            raise ValueError("source must identify an audited road-SDF construction strategy")
        if len(self.polygon_sha256) != 64:
            raise ValueError("polygon_sha256 must be a SHA-256 hex digest")
        object.__setattr__(self, "grid", grid)
        object.__setattr__(self, "origin_xy", origin)
        object.__setattr__(self, "geometry_valid", bool(self.geometry_valid))


def _polygon_digest(geometry: RoadGeometry, config: RoadSDFConfig) -> str:
    digest = hashlib.sha256()
    digest.update(geometry.polygons.tobytes(order="C"))
    digest.update(geometry.vertex_mask.tobytes(order="C"))
    digest.update(geometry.polygon_mask.tobytes(order="C"))
    digest.update(geometry.source.encode("utf-8"))
    digest.update(
        json.dumps(
            geometry.audit.to_mapping(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    )
    digest.update(
        json.dumps(asdict(config), sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    return digest.hexdigest()


def rasterize_road_geometry(
    geometry: RoadGeometry,
    config: RoadSDFConfig | None = None,
) -> RoadSDF:
    """Union semantic lane polygons, then compute a metric signed distance.

    Shapely is used only once on CPU while preparing a scene.  Runtime queries
    consume the resulting dense grid through :mod:`worldflowtest.drivable_sdf`.
    Holes and internal lane boundaries are handled by the polygon union before
    rasterization, so lane changes are not falsely classified as off-road.
    """

    if not isinstance(geometry, RoadGeometry):
        raise TypeError("geometry must be RoadGeometry")
    if geometry.source not in _ROAD_SDF_SOURCE_BY_GEOMETRY_SOURCE:
        raise ValueError("road geometry source is not an audited lane-width polygon source")
    cfg = config or RoadSDFConfig()
    sdf_source = _ROAD_SDF_SOURCE_BY_GEOMETRY_SOURCE[geometry.source]
    digest = _polygon_digest(geometry, cfg)
    empty = np.full((cfg.height, cfg.width), -float(cfg.resolution_m), dtype=np.float32)
    if not geometry.geometry_valid:
        return RoadSDF(
            grid=empty,
            origin_xy=np.asarray([cfg.x_min_m, cfg.y_min_m], dtype=np.float32),
            resolution_m=float(cfg.resolution_m),
            geometry_valid=False,
            source=sdf_source,
            polygon_sha256=digest,
        )

    try:
        from scipy.ndimage import distance_transform_edt
        from shapely import intersects_xy
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
    except ImportError as error:  # pragma: no cover - environment contract covers this
        raise RuntimeError("SciPy and Shapely are required to rasterize road geometry") from error

    polygons = []
    for index in np.flatnonzero(geometry.polygon_mask):
        vertices = geometry.polygons[index, geometry.vertex_mask[index]].astype(np.float64)
        polygon = Polygon(vertices)
        if not polygon.is_valid:
            polygon = polygon.buffer(0.0)
        if polygon.is_empty or not polygon.is_valid or polygon.area <= 0.0:
            raise ValueError(f"selected lane polygon {index} is invalid after repair")
        polygons.append(polygon)
    road_union = unary_union(polygons)
    if road_union.is_empty or not road_union.is_valid:
        raise ValueError("drivable lane union is empty or invalid")

    x = cfg.x_min_m + np.arange(cfg.width, dtype=np.float64) * cfg.resolution_m
    y = cfg.y_min_m + np.arange(cfg.height, dtype=np.float64) * cfg.resolution_m
    xx, yy = np.meshgrid(x, y)
    mask = np.asarray(intersects_xy(road_union, xx, yy), dtype=bool)
    if not np.any(mask):
        return RoadSDF(
            grid=empty,
            origin_xy=np.asarray([cfg.x_min_m, cfg.y_min_m], dtype=np.float32),
            resolution_m=float(cfg.resolution_m),
            geometry_valid=False,
            source=sdf_source,
            polygon_sha256=digest,
        )
    inside_pixels = distance_transform_edt(mask)
    outside_pixels = distance_transform_edt(~mask)
    half_pixel = 0.5
    signed_pixels = np.where(
        mask,
        np.maximum(inside_pixels - half_pixel, 0.0),
        -np.maximum(outside_pixels - half_pixel, 0.0),
    )
    grid = (signed_pixels * float(cfg.resolution_m)).astype(np.float32)
    return RoadSDF(
        grid=grid,
        origin_xy=np.asarray([cfg.x_min_m, cfg.y_min_m], dtype=np.float32),
        resolution_m=float(cfg.resolution_m),
        geometry_valid=True,
        source=sdf_source,
        polygon_sha256=digest,
    )


__all__ = [
    "ROAD_SDF_FIXED_WIDTH_FALLBACK_SOURCE",
    "ROAD_SDF_SOURCE",
    "RoadSDF",
    "RoadSDFConfig",
    "rasterize_road_geometry",
]
