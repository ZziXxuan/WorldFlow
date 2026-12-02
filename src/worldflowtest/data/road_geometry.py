"""Auditable drivable-lane polygons from raw ScenarioNet map features.

The prepared ``map_context`` point cloud intentionally has no role here: it
mixes lane centerlines, road markings, and road edges after discarding feature
identity and ordering.  Such points cannot be promoted back into a drivable
area.  This module accepts only explicitly typed motor-vehicle lane features
whose centerline and per-point left/right widths provide enough evidence to
construct a lane surface polygon.  Its default policy rejects missing width
evidence.  An explicitly configured fixed-half-width fallback is available for
datasets whose lane centerlines are authoritative but whose intersection width
fields are absent; its use is separately counted and receives distinct source
provenance.

The output uses fixed capacities so many scenes can later be stacked without
object arrays.  Every selected polygon is closed and deterministically
resampled along its boundary arclength.  Missing or malformed evidence is
reported through reason counts rather than silently repaired from unrelated
map features.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

MISSING_WIDTH_POLICY_STRICT_REJECT: Final = "strict_reject"
MISSING_WIDTH_POLICY_FIXED_HALF_WIDTH: Final = "fixed_half_width"
ROAD_GEOMETRY_SOURCE: Final = "scenarionet_lane_width_polygon"
ROAD_GEOMETRY_FIXED_WIDTH_FALLBACK_SOURCE: Final = (
    "scenarionet_lane_width_polygon_with_fixed_missing_width_fallback"
)
_ROAD_GEOMETRY_SOURCE_BY_POLICY: Final = {
    MISSING_WIDTH_POLICY_STRICT_REJECT: ROAD_GEOMETRY_SOURCE,
    MISSING_WIDTH_POLICY_FIXED_HALF_WIDTH: ROAD_GEOMETRY_FIXED_WIDTH_FALLBACK_SOURCE,
}
MOTOR_VEHICLE_LANE_TYPES: Final = frozenset(
    {
        "LANE_SURFACE_STREET",
        "LANE_FREEWAY",
    }
)


@dataclass(frozen=True)
class RoadGeometryConfig:
    """Capacity, evidence, and spatial policy for lane polygon extraction."""

    max_polygons: int = 64
    max_vertices: int = 64
    max_distance_m: float | None = 80.0
    min_valid_width_samples: int = 2
    min_half_width_m: float = 0.1
    missing_width_policy: str = MISSING_WIDTH_POLICY_STRICT_REJECT
    fixed_half_width_m: float = 1.8
    min_centerline_length_m: float = 0.5
    min_polygon_area_m2: float = 0.5
    motor_vehicle_lane_types: tuple[str, ...] = (
        "LANE_SURFACE_STREET",
        "LANE_FREEWAY",
    )

    def __post_init__(self) -> None:
        for name in ("max_polygons", "max_vertices", "min_valid_width_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_vertices < 4:
            raise ValueError("max_vertices must be at least four for a closed polygon")
        for name in (
            "min_half_width_m",
            "fixed_half_width_m",
            "min_centerline_length_m",
            "min_polygon_area_m2",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise ValueError(f"{name} must be a finite positive real number")
        policy = str(self.missing_width_policy).strip().lower()
        if policy not in _ROAD_GEOMETRY_SOURCE_BY_POLICY:
            raise ValueError(
                "missing_width_policy must be one of "
                f"{sorted(_ROAD_GEOMETRY_SOURCE_BY_POLICY)}"
            )
        if float(self.fixed_half_width_m) < float(self.min_half_width_m):
            raise ValueError("fixed_half_width_m must be at least min_half_width_m")
        if self.max_distance_m is not None and (
            isinstance(self.max_distance_m, bool)
            or not isinstance(self.max_distance_m, Real)
            or not math.isfinite(float(self.max_distance_m))
            or float(self.max_distance_m) <= 0.0
        ):
            raise ValueError("max_distance_m must be a finite positive real or None")
        lane_types = tuple(str(value).strip().upper() for value in self.motor_vehicle_lane_types)
        if not lane_types or len(lane_types) != len(set(lane_types)):
            raise ValueError("motor_vehicle_lane_types must be non-empty and unique")
        if "LANE_SURFACE_STREET" not in lane_types:
            raise ValueError("motor_vehicle_lane_types must include LANE_SURFACE_STREET")
        unsupported = set(lane_types).difference(MOTOR_VEHICLE_LANE_TYPES)
        if unsupported:
            raise ValueError(
                "only known motor-vehicle lane types are accepted; unsupported "
                f"types: {sorted(unsupported)}"
            )
        object.__setattr__(self, "motor_vehicle_lane_types", lane_types)
        object.__setattr__(self, "missing_width_policy", policy)


@dataclass(frozen=True)
class RoadGeometryAudit:
    """Counts explaining how raw map features became the fixed output.

    Fallback counts cover eligible lane-feature construction attempts where a
    fixed value was actually substituted, including attempts later rejected
    for an independent geometric reason.  They therefore audit evidence use,
    rather than only the final selected polygons.
    """

    total_features: int
    eligible_lane_features: int
    constructed_lane_polygons: int
    selected_lane_polygons: int
    truncated_lane_polygons: int
    skipped_by_reason: Mapping[str, int]
    missing_width_policy: str = MISSING_WIDTH_POLICY_STRICT_REJECT
    fixed_half_width_m: float | None = None
    fallback_lane_features: int = 0
    fallback_side_count: int = 0
    fallback_left_side_count: int = 0
    fallback_right_side_count: int = 0
    fallback_both_sides_lane_features: int = 0

    def __post_init__(self) -> None:
        counts = (
            self.total_features,
            self.eligible_lane_features,
            self.constructed_lane_polygons,
            self.selected_lane_polygons,
            self.truncated_lane_polygons,
            self.fallback_lane_features,
            self.fallback_side_count,
            self.fallback_left_side_count,
            self.fallback_right_side_count,
            self.fallback_both_sides_lane_features,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counts
        ):
            raise ValueError("road geometry audit counts must be non-negative integers")
        normalized: dict[str, int] = {}
        for raw_name, raw_value in self.skipped_by_reason.items():
            name = str(raw_name)
            value = int(raw_value)
            if not name or value < 0:
                raise ValueError("skipped reason names/counts are invalid")
            if value:
                normalized[name] = value
        object.__setattr__(self, "skipped_by_reason", dict(sorted(normalized.items())))
        policy = str(self.missing_width_policy).strip().lower()
        if policy not in _ROAD_GEOMETRY_SOURCE_BY_POLICY:
            raise ValueError("road geometry audit has an invalid missing-width policy")
        if self.fallback_side_count != (
            self.fallback_left_side_count + self.fallback_right_side_count
        ):
            raise ValueError("fallback side total must equal left plus right counts")
        if self.fallback_lane_features > self.eligible_lane_features:
            raise ValueError("fallback lanes cannot exceed eligible lane features")
        if self.fallback_both_sides_lane_features > self.fallback_lane_features:
            raise ValueError("both-side fallback lanes cannot exceed fallback lanes")
        if self.fallback_side_count < self.fallback_lane_features:
            raise ValueError("every fallback lane must have at least one fallback side")
        if policy == MISSING_WIDTH_POLICY_STRICT_REJECT:
            if self.fixed_half_width_m is not None or self.fallback_side_count:
                raise ValueError("strict-reject audit cannot report fixed-width fallback")
        else:
            value = self.fixed_half_width_m
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise ValueError("fallback audit must record a finite positive half-width")
            object.__setattr__(self, "fixed_half_width_m", float(value))
        object.__setattr__(self, "missing_width_policy", policy)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "total_features": self.total_features,
            "eligible_lane_features": self.eligible_lane_features,
            "constructed_lane_polygons": self.constructed_lane_polygons,
            "selected_lane_polygons": self.selected_lane_polygons,
            "truncated_lane_polygons": self.truncated_lane_polygons,
            "skipped_by_reason": dict(self.skipped_by_reason),
            "missing_width_policy": self.missing_width_policy,
            "fixed_half_width_m": self.fixed_half_width_m,
            "fallback_lane_features": self.fallback_lane_features,
            "fallback_side_count": self.fallback_side_count,
            "fallback_left_side_count": self.fallback_left_side_count,
            "fallback_right_side_count": self.fallback_right_side_count,
            "fallback_both_sides_lane_features": self.fallback_both_sides_lane_features,
        }


@dataclass(frozen=True)
class RoadGeometry:
    """Fixed-capacity ego-local lane polygons and their provenance."""

    polygons: NDArray[np.float32]
    vertex_mask: NDArray[np.bool_]
    polygon_mask: NDArray[np.bool_]
    geometry_valid: bool
    source: str
    audit: RoadGeometryAudit
    selected_feature_ids: tuple[str, ...]
    selected_distances_m: tuple[float, ...]

    def __post_init__(self) -> None:
        polygons = np.asarray(self.polygons, dtype=np.float32)
        vertex_mask = np.asarray(self.vertex_mask, dtype=bool)
        polygon_mask = np.asarray(self.polygon_mask, dtype=bool)
        if polygons.ndim != 3 or polygons.shape[-1] != 2:
            raise ValueError("polygons must have shape [R,V,2]")
        if vertex_mask.shape != polygons.shape[:2]:
            raise ValueError("vertex_mask must have shape [R,V]")
        if polygon_mask.shape != polygons.shape[:1]:
            raise ValueError("polygon_mask must have shape [R]")
        if not np.all(np.isfinite(polygons)):
            raise ValueError("polygons must contain only finite values")
        if np.any(vertex_mask & ~polygon_mask[:, None]):
            raise ValueError("padded polygons cannot contain valid vertices")
        selected_count = int(polygon_mask.sum())
        if len(self.selected_feature_ids) != selected_count:
            raise ValueError("selected_feature_ids must align with polygon_mask")
        if len(self.selected_distances_m) != selected_count:
            raise ValueError("selected_distances_m must align with polygon_mask")
        if bool(self.geometry_valid) != bool(selected_count):
            raise ValueError("geometry_valid must exactly reflect selected polygons")
        expected_source = _ROAD_GEOMETRY_SOURCE_BY_POLICY[self.audit.missing_width_policy]
        if self.source != expected_source:
            raise ValueError(
                "source must bind the audited missing-width strategy; expected "
                f"{expected_source!r}"
            )
        object.__setattr__(self, "polygons", polygons)
        object.__setattr__(self, "vertex_mask", vertex_mask)
        object.__setattr__(self, "polygon_mask", polygon_mask)
        object.__setattr__(self, "geometry_valid", bool(self.geometry_valid))


class _LaneEvidenceError(ValueError):
    def __init__(self, reason: str, fallback_sides: Sequence[str] = ()) -> None:
        super().__init__(reason)
        self.reason = reason
        self.fallback_sides = tuple(fallback_sides)


@dataclass(frozen=True)
class _ConstructedLane:
    feature_id: str
    distance_m: float
    polygon_local: NDArray[np.float64]
    fallback_sides: tuple[str, ...]


def _feature_sort_key(value: Any) -> tuple[str, str]:
    """Stable ordering even when feature ids mix integers and strings."""

    return type(value).__name__, str(value)


def _world_to_ego(
    points: NDArray[np.float64],
    frame_origin: NDArray[np.float64],
    frame_yaw: float,
) -> NDArray[np.float64]:
    cosine, sine = math.cos(frame_yaw), math.sin(frame_yaw)
    world_to_ego = np.asarray(((cosine, -sine), (sine, cosine)), dtype=np.float64)
    return (points - frame_origin) @ world_to_ego


def _remove_consecutive_duplicates(
    points: NDArray[np.float64],
    widths: NDArray[np.float64],
    *,
    tolerance: float = 1e-8,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if len(points) <= 1:
        return points, widths
    keep = np.concatenate(
        (np.ones(1, dtype=bool), np.linalg.norm(np.diff(points, axis=0), axis=1) > tolerance)
    )
    return points[keep], widths[keep]


def _resolve_width(
    arclength: NDArray[np.float64],
    values: NDArray[np.float64],
    config: RoadGeometryConfig,
    side: str,
) -> tuple[NDArray[np.float64], bool]:
    valid = np.isfinite(values) & (values >= float(config.min_half_width_m))
    enough_samples = int(valid.sum()) >= config.min_valid_width_samples
    enough_positions = (
        len(np.unique(arclength[valid])) >= config.min_valid_width_samples
        if enough_samples
        else False
    )
    if not (enough_samples and enough_positions):
        if config.missing_width_policy == MISSING_WIDTH_POLICY_FIXED_HALF_WIDTH:
            return (
                np.full_like(arclength, float(config.fixed_half_width_m), dtype=np.float64),
                True,
            )
        raise _LaneEvidenceError(f"insufficient_{side}_width_evidence")
    observed_arclength = arclength[valid]
    observed_values = values[valid]
    interpolated = np.interp(arclength, observed_arclength, observed_values)
    if not np.all(np.isfinite(interpolated)) or np.any(
        interpolated < float(config.min_half_width_m)
    ):
        raise _LaneEvidenceError(f"invalid_{side}_width_interpolation")
    return interpolated, False


def _centerline_normals(points: NDArray[np.float64]) -> NDArray[np.float64]:
    tangent = np.empty_like(points)
    tangent[0] = points[1] - points[0]
    tangent[-1] = points[-1] - points[-2]
    if len(points) > 2:
        tangent[1:-1] = points[2:] - points[:-2]
    norm = np.linalg.norm(tangent, axis=1)
    # A cleaned centerline has valid adjacent segments.  A central difference
    # can still cancel at a 180-degree turn, so use the forward segment there.
    invalid = norm <= 1e-8
    if np.any(invalid):
        forward = np.empty_like(points)
        forward[:-1] = points[1:] - points[:-1]
        forward[-1] = points[-1] - points[-2]
        tangent[invalid] = forward[invalid]
        norm = np.linalg.norm(tangent, axis=1)
    if np.any(norm <= 1e-8) or not np.all(np.isfinite(norm)):
        raise _LaneEvidenceError("degenerate_centerline_tangent")
    unit = tangent / norm[:, None]
    return np.column_stack((-unit[:, 1], unit[:, 0]))


def _polygon_area(closed_polygon: NDArray[np.float64]) -> float:
    x = closed_polygon[:, 0]
    y = closed_polygon[:, 1]
    return 0.5 * abs(float(np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:])))


def _close_polygon(points: NDArray[np.float64]) -> NDArray[np.float64]:
    if len(points) < 3:
        raise _LaneEvidenceError("insufficient_polygon_vertices")
    keep = np.concatenate(
        (np.ones(1, dtype=bool), np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-8)
    )
    unique = points[keep]
    if len(unique) >= 2 and np.linalg.norm(unique[-1] - unique[0]) <= 1e-8:
        unique = unique[:-1]
    if len(unique) < 3:
        raise _LaneEvidenceError("insufficient_polygon_vertices")
    return np.concatenate((unique, unique[:1]), axis=0)


def _resample_closed_polygon(
    polygon: NDArray[np.float64], max_vertices: int
) -> NDArray[np.float64]:
    segment_lengths = np.linalg.norm(np.diff(polygon, axis=0), axis=1)
    valid_segment = segment_lengths > 1e-8
    if int(valid_segment.sum()) < 3:
        raise _LaneEvidenceError("insufficient_polygon_segments")
    if not np.all(valid_segment):
        starts = polygon[:-1][valid_segment]
        ends = polygon[1:][valid_segment]
        rebuilt = [starts[0]]
        for start, end in zip(starts, ends):
            if np.linalg.norm(rebuilt[-1] - start) > 1e-8:
                rebuilt.append(start)
            rebuilt.append(end)
        polygon = _close_polygon(np.asarray(rebuilt, dtype=np.float64))
        segment_lengths = np.linalg.norm(np.diff(polygon, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    perimeter = float(cumulative[-1])
    if not math.isfinite(perimeter) or perimeter <= 1e-8:
        raise _LaneEvidenceError("degenerate_polygon_perimeter")
    targets = np.linspace(0.0, perimeter, max_vertices, endpoint=True)
    segment_index = np.searchsorted(cumulative, targets, side="right") - 1
    segment_index = np.clip(segment_index, 0, len(segment_lengths) - 1)
    denominator = segment_lengths[segment_index]
    fraction = (targets - cumulative[segment_index]) / denominator
    sampled = polygon[segment_index] + fraction[:, None] * (
        polygon[segment_index + 1] - polygon[segment_index]
    )
    sampled[-1] = sampled[0]
    return sampled


def _construct_lane(
    feature_id: Any,
    feature: Mapping[str, Any],
    frame_origin: NDArray[np.float64],
    frame_yaw: float,
    config: RoadGeometryConfig,
) -> _ConstructedLane:
    fallback_sides: list[str] = []
    if "polyline" not in feature:
        raise _LaneEvidenceError("missing_lane_polyline")
    try:
        polyline = np.asarray(feature["polyline"], dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise _LaneEvidenceError("invalid_lane_polyline_values") from error
    if polyline.ndim != 2 or polyline.shape[1] < 2:
        raise _LaneEvidenceError("invalid_lane_polyline_shape")
    if "width" not in feature:
        if config.missing_width_policy == MISSING_WIDTH_POLICY_STRICT_REJECT:
            raise _LaneEvidenceError("missing_lane_width")
        width = np.full((len(polyline), 2), np.nan, dtype=np.float64)
    else:
        try:
            width = np.asarray(feature["width"], dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise _LaneEvidenceError("invalid_lane_width_values") from error
        if width.ndim != 2 or width.shape != (len(polyline), 2):
            # A fixed fallback repairs absent evidence, not an ambiguous schema.
            raise _LaneEvidenceError("invalid_lane_width_shape")
    points = polyline[:, :2]
    finite_points = np.all(np.isfinite(points), axis=1)
    points = points[finite_points]
    width = width[finite_points]
    points, width = _remove_consecutive_duplicates(points, width)
    if len(points) < 2:
        raise _LaneEvidenceError("insufficient_centerline_points")
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arclength = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    if float(arclength[-1]) < float(config.min_centerline_length_m):
        raise _LaneEvidenceError("insufficient_centerline_length")
    try:
        left_width, left_fallback = _resolve_width(arclength, width[:, 0], config, "left")
        if left_fallback:
            fallback_sides.append("left")
        right_width, right_fallback = _resolve_width(arclength, width[:, 1], config, "right")
        if right_fallback:
            fallback_sides.append("right")
        normals = _centerline_normals(points)
        left_boundary = points + normals * left_width[:, None]
        right_boundary = points - normals * right_width[:, None]
        polygon_world = _close_polygon(
            np.concatenate((left_boundary, right_boundary[::-1]), axis=0)
        )
        if _polygon_area(polygon_world) < float(config.min_polygon_area_m2):
            raise _LaneEvidenceError("insufficient_polygon_area")
        polygon_local = _world_to_ego(polygon_world, frame_origin, frame_yaw)
        centerline_local = _world_to_ego(points, frame_origin, frame_yaw)
        distance = float(np.linalg.norm(centerline_local, axis=1).min())
        if config.max_distance_m is not None and distance > float(config.max_distance_m):
            raise _LaneEvidenceError("outside_selection_radius")
        sampled = _resample_closed_polygon(polygon_local, config.max_vertices)
        if _polygon_area(sampled) < float(config.min_polygon_area_m2):
            raise _LaneEvidenceError("resampled_polygon_area_too_small")
    except _LaneEvidenceError as error:
        if fallback_sides and not error.fallback_sides:
            raise _LaneEvidenceError(error.reason, fallback_sides) from error
        raise
    return _ConstructedLane(
        feature_id=str(feature_id),
        distance_m=distance,
        polygon_local=sampled,
        fallback_sides=tuple(fallback_sides),
    )


def extract_road_geometry(
    map_features: Mapping[Any, Any],
    *,
    frame_origin: Sequence[float] | NDArray[np.floating[Any]],
    frame_yaw: float,
    config: RoadGeometryConfig | None = None,
) -> RoadGeometry:
    """Extract fixed-capacity motor-lane polygons in the requested ego frame.

    Args:
        map_features: Raw ScenarioNet ``scenario["map_features"]`` mapping.
            Prepared unordered ``map_context`` arrays are rejected by type.
        frame_origin: Ego anchor ``[world_x, world_y]``.
        frame_yaw: Ego anchor heading in radians.
        config: Capacity and evidence thresholds.
    """

    if not isinstance(map_features, Mapping):
        raise TypeError("map_features must be the raw ScenarioNet feature mapping")
    cfg = config or RoadGeometryConfig()
    origin = np.asarray(frame_origin, dtype=np.float64)
    if origin.shape != (2,) or not np.all(np.isfinite(origin)):
        raise ValueError("frame_origin must be a finite [2] vector")
    if (
        isinstance(frame_yaw, bool)
        or not isinstance(frame_yaw, Real)
        or not math.isfinite(float(frame_yaw))
    ):
        raise ValueError("frame_yaw must be a finite real number")

    skipped: Counter[str] = Counter()
    eligible = 0
    constructed: list[_ConstructedLane] = []
    fallback_lane_features = 0
    fallback_left_side_count = 0
    fallback_right_side_count = 0
    fallback_both_sides_lane_features = 0

    def record_fallback(sides: Sequence[str]) -> None:
        nonlocal fallback_lane_features
        nonlocal fallback_left_side_count
        nonlocal fallback_right_side_count
        nonlocal fallback_both_sides_lane_features
        side_set = set(sides)
        if not side_set:
            return
        fallback_lane_features += 1
        fallback_left_side_count += int("left" in side_set)
        fallback_right_side_count += int("right" in side_set)
        fallback_both_sides_lane_features += int(side_set == {"left", "right"})

    allowed_types = set(cfg.motor_vehicle_lane_types)
    for feature_id, raw_feature in sorted(
        map_features.items(), key=lambda item: _feature_sort_key(item[0])
    ):
        if not isinstance(raw_feature, Mapping):
            skipped["invalid_feature_mapping"] += 1
            continue
        feature_type = str(raw_feature.get("type", "")).strip().upper()
        if feature_type not in allowed_types:
            skipped["not_motor_vehicle_lane"] += 1
            continue
        eligible += 1
        try:
            lane = _construct_lane(
                feature_id,
                raw_feature,
                origin,
                float(frame_yaw),
                cfg,
            )
            constructed.append(lane)
            record_fallback(lane.fallback_sides)
        except _LaneEvidenceError as error:
            skipped[error.reason] += 1
            record_fallback(error.fallback_sides)

    constructed.sort(key=lambda lane: (lane.distance_m, lane.feature_id))
    selected = constructed[: cfg.max_polygons]
    polygons = np.zeros((cfg.max_polygons, cfg.max_vertices, 2), dtype=np.float32)
    vertex_mask = np.zeros((cfg.max_polygons, cfg.max_vertices), dtype=bool)
    polygon_mask = np.zeros(cfg.max_polygons, dtype=bool)
    for index, lane in enumerate(selected):
        polygons[index] = lane.polygon_local.astype(np.float32)
        vertex_mask[index] = True
        polygon_mask[index] = True
    audit = RoadGeometryAudit(
        total_features=len(map_features),
        eligible_lane_features=eligible,
        constructed_lane_polygons=len(constructed),
        selected_lane_polygons=len(selected),
        truncated_lane_polygons=max(0, len(constructed) - len(selected)),
        skipped_by_reason=skipped,
        missing_width_policy=cfg.missing_width_policy,
        fixed_half_width_m=(
            float(cfg.fixed_half_width_m)
            if cfg.missing_width_policy == MISSING_WIDTH_POLICY_FIXED_HALF_WIDTH
            else None
        ),
        fallback_lane_features=fallback_lane_features,
        fallback_side_count=fallback_left_side_count + fallback_right_side_count,
        fallback_left_side_count=fallback_left_side_count,
        fallback_right_side_count=fallback_right_side_count,
        fallback_both_sides_lane_features=fallback_both_sides_lane_features,
    )
    return RoadGeometry(
        polygons=polygons,
        vertex_mask=vertex_mask,
        polygon_mask=polygon_mask,
        geometry_valid=bool(selected),
        source=_ROAD_GEOMETRY_SOURCE_BY_POLICY[cfg.missing_width_policy],
        audit=audit,
        selected_feature_ids=tuple(lane.feature_id for lane in selected),
        selected_distances_m=tuple(lane.distance_m for lane in selected),
    )


def extract_scenarionet_road_geometry(
    scenario: Mapping[str, Any],
    *,
    frame_origin: Sequence[float] | NDArray[np.floating[Any]],
    frame_yaw: float,
    config: RoadGeometryConfig | None = None,
) -> RoadGeometry:
    """Scenario-level wrapper suitable for later bulk raw-PKL conversion."""

    if not isinstance(scenario, Mapping):
        raise TypeError("scenario must be a ScenarioNet mapping")
    features = scenario.get("map_features")
    if not isinstance(features, Mapping):
        raise TypeError("scenario must contain a raw map_features mapping")
    return extract_road_geometry(
        features,
        frame_origin=frame_origin,
        frame_yaw=frame_yaw,
        config=config,
    )


__all__ = [
    "MISSING_WIDTH_POLICY_FIXED_HALF_WIDTH",
    "MISSING_WIDTH_POLICY_STRICT_REJECT",
    "MOTOR_VEHICLE_LANE_TYPES",
    "ROAD_GEOMETRY_FIXED_WIDTH_FALLBACK_SOURCE",
    "ROAD_GEOMETRY_SOURCE",
    "RoadGeometry",
    "RoadGeometryAudit",
    "RoadGeometryConfig",
    "extract_road_geometry",
    "extract_scenarionet_road_geometry",
]
