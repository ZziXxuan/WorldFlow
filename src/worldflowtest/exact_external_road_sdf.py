"""Live-frame SDF from a frozen exact external-road polygon.

Processed nuPlan/nuScenes runtime views carry trajectory-derived lane features
for MetaDrive compatibility.  Those features are not an authoritative road
surface.  This adapter consumes a separately hash-bound exact road-union WKB,
stored in scenario coordinates, and rasterizes it in the current live ego
frame without consulting planner responses or attack outcomes.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Final

import numpy as np

from .data.road_sdf import RoadSDFConfig
from .types import SceneObservation

EXACT_EXTERNAL_ROAD_SOURCE: Final = "external_processed_exact_road_union_sdf_v1"
EXACT_ROAD_WKB_SCHEMA: Final = "worldflowtest.exact_external_road_wkb_v1"


def _metadata_wkb(scenario: Mapping[str, Any]) -> tuple[bytes, str]:
    metadata = scenario.get("metadata")
    if not isinstance(metadata, Mapping):
        raise TypeError("scenario metadata is missing")
    if metadata.get("exact_external_road_wkb_schema") != EXACT_ROAD_WKB_SCHEMA:
        raise ValueError("scenario lacks the exact external-road schema")
    raw_hex = metadata.get("exact_external_road_wkb_hex")
    declared = metadata.get("exact_external_road_wkb_sha256")
    if not isinstance(raw_hex, str) or not raw_hex:
        raise TypeError("exact external-road WKB must be a non-empty hex string")
    if not isinstance(declared, str) or len(declared) != 64:
        raise TypeError("exact external-road WKB SHA-256 is invalid")
    try:
        payload = bytes.fromhex(raw_hex)
    except ValueError as error:
        raise ValueError("exact external-road WKB is not valid hex") from error
    if hashlib.sha256(payload).hexdigest() != declared:
        raise ValueError("exact external-road WKB digest differs")
    return payload, declared


def exact_external_road_sdf(
    scenario: Mapping[str, Any],
    *,
    frame_origin: np.ndarray,
    frame_yaw: float,
    config: RoadSDFConfig | None = None,
) -> dict[str, Any]:
    """Rasterize the exact scenario-coordinate road in one live ego frame."""

    payload, source_digest = _metadata_wkb(scenario)
    origin = np.asarray(frame_origin, dtype=np.float64)
    if origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError("frame_origin must be finite [2]")
    if not math.isfinite(float(frame_yaw)):
        raise ValueError("frame_yaw must be finite")
    cfg = config or RoadSDFConfig()
    try:
        from scipy.ndimage import distance_transform_edt
        from shapely import intersects_xy
        from shapely.wkb import loads
    except ImportError as error:  # pragma: no cover - environment contract
        raise RuntimeError("SciPy and Shapely are required for exact-road SDF") from error
    road = loads(payload)
    if road.is_empty or not road.is_valid or float(road.area) <= 0.0:
        raise ValueError("exact external-road WKB is empty or invalid")
    x = cfg.x_min_m + np.arange(cfg.width, dtype=np.float64) * cfg.resolution_m
    y = cfg.y_min_m + np.arange(cfg.height, dtype=np.float64) * cfg.resolution_m
    xx, yy = np.meshgrid(x, y)
    cosine = math.cos(float(frame_yaw))
    sine = math.sin(float(frame_yaw))
    scenario_x = origin[0] + cosine * xx - sine * yy
    scenario_y = origin[1] + sine * xx + cosine * yy
    mask = np.asarray(intersects_xy(road, scenario_x, scenario_y), dtype=bool)
    if not mask.any():
        raise ValueError("exact road has no coverage in the live SDF support")
    inside_pixels = distance_transform_edt(mask)
    outside_pixels = distance_transform_edt(~mask)
    signed_pixels = np.where(
        mask,
        np.maximum(inside_pixels - 0.5, 0.0),
        -np.maximum(outside_pixels - 0.5, 0.0),
    )
    grid = (signed_pixels * float(cfg.resolution_m)).astype(np.float32)
    live_digest = hashlib.sha256()
    live_digest.update(payload)
    live_digest.update(origin.tobytes(order="C"))
    live_digest.update(np.asarray(frame_yaw, dtype=np.float64).tobytes())
    live_digest.update(
        json.dumps(vars(cfg), sort_keys=True, separators=(",", ":")).encode()
    )
    return {
        "drivable_sdf_grid": grid,
        "drivable_grid_origin_xy": np.asarray(
            [cfg.x_min_m, cfg.y_min_m], dtype=np.float32
        ),
        "drivable_grid_resolution_m": np.asarray(cfg.resolution_m, dtype=np.float32),
        "drivable_geometry_valid": True,
        "drivable_geometry_source": EXACT_EXTERNAL_ROAD_SOURCE,
        "drivable_polygon_sha256": live_digest.hexdigest(),
        "drivable_polygon_count": np.asarray(
            len(getattr(road, "geoms", (road,))), dtype=np.int64
        ),
        "drivable_geometry_audit_json": json.dumps(
            {
                "source": EXACT_EXTERNAL_ROAD_SOURCE,
                "exact_road_wkb_sha256": source_digest,
                "raster_frame": "live_metadrive_ego_at_attack_anchor",
                "resolution_m": cfg.resolution_m,
            },
            sort_keys=True,
        ),
        "drivable_geometry_frame_source": "live_metadrive_ego_at_attack_anchor",
    }


def attach_exact_external_road_sdf(
    observation: SceneObservation, scenario: Mapping[str, Any]
) -> SceneObservation:
    """Attach exact external-road SDF fields to a live observation."""

    if not isinstance(observation, SceneObservation):
        raise TypeError("observation must be a SceneObservation")
    scenario_id = str(
        scenario.get("id", scenario.get("metadata", {}).get("scenario_id", "unknown"))
    )
    if scenario_id != observation.scene_id:
        raise ValueError("observation and exact-road scenario identities differ")
    fields = exact_external_road_sdf(
        scenario,
        frame_origin=np.asarray(observation.frame_origin, dtype=np.float64),
        frame_yaw=float(observation.frame_yaw),
    )
    return replace(observation, metadata={**dict(observation.metadata), **fields})


__all__ = [
    "EXACT_EXTERNAL_ROAD_SOURCE",
    "EXACT_ROAD_WKB_SCHEMA",
    "attach_exact_external_road_sdf",
    "exact_external_road_sdf",
]
