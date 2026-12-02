"""Build map-v2 SDF evidence in the live planner's current ego frame."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from .data.road_geometry import (
    MISSING_WIDTH_POLICY_FIXED_HALF_WIDTH,
    RoadGeometryConfig,
    extract_scenarionet_road_geometry,
)
from .data.road_sdf import RoadSDFConfig, rasterize_road_geometry
from .types import SceneObservation


def attach_live_mapv2_sdf(
    observation: SceneObservation,
    scenario: Mapping[str, Any],
) -> SceneObservation:
    """Attach a freshly rasterized map-v2 SDF to an online observation.

    The ScenarioNet map and MetaDrive actors share the centralized simulator
    coordinate system.  Re-rasterizing with the *current* ego pose therefore
    accounts for planner-controlled warm-up drift while retaining exactly the
    Phase-1 geometry policy, raster bounds, and resolution.
    """

    if not isinstance(observation, SceneObservation):
        raise TypeError("observation must be a SceneObservation")
    if not isinstance(scenario, Mapping):
        raise TypeError("scenario must be a ScenarioNet mapping")
    scenario_id = str(
        scenario.get("id", scenario.get("metadata", {}).get("scenario_id", "unknown"))
    )
    if scenario_id != observation.scene_id:
        raise ValueError("online observation and ScenarioNet map scene_id disagree")

    road_geometry = extract_scenarionet_road_geometry(
        scenario,
        frame_origin=np.asarray(observation.frame_origin, dtype=np.float64),
        frame_yaw=float(observation.frame_yaw),
        config=RoadGeometryConfig(
            missing_width_policy=MISSING_WIDTH_POLICY_FIXED_HALF_WIDTH,
            fixed_half_width_m=1.8,
        ),
    )
    road_sdf = rasterize_road_geometry(road_geometry, RoadSDFConfig())
    if not road_sdf.geometry_valid:
        raise ValueError("live planner frame produced no valid drivable SDF")
    metadata = {
        **dict(observation.metadata),
        "drivable_sdf_grid": road_sdf.grid,
        "drivable_grid_origin_xy": road_sdf.origin_xy,
        "drivable_grid_resolution_m": np.asarray(
            road_sdf.resolution_m, dtype=np.float32
        ),
        "drivable_geometry_valid": True,
        "drivable_geometry_source": road_sdf.source,
        "drivable_polygon_sha256": road_sdf.polygon_sha256,
        "drivable_polygon_count": np.asarray(
            int(road_geometry.polygon_mask.sum()), dtype=np.int64
        ),
        "drivable_geometry_audit_json": json.dumps(
            road_geometry.audit.to_mapping(), sort_keys=True
        ),
        "drivable_geometry_frame_source": "live_metadrive_ego_at_attack_anchor",
    }
    return replace(observation, metadata=metadata)


__all__ = ["attach_live_mapv2_sdf"]
