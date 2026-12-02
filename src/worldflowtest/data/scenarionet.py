"""Convert ScenarioNet/MetaDrive pickle scenarios to WorldFlowTest NPZ samples.

The converter is intentionally simulator independent: it reads the documented
ScenarioDescription dictionary fields only and never imports MetaDrive.  All
vehicle states are expressed in one ego-centric frame anchored at the current
ego state.  No per-agent min/max normalization is performed because doing so
would destroy relative geometry, velocity, and collision semantics.

NPZ schema
----------
``condition``
    Fixed-length vector containing ego/adversary histories, the nearest
    neighbors, validity masks, and nearby map-polyline points. Every entity and
    map point uses the same ego-centric rigid coordinate transform.
``adv_future`` / ``ego_future``
    Padded ``[future, 4]`` trajectories in the same ego-centric frame.
``*_mask``
    Boolean validity masks for padded histories and futures.
``risk_type`` / ``risk_type_name``
    Integer model id and its human-readable label.
``scene_id``
    Source scenario identifier.

The module exposes :func:`convert_directory` and is also callable as
``python -m worldflowtest.data.scenarionet``.

These NPZ files are an **offline training source**. Closed-loop testing rebuilds
the same schema from simulator observations and does not feed held-out log
futures to the tester. The converter is shared infrastructure for learned
components; it neither loads the independently trained VUT planner nor assigns
the attack-side ``densetnt.bin`` checkpoint a VUT role.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .road_geometry import (
    MISSING_WIDTH_POLICY_FIXED_HALF_WIDTH,
    MISSING_WIDTH_POLICY_STRICT_REJECT,
    RoadGeometryConfig,
    extract_scenarionet_road_geometry,
)
from .road_sdf import RoadSDFConfig, rasterize_road_geometry

RISK_TYPE_IDS: Mapping[str, int] = {
    "unknown": -1,
    "cut-in": 0,
    "hard-brake": 1,
    "merge-conflict": 2,
}


class SampleError(ValueError):
    """Expected malformed/ineligible scenario used for skip accounting."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class ConversionConfig:
    """Fixed dimensions and label policy for one converted sample.

    ``history`` includes the anchor/current frame; ``future`` starts one step
    after it. Neighbor and map counts define padded output capacities rather
    than requirements that every scenario contain that many valid entities.
    """

    history: int = 11
    future: int = 30
    neighbor_count: int = 8
    map_points: int = 64
    map_radius_m: float = 80.0
    anchor_index: int | None = None
    dt: float = 0.1
    risk_type: str = "unknown"
    infer_missing_risk_type: bool = True
    include_road_sdf: bool = True
    road_geometry: RoadGeometryConfig = field(default_factory=RoadGeometryConfig)
    road_sdf: RoadSDFConfig = field(default_factory=RoadSDFConfig)

    def __post_init__(self) -> None:
        if self.history < 1 or self.future < 1:
            raise ValueError("history and future must be positive")
        if self.neighbor_count < 0 or self.map_points < 0:
            raise ValueError("neighbor_count and map_points must be non-negative")
        if self.map_radius_m <= 0:
            raise ValueError("map_radius_m must be positive")
        if self.anchor_index is not None and self.anchor_index < 0:
            raise ValueError("anchor_index must be non-negative")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if not isinstance(self.include_road_sdf, bool):
            raise TypeError("include_road_sdf must be boolean")
        if not isinstance(self.road_geometry, RoadGeometryConfig):
            raise TypeError("road_geometry must be RoadGeometryConfig")
        if not isinstance(self.road_sdf, RoadSDFConfig):
            raise TypeError("road_sdf must be RoadSDFConfig")
        normalized = normalize_risk_type(self.risk_type)
        object.__setattr__(self, "risk_type", normalized)


@dataclass
class ConversionStats:
    """Auditable counts for a bulk conversion job, including skip reasons."""

    discovered: int = 0
    converted: int = 0
    skipped: int = 0
    skip_reasons: Counter[str] = field(default_factory=Counter)
    output_directory: str = ""

    def record_skip(self, reason: str) -> None:
        self.skipped += 1
        self.skip_reasons[reason] += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "discovered": self.discovered,
            "converted": self.converted,
            "skipped": self.skipped,
            "skip_reasons": dict(sorted(self.skip_reasons.items())),
            "output_directory": self.output_directory,
        }


def normalize_risk_type(value: Any) -> str:
    text = str(value).strip().lower().replace("_", "-").replace(" ", "-")
    aliases = {
        "cutin": "cut-in",
        "hardbrake": "hard-brake",
        "merge": "merge-conflict",
        "mergeconflict": "merge-conflict",
        "none": "unknown",
        "": "unknown",
    }
    text = aliases.get(text, text)
    if text not in RISK_TYPE_IDS:
        raise ValueError(
            f"unsupported risk type {value!r}; choose from {sorted(RISK_TYPE_IDS)}"
        )
    return text


def _as_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SampleError("invalid_structure", f"{name} must be a mapping")
    return value


def _resolve_key(mapping: Mapping[Any, Any], identifier: Any, label: str) -> Any:
    if identifier in mapping:
        return identifier
    identifier_text = str(identifier)
    for key in mapping:
        if str(key) == identifier_text:
            return key
    raise SampleError("missing_track", f"{label} track {identifier!r} not found")


def _one_dimensional(value: Any, length: int, default: float = 0.0) -> NDArray[np.float64]:
    if value is None:
        return np.full(length, default, dtype=np.float64)
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    result = np.full(length, default, dtype=np.float64)
    count = min(length, array.size)
    result[:count] = array[:count]
    return result


def _valid_mask(state: Mapping[str, Any], length: int) -> NDArray[np.bool_]:
    value = state.get("valid")
    if value is None:
        return np.ones(length, dtype=bool)
    array = np.asarray(value).reshape(-1).astype(bool, copy=False)
    result = np.zeros(length, dtype=bool)
    result[: min(length, array.size)] = array[:length]
    return result


def _infer_dt(metadata: Mapping[str, Any], fallback: float) -> float:
    timestamps = metadata.get("ts", metadata.get("timestep"))
    if timestamps is None:
        return fallback
    values = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    differences = np.diff(values)
    differences = differences[np.isfinite(differences) & (differences > 0)]
    return float(np.median(differences)) if differences.size else fallback


def _track_states(track: Any, dt: float) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    track_mapping = _as_mapping(track, "track")
    state = _as_mapping(track_mapping.get("state"), "track.state")
    if "position" not in state:
        raise SampleError("missing_position")
    position_raw = np.asarray(state["position"], dtype=np.float64)
    if position_raw.ndim != 2 or position_raw.shape[0] < 1 or position_raw.shape[1] < 2:
        raise SampleError("invalid_position", f"invalid position shape {position_raw.shape}")
    position = position_raw[:, :2]
    length = position.shape[0]
    valid = _valid_mask(state, length) & np.all(np.isfinite(position), axis=1)

    velocity_raw = state.get("velocity")
    if velocity_raw is not None:
        velocity = np.asarray(velocity_raw, dtype=np.float64)
        if velocity.ndim == 2 and velocity.shape[1] >= 2:
            aligned = np.zeros((length, 2), dtype=np.float64)
            count = min(length, velocity.shape[0])
            aligned[:count] = velocity[:count, :2]
            speed = np.linalg.norm(aligned, axis=1)
        else:
            speed = np.full(length, np.nan, dtype=np.float64)
    else:
        speed = np.full(length, np.nan, dtype=np.float64)

    delta = np.zeros((length, 2), dtype=np.float64)
    if length > 1:
        delta[1:] = position[1:] - position[:-1]
        delta[0] = delta[1]
    derived_speed = np.linalg.norm(delta, axis=1) / dt
    speed = np.where(np.isfinite(speed), speed, derived_speed)

    heading_value = state.get("heading", state.get("yaw", state.get("bbox_yaw")))
    heading = _one_dimensional(heading_value, length, default=np.nan)
    derived_heading = np.arctan2(delta[:, 1], delta[:, 0])
    heading = np.where(np.isfinite(heading), heading, derived_heading)
    heading = np.arctan2(np.sin(heading), np.cos(heading))

    states = np.column_stack((position, speed, heading))
    valid &= np.all(np.isfinite(states), axis=1)
    states[~valid] = 0.0
    return states, valid


def _vehicle_dimensions_at_anchor(
    track: Any,
    anchor: int,
    *,
    fallback: tuple[float, float] = (4.8, 2.0),
) -> tuple[NDArray[np.float32], bool, str]:
    """Return authoritative ``[length,width]`` dimensions for one track.

    ScenarioNet stores physical dimensions per timestep.  We use the same
    anchor as the trajectory frame so collision geometry is tied to the exact
    source observation.  Missing dimensions remain auditable: a conservative
    fallback is stored for shape stability together with ``valid=False`` and
    must not silently satisfy a configuration that requires source dimensions.
    """

    track_mapping = _as_mapping(track, "track")
    state = _as_mapping(track_mapping.get("state"), "track.state")
    length = np.asarray(state.get("length", ()), dtype=np.float64).reshape(-1)
    width = np.asarray(state.get("width", ()), dtype=np.float64).reshape(-1)
    if anchor < len(length) and anchor < len(width):
        dimensions = np.asarray([length[anchor], width[anchor]], dtype=np.float64)
        if np.all(np.isfinite(dimensions)) and np.all(dimensions > 0.0):
            return dimensions.astype(np.float32), True, "scenarionet_track_state_anchor"
    return np.asarray(fallback, dtype=np.float32), False, "fixed_screening_fallback"


def _ego_frame(
    states: NDArray[np.float64],
    valid: NDArray[np.bool_],
    origin: NDArray[np.float64],
    yaw: float,
) -> NDArray[np.float64]:
    result = states.copy()
    cosine, sine = math.cos(yaw), math.sin(yaw)
    world_to_ego = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    result[:, :2] = (states[:, :2] - origin) @ world_to_ego
    result[:, 3] = np.arctan2(np.sin(states[:, 3] - yaw), np.cos(states[:, 3] - yaw))
    result[~valid] = 0.0
    return result


def _window(
    values: NDArray[np.float64],
    valid: NDArray[np.bool_],
    start: int,
    size: int,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    output = np.zeros((size, values.shape[1]), dtype=np.float32)
    mask = np.zeros(size, dtype=bool)
    source_start = max(start, 0)
    source_end = min(start + size, values.shape[0])
    if source_end <= source_start:
        return output, mask
    destination_start = source_start - start
    count = source_end - source_start
    destination = slice(destination_start, destination_start + count)
    output[destination] = values[source_start:source_end].astype(np.float32)
    mask[destination] = valid[source_start:source_end]
    output[~mask] = 0.0
    return output, mask


def _metadata_risk_type(metadata: Mapping[str, Any], fallback: str) -> str:
    for key in ("risk_type", "scenario_type", "interaction_type", "attack_type"):
        if key in metadata:
            try:
                return normalize_risk_type(metadata[key])
            except ValueError:
                break
    return fallback


def _infer_risk_type(
    ego_history: NDArray[np.float32],
    adv_history: NDArray[np.float32],
    ego_future: NDArray[np.float32],
    adv_future: NDArray[np.float32],
    ego_future_mask: NDArray[np.bool_],
    adv_future_mask: NDArray[np.bool_],
    dt: float,
) -> tuple[str, Mapping[str, float]]:
    """Apply a fixed, auditable taxonomy only when metadata has no label.

    Ambiguous interactions remain ``unknown`` instead of being force-labelled.
    The returned evidence is stored with each sample for later label auditing.
    """

    valid = ego_future_mask & adv_future_mask
    if not np.any(valid):
        return "unknown", {}
    ego = ego_future[valid]
    adversary = adv_future[valid]
    current = adv_history[-1] - ego_history[-1]
    future_relative = adversary - ego
    minimum_lateral = float(np.min(np.abs(future_relative[:, 1])))
    minimum_distance = float(
        np.min(np.linalg.norm(future_relative[:, :2], axis=1))
    )
    acceleration = (
        np.diff(np.concatenate(([adv_history[-1, 2]], adversary[:, 2]))) / dt
    )
    minimum_acceleration = float(np.min(acceleration)) if len(acceleration) else 0.0
    evidence = {
        "anchor_delta_x_m": float(current[0]),
        "anchor_delta_y_m": float(current[1]),
        "minimum_future_lateral_m": minimum_lateral,
        "minimum_future_distance_m": minimum_distance,
        "minimum_tester_acceleration_mps2": minimum_acceleration,
    }
    same_lane_ahead = 0.0 < current[0] < 40.0 and abs(current[1]) < 1.8
    if same_lane_ahead and minimum_acceleration <= -3.0:
        return "hard-brake", evidence
    lateral_entry = (
        abs(current[1]) >= 2.0
        and minimum_lateral <= 1.5
        and -10.0 < current[0] < 40.0
    )
    if lateral_entry:
        return "cut-in", evidence
    return "unknown", evidence


def _neighbor_context(
    tracks: Mapping[Any, Any],
    excluded_keys: set[Any],
    anchor: int,
    history_start: int,
    config: ConversionConfig,
    dt: float,
    origin: NDArray[np.float64],
    frame_yaw: float,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    candidates: list[tuple[float, NDArray[np.float64], NDArray[np.bool_]]] = []
    for key, track in tracks.items():
        if key in excluded_keys:
            continue
        try:
            states, valid = _track_states(track, dt)
        except SampleError:
            continue
        if anchor >= len(states) or not valid[anchor]:
            continue
        distance = float(np.linalg.norm(states[anchor, :2] - origin))
        candidates.append((distance, states, valid))
    candidates.sort(key=lambda item: item[0])
    histories = np.zeros(
        (config.neighbor_count, config.history, 4), dtype=np.float32
    )
    masks = np.zeros((config.neighbor_count, config.history), dtype=bool)
    for index, (_, states, valid) in enumerate(candidates[: config.neighbor_count]):
        local = _ego_frame(states, valid, origin, frame_yaw)
        histories[index], masks[index] = _window(
            local, valid, history_start, config.history
        )
    return histories, masks


def _map_context(
    scenario: Mapping[str, Any],
    origin: NDArray[np.float64],
    frame_yaw: float,
    config: ConversionConfig,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    output = np.zeros((config.map_points, 2), dtype=np.float32)
    mask = np.zeros(config.map_points, dtype=bool)
    if config.map_points == 0:
        return output, mask
    features = scenario.get("map_features", {})
    if not isinstance(features, Mapping):
        return output, mask
    point_groups: list[NDArray[np.float64]] = []
    for feature in features.values():
        if not isinstance(feature, Mapping) or "polyline" not in feature:
            continue
        polyline = np.asarray(feature["polyline"], dtype=np.float64)
        if polyline.ndim == 2 and polyline.shape[1] >= 2:
            point_groups.append(polyline[:, :2])
    if not point_groups:
        return output, mask
    points = np.concatenate(point_groups, axis=0)
    finite = np.all(np.isfinite(points), axis=1)
    points = points[finite]
    if not len(points):
        return output, mask
    cosine, sine = math.cos(frame_yaw), math.sin(frame_yaw)
    world_to_ego = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    local = (points - origin) @ world_to_ego
    distance = np.linalg.norm(local, axis=1)
    local = local[distance <= config.map_radius_m]
    distance = distance[distance <= config.map_radius_m]
    if not len(local):
        return output, mask
    selected = np.argsort(distance)[: config.map_points]
    count = len(selected)
    output[:count] = local[selected].astype(np.float32)
    mask[:count] = True
    return output, mask


def extract_sample(
    scenario: Mapping[str, Any],
    config: ConversionConfig | None = None,
    *,
    source_name: str = "unknown",
) -> dict[str, NDArray[Any]]:
    """Extract one padded, ego-centric single-adversary training sample.

    Raises :class:`SampleError` for expected bad/ineligible scenarios so bulk
    conversion can skip them while retaining reason counts.

    The returned histories have shapes ``ego/adv[H,4]`` and
    ``neighbors[N,H,4]``; futures are ``[T,4]``; map context is ``[P,2]``.
    All use one frame anchored at the ego pose at ``anchor``. Boolean masks
    distinguish real observations from zero padding, and ``condition[C]`` is
    the flattened representation consumed by the learned models.
    """

    cfg = config or ConversionConfig()
    scenario = _as_mapping(scenario, "scenario")
    metadata = _as_mapping(scenario.get("metadata"), "metadata")
    tracks = _as_mapping(scenario.get("tracks"), "tracks")

    if "sdc_id" not in metadata:
        raise SampleError("missing_sdc_id")
    sdc_id = metadata["sdc_id"]
    objects = metadata.get("objects_of_interest")
    if objects is None or isinstance(objects, (str, bytes)):
        raise SampleError("missing_objects_of_interest")
    try:
        object_ids = list(objects)
    except TypeError as error:
        raise SampleError("invalid_objects_of_interest", str(error)) from error
    adversaries = [identifier for identifier in object_ids if str(identifier) != str(sdc_id)]
    if len(adversaries) != 1:
        raise SampleError(
            "not_single_adversary",
            f"expected one non-SDC object of interest, found {len(adversaries)}",
        )

    ego_key = _resolve_key(tracks, sdc_id, "ego")
    adversary_key = _resolve_key(tracks, adversaries[0], "adversary")
    dt = _infer_dt(metadata, cfg.dt)
    ego_states, ego_valid = _track_states(tracks[ego_key], dt)
    adv_states, adv_valid = _track_states(tracks[adversary_key], dt)

    metadata_anchor = metadata.get("current_time_index")
    if cfg.anchor_index is not None:
        anchor = cfg.anchor_index
    elif metadata_anchor is not None:
        try:
            anchor = int(metadata_anchor)
        except (TypeError, ValueError) as error:
            raise SampleError("invalid_anchor", str(error)) from error
    else:
        shared_length = min(ego_states.shape[0], adv_states.shape[0])
        anchor = min(cfg.history - 1, max(shared_length - cfg.future - 1, 0))

    if anchor >= ego_states.shape[0] or not ego_valid[anchor]:
        raise SampleError("invalid_ego_anchor", f"anchor {anchor} is not a valid ego state")
    if anchor >= adv_states.shape[0] or not adv_valid[anchor]:
        raise SampleError(
            "invalid_adversary_anchor", f"anchor {anchor} is not a valid adversary state"
        )

    ego_size_m, ego_size_valid, ego_size_source = _vehicle_dimensions_at_anchor(
        tracks[ego_key], anchor
    )
    attacker_size_m, attacker_size_valid, attacker_size_source = (
        _vehicle_dimensions_at_anchor(tracks[adversary_key], anchor)
    )

    origin = ego_states[anchor, :2].copy()
    frame_yaw = float(ego_states[anchor, 3])
    ego_local = _ego_frame(ego_states, ego_valid, origin, frame_yaw)
    adv_local = _ego_frame(adv_states, adv_valid, origin, frame_yaw)

    history_start = anchor - cfg.history + 1
    ego_history, ego_history_mask = _window(
        ego_local, ego_valid, history_start, cfg.history
    )
    adv_history, adv_history_mask = _window(
        adv_local, adv_valid, history_start, cfg.history
    )
    ego_future, ego_future_mask = _window(
        ego_local, ego_valid, anchor + 1, cfg.future
    )
    adv_future, adv_future_mask = _window(
        adv_local, adv_valid, anchor + 1, cfg.future
    )
    if not np.any(ego_future_mask):
        raise SampleError("no_valid_ego_future")
    if not np.any(adv_future_mask):
        raise SampleError("no_valid_adversary_future")

    neighbor_history, neighbor_history_mask = _neighbor_context(
        tracks,
        {ego_key, adversary_key},
        anchor,
        history_start,
        cfg,
        dt,
        origin,
        frame_yaw,
    )
    map_context, map_mask = _map_context(scenario, origin, frame_yaw, cfg)
    road_fields: dict[str, np.ndarray] = {}
    if cfg.include_road_sdf:
        road_geometry = extract_scenarionet_road_geometry(
            scenario,
            frame_origin=origin,
            frame_yaw=frame_yaw,
            config=cfg.road_geometry,
        )
        road_sdf = rasterize_road_geometry(road_geometry, cfg.road_sdf)
        road_fields = {
            "drivable_sdf_grid": road_sdf.grid,
            "drivable_grid_origin_xy": road_sdf.origin_xy,
            "drivable_grid_resolution_m": np.asarray(
                road_sdf.resolution_m, dtype=np.float32
            ),
            "drivable_geometry_valid": np.asarray(
                road_sdf.geometry_valid, dtype=bool
            ),
            "drivable_geometry_source": np.asarray(road_sdf.source),
            "drivable_polygon_sha256": np.asarray(road_sdf.polygon_sha256),
            "drivable_polygon_count": np.asarray(
                int(road_geometry.polygon_mask.sum()), dtype=np.int64
            ),
            "drivable_geometry_audit_json": np.asarray(
                json.dumps(road_geometry.audit.to_mapping(), sort_keys=True)
            ),
        }
    neighbor_by_step = neighbor_history.transpose(1, 0, 2).reshape(cfg.history, -1)
    neighbor_mask_by_step = neighbor_history_mask.T.astype(np.float32)
    # Preserve this ordering in features.build_online_observation: the online
    # simulator path must produce the same fixed vector as offline pretraining.
    condition_steps = np.concatenate(
        (
            ego_history,
            adv_history,
            neighbor_by_step,
            ego_history_mask[:, None].astype(np.float32),
            adv_history_mask[:, None].astype(np.float32),
            neighbor_mask_by_step,
        ),
        axis=1,
    )
    map_features = np.concatenate(
        (map_context, map_mask[:, None].astype(np.float32)), axis=1
    ).reshape(-1)
    risk_name = _metadata_risk_type(metadata, cfg.risk_type)
    risk_source = "metadata_or_fallback"
    risk_evidence: Mapping[str, float] = {}
    if risk_name == "unknown" and cfg.infer_missing_risk_type:
        risk_name, risk_evidence = _infer_risk_type(
            ego_history,
            adv_history,
            ego_future,
            adv_future,
            ego_future_mask,
            adv_future_mask,
            dt,
        )
        risk_source = "fixed_kinematic_taxonomy"
    scene_id = str(metadata.get("scenario_id", scenario.get("id", source_name)))
    map_cluster = str(
        metadata.get("map_cluster", metadata.get("map_name", scene_id))
    )
    return {
        "condition": np.concatenate(
            (condition_steps.reshape(-1), map_features)
        ).astype(np.float32),
        "adv_future": adv_future,
        "ego_future": ego_future,
        "risk_type": np.asarray(RISK_TYPE_IDS[risk_name], dtype=np.int64),
        "scene_id": np.asarray(scene_id),
        "map_cluster": np.asarray(map_cluster),
        "risk_type_name": np.asarray(risk_name),
        "risk_type_source": np.asarray(risk_source),
        "risk_evidence_json": np.asarray(json.dumps(risk_evidence, sort_keys=True)),
        "ego_history": ego_history,
        "adv_history": adv_history,
        "ego_history_mask": ego_history_mask,
        "adv_history_mask": adv_history_mask,
        "neighbor_history": neighbor_history,
        "neighbor_history_mask": neighbor_history_mask,
        "map_context": map_context,
        "map_mask": map_mask,
        "ego_future_mask": ego_future_mask,
        "adv_future_mask": adv_future_mask,
        "frame_origin": origin.astype(np.float32),
        "frame_yaw": np.asarray(frame_yaw, dtype=np.float32),
        "dt": np.asarray(dt, dtype=np.float32),
        "adversary_id": np.asarray(str(adversaries[0])),
        "ego_size_m": ego_size_m,
        "attacker_size_m": attacker_size_m,
        "ego_size_valid": np.asarray(ego_size_valid, dtype=bool),
        "attacker_size_valid": np.asarray(attacker_size_valid, dtype=bool),
        "ego_size_source": np.asarray(ego_size_source),
        "attacker_size_source": np.asarray(attacker_size_source),
        **road_fields,
    }


def _safe_filename(scene_id: str, ordinal: int) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", scene_id).strip("._")
    if not cleaned:
        cleaned = "scene"
    return f"{ordinal:06d}_{cleaned[:100]}.npz"


def _scenario_files(input_directory: Path, recursive: bool) -> Iterable[Path]:
    pattern = "**/*.pkl" if recursive else "*.pkl"
    for path in sorted(input_directory.glob(pattern)):
        lowered = path.name.lower()
        if path.is_file() and "summary" not in lowered and "mapping" not in lowered:
            yield path


def convert_directory(
    input_directory: str | Path,
    output_directory: str | Path,
    config: ConversionConfig | None = None,
    *,
    recursive: bool = True,
    overwrite: bool = False,
) -> ConversionStats:
    """Convert every eligible pickle under ``input_directory`` to one NPZ.

    Malformed or ineligible scenarios are counted and skipped rather than
    aborting the full corpus. This function performs preparation only: it does
    not split data, train a model, launch a simulator, or consume VUT budget.
    """

    cfg = config or ConversionConfig()
    input_path = Path(input_directory).expanduser().resolve()
    output_path = Path(output_directory).expanduser().resolve()
    if not input_path.is_dir():
        raise FileNotFoundError(f"input scenario directory does not exist: {input_path}")
    if output_path == input_path:
        raise ValueError("output_directory must differ from input_directory")
    output_path.mkdir(parents=True, exist_ok=True)

    files = list(_scenario_files(input_path, recursive))
    stats = ConversionStats(discovered=len(files), output_directory=str(output_path))
    for ordinal, path in enumerate(files):
        try:
            with path.open("rb") as stream:
                scenario = pickle.load(stream)
            sample = extract_sample(scenario, cfg, source_name=path.stem)
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            sample["source_file_sha256"] = np.asarray(digest.hexdigest())
            sample["source_relative_path"] = np.asarray(
                path.relative_to(input_path).as_posix()
            )
            destination = output_path / _safe_filename(str(sample["scene_id"]), ordinal)
            if destination.exists() and not overwrite:
                raise SampleError("output_exists", str(destination))
            # NumPy's overload currently models every ``**kwargs`` value as a
            # scalar flag even though heterogeneous arrays are supported.
            np.savez_compressed(destination, **sample)  # type: ignore[arg-type]
            stats.converted += 1
        except SampleError as error:
            stats.record_skip(error.reason)
        except (EOFError, pickle.UnpicklingError):
            stats.record_skip("unreadable_pickle")
        except (KeyError, TypeError, ValueError, IndexError) as error:
            # A malformed scenario must not terminate a large conversion job.
            stats.record_skip(f"malformed_{type(error).__name__.lower()}")

    stats_path = output_path / "conversion_stats.json"
    stats_path.write_text(
        json.dumps(
            {"config": asdict(cfg), **stats.to_dict()},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return stats


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert ScenarioNet/MetaDrive pickle scenarios to ego-centric NPZ samples."
    )
    parser.add_argument("input", type=Path, help="Directory containing ScenarioNet/MetaDrive .pkl files")
    parser.add_argument("output", type=Path, help="Destination directory for .npz samples")
    parser.add_argument("--history", type=int, default=11, help="History steps including the anchor")
    parser.add_argument("--future", type=int, default=30, help="Future steps after the anchor")
    parser.add_argument("--neighbors", type=int, default=8, help="Nearest neighbor histories")
    parser.add_argument("--map-points", type=int, default=64, help="Nearest map-polyline points")
    parser.add_argument(
        "--anchor-index",
        type=int,
        default=None,
        help="Override metadata.current_time_index",
    )
    parser.add_argument("--dt", type=float, default=0.1, help="Fallback sampling interval")
    parser.add_argument(
        "--risk-type",
        default="unknown",
        choices=sorted(RISK_TYPE_IDS),
        help="Fallback risk label when scenario metadata has none",
    )
    parser.add_argument("--no-recursive", action="store_true", help="Do not scan subdirectories")
    parser.add_argument(
        "--no-infer-risk-type",
        action="store_true",
        help="Keep missing labels unknown instead of applying the fixed kinematic taxonomy",
    )
    parser.add_argument(
        "--no-road-sdf",
        action="store_true",
        help="Skip audited lane-polygon/SDF construction (not valid for map-aware screening)",
    )
    parser.add_argument(
        "--missing-width-policy",
        choices=(
            MISSING_WIDTH_POLICY_STRICT_REJECT,
            MISSING_WIDTH_POLICY_FIXED_HALF_WIDTH,
        ),
        default=MISSING_WIDTH_POLICY_STRICT_REJECT,
        help=(
            "Road-polygon policy for eligible motor lanes lacking usable width "
            "samples. The default rejects them; fixed_half_width is an explicit, "
            "separately provenance-tagged Phase-1 fallback."
        ),
    )
    parser.add_argument(
        "--fixed-half-width-m",
        type=float,
        default=1.8,
        help="Half width used only with --missing-width-policy=fixed_half_width",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace colliding output files")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    config = ConversionConfig(
        history=args.history,
        future=args.future,
        neighbor_count=args.neighbors,
        map_points=args.map_points,
        anchor_index=args.anchor_index,
        dt=args.dt,
        risk_type=args.risk_type,
        infer_missing_risk_type=not args.no_infer_risk_type,
        include_road_sdf=not args.no_road_sdf,
        road_geometry=RoadGeometryConfig(
            missing_width_policy=args.missing_width_policy,
            fixed_half_width_m=args.fixed_half_width_m,
        ),
    )
    stats = convert_directory(
        args.input,
        args.output,
        config,
        recursive=not args.no_recursive,
        overwrite=args.overwrite,
    )
    print(json.dumps(stats.to_dict(), ensure_ascii=False, indent=2))
    return 0 if stats.converted > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "RISK_TYPE_IDS",
    "ConversionConfig",
    "ConversionStats",
    "SampleError",
    "build_argument_parser",
    "convert_directory",
    "extract_sample",
    "main",
]
