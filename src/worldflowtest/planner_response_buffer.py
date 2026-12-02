"""Verified structured responses for planner-conditioned world-model training."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import world_to_local
from .types import CandidateTrajectory, EpisodeTrace, SceneObservation

PLANNER_RESPONSE_SCHEMA_VERSION = 4

_DRIVABLE_GEOMETRY_COMPLETE_KEYS = frozenset(
    {
        "drivable_sdf_grid",
        "drivable_grid_origin_xy",
        "drivable_grid_resolution_m",
        "drivable_geometry_source",
        "drivable_geometry_valid",
    }
)
_DRIVABLE_GEOMETRY_ARRAY_KEYS = (
    "drivable_sdf_grid",
    "drivable_grid_origin_xy",
    "drivable_grid_resolution_m",
)


def _padded_states(states: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(states, dtype=np.float32).reshape(-1, 4)
    output = np.zeros((horizon, 4), dtype=np.float32)
    mask = np.zeros(horizon, dtype=bool)
    count = min(horizon, len(values))
    if count:
        output[:count] = values[:count]
        mask[:count] = True
    return output, mask


def _drivable_geometry(metadata: Mapping[str, Any]) -> dict[str, np.ndarray]:
    present = _DRIVABLE_GEOMETRY_COMPLETE_KEYS.intersection(metadata)
    if not present:
        return {
            "drivable_geometry_valid": np.asarray(False, dtype=bool),
            "drivable_geometry_source": np.asarray("unavailable"),
        }
    missing = _DRIVABLE_GEOMETRY_COMPLETE_KEYS.difference(metadata)
    if missing:
        raise ValueError(f"drivable geometry metadata is partial; missing {sorted(missing)}")

    grid = np.asarray(metadata["drivable_sdf_grid"], dtype=np.float32)
    if grid.ndim != 2 or not all(size > 0 for size in grid.shape):
        raise ValueError("drivable_sdf_grid must have fixed non-empty shape [H,W]")
    if not np.all(np.isfinite(grid)):
        raise ValueError("drivable_sdf_grid contains NaN or infinity")
    origin = np.asarray(metadata["drivable_grid_origin_xy"], dtype=np.float32)
    if origin.shape != (2,) or not np.all(np.isfinite(origin)):
        raise ValueError("drivable_grid_origin_xy must contain two finite coordinates")
    resolution = np.asarray(metadata["drivable_grid_resolution_m"], dtype=np.float32)
    if resolution.shape != () or not np.isfinite(resolution) or float(resolution) <= 0.0:
        raise ValueError("drivable_grid_resolution_m must be a finite positive scalar")
    source = metadata["drivable_geometry_source"]
    if not isinstance(source, str) or not source.strip() or source != source.strip():
        raise ValueError("drivable_geometry_source must be a non-empty trimmed string")
    valid = metadata["drivable_geometry_valid"]
    if not isinstance(valid, (bool, np.bool_)):
        raise TypeError("drivable_geometry_valid must be an explicit boolean")
    if bool(valid) and source == "unavailable":
        raise ValueError("valid drivable geometry cannot use source='unavailable'")
    return {
        "drivable_sdf_grid": grid,
        "drivable_grid_origin_xy": origin,
        "drivable_grid_resolution_m": resolution,
        "drivable_geometry_source": np.asarray(source),
        "drivable_geometry_valid": np.asarray(valid, dtype=bool),
    }


def _structured_observation(observation: SceneObservation) -> dict[str, np.ndarray]:
    ego = np.asarray(observation.ego_history, dtype=np.float32)
    attacker = np.asarray(observation.adversary_history, dtype=np.float32)
    neighbors = np.asarray(observation.neighbor_histories, dtype=np.float32)
    if ego.ndim != 2 or attacker.shape != ego.shape or ego.shape[1] != 4:
        raise ValueError("observation ego/attacker histories are incompatible")
    if neighbors.ndim != 3 or neighbors.shape[1:] != ego.shape:
        raise ValueError("observation neighbor histories are incompatible")
    history_steps = ego.shape[0]
    neighbor_count = neighbors.shape[0]
    metadata = observation.metadata
    ego_mask = np.asarray(
        metadata.get("ego_history_mask", np.ones(history_steps, dtype=bool)),
        dtype=bool,
    )
    attacker_mask = np.asarray(
        metadata.get("adversary_history_mask", np.ones(history_steps, dtype=bool)),
        dtype=bool,
    )
    neighbor_mask = np.asarray(
        metadata.get(
            "neighbor_history_mask",
            np.ones((neighbor_count, history_steps), dtype=bool),
        ),
        dtype=bool,
    )
    if ego_mask.shape != (history_steps,) or attacker_mask.shape != (history_steps,):
        raise ValueError("observation history masks are incompatible")
    if neighbor_mask.shape != (neighbor_count, history_steps):
        raise ValueError("observation neighbor mask is incompatible")

    raw_map_mask = metadata.get("map_mask")
    raw_map_points = np.asarray(metadata.get("map_points_local", ()), dtype=np.float32)
    if raw_map_mask is None:
        raw_map_points = raw_map_points.reshape(-1, 2)
        map_context = raw_map_points.copy()
        map_mask = np.ones(len(map_context), dtype=bool)
    else:
        map_mask = np.asarray(raw_map_mask, dtype=bool).reshape(-1)
        map_context = np.zeros((len(map_mask), 2), dtype=np.float32)
        valid_count = int(map_mask.sum())
        raw_map_points = raw_map_points.reshape(-1, 2)
        if len(raw_map_points) != valid_count:
            raise ValueError("map_points_local count does not match map_mask")
        map_context[map_mask] = raw_map_points
    return {
        "ego_history": ego,
        "adv_history": attacker,
        "neighbor_history": neighbors,
        "map_context": map_context,
        "ego_history_mask": ego_mask,
        "adv_history_mask": attacker_mask,
        "neighbor_history_mask": neighbor_mask,
        "map_mask": map_mask,
        **_drivable_geometry(metadata),
    }


@dataclass
class PlannerResponseBuffer:
    """Store only responses produced by executing a real black-box planner."""

    failure_types: tuple[str, ...] = (
        "ego_attacker_collision",
        "ego_offroad",
        "near_miss",
        "hard_brake",
        "route_failure",
    )
    capacity: int = 100_000
    _records: list[dict[str, np.ndarray]] = field(default_factory=list, init=False)
    _drivable_grid_shape: tuple[int, int] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.failure_types) < 2 or len(self.failure_types) != len(set(self.failure_types)):
            raise ValueError("failure_types must contain at least two unique names")
        if self.capacity <= 0:
            raise ValueError("capacity must be positive")

    def __len__(self) -> int:
        return len(self._records)

    @property
    def episode_count(self) -> int:
        return len({str(np.asarray(record["episode_id"]).item()) for record in self._records})

    def add(self, record: Mapping[str, Any]) -> None:
        """Add one already aligned record after using the shared data validator."""

        from .data.planner_world import planner_world_arrays_from_mapping

        values = {key: np.asarray(value) for key, value in record.items()}
        grid_keys = set(_DRIVABLE_GEOMETRY_ARRAY_KEYS).intersection(values)
        if grid_keys and grid_keys != set(_DRIVABLE_GEOMETRY_ARRAY_KEYS):
            missing = set(_DRIVABLE_GEOMETRY_ARRAY_KEYS).difference(values)
            raise ValueError(f"drivable geometry record is incomplete; missing {sorted(missing)}")
        if grid_keys:
            grid = np.asarray(values["drivable_sdf_grid"], dtype=np.float32)
            shape = tuple(grid.shape)
            if len(shape) != 2 or not all(size > 0 for size in shape):
                raise ValueError("drivable_sdf_grid must have fixed non-empty shape [H,W]")
            if self._drivable_grid_shape is not None and shape != self._drivable_grid_shape:
                raise ValueError(
                    "drivable_sdf_grid shape changed within one buffer: "
                    f"expected {self._drivable_grid_shape}, got {shape}"
                )
        batched: dict[str, np.ndarray] = {}
        scalar_keys = {
            "planner_id",
            "failure_time_index",
            "failure_time_mask",
            "episode_id",
            "scene_id",
            "replan_index",
            "schema_version",
            "candidate_id",
            "planner_checkpoint_sha256",
            "planner_identity_sha256",
            "planner_identity_kind",
            "seed",
            "primary_failure",
            "primary_failure_mask",
            "drivable_grid_resolution_m",
            "drivable_geometry_source",
            "drivable_geometry_valid",
        }
        for key, value in values.items():
            batched[key] = value.reshape(1) if key in scalar_keys else value[None, ...]
        planner_world_arrays_from_mapping(batched, failure_type_count=len(self.failure_types))
        self._records.append(values)
        if grid_keys and self._drivable_grid_shape is None:
            self._drivable_grid_shape = tuple(values["drivable_sdf_grid"].shape)
        if len(self._records) > self.capacity:
            del self._records[: len(self._records) - self.capacity]

    def add_verified_rollout(
        self,
        *,
        observation: SceneObservation,
        candidate: CandidateTrajectory,
        trace: EpisodeTrace,
        trace_start_index: int,
        planner_id: int,
        episode_id: str,
        replan_index: int,
        failure_labels: Sequence[float] | None = None,
        failure_label_mask: Sequence[bool] | None = None,
        failure_label_sources: Sequence[str] | None = None,
        failure_time_index: int | None = None,
        failure_time_mask: bool | None = None,
        candidate_id: str | None = None,
        planner_checkpoint_sha256: str | None = None,
        planner_identity_sha256: str | None = None,
        planner_identity_kind: str | None = None,
        seed: int | None = None,
        planner_behavior_probe: np.ndarray | None = None,
        planner_behavior_probe_episode_id: str | None = None,
        planner_behavior_probe_source: str | None = None,
        evidence_metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        """Convert one actually executed response prefix into structured data."""

        if planner_id < 0:
            raise ValueError("planner_id must be non-negative")
        if trace_start_index < 0 or trace_start_index >= trace.ego.horizon:
            raise ValueError("trace_start_index must reference the pre-execution state")
        executed_world = trace.ego.states[trace_start_index + 1 :]
        if not len(executed_world):
            return False
        response_local = world_to_local(
            executed_world, observation.frame_origin, observation.frame_yaw
        )
        horizon = candidate.trajectory.horizon
        ego_future, ego_future_mask = _padded_states(response_local, horizon)
        if planner_behavior_probe is None:
            if (
                planner_behavior_probe_episode_id is not None
                or planner_behavior_probe_source is not None
            ):
                raise ValueError("behavior probe metadata requires planner_behavior_probe")
            behavior_probe = np.zeros((horizon, 4), dtype=np.float32)
            behavior_probe_mask = np.zeros(horizon, dtype=bool)
            behavior_probe_episode = "unavailable"
            behavior_probe_source = "unavailable"
            behavior_probe_attack_independent = False
        else:
            raw_probe = np.asarray(planner_behavior_probe, dtype=np.float32)
            if raw_probe.ndim != 2 or raw_probe.shape[1] != 4 or not len(raw_probe):
                raise ValueError("planner_behavior_probe must have shape [T,4] with T > 0")
            if not np.all(np.isfinite(raw_probe)):
                raise ValueError("planner_behavior_probe contains NaN or infinity")
            behavior_probe, behavior_probe_mask = _padded_states(raw_probe, horizon)
            behavior_probe_episode = str(planner_behavior_probe_episode_id or "").strip()
            behavior_probe_source = str(planner_behavior_probe_source or "").strip()
            if not behavior_probe_episode or not behavior_probe_source:
                raise ValueError("behavior probe requires non-empty episode id and source")
            behavior_probe_attack_independent = True
        requested_attack_future, requested_attack_future_mask = _padded_states(
            candidate.trajectory.states, horizon
        )
        executed_attacker_world = trace.adversary.states[trace_start_index + 1 :]
        if len(executed_attacker_world):
            executed_attacker_local = world_to_local(
                executed_attacker_world, observation.frame_origin, observation.frame_yaw
            )
            attack_future, attack_future_mask = _padded_states(executed_attacker_local, horizon)
        else:
            return False
        structured = _structured_observation(observation)
        labels = np.zeros(len(self.failure_types), dtype=np.float32)
        label_mask = np.zeros(len(self.failure_types), dtype=bool)
        label_sources = np.full(len(self.failure_types), "unknown", dtype=np.str_)
        if failure_labels is not None:
            labels = np.asarray(failure_labels, dtype=np.float32)
            if labels.shape != (len(self.failure_types),):
                raise ValueError("failure_labels length must match failure_types")
            if not np.all(np.isfinite(labels)) or np.any((labels < 0.0) | (labels > 1.0)):
                raise ValueError("failure_labels must contain finite probabilities in [0,1]")
            if failure_label_mask is None:
                label_mask[:] = True
            else:
                raw_mask = np.asarray(failure_label_mask)
                if raw_mask.dtype.kind != "b" or raw_mask.shape != (len(self.failure_types),):
                    raise ValueError("failure_label_mask must contain one boolean per failure type")
                label_mask = raw_mask.astype(bool, copy=True)
            if np.any(labels[~label_mask] != 0.0):
                raise ValueError("unknown failure labels must use a zero storage placeholder")
            if failure_label_sources is None:
                label_sources[label_mask] = "caller_verified"
            else:
                raw_sources = np.asarray(failure_label_sources)
                if raw_sources.ndim != 1 or raw_sources.shape != (len(self.failure_types),):
                    raise ValueError("failure_label_sources must align with failure_types")
                normalized_sources = tuple(str(value).strip() for value in raw_sources.tolist())
                if any(not value for value in normalized_sources):
                    raise ValueError("failure_label_sources must be non-empty strings")
                label_sources = np.asarray(normalized_sources, dtype=np.str_)
        elif failure_label_mask is not None or failure_label_sources is not None:
            raise ValueError("failure label masks/sources require failure_labels")
        primary_positive = bool(np.any((labels[:2] > 0.5) & label_mask[:2]))
        primary_failure = primary_positive
        primary_failure_mask = bool(primary_positive or np.all(label_mask[:2]))
        time_value = -1 if failure_time_index is None else int(failure_time_index)
        known_no_failure = bool(np.all(label_mask) and not np.any(labels > 0.5))
        inferred_time_mask = failure_time_index is not None or known_no_failure
        if failure_time_mask is None:
            time_mask = inferred_time_mask
        else:
            if not isinstance(failure_time_mask, (bool, np.bool_)):
                raise TypeError("failure_time_mask must be an explicit boolean")
            time_mask = bool(failure_time_mask)
            if time_mask and failure_time_index is None and not known_no_failure:
                raise ValueError(
                    "known failure time requires an index or a fully known negative row"
                )
            if not time_mask and failure_time_index is not None:
                raise ValueError("failure_time_index cannot be present when its mask is false")
        tracking_error_mask = attack_future_mask & requested_attack_future_mask
        requested_tracking_error = np.linalg.norm(
            attack_future[:, :2] - requested_attack_future[:, :2], axis=-1
        )
        requested_tracking_error[~tracking_error_mask] = 0.0
        resolved_identity = planner_identity_sha256 or planner_checkpoint_sha256
        if (
            planner_identity_sha256 is not None
            and planner_checkpoint_sha256 is not None
            and planner_identity_sha256 != planner_checkpoint_sha256
        ):
            raise ValueError("planner checkpoint and generic identity SHA-256 disagree")
        resolved_identity_kind = planner_identity_kind or (
            "checkpoint_sha256" if planner_checkpoint_sha256 is not None else "unknown"
        )
        record: dict[str, Any] = {
            **structured,
            "adv_future": attack_future,
            "requested_adv_future": requested_attack_future,
            "requested_adv_future_mask": requested_attack_future_mask,
            "attack_tracking_error_m": requested_tracking_error.astype(np.float32),
            "attack_tracking_error_mask": tracking_error_mask,
            "ego_future": ego_future,
            "planner_behavior_probe": behavior_probe,
            "adv_future_mask": attack_future_mask,
            "ego_future_mask": ego_future_mask,
            "planner_behavior_probe_mask": behavior_probe_mask,
            "planner_behavior_probe_episode_id": np.asarray(behavior_probe_episode),
            "planner_behavior_probe_source": np.asarray(behavior_probe_source),
            "planner_behavior_probe_attack_independent": np.asarray(
                behavior_probe_attack_independent, dtype=bool
            ),
            "planner_id": np.asarray(planner_id, dtype=np.int64),
            "failure_labels": labels,
            "failure_label_mask": label_mask,
            "failure_label_sources": label_sources,
            "primary_failure": np.asarray(primary_failure, dtype=bool),
            "primary_failure_mask": np.asarray(primary_failure_mask, dtype=bool),
            "failure_time_index": np.asarray(time_value, dtype=np.int64),
            "failure_time_mask": np.asarray(time_mask, dtype=bool),
            "episode_id": np.asarray(episode_id),
            "scene_id": np.asarray(observation.scene_id),
            "replan_index": np.asarray(replan_index, dtype=np.int64),
            "schema_version": np.asarray(PLANNER_RESPONSE_SCHEMA_VERSION, dtype=np.int64),
            "candidate_id": np.asarray(
                candidate_id if candidate_id is not None else str(candidate.index)
            ),
            "planner_checkpoint_sha256": np.asarray(planner_checkpoint_sha256 or "unknown"),
            "planner_identity_sha256": np.asarray(resolved_identity or "unknown"),
            "planner_identity_kind": np.asarray(resolved_identity_kind),
            "seed": np.asarray(-1 if seed is None else seed, dtype=np.int64),
            "ego_vehicle_size_m": np.asarray([trace.ego.length, trace.ego.width], dtype=np.float32),
            "attacker_vehicle_size_m": np.asarray(
                [trace.adversary.length, trace.adversary.width], dtype=np.float32
            ),
            # Canonical map-v2 names.  The two ``*_vehicle_size_m`` aliases
            # above remain readable for schema-v3 consumers.
            "ego_size_m": np.asarray([trace.ego.length, trace.ego.width], dtype=np.float32),
            "attacker_size_m": np.asarray(
                [trace.adversary.length, trace.adversary.width], dtype=np.float32
            ),
            "ego_size_valid": np.asarray(True, dtype=bool),
            "attacker_size_valid": np.asarray(True, dtype=bool),
            "vehicle_dimension_source": np.asarray("native_metadrive_trace_actor_geometry"),
        }
        if evidence_metadata is not None:
            for raw_key, raw_value in evidence_metadata.items():
                key = str(raw_key).strip()
                if not key or key != raw_key:
                    raise ValueError("evidence metadata keys must be non-empty trimmed strings")
                if key in record:
                    raise ValueError(f"evidence metadata cannot replace core field {key!r}")
                value = np.asarray(raw_value)
                if value.dtype.kind == "O":
                    raise TypeError(f"evidence metadata {key!r} cannot use object dtype")
                if value.dtype.kind in "fc" and not np.all(np.isfinite(value)):
                    raise ValueError(f"evidence metadata {key!r} contains NaN or infinity")
                record[key] = value
        self.add(record)
        return True

    def save(
        self,
        path: str | Path,
        *,
        exclude_invalid_attacks: bool = False,
    ) -> Path:
        """Save the response rows, optionally producing a training-safe view.

        Native Phase-2 collection retains invalid attack attempts for audit.
        Those rows must not supervise either the response trajectory or failure
        heads, so callers creating a training dataset can explicitly exclude
        records whose native bridge marked ``native_attack_invalid``.
        """

        records = self._records
        if exclude_invalid_attacks:
            records = [
                record
                for record in records
                if not bool(np.asarray(record.get("native_attack_invalid", False)).item())
            ]
        if not records:
            raise ValueError("cannot save an empty planner-response buffer")
        common = set.intersection(*(set(record) for record in records))
        output = {
            key: np.stack([record[key] for record in records], axis=0) for key in common
        }
        geometry_records = [
            (index, record)
            for index, record in enumerate(records)
            if "drivable_sdf_grid" in record
        ]
        if geometry_records:
            output["drivable_sdf_record_index"] = np.asarray(
                [index for index, _ in geometry_records], dtype=np.int64
            )
            for key in _DRIVABLE_GEOMETRY_ARRAY_KEYS:
                output[key] = np.stack([record[key] for _, record in geometry_records], axis=0)
        output["buffer_schema_version"] = np.asarray(
            PLANNER_RESPONSE_SCHEMA_VERSION, dtype=np.int64
        )
        output["num_unique_vut_episodes"] = np.asarray(
            len(
                {
                    str(np.asarray(record["episode_id"]).item())
                    for record in records
                }
            ),
            dtype=np.int64,
        )
        output["failure_type_names"] = np.asarray(self.failure_types)
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, **output)
        return destination


__all__ = ["PLANNER_RESPONSE_SCHEMA_VERSION", "PlannerResponseBuffer"]
