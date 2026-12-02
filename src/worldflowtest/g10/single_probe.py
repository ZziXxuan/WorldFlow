"""Build a multi-actor model bank from one fixed world and planner probe."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ..geometry import world_to_local
from ..phase2_native_labels import extract_native_failure_evidence
from ..types import EpisodeTrace, ObservedVehicleTrajectory, SceneObservation
from .actor_assignment import G10ProbeFrame


@dataclass(frozen=True)
class SingleProbeActorBank:
    """Source-track actors aligned to one simulator-local planner frame."""

    scene_id: str
    actor_ids: tuple[str, ...]
    history: NDArray[np.float32]
    history_mask: NDArray[np.bool_]
    nominal_future: NDArray[np.float32]
    nominal_future_mask: NDArray[np.bool_]
    size_m: NDArray[np.float32]
    nominal_future_source: str = "source_track_replay"
    native_event_evidence_sha256: str | None = None

    def __post_init__(self) -> None:
        actors = len(self.actor_ids)
        if not self.scene_id or actors == 0 or len(set(self.actor_ids)) != actors:
            raise ValueError("single-probe actor bank requires unique actors")
        if self.history.ndim != 3 or self.history.shape[0] != actors or self.history.shape[-1] != 4:
            raise ValueError("actor-bank history must have shape [A,H,4]")
        if self.nominal_future.ndim != 3 or self.nominal_future.shape[0] != actors or self.nominal_future.shape[-1] != 4:
            raise ValueError("actor-bank future must have shape [A,T,4]")
        if self.history_mask.shape != self.history.shape[:-1] or self.nominal_future_mask.shape != self.nominal_future.shape[:-1]:
            raise ValueError("actor-bank masks do not align")
        if self.history_mask.dtype != np.bool_ or self.nominal_future_mask.dtype != np.bool_:
            raise TypeError("actor-bank masks must be boolean")
        if not self.history_mask.all() or not self.nominal_future_mask.all():
            raise ValueError("single-probe bank contains only complete source tracks")
        if self.size_m.shape != (actors, 2):
            raise ValueError("actor-bank sizes must have shape [A,2]")
        if any(
            not np.isfinite(value).all()
            for value in (self.history, self.nominal_future, self.size_m)
        ) or np.any(self.size_m <= 0.0):
            raise ValueError("actor-bank states and sizes must be finite")
        if self.nominal_future_source not in {
            "source_track_replay",
            "single_native_planner_trace_all_actors",
        }:
            raise ValueError("actor-bank nominal future source is unsupported")
        if self.nominal_future_source == "single_native_planner_trace_all_actors":
            digest = self.native_event_evidence_sha256
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ValueError("native actor-bank future requires its event digest")
        elif self.native_event_evidence_sha256 is not None:
            raise ValueError("source-track actor bank cannot claim native evidence")
        for value in (self.history, self.history_mask, self.nominal_future, self.nominal_future_mask, self.size_m):
            value.setflags(write=False)

    def tensors(self, device: torch.device | str) -> dict[str, Tensor]:
        """Return one-world tensors accepted by the amortized actor encoder."""

        return {
            "actor_history": torch.as_tensor(
                self.history.copy(), device=device
            )[None],
            "actor_history_mask": torch.as_tensor(
                self.history_mask.copy(), device=device
            )[None],
            "actor_nominal_future": torch.as_tensor(
                self.nominal_future.copy(), device=device
            )[None],
            "actor_nominal_future_mask": torch.as_tensor(
                self.nominal_future_mask.copy(), device=device
            )[None],
            "actor_size_m": torch.as_tensor(
                self.size_m.copy(), device=device
            )[None],
        }


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _states(
    track: Mapping[str, Any],
    *,
    start: int,
    stop: int,
    frame: G10ProbeFrame,
) -> NDArray[np.float32] | None:
    state = _mapping(track.get("state"), "actor.state")
    position = np.asarray(state.get("position"), dtype=np.float64)
    velocity = np.asarray(state.get("velocity"), dtype=np.float64)
    heading = np.asarray(state.get("heading"), dtype=np.float64)
    valid = np.asarray(state.get("valid"), dtype=bool)
    if (
        position.ndim != 2
        or position.shape[1] < 2
        or velocity.ndim != 2
        or velocity.shape[1] < 2
        or heading.ndim != 1
        or valid.ndim != 1
        or start < 0
        or stop <= start
        or any(len(value) < stop for value in (position, velocity, heading, valid))
        or not valid[start:stop].all()
    ):
        return None
    xy = position[start:stop, :2]
    delta = xy - np.asarray(frame.origin_xy, dtype=np.float64)
    cosine, sine = math.cos(frame.yaw_rad), math.sin(frame.yaw_rad)
    local_x = delta[:, 0] * cosine + delta[:, 1] * sine
    local_y = -delta[:, 0] * sine + delta[:, 1] * cosine
    speed = np.linalg.norm(velocity[start:stop, :2], axis=-1)
    yaw = np.arctan2(
        np.sin(heading[start:stop] - frame.yaw_rad),
        np.cos(heading[start:stop] - frame.yaw_rad),
    )
    result = np.stack((local_x, local_y, speed, yaw), -1).astype(np.float32)
    return result if np.isfinite(result).all() else None


def build_single_probe_actor_bank(
    scenario: Mapping[str, Any],
    frame: G10ProbeFrame,
    *,
    history_steps: int = 11,
    horizon: int = 30,
    minimum_anchor_distance_m: float = 2.0,
    maximum_anchor_distance_m: float = 80.0,
) -> SingleProbeActorBank:
    """Extract all complete nearby vehicle tracks without another planner run."""

    for name, value in (
        ("minimum_anchor_distance_m", minimum_anchor_distance_m),
        ("maximum_anchor_distance_m", maximum_anchor_distance_m),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or value <= 0.0
        ):
            raise ValueError(f"{name} must be finite and positive")
    if minimum_anchor_distance_m >= maximum_anchor_distance_m:
        raise ValueError("actor-bank distance interval is empty")
    if isinstance(history_steps, bool) or history_steps < 2:
        raise ValueError("actor-bank history requires at least two steps")
    if isinstance(horizon, bool) or horizon <= 1:
        raise ValueError("actor-bank horizon must exceed one step")
    metadata = _mapping(scenario.get("metadata"), "scenario.metadata")
    tracks = _mapping(scenario.get("tracks"), "scenario.tracks")
    scene_id = str(scenario.get("id", metadata.get("scenario_id", "")))
    sdc_id = str(metadata.get("sdc_id", ""))
    anchor = int(metadata.get("current_time_index", -1))
    if scene_id != frame.scene_id or anchor != frame.anchor_index or not sdc_id:
        raise ValueError("source scenario does not match the single planner-probe frame")
    history_start = anchor - history_steps + 1
    future_start, future_stop = anchor + 1, anchor + 1 + horizon
    rows: list[tuple[str, NDArray[np.float32], NDArray[np.float32], tuple[float, float]]] = []
    for raw_id, raw_track in tracks.items():
        actor_id = str(raw_id)
        if actor_id == sdc_id:
            continue
        track = _mapping(raw_track, "actor")
        if str(track.get("type", "")) != "VEHICLE":
            continue
        history = _states(
            track, start=history_start, stop=anchor + 1, frame=frame
        )
        future = _states(
            track, start=future_start, stop=future_stop, frame=frame
        )
        if history is None or future is None:
            continue
        distance = float(np.linalg.norm(history[-1, :2]))
        if not minimum_anchor_distance_m <= distance <= maximum_anchor_distance_m:
            continue
        state = _mapping(track.get("state"), "actor.state")
        length = np.asarray(state.get("length"), dtype=np.float64)
        width = np.asarray(state.get("width"), dtype=np.float64)
        if (
            length.ndim != 1
            or width.ndim != 1
            or len(length) <= anchor
            or len(width) <= anchor
            or not np.isfinite((length[anchor], width[anchor])).all()
            or min(length[anchor], width[anchor]) <= 0.0
        ):
            continue
        rows.append(
            (
                actor_id,
                history,
                future,
                (float(length[anchor]), float(width[anchor])),
            )
        )
    if not rows:
        raise ValueError("fixed world has no complete nearby source-track actor")
    rows.sort(key=lambda value: value[0])
    history = np.stack([value[1] for value in rows])
    future = np.stack([value[2] for value in rows])
    size = np.asarray([value[3] for value in rows], dtype=np.float32)
    return SingleProbeActorBank(
        scene_id=scene_id,
        actor_ids=tuple(value[0] for value in rows),
        history=history,
        history_mask=np.ones(history.shape[:-1], dtype=np.bool_),
        nominal_future=future,
        nominal_future_mask=np.ones(future.shape[:-1], dtype=np.bool_),
        size_m=size,
    )


def bind_actor_bank_to_single_nominal_trace(
    bank: SingleProbeActorBank,
    trace: EpisodeTrace,
    frame: G10ProbeFrame,
    *,
    native_frame_origin_xy: NDArray[np.float64] | None = None,
    native_frame_yaw_rad: float | None = None,
    anchor_state_tolerance: float = 2.0e-3,
) -> SingleProbeActorBank:
    """Replace replay futures by all actors observed in one native control.

    MetaDrive reactive traffic can diverge from the source-file replay after
    the shared anchor.  One native no-attack rollout already records every
    nearby actor, so the amortized world model can use those closed-loop
    nominal futures without paying one planner rollout per actor.
    """

    if trace.scene_id != bank.scene_id or frame.scene_id != bank.scene_id:
        raise ValueError("actor bank, frame, and nominal trace scenes differ")
    if (
        isinstance(anchor_state_tolerance, bool)
        or not isinstance(anchor_state_tolerance, Real)
        or not math.isfinite(float(anchor_state_tolerance))
        or anchor_state_tolerance < 0.0
    ):
        raise ValueError("anchor-state tolerance must be finite and non-negative")
    horizon = bank.nominal_future.shape[1]
    if trace.ego.horizon < horizon + 1:
        raise ValueError("single nominal trace does not cover the actor-bank horizon")
    observed: dict[str, ObservedVehicleTrajectory] = {
        actor.identifier: actor
        for actor in (trace.observed_adversary, *trace.observed_neighbors)
    }
    if len(observed) != 1 + len(trace.observed_neighbors):
        raise ValueError("single nominal trace has duplicate actor identities")
    futures: list[NDArray[np.float32]] = []
    sizes: list[tuple[float, float]] = []
    evidence_digest: str | None = None
    origin = np.asarray(
        frame.origin_xy
        if native_frame_origin_xy is None
        else native_frame_origin_xy,
        dtype=np.float64,
    )
    native_yaw = (
        frame.yaw_rad
        if native_frame_yaw_rad is None
        else float(native_frame_yaw_rad)
    )
    if origin.shape != (2,) or not np.isfinite(origin).all() or not math.isfinite(
        native_yaw
    ):
        raise ValueError("native single-probe frame must be finite x/y/yaw")
    for index, actor_id in enumerate(bank.actor_ids):
        actor = observed.get(actor_id)
        if actor is None:
            raise ValueError("actor-bank member is absent from the native nominal trace")
        if (
            not actor.timeline_reliable
            or actor.horizon != trace.ego.horizon
            or not actor.valid[: horizon + 1].all()
        ):
            raise ValueError("native nominal actor lacks complete reliable time support")
        evidence = extract_native_failure_evidence(
            trace,
            trace_start_index=0,
            response_horizon=horizon,
            role="matched_control",
            attribution_actor_id=actor_id,
        )
        if not evidence.evidence_complete or not evidence.label_mask[0]:
            raise ValueError("native nominal actor lacks complete collision evidence")
        if evidence.event_evidence_sha256 is None:
            raise ValueError("native nominal actor lacks an event-evidence digest")
        if evidence_digest is None:
            evidence_digest = evidence.event_evidence_sha256
        elif evidence.event_evidence_sha256 != evidence_digest:
            raise ValueError("actors do not share one immutable nominal event ledger")
        local = world_to_local(actor.states[: horizon + 1], origin, native_yaw)
        anchor_difference = np.abs(local[0] - bank.history[index, -1])
        anchor_difference[3] = abs(
            math.atan2(
                math.sin(float(local[0, 3] - bank.history[index, -1, 3])),
                math.cos(float(local[0, 3] - bank.history[index, -1, 3])),
            )
        )
        if float(anchor_difference.max()) > float(anchor_state_tolerance):
            raise ValueError(
                "native nominal actor anchor differs from its source track: "
                f"actor={actor_id} differences={anchor_difference.tolist()} "
                f"native={local[0].tolist()} "
                f"source={bank.history[index, -1].tolist()} "
                f"tolerance={float(anchor_state_tolerance)}"
            )
        futures.append(local[1:].astype(np.float32))
        sizes.append((actor.length, actor.width))
    assert evidence_digest is not None
    future = np.stack(futures)
    return SingleProbeActorBank(
        scene_id=bank.scene_id,
        actor_ids=bank.actor_ids,
        history=bank.history.copy(),
        history_mask=bank.history_mask.copy(),
        nominal_future=future,
        nominal_future_mask=np.ones(future.shape[:-1], dtype=np.bool_),
        size_m=np.asarray(sizes, dtype=np.float32),
        nominal_future_source="single_native_planner_trace_all_actors",
        native_event_evidence_sha256=evidence_digest,
    )


def build_live_single_probe_actor_bank(
    observation: SceneObservation,
    trace: EpisodeTrace,
    *,
    horizon: int = 30,
    minimum_anchor_distance_m: float = 2.0,
    maximum_anchor_distance_m: float = 80.0,
    anchor_state_tolerance: float = 2.0e-3,
) -> SingleProbeActorBank:
    """Build the multi-actor bank entirely from one native no-attack run.

    Unlike source-file tracks, these histories include reactive traffic during
    planner warm-up.  The same run supplies the post-anchor nominal futures and
    exact contact ledger, keeping planner conditioning at one completed
    rollout per world.
    """

    if observation.scene_id != trace.scene_id:
        raise ValueError("live anchor and nominal trace scenes differ")
    if isinstance(horizon, bool) or horizon <= 1 or trace.ego.horizon < horizon + 1:
        raise ValueError("live actor-bank horizon is invalid or unavailable")
    for name, value in (
        ("minimum_anchor_distance_m", minimum_anchor_distance_m),
        ("maximum_anchor_distance_m", maximum_anchor_distance_m),
        ("anchor_state_tolerance", anchor_state_tolerance),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or float(value) < 0.0
        ):
            raise ValueError(f"{name} must be finite and non-negative")
    if minimum_anchor_distance_m >= maximum_anchor_distance_m:
        raise ValueError("live actor-bank distance interval is empty")
    neighbor_ids = observation.metadata.get("neighbor_actor_ids")
    neighbor_sizes = np.asarray(
        observation.metadata.get("neighbor_actor_sizes_m"), dtype=np.float64
    )
    if (
        __import__("os").environ.get("WF_ALLOW_EMPTY_NEIGHBORS")
        and isinstance(neighbor_ids, (tuple, list))
        and len(neighbor_ids) == 0
    ):
        # An empty neighbour list yields shape (0,); the contract expects (0, 2).
        neighbor_sizes = neighbor_sizes.reshape(0, 2)
    neighbor_mask = np.asarray(
        observation.metadata.get("neighbor_history_mask"), dtype=bool
    )
    if (
        not isinstance(neighbor_ids, (tuple, list))
        or any(not isinstance(value, str) or not value for value in neighbor_ids)
        or len(set(neighbor_ids)) != len(neighbor_ids)
        or neighbor_sizes.shape != (len(neighbor_ids), 2)
        or neighbor_mask.shape != observation.neighbor_histories.shape[:2]
        or len(neighbor_ids) > observation.neighbor_histories.shape[0]
    ):
        raise ValueError("live anchor lacks aligned neighbor identities and sizes")
    adversary_mask = np.asarray(
        observation.metadata.get("adversary_history_mask"), dtype=bool
    )
    if adversary_mask.shape != observation.adversary_history.shape[:1]:
        raise ValueError("live anchor adversary history mask is malformed")
    traces: dict[str, ObservedVehicleTrajectory] = {
        actor.identifier: actor
        for actor in (trace.observed_adversary, *trace.observed_neighbors)
    }
    if len(traces) != 1 + len(trace.observed_neighbors):
        raise ValueError("single nominal trace has duplicate actor identities")
    candidates: list[
        tuple[
            str,
            NDArray[np.float32],
            NDArray[np.float32],
            tuple[float, float],
        ]
    ] = []
    history_rows = [observation.adversary_history, *observation.neighbor_histories]
    history_masks = [adversary_mask, *neighbor_mask]
    actor_ids = [trace.observed_adversary.identifier, *neighbor_ids]
    expected_sizes = [
        np.asarray(
            [trace.observed_adversary.length, trace.observed_adversary.width],
            dtype=np.float64,
        ),
        *neighbor_sizes,
    ]
    evidence_digest: str | None = None
    for actor_id, raw_history, raw_mask, expected_size in zip(
        actor_ids, history_rows, history_masks, expected_sizes
    ):
        history = np.asarray(raw_history, dtype=np.float32)
        mask = np.asarray(raw_mask, dtype=bool)
        actor = traces.get(actor_id)
        if (
            actor is None
            or history.ndim != 2
            or history.shape[1] != 4
            or mask.shape != history.shape[:1]
            or not mask.all()
            or not actor.timeline_reliable
            or actor.horizon != trace.ego.horizon
            or not actor.valid[: horizon + 1].all()
        ):
            continue
        if not minimum_anchor_distance_m <= float(
            np.linalg.norm(history[-1, :2])
        ) <= maximum_anchor_distance_m:
            continue
        native_size = np.asarray([actor.length, actor.width], dtype=np.float64)
        if not np.allclose(native_size, expected_size, rtol=0.0, atol=1.0e-6):
            raise ValueError("live anchor and trace actor geometry disagree")
        evidence = extract_native_failure_evidence(
            trace,
            trace_start_index=0,
            response_horizon=horizon,
            role="matched_control",
            attribution_actor_id=actor_id,
        )
        if (
            not evidence.evidence_complete
            or not evidence.label_mask[0]
            or evidence.event_evidence_sha256 is None
        ):
            raise ValueError("live actor lacks complete native nominal evidence")
        if evidence_digest is None:
            evidence_digest = evidence.event_evidence_sha256
        elif evidence.event_evidence_sha256 != evidence_digest:
            raise ValueError("live actors do not share one nominal event ledger")
        local = world_to_local(
            actor.states[: horizon + 1],
            np.asarray(observation.frame_origin, dtype=np.float64),
            float(observation.frame_yaw),
        )
        difference = np.abs(local[0] - history[-1])
        difference[3] = abs(
            math.atan2(
                math.sin(float(local[0, 3] - history[-1, 3])),
                math.cos(float(local[0, 3] - history[-1, 3])),
            )
        )
        if float(difference.max()) > float(anchor_state_tolerance):
            raise ValueError("live actor history and nominal trace anchor disagree")
        candidates.append(
            (
                actor_id,
                history.copy(),
                local[1:].astype(np.float32),
                (float(actor.length), float(actor.width)),
            )
        )
    if not candidates or evidence_digest is None:
        raise ValueError("single nominal run has no complete nearby live actors")
    candidates.sort(key=lambda value: value[0])
    histories = np.stack([value[1] for value in candidates])
    futures = np.stack([value[2] for value in candidates])
    return SingleProbeActorBank(
        scene_id=observation.scene_id,
        actor_ids=tuple(value[0] for value in candidates),
        history=histories,
        history_mask=np.ones(histories.shape[:-1], dtype=np.bool_),
        nominal_future=futures,
        nominal_future_mask=np.ones(futures.shape[:-1], dtype=np.bool_),
        size_m=np.asarray([value[3] for value in candidates], dtype=np.float32),
        nominal_future_source="single_native_planner_trace_all_actors",
        native_event_evidence_sha256=evidence_digest,
    )


def actor_bank_assignment_scenario(
    bank: SingleProbeActorBank,
    *,
    ego_size_m: tuple[float, float],
) -> tuple[dict[str, object], G10ProbeFrame]:
    """Expose a native actor bank to the unchanged G10 reachability solver."""

    ego_size = np.asarray(ego_size_m, dtype=np.float64)
    if (
        ego_size.shape != (2,)
        or not np.isfinite(ego_size).all()
        or np.any(ego_size <= 0.0)
    ):
        raise ValueError("assignment ego size must be finite and positive")
    history_steps = bank.history.shape[1]
    horizon = bank.nominal_future.shape[1]
    total = history_steps + horizon

    def state_payload(states: NDArray[np.floating[Any]], size: NDArray[np.float64]) -> dict[str, NDArray[Any]]:
        speed = states[:, 2].astype(np.float64)
        yaw = states[:, 3].astype(np.float64)
        return {
            "position": np.column_stack(
                (states[:, :2], np.zeros(len(states), dtype=np.float64))
            ),
            "velocity": np.column_stack(
                (
                    speed * np.cos(yaw),
                    speed * np.sin(yaw),
                    np.zeros(len(states), dtype=np.float64),
                )
            ),
            "heading": yaw,
            "valid": np.ones(len(states), dtype=np.bool_),
            "length": np.full(len(states), size[0], dtype=np.float64),
            "width": np.full(len(states), size[1], dtype=np.float64),
        }

    ego_states = np.zeros((total, 4), dtype=np.float64)
    tracks: dict[str, object] = {
        "ego": {"type": "VEHICLE", "state": state_payload(ego_states, ego_size)}
    }
    for index, actor_id in enumerate(bank.actor_ids):
        states = np.concatenate(
            (bank.history[index], bank.nominal_future[index]), axis=0
        ).astype(np.float64)
        tracks[actor_id] = {
            "type": "VEHICLE",
            "state": state_payload(
                states, bank.size_m[index].astype(np.float64)
            ),
        }
    anchor = history_steps - 1
    scenario: dict[str, object] = {
        "id": bank.scene_id,
        "metadata": {
            "scenario_id": bank.scene_id,
            "sdc_id": "ego",
            "current_time_index": anchor,
            "actor_state_source": bank.nominal_future_source,
        },
        "tracks": tracks,
    }
    return scenario, G10ProbeFrame(
        scene_id=bank.scene_id,
        anchor_index=anchor,
        origin_xy=(0.0, 0.0),
        yaw_rad=0.0,
    )


__all__ = [
    "SingleProbeActorBank",
    "actor_bank_assignment_scenario",
    "bind_actor_bank_to_single_nominal_trace",
    "build_live_single_probe_actor_bank",
    "build_single_probe_actor_bank",
]
