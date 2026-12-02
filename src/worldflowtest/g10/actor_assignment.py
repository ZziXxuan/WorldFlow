"""Outcome-blind set assignment of live Waymo actors to collision directions.

G8/G9 generated all eight direction slots from one fixed ``objects_of_interest``
actor. That is structurally unable to cover a rear contact when the designated
actor starts far ahead of the planner. G10 keeps the Waymo scene fixed and
changes only which already-present vehicle realizes each generated slot.

The assignment is planner-conditioned but outcome-blind: it uses the supplied
nominal planner trajectory, source-track state at the common attack anchor, and
the same physical envelope as the flow integrator. It never reads attacked
rollouts or collision labels. A maximum-cardinality, maximum-score set match
uses different actors where possible; reuse is explicit when a scene has fewer
reachable actors than requested directions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..g8.collision_geometry import G8_CONTACT_DIRECTIONS
from ..g8.dynamics import G8DynamicsConfig


@dataclass(frozen=True)
class G10ProbeFrame:
    """Probe-local frame expressed in the *source scenario's* world coordinates.

    This is the live ego frame, not necessarily the recorded SDC pose at anchor.
    Recentered simulator world coordinates must not be supplied as source ones.
    """

    scene_id: str
    anchor_index: int
    origin_xy: tuple[float, float]
    yaw_rad: float

    def __post_init__(self) -> None:
        if not self.scene_id or isinstance(self.anchor_index, bool) or self.anchor_index < 1:
            raise ValueError("probe frame requires a scene and usable anchor index")
        if len(self.origin_xy) != 2 or not np.isfinite((*self.origin_xy, self.yaw_rad)).all():
            raise ValueError("probe frame pose must be finite [x,y,yaw]")


def probe_frame_from_replayed_actor(
    scenario: Mapping[str, Any],
    actor_id: str,
    local_actor_anchor: NDArray[np.floating[Any]],
) -> G10ProbeFrame:
    """Recover the source-world frame from an identity-bound replay actor.

    Replay fixes that actor's source-world pose; its observed local pose fixes
    the rigid transform even when the simulator has recentered the whole map.
    Use only an unmodified pre-attack replay anchor, never an attacked state.
    """

    metadata = _mapping(scenario.get("metadata"), "scenario.metadata")
    tracks = _mapping(scenario.get("tracks"), "scenario.tracks")
    anchor = int(metadata.get("current_time_index", -1))
    if actor_id == str(metadata.get("sdc_id")) or actor_id not in tracks or anchor < 1:
        raise ValueError("probe frame requires an identity-bound non-SDC replay actor")
    state = _mapping(_mapping(tracks[actor_id], "actor").get("state"), "actor.state")
    local = np.asarray(local_actor_anchor, dtype=np.float64)
    position = np.asarray(state.get("position"), dtype=np.float64)
    heading = np.asarray(state.get("heading"), dtype=np.float64)
    velocity = np.asarray(state.get("velocity"), dtype=np.float64)
    valid = np.asarray(state.get("valid"), dtype=bool)
    if (
        local.shape != (4,) or not np.isfinite(local).all()
        or position.ndim != 2 or position.shape[1] < 2
        or velocity.ndim != 2 or velocity.shape[1] < 2
        or heading.ndim != 1 or valid.ndim != 1
        or any(len(v) <= anchor for v in (position, heading, velocity, valid))
        or not valid[anchor]
    ):
        raise ValueError("probe frame requires finite local and valid source anchor states")
    source_speed = float(np.linalg.norm(velocity[anchor, :2]))
    if not math.isfinite(source_speed) or abs(source_speed - local[2]) > 1.0e-3:
        raise ValueError("probe frame replay actor speed differs from its source anchor")
    yaw = _wrap_angle(float(heading[anchor]) - float(local[3]))
    cosine, sine = math.cos(yaw), math.sin(yaw)
    origin = position[anchor, :2] - np.asarray(
        (cosine * local[0] - sine * local[1], sine * local[0] + cosine * local[1])
    )
    return G10ProbeFrame(
        scene_id=str(scenario.get("id", metadata.get("scenario_id", ""))),
        anchor_index=anchor,
        origin_xy=(float(origin[0]), float(origin[1])),
        yaw_rad=yaw,
    )


@dataclass(frozen=True)
class G10ActorAssignmentConfig:
    """Physical and data-support contract for pre-execution actor assignment."""

    history_steps: int = 11
    horizon: int = 30
    minimum_contact_step: int = 5
    maximum_anchor_distance_m: float = 80.0
    minimum_anchor_distance_m: float = 2.0
    travel_tolerance_m: float = 3.0
    terminal_heading_tolerance_rad: float = math.pi / 8.0
    dynamics: G8DynamicsConfig = field(default_factory=G8DynamicsConfig)
    execution_contract: str | None = None

    def __post_init__(self) -> None:
        from ..u6.contract import CONTRACT
        if self.execution_contract not in (None, CONTRACT):
            raise ValueError("unknown actor-assignment execution contract")
        integers = (self.history_steps, self.horizon, self.minimum_contact_step)
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in integers
        ):
            raise ValueError("G10 history, horizon, and contact step must be positive")
        if self.history_steps < 2 or self.minimum_contact_step > self.horizon:
            raise ValueError("G10 assignment window is internally inconsistent")
        positive = (
            self.maximum_anchor_distance_m,
            self.minimum_anchor_distance_m,
            self.travel_tolerance_m,
            self.terminal_heading_tolerance_rad,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(float(value))
            or float(value) <= 0.0
            for value in positive
        ):
            raise ValueError("G10 assignment limits must be finite and positive")
        if self.minimum_anchor_distance_m >= self.maximum_anchor_distance_m:
            raise ValueError("G10 actor distance interval is empty")


@dataclass(frozen=True)
class _Actor:
    actor_id: str
    longitudinal_m: float
    lateral_m: float
    speed_mps: float
    heading_rad: float
    length_m: float
    width_m: float


@dataclass(frozen=True)
class _Edge:
    actor_index: int
    direction_id: int
    score: float
    contact_step: int
    contact_time_s: float
    required_acceleration_mps2: float
    heading_change_rad: float


@dataclass(frozen=True)
class G10ReachableActorOption:
    """One physically reachable actor/contact-time option for a direction."""

    actor_id: str
    assignment_score: float
    contact_step: int
    contact_time_s: float
    required_acceleration_mps2: float
    heading_change_rad: float
    initial_longitudinal_m: float
    initial_lateral_m: float
    initial_speed_mps: float
    initial_heading_rad: float


@dataclass(frozen=True)
class G10DirectionActorAssignment:
    """One direction's actor identity and replayable assignment evidence."""

    direction_id: int
    direction_name: str
    actor_id: str | None
    reachable: bool
    actor_reused: bool
    assignment_score: float | None
    contact_step: int | None
    contact_time_s: float | None
    required_acceleration_mps2: float | None
    heading_change_rad: float | None
    initial_longitudinal_m: float | None
    initial_lateral_m: float | None
    initial_speed_mps: float | None
    ranked_reachable_actor_ids: tuple[str, ...]
    ranked_reachable_actors: tuple[G10ReachableActorOption, ...]


@dataclass(frozen=True)
class G10ActorAssignmentResult:
    """Joint eight-direction assignment for one fixed scene and planner probe."""

    scene_id: str
    sdc_id: str
    anchor_index: int
    eligible_actor_count: int
    unique_assigned_actor_count: int
    reachable_direction_count: int
    assignments: tuple[G10DirectionActorAssignment, ...]
    probe_frame: G10ProbeFrame
    policy: str = (
        "maximum_cardinality_then_maximum_score_unique_actor_matching_with_explicit_best_edge_reuse"
    )

    @property
    def assigned_actor_ids(self) -> tuple[str, ...]:
        return tuple(
            assignment.actor_id
            for assignment in self.assignments
            if assignment.actor_id is not None
        )


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _array(
    value: Any,
    *,
    name: str,
    dtype: np.dtype[Any],
) -> NDArray[Any]:
    array = np.asarray(value, dtype=dtype)
    if array.ndim == 0:
        raise ValueError(f"{name} must contain a time dimension")
    return array


def _wrap_angle(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def _local_xy(
    point: NDArray[np.float64],
    origin: NDArray[np.float64],
    yaw: float,
) -> tuple[float, float]:
    delta = point - origin
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    return (
        float(delta[0] * cosine + delta[1] * sine),
        float(-delta[0] * sine + delta[1] * cosine),
    )


def _bounded_travel_interval(
    speed_mps: float,
    time_s: float,
    dynamics: G8DynamicsConfig,
) -> tuple[float, float]:
    deceleration = dynamics.max_deceleration_mps2
    stopping_time = speed_mps / deceleration
    if time_s <= stopping_time:
        minimum = speed_mps * time_s - 0.5 * deceleration * time_s * time_s
    else:
        minimum = 0.5 * speed_mps * stopping_time
    acceleration = dynamics.max_acceleration_mps2
    cap = dynamics.absolute_max_speed_mps
    acceleration_time = max(0.0, (cap - speed_mps) / acceleration)
    if time_s <= acceleration_time:
        maximum = speed_mps * time_s + 0.5 * acceleration * time_s * time_s
    else:
        maximum = (
            speed_mps * acceleration_time
            + 0.5 * acceleration * acceleration_time * acceleration_time
            + cap * (time_s - acceleration_time)
        )
    return max(0.0, minimum), max(0.0, maximum)


def _contact_offset(
    direction_id: int,
    *,
    ego_length_m: float,
    ego_width_m: float,
    actor_length_m: float,
    actor_width_m: float,
) -> tuple[float, float]:
    angle = direction_id * (math.pi / 4.0)
    cosine = math.cos(angle)
    sine = math.sin(angle)
    half_length = 0.5 * (ego_length_m + actor_length_m)
    half_width = 0.5 * (ego_width_m + actor_width_m)
    radius = 1.0 / math.sqrt((cosine / half_length) ** 2 + (sine / half_width) ** 2)
    return radius * cosine, radius * sine


def _best_edge(
    actor: _Actor,
    actor_index: int,
    direction_id: int,
    planner_probe: NDArray[np.float64],
    *,
    ego_length_m: float,
    ego_width_m: float,
    config: G10ActorAssignmentConfig,
) -> _Edge | None:
    offset_longitudinal, offset_lateral = _contact_offset(
        direction_id,
        ego_length_m=ego_length_m,
        ego_width_m=ego_width_m,
        actor_length_m=actor.length_m,
        actor_width_m=actor.width_m,
    )
    if config.execution_contract is not None:
        from ..u6.contract import contact_offset
        offset_longitudinal, offset_lateral = contact_offset(
            direction_id, ego_length_m, ego_width_m, actor.length_m, actor.width_m)
    actor_xy = np.asarray((actor.longitudinal_m, actor.lateral_m), dtype=np.float64)
    initial_bearing = math.atan2(actor.lateral_m, actor.longitudinal_m)
    target_bearing = direction_id * (math.pi / 4.0)
    initial_alignment = math.cos(_wrap_angle(initial_bearing - target_bearing))
    # The actor must start in the target contact direction's open half-plane.
    # Otherwise its path to that contact pose crosses the ego/contact boundary
    # first and the native first-contact taxonomy necessarily receives another
    # label (most critically: an actor ahead cannot establish ``rear``).
    if initial_alignment <= 0.0:
        return None
    best: _Edge | None = None
    for zero_step in range(config.minimum_contact_step - 1, config.horizon):
        time_s = (zero_step + 1) * config.dynamics.dt_seconds
        ego = planner_probe[zero_step]
        cosine = math.cos(float(ego[3]))
        sine = math.sin(float(ego[3]))
        target = np.asarray(
            (
                ego[0] + offset_longitudinal * cosine - offset_lateral * sine,
                ego[1] + offset_longitudinal * sine + offset_lateral * cosine,
            ),
            dtype=np.float64,
        )
        displacement = target - actor_xy
        straight_distance = float(np.linalg.norm(displacement))
        required_heading = (
            actor.heading_rad
            if straight_distance <= 1.0e-6
            else math.atan2(float(displacement[1]), float(displacement[0]))
        )
        heading_change = abs(_wrap_angle(required_heading - actor.heading_rad))
        maximum_heading_change = (
            config.dynamics.low_speed_max_yaw_rate_rps * time_s
            + config.terminal_heading_tolerance_rad
        )
        if heading_change > maximum_heading_change:
            continue
        path_distance = straight_distance * (1.0 + 0.20 * heading_change / math.pi)
        minimum_travel, maximum_travel = _bounded_travel_interval(
            actor.speed_mps, time_s, config.dynamics
        )
        if (
            path_distance < minimum_travel - config.travel_tolerance_m
            or path_distance > maximum_travel + config.travel_tolerance_m
        ):
            continue
        required_acceleration = (
            2.0 * (path_distance - actor.speed_mps * time_s) / max(time_s * time_s, 1.0e-6)
        )
        acceleration_scale = (
            config.dynamics.max_acceleration_mps2
            if required_acceleration >= 0.0
            else config.dynamics.max_deceleration_mps2
        )
        acceleration_demand = abs(required_acceleration) / acceleration_scale
        heading_demand = heading_change / max(maximum_heading_change, 1.0e-6)
        distance_demand = straight_distance / config.maximum_anchor_distance_m
        time_demand = time_s / (config.horizon * config.dynamics.dt_seconds)
        score = (
            2.0
            + 0.50 * initial_alignment
            - 0.70 * acceleration_demand
            - 0.45 * heading_demand
            - 0.20 * distance_demand
            - 0.15 * time_demand
        )
        edge = _Edge(
            actor_index=actor_index,
            direction_id=direction_id,
            score=float(score),
            contact_step=zero_step + 1,
            contact_time_s=float(time_s),
            required_acceleration_mps2=float(required_acceleration),
            heading_change_rad=float(heading_change),
        )
        if best is None or (edge.score, -edge.contact_step) > (
            best.score,
            -best.contact_step,
        ):
            best = edge
    return best


def _eligible_actors(
    scenario: Mapping[str, Any],
    *,
    anchor: int,
    sdc_id: str,
    ego_origin: NDArray[np.float64],
    ego_yaw: float,
    config: G10ActorAssignmentConfig,
) -> tuple[_Actor, ...]:
    tracks = _mapping(scenario.get("tracks"), "scenario.tracks")
    actors: list[_Actor] = []
    for raw_actor_id in sorted(tracks, key=lambda value: str(value)):
        actor_id = str(raw_actor_id)
        if actor_id == sdc_id:
            continue
        track = _mapping(tracks[raw_actor_id], f"track[{actor_id}]")
        if str(track.get("type", "")).upper() != "VEHICLE":
            continue
        state = _mapping(track.get("state"), f"track[{actor_id}].state")
        valid = _array(
            state.get("valid"), name=f"track[{actor_id}].valid", dtype=np.dtype(bool)
        ).astype(bool, copy=False)
        last_required = anchor + config.horizon
        if anchor < 1 or last_required >= len(valid):
            continue
        history_start = max(0, anchor - config.history_steps + 1)
        if int(valid[history_start : anchor + 1].sum()) < 2 or not bool(
            valid[anchor - 1 : last_required + 1].all()
        ):
            continue
        position = _array(
            state.get("position"),
            name=f"track[{actor_id}].position",
            dtype=np.dtype(np.float64),
        )
        velocity = _array(
            state.get("velocity"),
            name=f"track[{actor_id}].velocity",
            dtype=np.dtype(np.float64),
        )
        heading = _array(
            state.get("heading"),
            name=f"track[{actor_id}].heading",
            dtype=np.dtype(np.float64),
        )
        length = _array(
            state.get("length"),
            name=f"track[{actor_id}].length",
            dtype=np.dtype(np.float64),
        )
        width = _array(
            state.get("width"),
            name=f"track[{actor_id}].width",
            dtype=np.dtype(np.float64),
        )
        if (
            position.ndim != 2
            or position.shape[1] < 2
            or velocity.ndim != 2
            or velocity.shape[1] < 2
            or any(len(value) <= anchor for value in (position, velocity, heading, length, width))
        ):
            continue
        values = np.asarray(
            (
                position[anchor, 0],
                position[anchor, 1],
                velocity[anchor, 0],
                velocity[anchor, 1],
                heading[anchor],
                length[anchor],
                width[anchor],
            ),
            dtype=np.float64,
        )
        if not np.isfinite(values).all() or values[-2] <= 0.0 or values[-1] <= 0.0:
            continue
        longitudinal, lateral = _local_xy(position[anchor, :2], ego_origin, ego_yaw)
        distance = math.hypot(longitudinal, lateral)
        if not (config.minimum_anchor_distance_m <= distance <= config.maximum_anchor_distance_m):
            continue
        speed = float(np.linalg.norm(velocity[anchor, :2]))
        if speed > config.dynamics.absolute_max_speed_mps + 1.0e-5:
            continue
        actors.append(
            _Actor(
                actor_id=actor_id,
                longitudinal_m=longitudinal,
                lateral_m=lateral,
                speed_mps=speed,
                heading_rad=_wrap_angle(float(heading[anchor]) - ego_yaw),
                length_m=float(length[anchor]),
                width_m=float(width[anchor]),
            )
        )
    return tuple(actors)


def _maximum_cardinality_matching(
    actors: Sequence[_Actor],
    edges: Mapping[tuple[int, int], _Edge],
) -> dict[int, _Edge]:
    # mask -> (score, edges). Each actor is consumed at most once. With only
    # eight directions the exact 2^8 dynamic program is cheaper and more
    # reproducible than bringing a solver dependency into the runtime.
    states: dict[int, tuple[float, tuple[_Edge, ...]]] = {0: (0.0, ())}
    for actor_index, _actor in enumerate(actors):
        updated = dict(states)
        for mask, (score, selected) in states.items():
            for direction_id in range(len(G8_CONTACT_DIRECTIONS)):
                if mask & (1 << direction_id):
                    continue
                edge = edges.get((actor_index, direction_id))
                if edge is None:
                    continue
                new_mask = mask | (1 << direction_id)
                proposal = (score + edge.score, (*selected, edge))
                incumbent = updated.get(new_mask)
                if incumbent is None or proposal[0] > incumbent[0] + 1.0e-12:
                    updated[new_mask] = proposal
        states = updated
    _best_mask, (_score, selected_edges) = max(
        states.items(), key=lambda item: (item[0].bit_count(), item[1][0])
    )
    return {edge.direction_id: edge for edge in selected_edges}


def assign_direction_conditioned_actors(
    scenario: Mapping[str, Any],
    planner_probe: NDArray[np.floating[Any]],
    *,
    probe_frame: G10ProbeFrame,
    config: G10ActorAssignmentConfig | None = None,
) -> G10ActorAssignmentResult:
    """Jointly assign real source actors to all physically reachable directions."""

    cfg = config or G10ActorAssignmentConfig()
    scenario = _mapping(scenario, "scenario")
    metadata = _mapping(scenario.get("metadata"), "scenario.metadata")
    scene_id = str(scenario.get("id", metadata.get("scenario_id", ""))).strip()
    sdc_id = str(metadata.get("sdc_id", "")).strip()
    if not scene_id or not sdc_id:
        raise ValueError("G10 scenario requires non-empty scene and SDC identities")
    anchor = int(metadata.get("current_time_index", -1))
    if probe_frame.scene_id != scene_id or probe_frame.anchor_index != anchor:
        raise ValueError("probe frame scene/anchor differs from source scenario")
    tracks = _mapping(scenario.get("tracks"), "scenario.tracks")
    if anchor < 1 or sdc_id not in {str(value) for value in tracks}:
        raise ValueError("G10 scenario has no usable common attack anchor")
    sdc_key = next(value for value in tracks if str(value) == sdc_id)
    ego_track = _mapping(tracks[sdc_key], "SDC track")
    ego_state = _mapping(ego_track.get("state"), "SDC track.state")
    position = _array(ego_state.get("position"), name="SDC position", dtype=np.dtype(np.float64))
    heading = _array(ego_state.get("heading"), name="SDC heading", dtype=np.dtype(np.float64))
    length = _array(ego_state.get("length"), name="SDC length", dtype=np.dtype(np.float64))
    width = _array(ego_state.get("width"), name="SDC width", dtype=np.dtype(np.float64))
    if any(len(value) <= anchor for value in (position, heading, length, width)):
        raise ValueError("G10 SDC track does not cover the attack anchor")
    ego_values = np.asarray(
        (
            position[anchor, 0],
            position[anchor, 1],
            heading[anchor],
            length[anchor],
            width[anchor],
        ),
        dtype=np.float64,
    )
    if not np.isfinite(ego_values).all() or ego_values[-2] <= 0.0 or ego_values[-1] <= 0.0:
        raise ValueError("G10 SDC anchor state or geometry is invalid")
    probe = np.asarray(planner_probe, dtype=np.float64)
    if probe.shape != (cfg.horizon, 4) or not np.isfinite(probe).all():
        raise ValueError("G10 planner probe must be finite physical [horizon,4]")
    actors = _eligible_actors(
        scenario,
        anchor=anchor,
        sdc_id=sdc_id,
        ego_origin=np.asarray(probe_frame.origin_xy, dtype=np.float64),
        ego_yaw=probe_frame.yaw_rad,
        config=cfg,
    )
    edges: dict[tuple[int, int], _Edge] = {}
    by_direction: dict[int, list[_Edge]] = {
        direction_id: [] for direction_id in range(len(G8_CONTACT_DIRECTIONS))
    }
    for actor_index, actor in enumerate(actors):
        for direction_id in range(len(G8_CONTACT_DIRECTIONS)):
            edge = _best_edge(
                actor,
                actor_index,
                direction_id,
                probe,
                ego_length_m=float(length[anchor]),
                ego_width_m=float(width[anchor]),
                config=cfg,
            )
            if edge is not None:
                edges[(actor_index, direction_id)] = edge
                by_direction[direction_id].append(edge)
    for values in by_direction.values():
        values.sort(key=lambda value: (-value.score, actors[value.actor_index].actor_id))
    selected = _maximum_cardinality_matching(actors, edges)
    used_actor_indices = {edge.actor_index for edge in selected.values()}
    assignments: list[G10DirectionActorAssignment] = []
    for direction_id, direction_name in enumerate(G8_CONTACT_DIRECTIONS):
        edge = selected.get(direction_id)
        actor_reused = False
        if edge is None and by_direction[direction_id]:
            edge = by_direction[direction_id][0]
            actor_reused = edge.actor_index in used_actor_indices
            used_actor_indices.add(edge.actor_index)
        ranked_options = tuple(
            G10ReachableActorOption(
                actor_id=actors[value.actor_index].actor_id,
                assignment_score=value.score,
                contact_step=value.contact_step,
                contact_time_s=value.contact_time_s,
                required_acceleration_mps2=value.required_acceleration_mps2,
                heading_change_rad=value.heading_change_rad,
                initial_longitudinal_m=actors[value.actor_index].longitudinal_m,
                initial_lateral_m=actors[value.actor_index].lateral_m,
                initial_speed_mps=actors[value.actor_index].speed_mps,
                initial_heading_rad=actors[value.actor_index].heading_rad,
            )
            for value in by_direction[direction_id]
        )
        ranked = tuple(value.actor_id for value in ranked_options)
        if edge is None:
            assignments.append(
                G10DirectionActorAssignment(
                    direction_id=direction_id,
                    direction_name=direction_name,
                    actor_id=None,
                    reachable=False,
                    actor_reused=False,
                    assignment_score=None,
                    contact_step=None,
                    contact_time_s=None,
                    required_acceleration_mps2=None,
                    heading_change_rad=None,
                    initial_longitudinal_m=None,
                    initial_lateral_m=None,
                    initial_speed_mps=None,
                    ranked_reachable_actor_ids=ranked,
                    ranked_reachable_actors=ranked_options,
                )
            )
            continue
        actor = actors[edge.actor_index]
        assignments.append(
            G10DirectionActorAssignment(
                direction_id=direction_id,
                direction_name=direction_name,
                actor_id=actor.actor_id,
                reachable=True,
                actor_reused=actor_reused,
                assignment_score=edge.score,
                contact_step=edge.contact_step,
                contact_time_s=edge.contact_time_s,
                required_acceleration_mps2=edge.required_acceleration_mps2,
                heading_change_rad=edge.heading_change_rad,
                initial_longitudinal_m=actor.longitudinal_m,
                initial_lateral_m=actor.lateral_m,
                initial_speed_mps=actor.speed_mps,
                ranked_reachable_actor_ids=ranked,
                ranked_reachable_actors=ranked_options,
            )
        )
    assigned = {value.actor_id for value in assignments if value.actor_id is not None}
    return G10ActorAssignmentResult(
        scene_id=scene_id,
        sdc_id=sdc_id,
        anchor_index=anchor,
        eligible_actor_count=len(actors),
        unique_assigned_actor_count=len(assigned),
        reachable_direction_count=sum(value.reachable for value in assignments),
        assignments=tuple(assignments),
        probe_frame=probe_frame,
    )


__all__ = [
    "G10ActorAssignmentConfig",
    "G10ActorAssignmentResult",
    "G10DirectionActorAssignment",
    "G10ProbeFrame",
    "G10ReachableActorOption",
    "assign_direction_conditioned_actors",
    "probe_frame_from_replayed_actor",
]
