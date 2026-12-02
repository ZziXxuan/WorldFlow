"""Closed-loop bridge for a trajectory-injection-capable MetaDrive environment.

This adapter deliberately accepts an already-created environment. It does not
import MetaDrive, CAT, or FLO. The environment only needs to satisfy the manager
contract described by :mod:`worldflowtest.simulators.metadrive`. The historical
class name is retained for compatibility; new code uses ``MetaDriveClosedLoop``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Any

import numpy as np

from ..features import ConditionSpec, build_online_observation
from ..geometry import world_to_local
from ..types import (
    AMENDMENT6_TRACE_SUPPORT_CONTRACT,
    FORMAL_TRACE_SUPPORT_CONTRACT,
    CandidateTrajectory,
    EpisodeTrace,
    ObservedVehicleTrajectory,
    SceneObservation,
    VehicleTrajectory,
)
from .legacy_cat import LegacyCatError, get_legacy_traffic_manager, inject_candidate

EgoAction = Callable[[Any, Any], Any]
TrafficManagerGetter = Callable[[Any], Any]
TrajectoryInjector = Callable[..., Any]
InjectionCapabilityCheck = Callable[[Any], None]
DEFAULT_INTERACTION_WINDOW_M = 50


@dataclass(frozen=True)
class _EvaluationHorizon:
    """Observable common-prefix boundary for one ScenarioNet evaluation.

    ``effective_transitions`` counts simulator transitions after the shared
    anchor, not trajectory rows.  A fully valid 91-row source scenario with
    anchor index 10 therefore supports 80 transitions (rows 10 through 90),
    never 91.  Restricting execution to this boundary preserves a trace made
    only of jointly observed ego/tester states; it does not pad or resurrect a
    dataset actor after its recorded lifetime.
    """

    configured_max_steps: int
    source_scenario_length: int
    source_last_index: int
    tester_last_valid_index: int
    effective_transitions: int
    limit_sources: tuple[str, ...]
    termination_reason: str


def _track_by_identifier(
    tracks: Mapping[object, Any], identifier: str
) -> Mapping[str, Any]:
    """Resolve a ScenarioNet track without assuming string-typed keys."""

    if identifier in tracks:
        track = tracks[identifier]
    else:
        matching = [value for key, value in tracks.items() if str(key) == identifier]
        if len(matching) != 1:
            raise LegacyCatError(f"tester track {identifier!r} is missing from the scenario")
        track = matching[0]
    if not isinstance(track, Mapping):
        raise LegacyCatError(f"tester track {identifier!r} is not a mapping")
    return track


def _evaluation_horizon(
    scenario: Mapping[str, Any],
    *,
    adversary_id: str,
    anchor_index: int,
    configured_max_steps: int,
) -> _EvaluationHorizon:
    """Derive the contiguous, jointly observable evaluation prefix.

    The source scenario length and the tester's original validity mask are the
    only lifetime authorities.  Valid frames after the first invalid suffix
    frame are deliberately ignored: crossing a validity gap would require
    invented states or actor resurrection.
    """

    try:
        raw_source_length = scenario["length"]
        source_length = int(raw_source_length)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise LegacyCatError("scenario requires a positive integer length") from error
    if (
        isinstance(raw_source_length, (bool, np.bool_))
        or source_length < 1
        or float(raw_source_length) != float(source_length)
    ):
        raise LegacyCatError(f"invalid scenario length={source_length}")
    source_last_index = source_length - 1
    if anchor_index < 0 or anchor_index > source_last_index:
        raise LegacyCatError(
            "attack anchor is outside the source scenario: "
            f"anchor={anchor_index}, source_last_index={source_last_index}"
        )
    if configured_max_steps < 1:
        raise ValueError("max_steps must be a positive number of evaluation transitions")

    tracks = scenario.get("tracks")
    if not isinstance(tracks, Mapping):
        raise LegacyCatError("scenario tracks must be a mapping")
    track = _track_by_identifier(tracks, adversary_id)
    state = track.get("state")
    if not isinstance(state, Mapping):
        raise LegacyCatError(f"tester track {adversary_id!r} has no state mapping")
    valid_value = state.get("valid")
    if valid_value is None:
        raise LegacyCatError(
            f"tester track {adversary_id!r} has no source validity mask"
        )
    raw_valid_value = np.asarray(valid_value).reshape(-1)
    if raw_valid_value.dtype.kind not in "biuf" or (
        raw_valid_value.dtype.kind == "f" and not np.all(np.isfinite(raw_valid_value))
    ):
        raise LegacyCatError(
            f"tester track {adversary_id!r} has a malformed validity mask"
        )
    if not np.all((raw_valid_value == 0) | (raw_valid_value == 1)):
        raise LegacyCatError(
            f"tester track {adversary_id!r} validity mask is not binary"
        )
    raw_valid = raw_valid_value.astype(bool, copy=False)
    tester_valid = np.zeros(source_length, dtype=bool)
    count = min(source_length, raw_valid.size)
    tester_valid[:count] = raw_valid[:count]
    if not tester_valid[anchor_index]:
        raise LegacyCatError(
            "tester is not valid at the preregistered attack anchor: "
            f"tester={adversary_id!r}, anchor={anchor_index}"
        )

    invalid_suffix = np.flatnonzero(~tester_valid[anchor_index:])
    tester_last_valid_index = (
        anchor_index + int(invalid_suffix[0]) - 1
        if invalid_suffix.size
        else source_last_index
    )
    source_transitions = source_last_index - anchor_index
    tester_transitions = tester_last_valid_index - anchor_index
    effective_transitions = min(
        configured_max_steps,
        source_transitions,
        tester_transitions,
    )
    if effective_transitions < 1:
        raise LegacyCatError(
            "scenario has no legal post-anchor evaluation transition: "
            f"anchor={anchor_index}, source_last_index={source_last_index}, "
            f"tester_last_valid_index={tester_last_valid_index}"
        )
    limits = (
        ("configured_evaluation_horizon", configured_max_steps),
        ("source_scenario_horizon", source_transitions),
        ("tester_validity_horizon", tester_transitions),
    )
    limit_sources = tuple(
        name for name, transitions in limits if transitions == effective_transitions
    )
    # Prefer the experiment's configured cap when it was completely observed;
    # otherwise distinguish source exhaustion from an earlier tester-validity
    # cutoff.  ``limit_sources`` retains all ties for exact provenance.
    if configured_max_steps == effective_transitions:
        termination_reason = "configured_evaluation_horizon"
    elif source_transitions == effective_transitions:
        termination_reason = "source_scenario_horizon"
    else:
        termination_reason = "tester_validity_horizon"
    return _EvaluationHorizon(
        configured_max_steps=configured_max_steps,
        source_scenario_length=source_length,
        source_last_index=source_last_index,
        tester_last_valid_index=tester_last_valid_index,
        effective_transitions=effective_transitions,
        limit_sources=limit_sources,
        termination_reason=termination_reason,
    )


def _traffic_vehicles_by_scenario_id(manager: Any) -> dict[str, Any]:
    """Return traffic objects keyed by their dataset scenario identifiers.

    MetaDrive 0.4.3 stores spawned traffic objects by engine object ID and keeps
    a separate scenario-ID mapping.  Archived integrations exposed the already
    joined mapping as ``v_map``.  Normalize both shapes at this boundary so the
    rest of the bridge always works with stable ScenarioNet identifiers.
    """

    legacy = getattr(manager, "v_map", None)
    if isinstance(legacy, dict):
        return {str(identifier): vehicle for identifier, vehicle in legacy.items()}

    scenario_to_object = getattr(manager, "_scenario_id_to_obj_id", None)
    spawned_objects = getattr(manager, "spawned_objects", None)
    if not isinstance(scenario_to_object, dict) or not isinstance(spawned_objects, dict):
        raise LegacyCatError(
            "traffic_manager does not expose MetaDrive 0.4.3 scenario/object mappings"
        )
    return {
        str(scenario_id): spawned_objects[object_id]
        for scenario_id, object_id in scenario_to_object.items()
        if object_id in spawned_objects
    }


def _vehicle_state(vehicle: Any) -> np.ndarray:
    try:
        position = np.asarray(vehicle.position, dtype=np.float64)[:2]
        velocity = np.asarray(vehicle.velocity, dtype=np.float64)[:2]
        yaw = float(vehicle.heading_theta)
    except (AttributeError, TypeError, ValueError) as error:
        raise LegacyCatError(f"cannot read vehicle state from {type(vehicle).__name__}") from error
    return np.array([position[0], position[1], np.linalg.norm(velocity), yaw], dtype=np.float64)


def _event_snapshot_state(snapshot: Any) -> np.ndarray:
    """Project a validated A6 pre-cleanup snapshot onto the trace row schema."""

    try:
        values = np.asarray(
            [snapshot.x_m, snapshot.y_m, snapshot.speed_mps, snapshot.heading_rad],
            dtype=np.float64,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise LegacyCatError("invalid A6 terminal tester snapshot") from error
    if values.shape != (4,) or not np.all(np.isfinite(values)):
        raise LegacyCatError("invalid A6 terminal tester snapshot")
    return values


def _vehicle_geometry(vehicle: Any) -> tuple[float, float]:
    """Read the exact OBB dimensions used by the live MetaDrive actor."""

    try:
        length_value = vehicle.LENGTH
        width_value = vehicle.WIDTH
        length = float(length_value() if callable(length_value) else length_value)
        width = float(width_value() if callable(width_value) else width_value)
    except (AttributeError, TypeError, ValueError) as error:
        raise LegacyCatError(
            f"cannot read vehicle geometry from {type(vehicle).__name__}"
        ) from error
    if not np.isfinite(length) or not np.isfinite(width) or length <= 0 or width <= 0:
        raise LegacyCatError(
            f"invalid vehicle geometry length={length!r}, width={width!r}"
        )
    return length, width


def _require_same_geometry(
    identifier: str,
    expected: tuple[float, float] | None,
    vehicle: Any,
) -> tuple[float, float]:
    """Capture one actor geometry and reject ID reuse with changed dimensions."""

    observed = _vehicle_geometry(vehicle)
    if expected is not None and not np.allclose(
        observed, expected, rtol=0.0, atol=1e-12
    ):
        raise LegacyCatError(
            f"actor {identifier!r} geometry changed within the evaluation trace: "
            f"expected={expected}, observed={observed}"
        )
    return observed


def _map_points(scenario: dict[str, Any]) -> np.ndarray:
    groups: list[np.ndarray] = []
    for feature in scenario.get("map_features", {}).values():
        if isinstance(feature, dict) and "polyline" in feature:
            polyline = np.asarray(feature["polyline"], dtype=np.float64)
            if polyline.ndim == 2 and polyline.shape[1] >= 2:
                groups.append(polyline[:, :2])
    return np.concatenate(groups, axis=0) if groups else np.empty((0, 2))


def _scenario_dt(scenario: dict[str, Any]) -> float:
    timestamps = np.asarray(
        scenario.get("metadata", {}).get("ts", [0.0, 0.1]), dtype=np.float64
    )
    differences = np.diff(timestamps)
    valid = differences[np.isfinite(differences) & (differences > 0)]
    return float(np.median(valid)) if valid.size else 0.1


def _lane_reference_local(
    vehicle: Any, *, frame_origin: np.ndarray, frame_yaw: float
) -> tuple[np.ndarray, float] | None:
    """Return the current lane center and tangent in the ego-local frame.

    Archived MetaDrive versions expose slightly different lane APIs, so this
    adapter treats the reference as optional.  When available, the safe
    fallback can converge to the actual lane centerline; otherwise it retains
    the tester's measured pose and heading without inventing map geometry.
    """

    lane = getattr(vehicle, "lane", None)
    if lane is None:
        return None
    try:
        longitudinal, _ = lane.local_coordinates(vehicle.position)
        center_world = np.asarray(lane.position(float(longitudinal), 0.0), dtype=np.float64)
        if hasattr(lane, "heading_theta_at"):
            heading_world = float(lane.heading_theta_at(float(longitudinal)))
        else:
            heading_world = float(lane.heading_at(float(longitudinal)))
        reference_world = np.asarray(
            [[center_world[0], center_world[1], 0.0, heading_world]],
            dtype=np.float64,
        )
        reference_local = world_to_local(reference_world, frame_origin, frame_yaw)[0]
    except (AttributeError, TypeError, ValueError, IndexError):
        return None
    if not np.all(np.isfinite(reference_local)):
        return None
    return reference_local[:2].copy(), float(reference_local[3])


def _navigation_route_points_local(
    vehicle: Any,
    *,
    frame_origin: np.ndarray,
    frame_yaw: float,
    maximum_distance_m: float = 90.0,
    spacing_m: float = 1.5,
) -> np.ndarray:
    """Sample the public navigation reference ahead of the ego vehicle.

    This is route/map input available to a real planner, not a recorded future
    state.  Returning an empty array is explicit when a MetaDrive version does
    not expose a usable reference trajectory.
    """

    navigation = getattr(vehicle, "navigation", None)
    route = getattr(navigation, "reference_trajectory", None)
    if route is None:
        return np.empty((0, 2), dtype=np.float64)
    try:
        longitudinal, _ = route.local_coordinates(vehicle.position)
        route_length = float(route.length)
        start = float(np.clip(longitudinal, 0.0, route_length))
        remaining = min(maximum_distance_m, max(0.0, route_length - start))
        offsets = np.arange(0.0, remaining + 0.5 * spacing_m, spacing_m)
        if offsets.size < 2:
            return np.empty((0, 2), dtype=np.float64)
        world_points = np.asarray(
            [route.position(start + float(offset), 0.0) for offset in offsets],
            dtype=np.float64,
        ).reshape(-1, 2)
        pseudo_states = np.column_stack(
            (world_points, np.zeros((len(world_points), 2), dtype=np.float64))
        )
        local = world_to_local(pseudo_states, frame_origin, frame_yaw)[:, :2]
    except (AttributeError, TypeError, ValueError, IndexError):
        return np.empty((0, 2), dtype=np.float64)
    finite = np.all(np.isfinite(local), axis=1)
    return local[finite]


class LegacyMetaDriveClosedLoop:
    """Execute receding-horizon candidates against a user-supplied black-box VUT.

    ``ego_action`` is the only VUT-specific hook: this adapter never inspects
    the planner internals.  The designated tester remains on the replay
    policy so ``set_adv_info`` can replace its short future, while ordinary
    neighbors remain reactive.  This is the publication-facing simulator bridge;
    :class:`ToyClosedLoopSimulator` is only a software smoke test.
    """

    def __init__(
        self,
        env: Any,
        ego_action: EgoAction,
        *,
        condition_spec: ConditionSpec | None = None,
        history_steps: int = 11,
        max_steps: int = 91,
        keep_tester_on_replay: bool = True,
        interaction_window_m: float = DEFAULT_INTERACTION_WINDOW_M,
        traffic_manager_getter: TrafficManagerGetter = get_legacy_traffic_manager,
        trajectory_injector: TrajectoryInjector = inject_candidate,
        injection_capability_check: InjectionCapabilityCheck | None = None,
        amendment6_event_contract_sha256: str | None = None,
        amendment6_predicate_contract_sha256: str | None = None,
        amendment6_evaluator_source_ledger_sha256: str | None = None,
        amendment6_environment_contract_sha256: str | None = None,
        amendment6_environment_runtime_view_identity: Mapping[str, object]
        | None = None,
        amendment6_runtime_import_resolution: Mapping[str, object] | None = None,
        amendment6_policy_identity: str | None = None,
    ) -> None:
        self.env = env
        self.ego_action = ego_action
        self.condition_spec = condition_spec or ConditionSpec(history_steps=history_steps)
        if isinstance(max_steps, bool) or int(max_steps) != max_steps or int(max_steps) < 1:
            raise ValueError("max_steps must be a positive integer")
        self.max_steps = int(max_steps)
        self.keep_tester_on_replay = keep_tester_on_replay
        self._traffic_manager_getter = traffic_manager_getter
        self._trajectory_injector = trajectory_injector
        self._injection_capability_check = injection_capability_check
        # Historical runs never import or install the Amendment #6 lifecycle
        # bridge.  Supplying a pinned composite event-contract digest is the
        # sole opt-in; installation itself does not reset or step MetaDrive.
        self._amendment6_event_bridge: Any | None = None
        self._native_event_bridge: Any | None = None
        amendment6_bindings = (
            amendment6_event_contract_sha256,
            amendment6_predicate_contract_sha256,
            amendment6_evaluator_source_ledger_sha256,
            amendment6_environment_contract_sha256,
            amendment6_environment_runtime_view_identity,
            amendment6_runtime_import_resolution,
            amendment6_policy_identity,
        )
        if any(value is not None for value in amendment6_bindings):
            raise RuntimeError(
                "A6_EVALUATION_EXECUTION_PREFLIGHT_BLOCKED: public "
                "LegacyMetaDriveClosedLoop A6 opt-in is not authorized"
            )
        self.interaction_window_m = float(interaction_window_m)
        if not np.isfinite(self.interaction_window_m) or self.interaction_window_m <= 0:
            raise ValueError("interaction_window_m must be finite and positive")
        self._risk_type = "unknown"
        self._step = 0
        self._done = False
        self._last_env_observation: Any = None
        self._last_info: dict[str, Any] = {}
        self._adversary_id = ""
        self._ego_id = ""
        self._episode_id = ""
        self._injection_ready = False
        self._ego_history: deque[np.ndarray] = deque(maxlen=history_steps)
        self._adv_history: deque[np.ndarray] = deque(maxlen=history_steps)
        self._ego_history_mask: deque[bool] = deque(maxlen=history_steps)
        self._adv_history_mask: deque[bool] = deque(maxlen=history_steps)
        self._neighbor_histories: dict[str, deque[np.ndarray]] = {}
        self._neighbor_history_masks: dict[str, deque[bool]] = {}
        self._neighbor_history_geometry: dict[str, tuple[float, float]] = {}
        self._neighbor_history_key_by_actor_id: dict[str, str] = {}
        self._neighbor_history_reuse_generation: dict[str, int] = {}
        self._ego_trace: list[np.ndarray] = []
        self._adv_trace: list[np.ndarray] = []
        self._neighbor_trace: dict[str, list[np.ndarray]] = {}
        self._neighbor_trace_masks: dict[str, list[bool]] = {}
        self._ego_trace_geometry: tuple[float, float] | None = None
        self._adversary_trace_geometry: tuple[float, float] | None = None
        self._neighbor_trace_geometry: dict[str, tuple[float, float]] = {}
        self._neighbor_trace_key_by_actor_id: dict[str, str] = {}
        self._neighbor_trace_reuse_generation: dict[str, int] = {}
        self._map_points = np.empty((0, 2))
        self._seed = 0
        self._tester_invalid = False
        self._minimum_ego_tester_distance = float("inf")
        self._anchor_index = 0
        self._warmup_steps = 0
        self._source_scenario_length = 0
        self._source_last_index = -1
        self._tester_last_valid_index = -1
        self._effective_evaluation_transitions = self.max_steps
        self._horizon_limit_sources: tuple[str, ...] = (
            "configured_evaluation_horizon",
        )
        self._horizon_termination_reason = "configured_evaluation_horizon"
        self._termination_reason = "not_started"
        self._observation_horizon_censored = False
        # Raw seconds are retained per simulator step so publication runners
        # can report mean/p50/p95 without mixing planner and physics costs.
        self._planner_step_times: list[float] = []
        self._simulator_step_times: list[float] = []

    def _event_bridge(self) -> Any | None:
        """Return the active clean Phase-2 bridge or archived A6 bridge."""

        if (
            self._native_event_bridge is not None
            and self._amendment6_event_bridge is not None
        ):
            raise LegacyCatError("multiple native event bridges are installed")
        return self._native_event_bridge or self._amendment6_event_bridge

    @property
    def amendment6_environment_instance_binding(self) -> dict[str, object]:
        """Expose the exact evaluator identity only on the explicit A6 path."""

        if self._amendment6_event_bridge is None:
            raise RuntimeError("the Amendment #6 evaluator bridge is not installed")
        return self._amendment6_event_bridge.environment_instance_binding

    @property
    def evaluation_actor_sizes_m(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return live ``(length, width)`` for ego and designated tester.

        The values are captured from the actual MetaDrive actors at the attack
        anchor.  Phase-2 screening uses this public read-only contract instead
        of silently substituting generic vehicle dimensions.
        """

        if self._ego_trace_geometry is None or self._adversary_trace_geometry is None:
            raise LegacyCatError("evaluation actor geometry is unavailable before reset")
        return self._ego_trace_geometry, self._adversary_trace_geometry

    @property
    def amendment6_metadrive_installation_ledger(self) -> dict[str, object]:
        if self._amendment6_event_bridge is None:
            raise RuntimeError("the Amendment #6 evaluator bridge is not installed")
        return self._amendment6_event_bridge.metadrive_installation_ledger

    def verify_amendment6_installation_integrity(self) -> dict[str, object]:
        if self._amendment6_event_bridge is None:
            raise RuntimeError("the Amendment #6 evaluator bridge is not installed")
        return self._amendment6_event_bridge.verify_installation_integrity()

    def verify_amendment6_runtime_view_integrity(self) -> dict[str, object]:
        if self._amendment6_event_bridge is None:
            raise RuntimeError("the Amendment #6 evaluator bridge is not installed")
        return self._amendment6_event_bridge.verify_runtime_view_integrity()

    def bind_amendment6_evaluation_slot(self, slot: Mapping[str, object]) -> None:
        """Bind exact runner identity/execution evidence to the next A6 trace."""

        if self._amendment6_event_bridge is None:
            raise LegacyCatError(
                "A6 evaluation slot binding requires explicit A6 constructor opt-in"
            )
        self._amendment6_event_bridge.bind_evaluation_slot(slot)

    def reset(
        self,
        *,
        seed: int,
        risk_type: str,
        episode_nonce: str | None = None,
    ) -> SceneObservation:
        """Reset one ScenarioNet scene and identify its single tester agent."""

        if episode_nonce is not None and (
            not isinstance(episode_nonce, str)
            or not episode_nonce.strip()
            or episode_nonce != episode_nonce.strip()
        ):
            raise ValueError("episode_nonce must be a non-empty trimmed string or None")

        self._seed = seed
        # MetaDrive 0.4.3 follows the Gymnasium reset API.  ScenarioEnv treats
        # ``seed`` as the dataset scenario index, so keep the public adapter's
        # explicit scenario-selection semantics without using the removed
        # ``force_seed`` keyword from archived MetaDrive releases.
        reset_result = self.env.reset(seed=seed)
        self._last_env_observation = reset_result[0] if isinstance(reset_result, tuple) else reset_result
        manager = self._traffic_manager_getter(self.env)
        if self._injection_capability_check is not None:
            # ``run_episode`` calls reset before charging the budget, so a stock
            # MetaDrive environment without the FLO plugin fails at zero cost.
            self._injection_capability_check(self.env)
        scenario = self.env.engine.data_manager.current_scenario
        metadata = scenario["metadata"]
        sdc_id = str(metadata["sdc_id"])
        self._ego_id = sdc_id
        adversaries = [str(value) for value in metadata["objects_of_interest"] if str(value) != sdc_id]
        if len(adversaries) != 1:
            raise LegacyCatError(f"expected one tester-agent object of interest, got {adversaries}")
        self._adversary_id = adversaries[0]
        scene_id = str(
            scenario.get("id", metadata.get("scenario_id", "unknown"))
        )
        self._episode_id = (
            f"{scene_id}:scenario_seed={seed}:ego={sdc_id}:"
            f"tester={self._adversary_id}"
        )
        if episode_nonce is not None:
            self._episode_id += f":nonce={episode_nonce}"
        self._injection_ready = True
        self._risk_type = risk_type
        self._step = 0
        self._done = False
        self._last_info = {}
        self._map_points = _map_points(scenario)
        self._ego_history.clear()
        self._adv_history.clear()
        self._ego_history_mask.clear()
        self._adv_history_mask.clear()
        self._neighbor_histories.clear()
        self._neighbor_history_masks.clear()
        self._neighbor_history_geometry.clear()
        self._neighbor_history_key_by_actor_id.clear()
        self._neighbor_history_reuse_generation.clear()
        self._ego_trace.clear()
        self._adv_trace.clear()
        self._neighbor_trace.clear()
        self._neighbor_trace_masks.clear()
        self._ego_trace_geometry = None
        self._adversary_trace_geometry = None
        self._neighbor_trace_geometry.clear()
        self._neighbor_trace_key_by_actor_id.clear()
        self._neighbor_trace_reuse_generation.clear()
        self._tester_invalid = False
        self._minimum_ego_tester_distance = float("inf")
        self._planner_step_times.clear()
        self._simulator_step_times.clear()
        self._anchor_index = int(metadata.get("current_time_index", 0))
        if self._anchor_index < 0:
            raise LegacyCatError(
                f"invalid scenario current_time_index={self._anchor_index}"
            )
        horizon = _evaluation_horizon(
            scenario,
            adversary_id=self._adversary_id,
            anchor_index=self._anchor_index,
            configured_max_steps=self.max_steps,
        )
        self._source_scenario_length = horizon.source_scenario_length
        self._source_last_index = horizon.source_last_index
        self._tester_last_valid_index = horizon.tester_last_valid_index
        self._effective_evaluation_transitions = horizon.effective_transitions
        self._horizon_limit_sources = horizon.limit_sources
        self._horizon_termination_reason = horizon.termination_reason
        self._termination_reason = "evaluation_in_progress"
        self._observation_horizon_censored = False
        self._warmup_steps = 0
        if self.keep_tester_on_replay:
            self._restore_tester_replay(manager, required=False)
        self._record(manager, record_trace=False)
        for _ in range(self._anchor_index):
            action = self._timed_ego_action()
            result = self._timed_simulator_step(action)
            done = self._consume_step_result(result)
            self._warmup_steps += 1
            if done:
                raise LegacyCatError(
                    "scenario terminated before the preregistered attack anchor: "
                    f"warmup={self._warmup_steps}/{self._anchor_index}"
                )
            manager = self._traffic_manager_getter(self.env)
            if self.keep_tester_on_replay:
                self._restore_tester_replay(manager, required=False)
            self._record(manager, record_trace=False)
        if self.keep_tester_on_replay:
            self._restore_tester_replay(manager, required=True)
        # Evaluation traces begin at the shared anchor; the history deques keep
        # the full t0..anchor timeline used by the online condition encoder.
        self._minimum_ego_tester_distance = float("inf")
        self._start_evaluation_trace(manager)
        return self._observation()

    def _consume_step_result(self, result: Any) -> bool:
        """Store a Gym/Gymnasium step result and return its done flag."""

        if len(result) == 4:
            self._last_env_observation, _, done, info = result
        else:
            self._last_env_observation, _, terminated, truncated, info = result
            done = bool(terminated or truncated)
        self._last_info = dict(info)
        return bool(done)

    def _timed_ego_action(self) -> Any:
        """Call the supplied VUT hook and record only its wall time in seconds.

        The hook is an external black-box contract, so this measurement is
        truthfully labelled as the duration of ``ego_action``.  It is model-only
        inference *only if* the caller supplies a model-only callable; the
        simulator adapter does not inspect or make that stronger claim.
        """

        start = perf_counter()
        try:
            if bool(
                getattr(
                    self.ego_action,
                    "worldflow_requires_scene_observation",
                    False,
                )
            ):
                return self.ego_action(self._observation(), self.env)
            return self.ego_action(self._last_env_observation, self.env)
        finally:
            self._planner_step_times.append(perf_counter() - start)

    def _timed_simulator_step(self, action: Any) -> Any:
        """Advance physics and record only ``env.step`` wall time in seconds."""

        start = perf_counter()
        try:
            return self.env.step(action)
        finally:
            self._simulator_step_times.append(perf_counter() - start)

    def _restore_tester_replay(self, manager: Any, *, required: bool = True) -> bool:
        """Keep only the tester on replay while other traffic remains reactive."""

        try:
            from metadrive.policy.replay_policy import (  # type: ignore[import-untyped]
                ReplayTrafficParticipantPolicy,
            )
        except ImportError as error:
            raise LegacyCatError("cannot import ReplayTrafficParticipantPolicy") from error
        object_id = manager._scenario_id_to_obj_id.get(self._adversary_id, self._adversary_id)
        vehicle = _traffic_vehicles_by_scenario_id(manager).get(self._adversary_id)
        track = manager.current_traffic_data.get(self._adversary_id)
        if vehicle is None or track is None:
            if required:
                raise LegacyCatError(
                    "tester is not spawned/valid at the preregistered attack anchor"
                )
            return False
        current_policy = manager.get_policy(object_id)
        if isinstance(current_policy, ReplayTrafficParticipantPolicy):
            return True
        policy = manager.add_policy(
            object_id, ReplayTrafficParticipantPolicy, vehicle, track
        )
        policy.act()
        return True

    def _objects(
        self, manager: Any, *, require_adversary: bool = True
    ) -> tuple[Any, Any | None, dict[str, Any]]:
        ego = getattr(self.env, "agent", None)
        if ego is None:
            ego = self.env.vehicle
        traffic_vehicles = _traffic_vehicles_by_scenario_id(manager)
        adversary = traffic_vehicles.get(self._adversary_id)
        if adversary is None and require_adversary:
            raise LegacyCatError(
                f"tester agent {self._adversary_id!r} is not in the traffic manager"
            )
        neighbors = {
            str(identifier): vehicle
            for identifier, vehicle in traffic_vehicles.items()
            if str(identifier) != self._adversary_id
        }
        return ego, adversary, neighbors

    def _record(
        self,
        manager: Any,
        *,
        record_trace: bool = True,
        terminal_adversary_snapshot: Any | None = None,
    ) -> None:
        """Record simulator truth and flag tester-caused invalid interactions."""

        ego, adversary, neighbors = self._objects(
            manager, require_adversary=False
        )
        if (
            record_trace
            and adversary is None
            and terminal_adversary_snapshot is None
        ):
            # Missing history before the anchor is represented by an explicit
            # mask.  Evaluation is stricter: never append a zero state, carry a
            # last observation forward, or respawn a source actor.
            raise LegacyCatError("tester disappeared during the evaluation trace")
        ego_state = _vehicle_state(ego)
        adversary_valid = adversary is not None or terminal_adversary_snapshot is not None
        adv_state = (
            _vehicle_state(adversary)
            if adversary is not None
            else (
                _event_snapshot_state(terminal_adversary_snapshot)
                if terminal_adversary_snapshot is not None
                else np.zeros(4, dtype=np.float64)
            )
        )
        if adversary_valid:
            self._minimum_ego_tester_distance = min(
                self._minimum_ego_tester_distance,
                float(np.linalg.norm(ego_state[:2] - adv_state[:2])),
            )
        if self._event_bridge() is None and self._step > 0 and adversary is not None:
            tester_collision = bool(
                getattr(adversary, "crash_vehicle", False)
                or getattr(adversary, "crash_object", False)
            )
            ego_tester_collision = bool(getattr(ego, "crash_vehicle", False)) and (
                self._minimum_ego_tester_distance < 6.0
            )
            on_lane = getattr(adversary, "on_lane", True)
            if callable(on_lane):
                on_lane = on_lane()
            self._tester_invalid = self._tester_invalid or bool(
                (tester_collision and not ego_tester_collision) or not on_lane
            )
        self._ego_history.append(ego_state)
        self._adv_history.append(adv_state)
        self._ego_history_mask.append(True)
        self._adv_history_mask.append(adversary_valid)
        resolved_history_neighbors: dict[str, Any] = {}
        for actor_id, vehicle in neighbors.items():
            observed_geometry = _vehicle_geometry(vehicle)
            history_id = self._neighbor_history_key_by_actor_id.get(
                actor_id, actor_id
            )
            expected_geometry = self._neighbor_history_geometry.get(history_id)
            if expected_geometry is not None and not np.allclose(
                observed_geometry,
                expected_geometry,
                rtol=0.0,
                atol=1e-12,
            ):
                generation = (
                    self._neighbor_history_reuse_generation.get(actor_id, 0) + 1
                )
                history_id = f"{actor_id}#reuse{generation}"
                while history_id in self._neighbor_histories:
                    generation += 1
                    history_id = f"{actor_id}#reuse{generation}"
                self._neighbor_history_reuse_generation[actor_id] = generation
                self._neighbor_history_key_by_actor_id[actor_id] = history_id
                expected_geometry = None
            else:
                self._neighbor_history_key_by_actor_id.setdefault(
                    actor_id, history_id
                )
                self._neighbor_history_reuse_generation.setdefault(actor_id, 0)
            self._neighbor_history_geometry[history_id] = _require_same_geometry(
                history_id,
                expected_geometry,
                vehicle,
            )
            resolved_history_neighbors[history_id] = vehicle

        existing_neighbor_ids = set(self._neighbor_histories)
        current_neighbor_ids = set(resolved_history_neighbors)
        for identifier in existing_neighbor_ids.difference(current_neighbor_ids):
            self._neighbor_histories[identifier].append(
                np.zeros(4, dtype=np.float64)
            )
            self._neighbor_history_masks[identifier].append(False)
        for identifier, vehicle in resolved_history_neighbors.items():
            state = _vehicle_state(vehicle)
            if identifier not in self._neighbor_histories:
                history: deque[np.ndarray] = deque(
                    maxlen=self.condition_spec.history_steps
                )
                history_mask: deque[bool] = deque(
                    maxlen=self.condition_spec.history_steps
                )
                prior_frames = max(len(self._ego_history) - 1, 0)
                for _ in range(prior_frames):
                    history.append(np.zeros(4, dtype=np.float64))
                    history_mask.append(False)
                self._neighbor_histories[identifier] = history
                self._neighbor_history_masks[identifier] = history_mask
            self._neighbor_histories[identifier].append(state)
            self._neighbor_history_masks[identifier].append(True)
        if record_trace:
            self._ego_trace_geometry = _require_same_geometry(
                "ego", self._ego_trace_geometry, ego
            )
            if adversary is not None:
                self._adversary_trace_geometry = _require_same_geometry(
                    self._adversary_id,
                    self._adversary_trace_geometry,
                    adversary,
                )
            elif self._adversary_trace_geometry is None:
                raise LegacyCatError(
                    "terminal tester snapshot has no anchor geometry authority"
                )
            self._ego_trace.append(ego_state)
            self._adv_trace.append(adv_state)
            resolved_neighbors: dict[str, Any] = {}
            for actor_id, vehicle in neighbors.items():
                observed_geometry = _vehicle_geometry(vehicle)
                trace_id = self._neighbor_trace_key_by_actor_id.get(
                    actor_id, actor_id
                )
                expected_geometry = self._neighbor_trace_geometry.get(trace_id)
                if expected_geometry is not None and not np.allclose(
                    observed_geometry,
                    expected_geometry,
                    rtol=0.0,
                    atol=1e-12,
                ):
                    generation = (
                        self._neighbor_trace_reuse_generation.get(actor_id, 0) + 1
                    )
                    trace_id = f"{actor_id}#reuse{generation}"
                    while trace_id in self._neighbor_trace:
                        generation += 1
                        trace_id = f"{actor_id}#reuse{generation}"
                    self._neighbor_trace_reuse_generation[actor_id] = generation
                    self._neighbor_trace_key_by_actor_id[actor_id] = trace_id
                    expected_geometry = None
                else:
                    self._neighbor_trace_key_by_actor_id.setdefault(actor_id, trace_id)
                    self._neighbor_trace_reuse_generation.setdefault(actor_id, 0)
                self._neighbor_trace_geometry[trace_id] = _require_same_geometry(
                    trace_id,
                    expected_geometry,
                    vehicle,
                )
                resolved_neighbors[trace_id] = vehicle

            existing_trace_ids = set(self._neighbor_trace)
            current_trace_ids = set(resolved_neighbors)
            for identifier in existing_trace_ids.difference(current_trace_ids):
                self._neighbor_trace[identifier].append(
                    np.zeros(4, dtype=np.float64)
                )
                self._neighbor_trace_masks[identifier].append(False)
            for identifier, vehicle in resolved_neighbors.items():
                if identifier not in self._neighbor_trace:
                    prior_frames = max(len(self._ego_trace) - 1, 0)
                    self._neighbor_trace[identifier] = [
                        np.zeros(4, dtype=np.float64)
                        for _ in range(prior_frames)
                    ]
                    self._neighbor_trace_masks[identifier] = [False] * prior_frames
                self._neighbor_trace[identifier].append(_vehicle_state(vehicle))
                self._neighbor_trace_masks[identifier].append(True)

    def _advance_evaluation_transition(
        self, manager: Any, *, environment_done: bool
    ) -> None:
        """Record one real transition and apply the shared stop contract."""

        next_step = self._step + 1
        if environment_done:
            self._done = True
            self._termination_reason = "environment_terminated"
            self._observation_horizon_censored = False
        elif next_step >= self._effective_evaluation_transitions:
            self._done = True
            self._termination_reason = self._horizon_termination_reason
            self._observation_horizon_censored = True
        else:
            self._done = False

        terminal_snapshot = None
        event_bridge = self._event_bridge()
        if event_bridge is not None:
            committed = event_bridge.commit_transition(
                post_cleanup_manager=manager,
                info=self._last_info,
                episode_end=self._done,
                end_reason=self._termination_reason,
            )
            if committed.trace_index != next_step:
                raise LegacyCatError(
                    "A6 event timeline disagrees with evaluation trace timeline"
                )
            if committed.tester_removed_after_physics:
                terminal_snapshot = committed.tester_snapshot
            if committed.summary is not None:
                self._tester_invalid = committed.summary.invalid_attack

        self._step = next_step
        # Historical execution still fails on every missing tester.  A6 may
        # use only the same-transition snapshot captured before manager cleanup,
        # and the bridge has already rejected a non-terminal disappearance.
        self._record(
            manager,
            terminal_adversary_snapshot=terminal_snapshot,
        )

    def _begin_evaluation_transition(self, manager: Any) -> None:
        """Stage the A6 pre-state immediately before one physical step."""

        event_bridge = self._event_bridge()
        if event_bridge is None:
            return
        ego, adversary, _ = self._objects(manager, require_adversary=True)
        assert adversary is not None
        event_bridge.begin_transition(
            ego=ego,
            tester=adversary,
        )

    def _start_evaluation_trace(self, manager: Any) -> None:
        """Start trace time zero at the offline/online shared attack anchor."""

        self._ego_trace.clear()
        self._adv_trace.clear()
        self._neighbor_trace.clear()
        self._neighbor_trace_masks.clear()
        self._neighbor_trace_geometry.clear()
        self._neighbor_trace_key_by_actor_id.clear()
        self._neighbor_trace_reuse_generation.clear()
        ego, adversary, neighbors = self._objects(manager, require_adversary=True)
        assert adversary is not None
        self._ego_trace_geometry = _vehicle_geometry(ego)
        self._adversary_trace_geometry = _vehicle_geometry(adversary)
        ego_state, adv_state = _vehicle_state(ego), _vehicle_state(adversary)
        self._ego_trace.append(ego_state)
        self._adv_trace.append(adv_state)
        self._minimum_ego_tester_distance = float(
            np.linalg.norm(ego_state[:2] - adv_state[:2])
        )
        for identifier, vehicle in neighbors.items():
            trace_id = self._neighbor_history_key_by_actor_id.get(
                identifier, identifier
            )
            self._neighbor_trace_geometry[trace_id] = _vehicle_geometry(vehicle)
            self._neighbor_trace_key_by_actor_id[identifier] = trace_id
            self._neighbor_trace_reuse_generation[identifier] = (
                self._neighbor_history_reuse_generation.get(identifier, 0)
            )
            self._neighbor_trace[trace_id] = [_vehicle_state(vehicle)]
            self._neighbor_trace_masks[trace_id] = [True]
        event_bridge = self._event_bridge()
        if event_bridge is not None:
            event_bridge.start_episode(
                episode_id=self._episode_id,
                ego_id=self._ego_id,
                tester_id=self._adversary_id,
            )

    def _observation(self) -> SceneObservation:
        """Convert live simulator state into the common ego-local observation."""

        scenario = self.env.engine.data_manager.current_scenario
        scene_id = str(scenario.get("id", scenario.get("metadata", {}).get("scenario_id", "unknown")))
        manager = self._traffic_manager_getter(self.env)
        allow_a6_terminal_snapshot = (
            self._event_bridge() is not None and self._done
        )
        ego, adversary, _ = self._objects(
            manager,
            require_adversary=not allow_a6_terminal_snapshot,
        )
        frame_origin = np.asarray(self._ego_history[-1][:2], dtype=np.float64)
        frame_yaw = float(self._ego_history[-1][3])
        lane_reference = (
            None
            if adversary is None
            else _lane_reference_local(
                adversary,
                frame_origin=frame_origin,
                frame_yaw=frame_yaw,
            )
        )
        observation_metadata: dict[str, object] = {"road_half_width_m": 8.0}
        route_points_local = _navigation_route_points_local(
            ego,
            frame_origin=frame_origin,
            frame_yaw=frame_yaw,
        )
        if len(route_points_local):
            observation_metadata["route_points_local"] = route_points_local
        if lane_reference is not None:
            lane_center, lane_heading = lane_reference
            observation_metadata.update(
                {
                    "current_lane_center_local": lane_center,
                    "current_lane_heading_local": lane_heading,
                }
            )
        return build_online_observation(
            ego_history_world=np.asarray(self._ego_history),
            adversary_history_world=np.asarray(self._adv_history),
            ego_history_mask=np.asarray(self._ego_history_mask, dtype=bool),
            adversary_history_mask=np.asarray(self._adv_history_mask, dtype=bool),
            neighbor_histories_world=[np.asarray(value) for value in self._neighbor_histories.values()],
            neighbor_history_masks=[
                np.asarray(self._neighbor_history_masks[identifier], dtype=bool)
                for identifier in self._neighbor_histories
            ],
            neighbor_identifiers=tuple(self._neighbor_histories),
            neighbor_sizes_m=tuple(
                self._neighbor_history_geometry[identifier]
                for identifier in self._neighbor_histories
            ),
            map_points_world=self._map_points,
            scene_id=scene_id,
            map_cluster=str(scenario.get("metadata", {}).get("map_cluster", scene_id)),
            step=self._anchor_index + self._step,
            dt=_scenario_dt(scenario),
            spec=(
                self.condition_spec
                if not __import__("os").environ.get("WF_NEIGHBOR_COUNT")
                else __import__("dataclasses").replace(
                    self.condition_spec,
                    neighbor_count=int(__import__("os").environ["WF_NEIGHBOR_COUNT"]),
                )
            ),
            metadata={
                **observation_metadata,
                "anchor_index": self._anchor_index,
                "warmup_steps": self._warmup_steps,
                "attack_step": self._step,
            },
        )

    def execute(
        self, candidate: CandidateTrajectory, *, steps: int
    ) -> tuple[SceneObservation, bool]:
        """Inject and execute one short tester prefix while the VUT reacts."""

        if not self._injection_ready:
            raise LegacyCatError("call reset() before execute()")
        observation = self._observation()
        if self._done:
            return observation, True
        # The model predicts ego-local [x, y, speed, yaw]; the legacy adapter
        # converts it to the archived manager's world-frame queue format.
        self._trajectory_injector(
            self.env,
            self._adversary_id,
            candidate.trajectory.states,
            frame_origin=observation.frame_origin,
            frame_yaw=observation.frame_yaw,
        )
        event_bridge = self._event_bridge()
        record_application = (
            None
            if event_bridge is None
            else getattr(event_bridge, "record_attack_application", None)
        )
        if callable(record_application):
            record_application()
        manager = self._traffic_manager_getter(self.env)
        for _ in range(max(1, steps)):
            action = self._timed_ego_action()
            self._begin_evaluation_transition(manager)
            result = self._timed_simulator_step(action)
            done = self._consume_step_result(result)
            self._advance_evaluation_transition(manager, environment_done=done)
            if self._done:
                break
        return self._observation(), self._done

    def execute_control(self, *, steps: int) -> tuple[SceneObservation, bool]:
        """Execute a native matched no-attack rollout without tester injection."""

        if not self._injection_ready:
            raise LegacyCatError("call reset() before execute_control()")
        if self._risk_type != "no_attack":
            raise LegacyCatError(
                "execute_control() requires reset(..., risk_type='no_attack')"
            )
        observation = self._observation()
        if self._done:
            return observation, True
        manager = self._traffic_manager_getter(self.env)
        for _ in range(max(1, steps)):
            action = self._timed_ego_action()
            self._begin_evaluation_transition(manager)
            result = self._timed_simulator_step(action)
            done = self._consume_step_result(result)
            self._advance_evaluation_transition(manager, environment_done=done)
            if self._done:
                break
        return self._observation(), self._done

    def trace(self) -> EpisodeTrace:
        """Return only simulator-observed trajectories and attribution metadata."""

        if not self._ego_trace:
            raise LegacyCatError("no trace is available; call reset() first")
        scenario = self.env.engine.data_manager.current_scenario
        scene_id = str(scenario.get("id", scenario.get("metadata", {}).get("scenario_id", "unknown")))
        dt = _scenario_dt(scenario)
        event_bridge = self._event_bridge()
        event_summary = None
        event_adapter_contract = None
        event_trace_bindings: dict[str, object] = {}
        if event_bridge is not None:
            event_summary = event_bridge.require_summary()
            event_adapter_contract = event_bridge.adapter_contract
            if (
                event_summary.episode_id != self._episode_id
                or event_summary.ego_id != self._ego_id
                or event_summary.tester_id != self._adversary_id
                or event_summary.transition_count != self._step
            ):
                raise LegacyCatError(
                    "A6 event summary identity/timeline disagrees with trace"
                )
            event_trace_bindings = event_bridge.trace_bindings(
                scene_id=scene_id,
                risk_type=self._risk_type,
            )
        if self._ego_trace_geometry is None or self._adversary_trace_geometry is None:
            raise LegacyCatError("trace actor geometry was not captured at the anchor")
        ego_length, ego_width = self._ego_trace_geometry
        adversary_length, adversary_width = self._adversary_trace_geometry
        neighbor_ids = tuple(sorted(self._neighbor_trace))
        neighbors = tuple(
            ObservedVehicleTrajectory(
                states=np.asarray(self._neighbor_trace[identifier]),
                dt=dt,
                length=self._neighbor_trace_geometry[identifier][0],
                width=self._neighbor_trace_geometry[identifier][1],
                identifier=identifier,
                valid=np.asarray(
                    self._neighbor_trace_masks[identifier], dtype=np.bool_
                ),
                timeline_reliable=True,
            )
            for identifier in neighbor_ids
            if self._neighbor_trace[identifier]
        )
        return EpisodeTrace(
            ego=VehicleTrajectory(
                np.asarray(self._ego_trace),
                dt=dt,
                length=ego_length,
                width=ego_width,
            ),
            adversary=ObservedVehicleTrajectory(
                np.asarray(self._adv_trace),
                dt=dt,
                length=adversary_length,
                width=adversary_width,
                identifier=self._adversary_id,
                valid=np.ones(len(self._adv_trace), dtype=np.bool_),
                timeline_reliable=True,
            ),
            neighbors=neighbors,
            scene_id=scene_id,
            map_cluster=str(scenario.get("metadata", {}).get("map_cluster", scene_id)),
            risk_type=self._risk_type,
            planner_step_times=tuple(self._planner_step_times),
            simulator_step_times=tuple(self._simulator_step_times),
            invalid_attack=(
                event_summary.invalid_attack
                if event_summary is not None
                else self._tester_invalid
            ),
            attributable=(
                self._minimum_ego_tester_distance < self.interaction_window_m
            ),
            route_deviation=bool(self._last_info.get("route_deviation", False)),
            stuck=(
                False
                if event_summary is not None
                else bool(self._last_info.get("stuck", False))
            ),
            offroad=(
                any(
                    event.category in {"out_of_road", "ego_offroad"}
                    for event in event_summary.events
                )
                if event_summary is not None
                else bool(
                    self._last_info.get(
                        "out_of_road", self._last_info.get("offroad", False)
                    )
                )
            ),
            event_evidence=(
                event_summary.to_dict() if event_summary is not None else None
            ),
            metadata={
                "legacy_info": self._last_info,
                "scenario_seed": self._seed,
                "is_no_attack": self._risk_type == "no_attack",
                "minimum_ego_tester_distance_m": self._minimum_ego_tester_distance,
                "interaction_window_m": self.interaction_window_m,
                "attribution_status": "provisional_until_matched_control",
                "timing_unit": "seconds",
                "planner_timing_source": "supplied_ego_action_callable",
                "planner_timing_scope": (
                    "wall time around ego_action(observation, env); model-only "
                    "inference only when the supplied hook itself is model-only"
                ),
                "simulator_timing_source": "env.step",
                "anchor_index": self._anchor_index,
                "warmup_steps": self._warmup_steps,
                "online_history_frames": len(self._ego_history),
                "neighbor_actor_id_reuse_count": sum(
                    self._neighbor_trace_reuse_generation.values()
                ),
                "neighbor_actor_id_reuse_generations": dict(
                    self._neighbor_trace_reuse_generation
                ),
                "attack_start_trace_index": 0,
                "warmup_vut_control": "same_supplied_ego_action_as_evaluation",
                "configured_max_evaluation_transitions": self.max_steps,
                "effective_evaluation_transitions": (
                    self._effective_evaluation_transitions
                ),
                "evaluation_horizon_unit": "transitions",
                "source_scenario_length": self._source_scenario_length,
                "source_last_index": self._source_last_index,
                "tester_last_valid_index": self._tester_last_valid_index,
                "adversary_id": self._adversary_id,
                "ego_id": self._ego_id,
                "episode_id": self._episode_id,
                "scene_id": scene_id,
                "horizon_limit_sources": self._horizon_limit_sources,
                "termination_reason": self._termination_reason,
                "observation_horizon_censored": (
                    self._observation_horizon_censored
                ),
                "trace_support_contract": FORMAL_TRACE_SUPPORT_CONTRACT,
                **(
                    {
                        **(
                            {
                                "amendment6_trace_support_contract": (
                                    AMENDMENT6_TRACE_SUPPORT_CONTRACT
                                )
                            }
                            if event_adapter_contract.startswith(
                                "worldflowtest.amendment6_"
                            )
                            else {}
                        ),
                        **event_trace_bindings,
                        **(
                            {
                                "amendment6_evaluation_adapter_contract": (
                                    event_adapter_contract
                                )
                            }
                            if event_adapter_contract.startswith(
                                "worldflowtest.amendment6_"
                            )
                            else {}
                        ),
                        "reset_identity": {
                            "episode_id": self._episode_id,
                            "scene_id": scene_id,
                            "ego_id": self._ego_id,
                            "tester_id": self._adversary_id,
                        },
                        "stuck_measurement_status": (
                            event_summary.stuck_measurement_status
                        ),
                    }
                    if event_summary is not None
                    else {}
                ),
            },
        )

    def run_control_episode(self, *, seed: int, matched_risk_type: str) -> EpisodeTrace:
        """Execute a matched no-attack control with the same black-box VUT.

        The seed, scene, and VUT match the attacked episode.  The formal
        evaluation protocol uses this trace to exclude failures that would have
        occurred without tester intervention.
        """

        self.reset(seed=seed, risk_type=matched_risk_type)
        self._risk_type = "no_attack"
        start = perf_counter()
        _, done = self.execute_control(steps=self._effective_evaluation_transitions)
        if not done:
            raise LegacyCatError("matched control did not reach its terminal horizon")
        trace = self.trace()
        return replace(
            trace,
            wall_time_s=perf_counter() - start,
            metadata={
                **trace.metadata,
                "is_no_attack": True,
                "scenario_seed": seed,
            },
        )

    def close(self) -> None:
        event_bridge = self._event_bridge()
        if event_bridge is None:
            self.env.close()
            return
        try:
            event_bridge.close()
        finally:
            self.env.close()

    def discard_unexecuted_evaluation_trace(self) -> None:
        """Release a native trace rejected by the post-reset anchor check."""

        event_bridge = self._event_bridge()
        if event_bridge is None:
            raise LegacyCatError("native event bridge is not installed")
        event_bridge.discard_unexecuted_episode()
