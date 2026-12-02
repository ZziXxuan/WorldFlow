"""Shared, simulator-agnostic contracts for the nine-stage testing pipeline.

Unless a field explicitly says otherwise, a vehicle row is
``[x, y, speed, yaw]`` and a trajectory has shape ``[T, 4]``. Candidate
generation and imagination use the ego-centric Cartesian frame captured by
:class:`SceneObservation`; simulator adapters alone convert selected segments
back to world coordinates. Predicted objects and verified simulator traces use
different types so a world-model prediction cannot silently become a failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Mapping, cast

import numpy as np
from numpy.typing import NDArray
from .provenance import canonical_sha256


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


# Publication runners and simulator adapters share this exact value.  A trace
# may claim the contract in metadata only when ``validate_formal_trace_support``
# also accepts its concrete actor/time representation.
FORMAL_TRACE_SUPPORT_CONTRACT = (
    "absolute_timeline_v3_with_actor_ids_validity_masks_and_geometry"
)

# Amendment #6 adds an episode-event/contact envelope, exact raw/reported route
# semantics and environment identity on top of the v3 actor-time
# representation.  Keep this declaration separate: a perfectly valid
# historical v3/v4 trajectory must never be silently promoted to this evidence.
AMENDMENT6_TRACE_SUPPORT_CONTRACT = (
    "absolute_timeline_v6_with_actor_time_event_contact_dual_route_environment_and_vut_binding"
)
AMENDMENT6_VUT_IDENTITY_BINDING_SCHEMA = (
    "worldflowtest.amendment6_vut_identity_binding_v2"
)
AMENDMENT6_EGO_ACTION_IDENTITY_BINDING_SCHEMA = (
    "worldflowtest.amendment6_ego_action_identity_binding_v1"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def build_amendment6_ego_action_identity_binding(
    *,
    callable_identity: str,
    callable_source_path: str,
    callable_source_sha256: str,
    runtime_fingerprint_sha256: str,
) -> dict[str, object]:
    """Build the action-callable half of an A6 VUT identity."""

    payload: dict[str, object] = {
        "schema": AMENDMENT6_EGO_ACTION_IDENTITY_BINDING_SCHEMA,
        "callable_identity": callable_identity,
        "callable_source_path": callable_source_path,
        "callable_source_sha256": callable_source_sha256,
        "runtime_fingerprint_sha256": runtime_fingerprint_sha256,
    }
    payload["logical_sha256"] = canonical_sha256(payload)
    return validate_amendment6_ego_action_identity_binding(payload)


def validate_amendment6_ego_action_identity_binding(
    value: Mapping[str, object],
) -> dict[str, object]:
    """Validate a stable module-exported action callable identity."""

    expected_keys = {
        "schema",
        "callable_identity",
        "callable_source_path",
        "callable_source_sha256",
        "runtime_fingerprint_sha256",
        "logical_sha256",
    }
    if not isinstance(value, Mapping) or set(value) != expected_keys:
        raise ValueError("Amendment #6 ego-action identity binding keys mismatch")
    if value["schema"] != AMENDMENT6_EGO_ACTION_IDENTITY_BINDING_SCHEMA:
        raise ValueError("Amendment #6 ego-action identity schema mismatch")
    identity = value["callable_identity"]
    source_path = value["callable_source_path"]
    if (
        type(identity) is not str
        or not identity
        or identity != identity.strip()
        or ":" not in identity
        or "<locals>" in identity
        or type(source_path) is not str
        or not source_path.startswith("/")
    ):
        raise ValueError("Amendment #6 ego-action callable identity is invalid")
    for key in (
        "callable_source_sha256",
        "runtime_fingerprint_sha256",
        "logical_sha256",
    ):
        digest = value[key]
        if (
            type(digest) is not str
            or _SHA256_RE.fullmatch(digest) is None
            or digest == "0" * 64
        ):
            raise ValueError(f"Amendment #6 ego-action {key} is invalid")
    unhashed = dict(value)
    declared = unhashed.pop("logical_sha256")
    if canonical_sha256(unhashed) != declared:
        raise ValueError("Amendment #6 ego-action identity binding is tampered")
    return dict(value)


def build_amendment6_vut_identity_binding(
    *,
    environment_policy_identity: str,
    environment_policy_source_sha256: str,
    ego_action_identity_binding: Mapping[str, object],
    checkpoint_sha256: str,
    training_receipt_sha256: str,
) -> dict[str, object]:
    """Build the exact VUT identity required by matched-control attribution."""

    payload: dict[str, object] = {
        "schema": AMENDMENT6_VUT_IDENTITY_BINDING_SCHEMA,
        "environment_policy_identity": environment_policy_identity,
        "environment_policy_source_sha256": environment_policy_source_sha256,
        "ego_action_identity_binding": (
            validate_amendment6_ego_action_identity_binding(
                ego_action_identity_binding
            )
        ),
        "checkpoint_sha256": checkpoint_sha256,
        "training_receipt_sha256": training_receipt_sha256,
    }
    payload["logical_sha256"] = canonical_sha256(payload)
    return validate_amendment6_vut_identity_binding(payload)


def validate_amendment6_vut_identity_binding(
    value: Mapping[str, object],
) -> dict[str, object]:
    """Validate one serialized VUT checkpoint/receipt/policy identity."""

    expected_keys = {
        "schema",
        "environment_policy_identity",
        "environment_policy_source_sha256",
        "ego_action_identity_binding",
        "checkpoint_sha256",
        "training_receipt_sha256",
        "logical_sha256",
    }
    if not isinstance(value, Mapping) or set(value) != expected_keys:
        raise ValueError("Amendment #6 VUT identity binding keys mismatch")
    if value["schema"] != AMENDMENT6_VUT_IDENTITY_BINDING_SCHEMA:
        raise ValueError("Amendment #6 VUT identity binding schema mismatch")
    policy_identity = value["environment_policy_identity"]
    if (
        type(policy_identity) is not str
        or not policy_identity
        or policy_identity != policy_identity.strip()
        or ":" not in policy_identity
    ):
        raise ValueError("Amendment #6 VUT policy identity is invalid")
    ego_action = value["ego_action_identity_binding"]
    if not isinstance(ego_action, Mapping):
        raise ValueError("Amendment #6 VUT ego-action identity is absent")
    validate_amendment6_ego_action_identity_binding(ego_action)
    for key in (
        "environment_policy_source_sha256",
        "checkpoint_sha256",
        "training_receipt_sha256",
        "logical_sha256",
    ):
        digest = value[key]
        if (
            type(digest) is not str
            or _SHA256_RE.fullmatch(digest) is None
            or digest == "0" * 64
        ):
            raise ValueError(f"Amendment #6 VUT {key} is invalid")
    unhashed = dict(value)
    declared = unhashed.pop("logical_sha256")
    if canonical_sha256(unhashed) != declared:
        raise ValueError("Amendment #6 VUT identity binding is tampered")
    return dict(value)


def _float_array(value: Any, *, ndim: int, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinity")
    return array


@dataclass(frozen=True)
class VehicleTrajectory:
    """A sampled vehicle trajectory with states ``[T, 4]``.

    ``x``/``y`` are metres, speed is m/s, yaw is radians, and ``dt`` is seconds
    between rows. ``length`` and ``width`` define the oriented footprint used by
    geometric risk and collision checks.
    """

    states: FloatArray
    dt: float = 0.1
    length: float = 4.8
    width: float = 2.0

    def __post_init__(self) -> None:
        states = _float_array(self.states, ndim=2, name="states")
        if states.shape[0] < 1 or states.shape[1] != 4:
            raise ValueError(f"states must have shape [T, 4], got {states.shape}")
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive")
        if (
            not np.isfinite(self.length)
            or not np.isfinite(self.width)
            or self.length <= 0
            or self.width <= 0
        ):
            raise ValueError("vehicle dimensions must be finite and positive")
        object.__setattr__(self, "states", states)

    @property
    def positions(self) -> FloatArray:
        return self.states[:, :2]

    @property
    def speed(self) -> FloatArray:
        return self.states[:, 2]

    @property
    def yaw(self) -> FloatArray:
        return self.states[:, 3]

    @property
    def velocity(self) -> FloatArray:
        return np.column_stack(
            (self.speed * np.cos(self.yaw), self.speed * np.sin(self.yaw))
        )

    @property
    def horizon(self) -> int:
        return int(self.states.shape[0])


@dataclass(frozen=True)
class ObservedVehicleTrajectory(VehicleTrajectory):
    """A simulator-observed vehicle on an explicit episode timeline.

    ``valid`` has one entry for every row in ``states``.  Row ``t`` therefore
    refers to absolute episode trace index ``t`` even when the actor spawned
    after the attack anchor, temporarily disappeared, or later reappeared.
    Invalid state rows are storage placeholders and must never enter geometry
    or risk calculations.

    ``timeline_reliable`` is false for legacy artifacts that stored only a
    dense state array and omitted its start offset/validity mask.  Such an
    artifact remains inspectable, but formal evaluation must not silently
    assume that its first neighbor row corresponds to ego row zero.
    """

    identifier: str = "unknown"
    valid: BoolArray = field(
        default_factory=lambda: np.empty(0, dtype=np.bool_)
    )
    timeline_reliable: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        identifier = str(self.identifier).strip()
        if not identifier:
            raise ValueError("observed vehicle identifier must be non-empty")
        raw_validity = np.asarray(self.valid)
        validity_was_explicit = raw_validity.size > 0
        if validity_was_explicit and raw_validity.dtype.kind != "b":
            raise ValueError("observed vehicle validity must have boolean dtype")
        validity = np.asarray(raw_validity, dtype=np.bool_)
        if not validity_was_explicit:
            validity = np.ones(self.horizon, dtype=np.bool_)
        if validity.ndim != 1 or validity.shape != (self.horizon,):
            raise ValueError(
                "observed vehicle validity must have shape [T], got "
                f"{validity.shape} for horizon {self.horizon}"
            )
        if not np.any(validity):
            raise ValueError("observed vehicle validity must contain an observed row")
        object.__setattr__(self, "identifier", identifier)
        object.__setattr__(self, "valid", validity)
        # An omitted mask is convenient for old debug callers, but it is not
        # publication-grade evidence.  In particular, do not let constructing
        # the observed subtype silently upgrade a dense legacy array.
        if not isinstance(self.timeline_reliable, (bool, np.bool_)):
            raise ValueError("timeline_reliable must be boolean")
        object.__setattr__(
            self,
            "timeline_reliable",
            bool(self.timeline_reliable and validity_was_explicit),
        )

    @property
    def start_index(self) -> int:
        """First valid absolute episode trace index."""

        return int(np.flatnonzero(self.valid)[0])


@dataclass(frozen=True)
class SceneObservation:
    """Online black-box observation passed to the testing network.

    ``condition`` is the flattened model input ``[C]``; ego/tester histories
    are ``[H, 4]`` and neighbors are ``[N, H, 4]``. ``frame_origin`` and
    ``frame_yaw`` record the world pose defining this observation's local frame.
    The object is reconstructed from simulator history at runtime—offline real
    data is used to train models, not injected here during evaluation.
    """

    condition: FloatArray
    ego_history: FloatArray
    adversary_history: FloatArray
    neighbor_histories: FloatArray = field(
        default_factory=lambda: np.empty((0, 0, 4), dtype=np.float64)
    )
    scene_id: str = "unknown"
    map_cluster: str = "unknown"
    step: int = 0
    dt: float = 0.1
    frame_origin: FloatArray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    frame_yaw: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        condition = _float_array(self.condition, ndim=1, name="condition")
        ego = _float_array(self.ego_history, ndim=2, name="ego_history")
        adversary = _float_array(
            self.adversary_history, ndim=2, name="adversary_history"
        )
        neighbors = _float_array(
            self.neighbor_histories, ndim=3, name="neighbor_histories"
        )
        origin = _float_array(self.frame_origin, ndim=1, name="frame_origin")
        if ego.shape[1] != 4 or adversary.shape[1] != 4:
            raise ValueError("ego/adversary histories must have shape [H, 4]")
        if neighbors.size and neighbors.shape[2] != 4:
            raise ValueError("neighbor_histories must have shape [N, H, 4]")
        if origin.shape != (2,):
            raise ValueError("frame_origin must have shape [2]")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        object.__setattr__(self, "condition", condition)
        object.__setattr__(self, "ego_history", ego)
        object.__setattr__(self, "adversary_history", adversary)
        object.__setattr__(self, "neighbor_histories", neighbors)
        object.__setattr__(self, "frame_origin", origin)


@dataclass(frozen=True)
class CandidateTrajectory:
    """One generated tester-agent proposal before simulator verification."""

    trajectory: VehicleTrajectory
    risk_type: str
    index: int


@dataclass(frozen=True)
class RiskMetrics:
    """Analytical diagnostics computed from imagined or verified trajectories."""

    score: float
    min_distance: float
    min_clearance: float
    min_ttc: float
    pet: float
    max_drac: float
    max_ego_deceleration: float
    collision: bool


@dataclass(frozen=True)
class FeasibilityResult:
    """Hard-guard decision plus a soft behavioral-plausibility cost."""

    feasible: bool
    reasons: tuple[str, ...] = ()
    plausibility_cost: float = 0.0


@dataclass(frozen=True)
class CandidateEvaluation:
    """Ranker-side evaluation of a candidate; never a verified failure label."""

    candidate: CandidateTrajectory
    predicted_ego: VehicleTrajectory
    predicted_neighbors: tuple[VehicleTrajectory, ...]
    risk: RiskMetrics
    uncertainty: float
    feasibility: FeasibilityResult
    score: float
    # True only for the non-adversarial continuity action used when every
    # generated candidate is rejected by the hard feasibility guard.
    fallback: bool = False


@dataclass(frozen=True)
class EpisodeTrace:
    """Verified closed-loop simulator trace in world coordinates.

    Predicted trajectories never enter this type. Consequently, downstream
    failure accounting can require an :class:`EpisodeTrace` and preserve the
    boundary between inexpensive imagination and real VUT execution.

    The three ``*_step_times`` sequences contain wall-clock durations in
    **seconds**.  ``planner_step_times`` measures only the supplied black-box
    VUT action callable, ``simulator_step_times`` measures only the physical
    simulator ``step`` call, and ``tester_step_times`` measures one complete
    candidate-generation/ranking pass.  Keeping the raw samples, rather than
    only aggregates, lets the evaluation runner report reproducible mean/p50/
    p95 statistics without conflating planner, simulator, and tester costs.
    """

    ego: VehicleTrajectory
    adversary: VehicleTrajectory
    neighbors: tuple[VehicleTrajectory, ...] = ()
    scene_id: str = "unknown"
    map_cluster: str = "unknown"
    risk_type: str = "unknown"
    wall_time_s: float = 0.0
    planner_step_times: tuple[float, ...] = ()
    simulator_step_times: tuple[float, ...] = ()
    tester_step_times: tuple[float, ...] = ()
    invalid_attack: bool = False
    attributable: bool = True
    route_deviation: bool = False
    stuck: bool = False
    offroad: bool = False
    # Canonical JSON projection of the reset-scoped Amendment #6 event/contact
    # summary.  ``None`` is explicit legacy/debug evidence, not an empty
    # event-free A6 episode.  The stricter validator lives beside the adapter
    # to avoid making this simulator-agnostic type import MetaDrive.
    event_evidence: Mapping[str, Any] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.adversary, ObservedVehicleTrajectory):
            observed_adversary = self.adversary
        elif isinstance(self.adversary, VehicleTrajectory):
            # Backward-compatible debug representation.  Formal runners reject
            # this explicit unreliable marker instead of inventing an actor ID.
            observed_adversary = ObservedVehicleTrajectory(
                states=self.adversary.states,
                dt=self.adversary.dt,
                length=self.adversary.length,
                width=self.adversary.width,
                identifier="legacy-adversary",
                valid=np.ones(self.adversary.horizon, dtype=np.bool_),
                timeline_reliable=False,
            )
        else:
            raise TypeError("adversary must be a VehicleTrajectory instance")
        object.__setattr__(self, "adversary", observed_adversary)

        neighbors: list[ObservedVehicleTrajectory] = []
        for index, neighbor in enumerate(self.neighbors):
            if isinstance(neighbor, ObservedVehicleTrajectory):
                observed = neighbor
            elif isinstance(neighbor, VehicleTrajectory):
                # A plain dense array has neither stable identity nor explicit
                # time support.  Keep it usable for debug callers, but never
                # silently promote it to formal interaction evidence.
                observed = ObservedVehicleTrajectory(
                    states=neighbor.states,
                    dt=neighbor.dt,
                    length=neighbor.length,
                    width=neighbor.width,
                    identifier=f"legacy-neighbor-{index:03d}",
                    valid=np.ones(neighbor.horizon, dtype=np.bool_),
                    timeline_reliable=False,
                )
            else:
                raise TypeError("neighbors must contain VehicleTrajectory instances")
            if observed.horizon > self.ego.horizon:
                raise ValueError(
                    "neighbor timeline cannot exceed ego timeline: "
                    f"{observed.identifier!r} has {observed.horizon} rows, "
                    f"ego has {self.ego.horizon}"
                )
            neighbors.append(observed)
        identifiers = [neighbor.identifier for neighbor in neighbors]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("neighbor identifiers must be unique within an episode")
        object.__setattr__(self, "neighbors", tuple(neighbors))
        if not np.isfinite(self.wall_time_s) or self.wall_time_s < 0:
            raise ValueError("wall_time_s must be finite and non-negative")
        for name in (
            "planner_step_times",
            "simulator_step_times",
            "tester_step_times",
        ):
            values = tuple(float(value) for value in getattr(self, name))
            if any(not np.isfinite(value) or value < 0 for value in values):
                raise ValueError(f"{name} must contain finite non-negative seconds")
            object.__setattr__(self, name, values)
        if self.event_evidence is not None:
            if not isinstance(self.event_evidence, Mapping):
                raise TypeError("event_evidence must be a mapping or None")
            if any(not isinstance(key, str) for key in self.event_evidence):
                raise TypeError("event_evidence keys must be strings")
            # Copy the top-level mapping so callers cannot mutate it through a
            # subsequently changed dictionary.  Deep/canonical validation is
            # performed by ``validate_amendment6_trace_support``.
            object.__setattr__(self, "event_evidence", dict(self.event_evidence))

    @property
    def observed_neighbors(self) -> tuple[ObservedVehicleTrajectory, ...]:
        """Canonical ID/mask-bearing view of ``neighbors``.

        ``neighbors`` keeps its historical ``VehicleTrajectory`` annotation so
        existing simulator-independent constructors remain source compatible;
        :meth:`__post_init__` normalizes every member to the observed subtype.
        """

        return cast(tuple[ObservedVehicleTrajectory, ...], self.neighbors)

    @property
    def observed_adversary(self) -> ObservedVehicleTrajectory:
        """Canonical ID/mask-bearing view of the designated tester actor."""

        return cast(ObservedVehicleTrajectory, self.adversary)


def validate_formal_trace_support(trace: EpisodeTrace) -> None:
    """Fail closed unless ``trace`` satisfies the publication actor-time contract.

    The metadata string is only a declaration.  This validator checks the
    corresponding structure so a short dense array, generated identifier, or
    mismatched sampling interval cannot masquerade as aligned formal evidence.
    """

    if trace.metadata.get("trace_support_contract") != FORMAL_TRACE_SUPPORT_CONTRACT:
        raise ValueError("formal trace support contract is missing or invalid")
    horizon = trace.ego.horizon
    adversary = trace.observed_adversary
    if adversary.horizon != horizon:
        raise ValueError("formal ego and adversary timelines must have equal horizon")
    if not adversary.timeline_reliable:
        raise ValueError("formal adversary timeline is not reliable")
    if adversary.identifier in {"unknown", "legacy-adversary"}:
        raise ValueError("formal adversary requires a stable actor identifier")
    declared_adversary_id = trace.metadata.get("adversary_id")
    if not isinstance(declared_adversary_id, str) or not declared_adversary_id:
        raise ValueError("formal trace metadata requires adversary_id")
    if declared_adversary_id != adversary.identifier:
        raise ValueError(
            "formal adversary identifier does not match metadata adversary_id"
        )
    if not np.any(adversary.valid):
        raise ValueError("formal adversary must have at least one observed state")

    actors = (adversary, *trace.observed_neighbors)
    identifiers = [actor.identifier for actor in actors]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("formal adversary and neighbor identifiers must be unique")
    for actor in actors:
        if actor.horizon != horizon:
            raise ValueError(
                f"formal actor {actor.identifier!r} timeline must match ego horizon"
            )
        if not actor.timeline_reliable:
            raise ValueError(f"formal actor {actor.identifier!r} timeline is not reliable")
        if actor.identifier == "unknown" or actor.identifier.startswith("legacy-"):
            raise ValueError(f"formal actor {actor.identifier!r} lacks stable identity")
        if not np.isclose(actor.dt, trace.ego.dt, rtol=0.0, atol=1e-12):
            raise ValueError(f"formal actor {actor.identifier!r} dt does not match ego")
        if np.any(actor.states[~actor.valid] != 0.0):
            raise ValueError(
                f"formal actor {actor.identifier!r} has nonzero invalid placeholders"
            )


def validate_amendment6_trace_support(trace: EpisodeTrace) -> None:
    """Fail closed unless actor-time and A6 event/contact evidence both hold.

    This is deliberately stronger than :func:`validate_formal_trace_support`.
    Old schema-v3 traces remain scientifically inspectable for their original
    actor-time contract, but cannot satisfy this A6 contract merely because
    their trajectories can be loaded.
    """

    validate_formal_trace_support(trace)
    if (
        trace.metadata.get("amendment6_trace_support_contract")
        != AMENDMENT6_TRACE_SUPPORT_CONTRACT
    ):
        raise ValueError("Amendment #6 trace support contract is missing or invalid")
    if trace.event_evidence is None:
        raise ValueError("Amendment #6 trace requires episode event/contact evidence")

    # Import lazily so the shared type layer stays simulator-agnostic and does
    # not import MetaDrive during ordinary model/training use.
    from .simulators.amendment6_events import EpisodeEventSummary

    try:
        summary = EpisodeEventSummary.from_dict(trace.event_evidence)
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError("Amendment #6 event/contact evidence is invalid") from error
    if not summary.evidence_complete:
        raise ValueError("Amendment #6 event/contact evidence is incomplete")
    if summary.integrity_errors:
        raise ValueError("Amendment #6 event/contact evidence has integrity errors")
    declared_ego_id = trace.metadata.get("ego_id")
    if not isinstance(declared_ego_id, str) or not declared_ego_id:
        raise ValueError("Amendment #6 trace metadata requires ego_id")
    if summary.ego_id != declared_ego_id:
        raise ValueError("Amendment #6 event evidence ego_id does not match trace metadata")
    expected_tester = trace.observed_adversary.identifier
    # A formal attacked trace and its matched control both retain the same
    # designated tester actor.  ``tester_id=None`` remains valid for the A6
    # *training* accumulator, which never passes through this formal evaluator
    # trace validator, but must not erase the evaluator's adversary identity.
    if summary.tester_id != expected_tester:
        raise ValueError(
            "Amendment #6 event evidence tester_id does not match adversary identity"
        )

    # The absolute trajectory has one reset/anchor row followed by exactly one
    # row per committed transition.  This binds the reset-scoped event ledger
    # to the physical actor timeline instead of accepting an internally valid
    # but unrelated summary.
    expected_transitions = trace.ego.horizon - 1
    if summary.transition_count != expected_transitions:
        raise ValueError(
            "Amendment #6 event transition_count does not match trace horizon"
        )
    if summary.terminal_transition_index != expected_transitions:
        raise ValueError(
            "Amendment #6 terminal transition does not match trace horizon"
        )
    for event in summary.events:
        if not 1 <= event.first_transition_index <= expected_transitions:
            raise ValueError(
                "Amendment #6 event transition index lies outside trace horizon"
            )
        if event.ego_id != summary.ego_id:
            raise ValueError(
                "Amendment #6 event ego_id does not match episode identity"
            )
    for contact in summary.contacts:
        if not 1 <= contact.trace_index <= expected_transitions:
            raise ValueError(
                "Amendment #6 contact transition index lies outside trace horizon"
            )
    if summary.invalid_attack != trace.invalid_attack:
        raise ValueError(
            "Amendment #6 event invalid_attack does not match trace evidence"
        )

    # Amendment #6 v6 binds the exact native navigation value separately from
    # the bounded value used for reporting.  The old ambiguous key is rejected
    # even when the two new keys are also present: accepting it would leave two
    # possible scientific meanings in one supposedly canonical artifact.
    if "route_completion" in trace.metadata:
        raise ValueError(
            "Amendment #6 metadata must not contain legacy route_completion"
        )
    raw_route = trace.metadata.get("raw_route_completion")
    reported_route = trace.metadata.get("reported_route_completion")
    if type(raw_route) is not float or not np.isfinite(raw_route):
        raise ValueError(
            "Amendment #6 metadata raw_route_completion must be a finite float"
        )
    if type(reported_route) is not float or not np.isfinite(reported_route):
        raise ValueError(
            "Amendment #6 metadata reported_route_completion must be a finite float"
        )
    expected_reported = min(max(raw_route, 0.0), 1.0)
    if reported_route.hex() != expected_reported.hex():
        raise ValueError(
            "Amendment #6 reported_route_completion must exactly equal "
            "min(max(raw_route_completion, 0.0), 1.0)"
        )

    # These one-way implications follow directly from the approved A6
    # predicate contract.  Their converses are intentionally not required:
    # native lateral/road flags can also cause out-of-road, while a route under
    # two metres can satisfy arrival below the 0.95 route threshold.
    categories = {event.category for event in summary.events}
    if raw_route < -0.1 and "out_of_road" not in categories:
        raise ValueError(
            "Amendment #6 raw route below -0.1 requires out_of_road evidence"
        )
    if raw_route > 0.95 and "arrival" not in categories:
        raise ValueError(
            "Amendment #6 raw route above 0.95 requires arrival evidence"
        )

    from .simulators.amendment6_environment import (
        AMENDMENT6_METADRIVE_ENVIRONMENT_CONTRACT_SHA256,
        build_amendment6_metadrive_installation_ledger,
        validate_amendment6_environment_instance_binding,
        validate_amendment6_reset_scoped_config_binding,
    )

    static_environment_sha = trace.metadata.get(
        "amendment6_environment_static_contract_sha256"
    )
    instance_environment_sha = trace.metadata.get(
        "amendment6_environment_instance_sha256"
    )
    if (
        type(static_environment_sha) is not str
        or static_environment_sha
        != AMENDMENT6_METADRIVE_ENVIRONMENT_CONTRACT_SHA256
    ):
        raise ValueError(
            "Amendment #6 environment static-contract SHA-256 is missing or invalid"
        )
    if (
        type(instance_environment_sha) is not str
        or len(instance_environment_sha) != 64
        or any(character not in "0123456789abcdef" for character in instance_environment_sha)
        or instance_environment_sha == "0" * 64
    ):
        raise ValueError(
            "Amendment #6 environment instance SHA-256 is missing or invalid"
        )
    raw_environment_binding = trace.metadata.get(
        "amendment6_environment_instance_binding"
    )
    if not isinstance(raw_environment_binding, Mapping):
        raise ValueError(
            "Amendment #6 trace metadata requires the complete environment "
            "instance binding"
        )
    try:
        environment_binding = validate_amendment6_environment_instance_binding(
            raw_environment_binding
        )
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError(
            "Amendment #6 environment instance binding is invalid"
        ) from error
    if (
        environment_binding["static_contract_sha256"]
        != static_environment_sha
        or environment_binding["instance_sha256"] != instance_environment_sha
    ):
        raise ValueError(
            "Amendment #6 environment instance binding disagrees with its SHA fields"
        )
    raw_reset_binding = trace.metadata.get(
        "amendment6_environment_reset_config_binding"
    )
    reset_binding_sha = trace.metadata.get(
        "amendment6_environment_reset_config_sha256"
    )
    if not isinstance(raw_reset_binding, Mapping):
        raise ValueError(
            "Amendment #6 trace metadata requires the reset-scoped config binding"
        )
    try:
        reset_binding = validate_amendment6_reset_scoped_config_binding(
            raw_reset_binding,
            environment_instance_binding=environment_binding,
        )
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError(
            "Amendment #6 reset-scoped config binding is invalid"
        ) from error
    if reset_binding_sha != reset_binding["reset_config_sha256"]:
        raise ValueError(
            "Amendment #6 reset-scoped config binding disagrees with its SHA field"
        )
    raw_vut_binding = trace.metadata.get("amendment6_vut_identity_binding")
    vut_binding_sha = trace.metadata.get("amendment6_vut_identity_sha256")
    if not isinstance(raw_vut_binding, Mapping):
        raise ValueError(
            "Amendment #6 trace metadata requires the complete VUT identity binding"
        )
    try:
        vut_binding = validate_amendment6_vut_identity_binding(
            raw_vut_binding
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Amendment #6 VUT identity binding is invalid") from error
    if vut_binding_sha != vut_binding["logical_sha256"]:
        raise ValueError(
            "Amendment #6 VUT identity binding disagrees with its SHA field"
        )
    runtime_import_resolution = environment_binding[
        "runtime_import_resolution"
    ]
    if not isinstance(runtime_import_resolution, Mapping):
        raise ValueError("Amendment #6 environment import resolution is invalid")
    external_policy = runtime_import_resolution.get("external_policy_import")
    if (
        environment_binding["profile"] != "evaluation"
        or environment_binding["policy_identity"]
        != vut_binding["environment_policy_identity"]
        or not isinstance(external_policy, Mapping)
        or external_policy.get("identity")
        != vut_binding["environment_policy_identity"]
        or external_policy.get("source_sha256")
        != vut_binding["environment_policy_source_sha256"]
    ):
        raise ValueError(
            "Amendment #6 VUT identity disagrees with the bound policy import"
        )
    current_installation = build_amendment6_metadrive_installation_ledger()
    if (
        environment_binding["metadrive_installation_ledger_sha256"]
        != current_installation["logical_sha256"]
    ):
        raise ValueError(
            "Amendment #6 trace was produced by a different MetaDrive/physics "
            "installation"
        )

    # A v6 semantic trace must carry the exact reset/scene identity emitted by
    # the evaluation adapter.  Physical storage remains schema v4, but that is
    # not permission to omit semantic-v6 matched-control evidence.
    declared_episode_id = trace.metadata.get("episode_id")
    if not isinstance(declared_episode_id, str) or not declared_episode_id:
        raise ValueError("Amendment #6 metadata episode_id must be non-empty")
    if declared_episode_id != summary.episode_id:
        raise ValueError(
            "Amendment #6 event episode_id does not match trace metadata"
        )
    declared_scene_id = trace.metadata.get("scene_id")
    if not isinstance(declared_scene_id, str) or not declared_scene_id:
        raise ValueError("Amendment #6 metadata scene_id must be non-empty")
    if declared_scene_id != trace.scene_id:
        raise ValueError("Amendment #6 metadata scene_id does not match trace")
    scenario_seed = trace.metadata.get("scenario_seed")
    if type(scenario_seed) is not int or scenario_seed < 0:
        raise ValueError(
            "Amendment #6 metadata scenario_seed must be a non-negative integer"
        )
    reset_identity = trace.metadata.get("reset_identity")
    if not isinstance(reset_identity, Mapping):
        raise ValueError("Amendment #6 reset_identity must be an object")
    expected_reset_identity: dict[str, str] = {
        "episode_id": summary.episode_id,
        "scene_id": trace.scene_id,
        "ego_id": summary.ego_id,
        "tester_id": expected_tester,
    }
    if set(reset_identity) != set(expected_reset_identity):
        raise ValueError(
            "Amendment #6 reset_identity keys do not match the trace contract"
        )
    for key, expected in expected_reset_identity.items():
        if reset_identity[key] != expected:
            raise ValueError(
                f"Amendment #6 reset_identity {key} does not match trace"
            )


@dataclass(frozen=True)
class FailureEvent:
    """One layered, attributable event extracted from a verified episode.

    ``relative_geometry`` is ``[dx, dy, dv, dyaw]`` at the event time and feeds
    the preregistered greedy-leader deduplication protocol.
    """

    failure_type: str
    severity: int
    time_index: int
    time_s: float
    scene_id: str
    map_cluster: str
    risk_type: str
    response_class: str
    relative_geometry: FloatArray
    attributable: bool
    valid: bool

    def __post_init__(self) -> None:
        geometry = _float_array(
            self.relative_geometry, ndim=1, name="relative_geometry"
        )
        if geometry.shape != (4,):
            raise ValueError("relative_geometry must be [dx, dy, dv, dyaw]")
        object.__setattr__(self, "relative_geometry", geometry)
