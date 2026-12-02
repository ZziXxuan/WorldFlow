"""Native MetaDrive event recorder for PCWM Phase-2 response collection.

The recorder is installed only after the ScenarioNet warm-up reaches the
shared attack anchor.  It captures Bullet actor-pair contacts after physics
and before traffic-manager cleanup, then combines them with MetaDrive's native
per-step ``out_of_road`` flag.  It is a development/training evidence contract;
it has no dependency on archived Amendment authorization machinery.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MethodType
from typing import Any

import numpy as np

from ..provenance import canonical_sha256
from .amendment6_events import ActorSnapshot, ContactEvidence

PHASE2_NATIVE_TRACE_CONTRACT = "worldflowtest.pcwm_phase2_native_trace_v1"
PHASE2_NATIVE_EVENT_SCHEMA = "worldflowtest.pcwm_phase2_native_events_v1"
PHASE2_NATIVE_METADRIVE_ADAPTER_CONTRACT = (
    "worldflowtest.pcwm_phase2_metadrive_adapter_v1"
)
# 11-13: public planners added in v130 (MetaDrive PPO expert, PDM-Closed, Diffusion Planner).
PHASE2_NATIVE_SUPPORTED_PLANNER_IDS = frozenset((1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14))


class Phase2NativeMetaDriveError(RuntimeError):
    """Raised when exact native evidence cannot be completed."""


def _strict_bool(value: object, *, label: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise TypeError(f"{label} must be a native boolean")


def _strict_sha256(value: object, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        or value == "0" * 64
    ):
        raise ValueError(f"{label} must be a non-zero lowercase SHA-256")
    return value


def _same_bound_callable(left: object, right: object) -> bool:
    return left is right or (
        getattr(left, "__self__", None) is getattr(right, "__self__", None)
        and getattr(left, "__func__", None) is getattr(right, "__func__", None)
        and getattr(left, "__func__", None) is not None
    )


def _actor_kind(actor: Any) -> str:
    name = type(actor).__name__.lower()
    return "human" if "pedestrian" in name or "cyclist" in name else "vehicle"


def _ego_actor(environment: Any) -> Any:
    actor = getattr(environment, "agent", None)
    if actor is None:
        actor = getattr(environment, "vehicle", None)
    if actor is None:
        raise Phase2NativeMetaDriveError("MetaDrive exposes no ego actor")
    return actor


def _traffic_actors(manager: Any) -> dict[str, Any]:
    scenario_to_object = getattr(manager, "_scenario_id_to_obj_id", None)
    spawned = getattr(manager, "spawned_objects", None)
    if not isinstance(scenario_to_object, Mapping) or not isinstance(spawned, Mapping):
        legacy = getattr(manager, "v_map", None)
        if isinstance(legacy, Mapping):
            return {str(identifier): actor for identifier, actor in legacy.items()}
        raise Phase2NativeMetaDriveError(
            "traffic manager lacks stable ScenarioNet actor identity mappings"
        )
    return {
        str(scenario_id): spawned[object_id]
        for scenario_id, object_id in scenario_to_object.items()
        if object_id in spawned
    }


def _node_base_name(node: Any) -> str | None:
    try:
        name = str(node.getName())
        tagged = node.getPythonTag(name)
        value = getattr(tagged, "base_object_name", None)
    except (AttributeError, TypeError, ValueError):
        return None
    return None if value is None else str(value)


def _out_of_road(info: Mapping[str, Any]) -> bool:
    present = [key for key in ("out_of_road", "offroad") if key in info]
    if not present:
        raise Phase2NativeMetaDriveError(
            "MetaDrive step info has no native out_of_road/offroad flag"
        )
    values = {_strict_bool(info[key], label=key) for key in present}
    if len(values) != 1:
        raise Phase2NativeMetaDriveError("MetaDrive out-of-road flags disagree")
    return values.pop()


@dataclass(frozen=True)
class Phase2NativeEvent:
    category: str
    first_transition_index: int
    evidence_source: str
    native_step_flag: bool

    def __post_init__(self) -> None:
        if self.category not in {"ego_offroad"}:
            raise ValueError("unsupported PCWM Phase-2 event category")
        if self.first_transition_index < 1:
            raise ValueError("native event transition index must be positive")
        if not self.evidence_source:
            raise ValueError("native event requires an evidence source")
        _strict_bool(self.native_step_flag, label="native_step_flag")

    def to_dict(self) -> dict[str, object]:
        return {
            "category": self.category,
            "first_transition_index": self.first_transition_index,
            "evidence_source": self.evidence_source,
            "native_step_flag": self.native_step_flag,
        }

    @classmethod
    def from_dict(cls, value: object) -> Phase2NativeEvent:
        if not isinstance(value, Mapping) or set(value) != {
            "category",
            "first_transition_index",
            "evidence_source",
            "native_step_flag",
        }:
            raise ValueError("invalid PCWM Phase-2 native event")
        return cls(**dict(value))  # type: ignore[arg-type]


@dataclass(frozen=True)
class Phase2NativeEventSummary:
    schema: str
    episode_id: str
    ego_id: str
    tester_id: str
    transition_count: int
    events: tuple[Phase2NativeEvent, ...]
    contacts: tuple[ContactEvidence, ...]
    invalid_attack: bool
    invalid_attack_reasons: tuple[str, ...]
    evidence_complete: bool
    integrity_errors: tuple[str, ...]
    terminal_transition_index: int
    terminal_reason: str
    stuck_measurement_status: str
    logical_sha256: str

    def __post_init__(self) -> None:
        if self.schema != PHASE2_NATIVE_EVENT_SCHEMA:
            raise ValueError("unsupported PCWM Phase-2 native event schema")
        if not self.episode_id or not self.ego_id or not self.tester_id:
            raise ValueError("native event summary identities must be non-empty")
        if self.ego_id == self.tester_id:
            raise ValueError("ego and tester identities must differ")
        if self.transition_count < 1:
            raise ValueError("native event summary must contain a transition")
        if self.terminal_transition_index != self.transition_count:
            raise ValueError("terminal transition must equal transition count")
        if not self.terminal_reason:
            raise ValueError("terminal reason must be non-empty")
        _strict_bool(self.invalid_attack, label="invalid_attack")
        _strict_bool(self.evidence_complete, label="evidence_complete")
        _strict_sha256(self.logical_sha256, label="logical_sha256")
        payload = self.to_dict()
        declared = payload.pop("logical_sha256")
        if canonical_sha256(payload) != declared:
            raise ValueError("PCWM Phase-2 native event digest mismatch")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "episode_id": self.episode_id,
            "ego_id": self.ego_id,
            "tester_id": self.tester_id,
            "transition_count": self.transition_count,
            "events": [event.to_dict() for event in self.events],
            "contacts": [contact.to_dict() for contact in self.contacts],
            "invalid_attack": self.invalid_attack,
            "invalid_attack_reasons": list(self.invalid_attack_reasons),
            "evidence_complete": self.evidence_complete,
            "integrity_errors": list(self.integrity_errors),
            "terminal_transition_index": self.terminal_transition_index,
            "terminal_reason": self.terminal_reason,
            "stuck_measurement_status": self.stuck_measurement_status,
            "logical_sha256": self.logical_sha256,
        }

    @classmethod
    def from_dict(cls, value: object) -> Phase2NativeEventSummary:
        if not isinstance(value, Mapping) or set(value) != set(cls.__dataclass_fields__):
            raise ValueError("invalid PCWM Phase-2 native event summary")
        payload = dict(value)
        for key in ("events", "contacts", "invalid_attack_reasons", "integrity_errors"):
            if isinstance(payload[key], (str, bytes)) or not isinstance(
                payload[key], Sequence
            ):
                raise TypeError(f"{key} must be an array")
        payload["events"] = tuple(
            Phase2NativeEvent.from_dict(item) for item in payload["events"]
        )
        payload["contacts"] = tuple(
            ContactEvidence.from_dict(item) for item in payload["contacts"]
        )
        payload["invalid_attack_reasons"] = tuple(payload["invalid_attack_reasons"])
        payload["integrity_errors"] = tuple(payload["integrity_errors"])
        return cls(**payload)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Phase2CommittedTransition:
    trace_index: int
    tester_snapshot: ActorSnapshot
    tester_removed_after_physics: bool
    summary: Phase2NativeEventSummary | None


class Phase2MetaDriveEventBridge:
    """Reset-scoped native evidence bridge for one MetaDrive environment."""

    adapter_contract = PHASE2_NATIVE_METADRIVE_ADAPTER_CONTRACT

    def __init__(
        self,
        environment: Any,
        *,
        traffic_manager_getter: Any,
        planner_id: int,
        planner_identity_sha256: str,
        planner_identity_kind: str,
    ) -> None:
        if planner_id not in PHASE2_NATIVE_SUPPORTED_PLANNER_IDS:
            raise ValueError(
                "Phase-2 planner_id must be one of "
                f"{sorted(PHASE2_NATIVE_SUPPORTED_PLANNER_IDS)}"
            )
        if not planner_identity_kind:
            raise ValueError("planner identity kind must be non-empty")
        self._environment = environment
        self._traffic_manager_getter = traffic_manager_getter
        self._planner_id = planner_id
        self._planner_identity_sha256 = _strict_sha256(
            planner_identity_sha256, label="planner_identity_sha256"
        )
        self._planner_identity_kind = planner_identity_kind
        native = getattr(environment, "_step_simulator", None)
        if not callable(native):
            raise Phase2NativeMetaDriveError(
                "MetaDrive has no auditable _step_simulator lifecycle seam"
            )
        self._native_step_simulator = native
        self._installed_step_simulator: Any = None
        self._active = False
        self._trace_index = 0
        self._episode_id = ""
        self._ego_id = ""
        self._tester_id = ""
        self._contacts: list[ContactEvidence] = []
        self._events: list[Phase2NativeEvent] = []
        self._integrity_errors: set[str] = set()
        self._invalid_reasons: set[str] = set()
        self._pending_tester: ActorSnapshot | None = None
        self._last_summary: Phase2NativeEventSummary | None = None
        self._attack_application_count = 0

    @property
    def summary(self) -> Phase2NativeEventSummary | None:
        return self._last_summary

    def record_attack_application(self) -> None:
        if not self._active:
            raise Phase2NativeMetaDriveError("attack application lies outside an episode")
        self._attack_application_count += 1

    def start_episode(self, *, episode_id: str, ego_id: str, tester_id: str) -> None:
        if self._active:
            raise Phase2NativeMetaDriveError("previous native episode is still active")
        self._episode_id = str(episode_id)
        self._ego_id = str(ego_id)
        self._tester_id = str(tester_id)
        if not self._episode_id or not self._ego_id or not self._tester_id:
            raise ValueError("native episode identities must be non-empty")
        self._trace_index = 0
        self._contacts.clear()
        self._events.clear()
        self._integrity_errors.clear()
        self._invalid_reasons.clear()
        self._pending_tester = None
        self._last_summary = None
        self._attack_application_count = 0
        self._active = True
        self._install_hook()

    def begin_transition(self, *, ego: Any, tester: Any) -> None:
        if not self._active:
            raise Phase2NativeMetaDriveError("native episode is not active")
        del ego, tester
        if self._pending_tester is not None:
            raise Phase2NativeMetaDriveError("previous transition was not committed")

    def commit_transition(
        self,
        *,
        post_cleanup_manager: Any,
        info: Mapping[str, Any],
        episode_end: bool,
        end_reason: str,
    ) -> Phase2CommittedTransition:
        if not self._active or self._pending_tester is None:
            raise Phase2NativeMetaDriveError("native physics capture is missing")
        next_index = self._trace_index + 1
        if _out_of_road(info) and not self._events:
            self._events.append(
                Phase2NativeEvent(
                    category="ego_offroad",
                    first_transition_index=next_index,
                    evidence_source="pcwm_phase2_native_metadrive_step_info",
                    native_step_flag=True,
                )
            )
        returned = _traffic_actors(post_cleanup_manager).get(self._tester_id)
        removed = returned is None
        if removed and not episode_end:
            self._integrity_errors.add("tester_removed_before_episode_end")
        self._trace_index = next_index
        tester_snapshot = self._pending_tester
        self._pending_tester = None
        summary = None
        if episode_end:
            summary = self._finalize(end_reason=end_reason)
            self._last_summary = summary
            self._active = False
            self._restore_hook()
        return Phase2CommittedTransition(
            trace_index=next_index,
            tester_snapshot=tester_snapshot,
            tester_removed_after_physics=removed,
            summary=summary,
        )

    def require_summary(self) -> Phase2NativeEventSummary:
        if self._last_summary is None:
            raise Phase2NativeMetaDriveError(
                "native trace requested before the episode reached its terminal horizon"
            )
        return self._last_summary

    def trace_bindings(self, *, scene_id: str, risk_type: str) -> dict[str, object]:
        summary = self.require_summary()
        attack_requested = risk_type != "no_attack"
        if attack_requested != (self._attack_application_count > 0):
            raise Phase2NativeMetaDriveError(
                "risk type and actual candidate applications disagree"
            )
        return {
            "pcwm_phase2_trace_contract": PHASE2_NATIVE_TRACE_CONTRACT,
            "pcwm_phase2_evaluation_adapter_contract": self.adapter_contract,
            "pcwm_phase2_event_evidence_logical_sha256": summary.logical_sha256,
            "planner_id": self._planner_id,
            "planner_identity_sha256": self._planner_identity_sha256,
            "planner_identity_kind": self._planner_identity_kind,
            "pcwm_phase2_execution": {
                "attack_requested": attack_requested,
                "actual_nonfallback_application_count": self._attack_application_count,
            },
            "reset_identity": {
                "episode_id": summary.episode_id,
                "scene_id": scene_id,
                "ego_id": summary.ego_id,
                "tester_id": summary.tester_id,
            },
            "stuck_measurement_status": summary.stuck_measurement_status,
        }

    def close(self) -> None:
        self._restore_hook()

    def discard_unexecuted_episode(self) -> None:
        """Release an anchor-only trace without fabricating terminal evidence.

        A strict replay-anchor check runs immediately after ``reset`` starts the
        native trace and before an attack is applied.  If that check rejects the
        replay, the collector must be able to move to the next frozen candidate
        without turning the rejected anchor into an apparent evaluated episode.
        Only a completely untouched trace may be discarded.
        """

        if not self._active:
            raise Phase2NativeMetaDriveError("native episode is not active")
        if (
            self._trace_index != 0
            or self._pending_tester is not None
            or self._attack_application_count != 0
            or self._contacts
            or self._events
        ):
            raise Phase2NativeMetaDriveError(
                "only an unexecuted native episode may be discarded"
            )
        self._active = False
        self._restore_hook()

    def _finalize(self, *, end_reason: str) -> Phase2NativeEventSummary:
        payload: dict[str, object] = {
            "schema": PHASE2_NATIVE_EVENT_SCHEMA,
            "episode_id": self._episode_id,
            "ego_id": self._ego_id,
            "tester_id": self._tester_id,
            "transition_count": self._trace_index,
            "events": [event.to_dict() for event in self._events],
            "contacts": [contact.to_dict() for contact in self._contacts],
            "invalid_attack": bool(self._invalid_reasons),
            "invalid_attack_reasons": sorted(self._invalid_reasons),
            "evidence_complete": not self._integrity_errors,
            "integrity_errors": sorted(self._integrity_errors),
            "terminal_transition_index": self._trace_index,
            "terminal_reason": str(end_reason),
            "stuck_measurement_status": "unsupported_not_measured",
        }
        payload["logical_sha256"] = canonical_sha256(payload)
        return Phase2NativeEventSummary.from_dict(payload)

    def _install_hook(self) -> None:
        current = getattr(self._environment, "_step_simulator", None)
        if self._installed_step_simulator is not None:
            if not _same_bound_callable(current, self._installed_step_simulator):
                raise Phase2NativeMetaDriveError("native lifecycle hook was replaced")
            return
        if not _same_bound_callable(current, self._native_step_simulator):
            raise Phase2NativeMetaDriveError("MetaDrive lifecycle seam changed")
        installed = MethodType(self._capturing_step_simulator, self._environment)
        self._environment._step_simulator = installed
        self._installed_step_simulator = installed

    def _restore_hook(self) -> None:
        if self._installed_step_simulator is None:
            return
        current = getattr(self._environment, "_step_simulator", None)
        if not _same_bound_callable(current, self._installed_step_simulator):
            raise Phase2NativeMetaDriveError("native lifecycle hook was replaced")
        self._environment._step_simulator = self._native_step_simulator
        self._installed_step_simulator = None

    def _capturing_step_simulator(self, bound_environment: Any, actions: Any) -> Any:
        if bound_environment is not self._environment:
            raise Phase2NativeMetaDriveError("native hook bound to wrong environment")
        from metadrive.utils.utils import merge_dicts

        before = bound_environment.engine.before_step(actions)
        bound_environment.engine.step(bound_environment.config["decision_repeat"])
        self._capture_after_physics()
        after = bound_environment.engine.after_step()
        return merge_dicts(after, before, allow_new_keys=True, without_copy=True)

    def _capture_after_physics(self) -> None:
        index = self._trace_index + 1
        manager = self._traffic_manager_getter(self._environment)
        traffic = _traffic_actors(manager)
        ego = _ego_actor(self._environment)
        tester = traffic.get(self._tester_id)
        if tester is None:
            raise Phase2NativeMetaDriveError(
                "tester missing after physics and before manager cleanup"
            )
        ego_snapshot = ActorSnapshot.capture(
            ego,
            trace_index=index,
            actor_id=self._ego_id,
            role="ego",
            kind=_actor_kind(ego),
            source="pcwm_phase2_after_physics_before_cleanup",
        )
        tester_snapshot = ActorSnapshot.capture(
            tester,
            trace_index=index,
            actor_id=self._tester_id,
            role="tester",
            kind=_actor_kind(tester),
            source="pcwm_phase2_after_physics_before_cleanup",
        )
        self._pending_tester = tester_snapshot
        self._capture_contacts(
            index=index,
            ego=ego,
            tester=tester,
            ego_snapshot=ego_snapshot,
            tester_snapshot=tester_snapshot,
            traffic=traffic,
        )

    def _capture_contacts(
        self,
        *,
        index: int,
        ego: Any,
        tester: Any,
        ego_snapshot: ActorSnapshot,
        tester_snapshot: ActorSnapshot,
        traffic: Mapping[str, Any],
    ) -> None:
        snapshots: dict[str, ActorSnapshot] = {}
        for scenario_id, actor in traffic.items():
            snapshot = tester_snapshot if scenario_id == self._tester_id else ActorSnapshot.capture(
                actor,
                trace_index=index,
                actor_id=scenario_id,
                role="traffic",
                kind=_actor_kind(actor),
                source="pcwm_phase2_after_physics_before_cleanup",
            )
            for value in (scenario_id, getattr(actor, "name", None), getattr(actor, "id", None)):
                if value is not None:
                    snapshots[str(value)] = snapshot
        for value in (self._ego_id, getattr(ego, "name", None), getattr(ego, "id", None)):
            if value is not None:
                snapshots[str(value)] = ego_snapshot

        existing = {
            (contact.trace_index, *sorted((contact.subject.actor_id, contact.counterpart_id)))
            for contact in self._contacts
            if contact.category == "crash_vehicle"
        }
        for actor, subject in ((ego, ego_snapshot), (tester, tester_snapshot)):
            own_names = {
                str(value)
                for value in (subject.actor_id, getattr(actor, "name", None), getattr(actor, "id", None))
                if value is not None
            }
            try:
                result = self._environment.engine.physics_world.dynamic_world.contactTest(
                    actor.chassis.node(), True
                )
                contacts = result.getContacts()
            except (AttributeError, TypeError, ValueError) as error:
                raise Phase2NativeMetaDriveError(
                    "cannot query Bullet dynamic contacts "
                    f"(actor={'ego' if actor is ego else 'tester'} id={subject.actor_id} "
                    f"chassis={getattr(actor, 'chassis', 'MISSING')!r} error={type(error).__name__}: {error})"
                ) from error
            for raw_contact in contacts:
                node0, node1 = raw_contact.getNode0(), raw_contact.getNode1()
                base0, base1 = _node_base_name(node0), _node_base_name(node1)
                if base0 in own_names:
                    other_base = base1
                elif base1 in own_names:
                    other_base = base0
                else:
                    candidates = [
                        value
                        for value in (base0, base1)
                        if value in snapshots and snapshots[value].actor_id != subject.actor_id
                    ]
                    if len(set(candidates)) != 1:
                        continue
                    other_base = candidates[0]
                counterpart = None if other_base is None else snapshots.get(other_base)
                if counterpart is None or counterpart.kind != "vehicle":
                    continue
                key = (index, *sorted((subject.actor_id, counterpart.actor_id)))
                if key in existing:
                    continue
                existing.add(key)
                native_flag = bool(
                    getattr(actor, "crash_vehicle", False)
                    or getattr(
                        tester if counterpart.actor_id == self._tester_id else ego,
                        "crash_vehicle",
                        False,
                    )
                )
                evidence = ContactEvidence.physics_pair(
                    trace_index=index,
                    category="crash_vehicle",
                    actor_a=subject,
                    actor_b=counterpart,
                    native_step_flag=native_flag,
                    source="exact_physics_pair",
                )
                self._contacts.append(evidence)
                pair = {subject.actor_id, counterpart.actor_id}
                if self._tester_id in pair and self._ego_id not in pair:
                    self._invalid_reasons.add(
                        f"tester_contacted_third_party_at_transition_{index}"
                    )


def install_phase2_native_bridge(
    simulator: Any,
    *,
    planner_id: int,
    planner_identity_sha256: str,
    planner_identity_kind: str,
) -> Phase2MetaDriveEventBridge:
    """Attach a clean Phase-2 recorder to a fresh MetaDrive adapter."""

    if getattr(simulator, "_native_event_bridge", None) is not None:
        raise Phase2NativeMetaDriveError("simulator already has a native event bridge")
    bridge = Phase2MetaDriveEventBridge(
        simulator.env,
        traffic_manager_getter=simulator._traffic_manager_getter,
        planner_id=planner_id,
        planner_identity_sha256=planner_identity_sha256,
        planner_identity_kind=planner_identity_kind,
    )
    simulator._native_event_bridge = bridge
    return bridge


def validate_phase2_native_trace_support(trace: Any) -> None:
    """Validate the clean native-event, actor-time, and planner bindings."""

    from ..types import EpisodeTrace, validate_formal_trace_support

    if not isinstance(trace, EpisodeTrace):
        raise TypeError("Phase-2 native trace must be an EpisodeTrace")
    validate_formal_trace_support(trace)
    metadata = trace.metadata
    if metadata.get("pcwm_phase2_trace_contract") != PHASE2_NATIVE_TRACE_CONTRACT:
        raise ValueError("PCWM Phase-2 native trace contract is absent")
    if (
        metadata.get("pcwm_phase2_evaluation_adapter_contract")
        != PHASE2_NATIVE_METADRIVE_ADAPTER_CONTRACT
    ):
        raise ValueError("PCWM Phase-2 MetaDrive adapter contract is absent")
    if trace.event_evidence is None:
        raise ValueError("PCWM Phase-2 trace has no native event evidence")
    summary = Phase2NativeEventSummary.from_dict(trace.event_evidence)
    if not summary.evidence_complete or summary.integrity_errors:
        raise ValueError("PCWM Phase-2 native event evidence is incomplete")
    if summary.logical_sha256 != metadata.get(
        "pcwm_phase2_event_evidence_logical_sha256"
    ):
        raise ValueError("PCWM Phase-2 native event digest is not trace-bound")
    if (
        summary.episode_id != metadata.get("episode_id")
        or summary.ego_id != metadata.get("ego_id")
        or summary.tester_id != trace.observed_adversary.identifier
        or summary.transition_count != trace.ego.horizon - 1
        or summary.terminal_transition_index != trace.ego.horizon - 1
    ):
        raise ValueError("PCWM Phase-2 event identity/timeline mismatch")
    if summary.invalid_attack != trace.invalid_attack:
        raise ValueError("PCWM Phase-2 invalid-attack evidence mismatch")
    if metadata.get("planner_id") not in PHASE2_NATIVE_SUPPORTED_PLANNER_IDS:
        raise ValueError("PCWM Phase-2 planner_id is invalid")
    _strict_sha256(
        metadata.get("planner_identity_sha256"), label="planner_identity_sha256"
    )
    if not isinstance(metadata.get("planner_identity_kind"), str) or not metadata.get(
        "planner_identity_kind"
    ):
        raise ValueError("PCWM Phase-2 planner identity kind is absent")
    execution = metadata.get("pcwm_phase2_execution")
    if not isinstance(execution, Mapping) or set(execution) != {
        "attack_requested",
        "actual_nonfallback_application_count",
    }:
        raise ValueError("PCWM Phase-2 execution evidence is malformed")
    if type(execution["attack_requested"]) is not bool or type(
        execution["actual_nonfallback_application_count"]
    ) is not int:
        raise TypeError("PCWM Phase-2 execution evidence has invalid scalar types")
    reset_identity = metadata.get("reset_identity")
    expected_reset = {
        "episode_id": summary.episode_id,
        "scene_id": trace.scene_id,
        "ego_id": summary.ego_id,
        "tester_id": summary.tester_id,
    }
    if not isinstance(reset_identity, Mapping) or dict(reset_identity) != expected_reset:
        raise ValueError("PCWM Phase-2 reset identity mismatch")
    for event in summary.events:
        if not 1 <= event.first_transition_index <= summary.transition_count:
            raise ValueError("PCWM Phase-2 event lies outside trace horizon")
    for contact in summary.contacts:
        if not 1 <= contact.trace_index <= summary.transition_count:
            raise ValueError("PCWM Phase-2 contact lies outside trace horizon")


__all__ = [
    "PHASE2_NATIVE_EVENT_SCHEMA",
    "PHASE2_NATIVE_METADRIVE_ADAPTER_CONTRACT",
    "PHASE2_NATIVE_SUPPORTED_PLANNER_IDS",
    "PHASE2_NATIVE_TRACE_CONTRACT",
    "Phase2MetaDriveEventBridge",
    "Phase2NativeEventSummary",
    "Phase2NativeMetaDriveError",
    "install_phase2_native_bridge",
    "validate_phase2_native_trace_support",
]
