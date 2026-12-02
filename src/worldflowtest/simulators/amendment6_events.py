"""Reset-scoped Amendment #6 event/contact evidence.

This module is intentionally independent of MetaDrive.  A simulator-specific
bridge supplies actor snapshots, exact physics contact pairs and returned
step flags at the lifecycle boundaries defined by
:class:`EpisodeEventAccumulator`.  In particular, this module never infers a
tester collision from historical proximity and never turns a missing
``stuck`` signal into ``False``.

The contract is fail closed.  Dynamic collision flags require a same-step
contact pair (or an explicitly labelled synchronized-OBB source); static
object/building/sidewalk flags may retain an ``unknown`` stable identifier as
an ego-safety event, but are never tester-attributable.  A disappearing tester
requires a same-transition pre-despawn snapshot and is legal only on an
episode-ending transition.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any, Mapping, Sequence, cast

import numpy as np


AMENDMENT6_EVENT_CONTRACT = "worldflowtest.amendment6_event_contact_timeline_v1"
AMENDMENT6_EVENT_SCHEMA_VERSION = 1
STUCK_MEASUREMENT_STATUS = "unsupported_not_measured"

COLLISION_CATEGORIES = (
    "crash_vehicle",
    "crash_object",
    "crash_building",
    "crash_human",
    "crash_sidewalk",
)
_DYNAMIC_COLLISION_CATEGORIES = frozenset({"crash_vehicle", "crash_human"})
_EVENT_CATEGORIES = frozenset((*COLLISION_CATEGORIES, "out_of_road", "arrival"))
_CONTACT_SOURCES = frozenset(
    {"exact_physics_pair", "synchronized_obb_overlap", "static_contact"}
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class Amendment6EventIntegrityError(ValueError):
    """Raised when an episode cannot support A6 event/contact claims."""


def _strict_bool(value: object, *, label: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{label} must be a JSON boolean")
    return bool(value)


def _strict_int(value: object, *, label: str, minimum: int = 0) -> int:
    if type(value) is not int or int(value) < minimum:
        raise TypeError(f"{label} must be a JSON integer >= {minimum}")
    return int(value)


def _text(value: object, *, label: str) -> str:
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{label} must be a non-empty trimmed string")
    return str(value)


def _optional_text(value: object, *, label: str) -> str | None:
    if value is None:
        return None
    return _text(value, label=label)


def _finite(value: object, *, label: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{label} must be a real scalar")
    try:
        result = float(cast(Any, value))
    except (TypeError, ValueError) as error:
        raise TypeError(f"{label} must be a real scalar") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def amendment6_event_canonical_json(value: object) -> str:
    """Return finite, stable JSON used by every event-evidence digest."""

    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise Amendment6EventIntegrityError(
            "event evidence is not finite canonical JSON"
        ) from error


def ego_third_party_contacts(
    evidence: Mapping[str, Any] | None,
) -> tuple[dict[str, object], ...]:
    """Return contacts where the ego touched something other than the tester.

    The tester hitting a bystander is attacker misbehaviour and already
    invalidates the attack. This is the opposite event: the planner's own
    vehicle contacted a third party while under attack. That is a forced
    failure of the planner, not a reason to reject the attack, so it is
    reported as evidence and never used to invalidate anything.

    The complete contact ledger already exists in the episode summary; this
    only reads it, so no detection, label vocabulary or digest changes.
    """

    if not isinstance(evidence, Mapping):
        return ()
    ego_id = evidence.get("ego_id")
    tester_id = evidence.get("tester_id")
    contacts = evidence.get("contacts")
    if not isinstance(ego_id, str) or not isinstance(contacts, Sequence):
        return ()
    if isinstance(contacts, (str, bytes)):
        return ()
    found: list[dict[str, object]] = []
    for item in contacts:
        if not isinstance(item, Mapping):
            continue
        subject = item.get("subject")
        subject_id = subject.get("actor_id") if isinstance(subject, Mapping) else None
        counterpart_id = item.get("counterpart_id")
        if subject_id == ego_id:
            other = counterpart_id
        elif counterpart_id == ego_id:
            other = subject_id
        else:
            continue
        if not isinstance(other, str) or other == ego_id:
            continue
        if isinstance(tester_id, str) and other == tester_id:
            continue
        found.append(
            {
                "trace_index": item.get("trace_index"),
                "category": item.get("category"),
                "counterpart_id": other,
                "counterpart_kind": item.get("counterpart_kind"),
                "source": item.get("source"),
            }
        )
    return tuple(found)


def amendment6_event_logical_sha256(value: object) -> str:
    return hashlib.sha256(amendment6_event_canonical_json(value).encode()).hexdigest()


@dataclass(frozen=True)
class ActorSnapshot:
    """One physical actor state captured on the absolute trace timeline."""

    trace_index: int
    actor_id: str
    role: str
    kind: str
    x_m: float
    y_m: float
    speed_mps: float
    heading_rad: float
    length_m: float
    width_m: float
    source: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "trace_index", _strict_int(self.trace_index, label="trace_index"))
        for name in ("actor_id", "role", "kind", "source"):
            object.__setattr__(self, name, _text(getattr(self, name), label=name))
        for name in ("x_m", "y_m", "speed_mps", "heading_rad", "length_m", "width_m"):
            object.__setattr__(self, name, _finite(getattr(self, name), label=name))
        if self.speed_mps < 0.0 or self.length_m <= 0.0 or self.width_m <= 0.0:
            raise ValueError("actor speed/dimensions are physically invalid")

    @classmethod
    def capture(
        cls,
        actor: Any,
        *,
        trace_index: int,
        actor_id: str,
        role: str,
        kind: str,
        source: str,
    ) -> "ActorSnapshot":
        """Capture a duck-typed MetaDrive-like actor without importing it."""

        try:
            position = np.asarray(actor.position, dtype=np.float64).reshape(-1)
            velocity = np.asarray(actor.velocity, dtype=np.float64).reshape(-1)
            heading = float(actor.heading_theta)
            raw_length = getattr(actor, "LENGTH")
            raw_width = getattr(actor, "WIDTH")
            length = float(raw_length() if callable(raw_length) else raw_length)
            width = float(raw_width() if callable(raw_width) else raw_width)
        except (AttributeError, TypeError, ValueError) as error:
            raise Amendment6EventIntegrityError(
                f"cannot capture actor {actor_id!r}"
            ) from error
        if position.size < 2 or velocity.size < 2:
            raise Amendment6EventIntegrityError("actor position/velocity must be 2-D")
        return cls(
            trace_index=trace_index,
            actor_id=actor_id,
            role=role,
            kind=kind,
            x_m=float(position[0]),
            y_m=float(position[1]),
            speed_mps=float(np.linalg.norm(velocity[:2])),
            heading_rad=heading,
            length_m=length,
            width_m=width,
            source=source,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "trace_index": self.trace_index,
            "actor_id": self.actor_id,
            "role": self.role,
            "kind": self.kind,
            "x_m": self.x_m,
            "y_m": self.y_m,
            "speed_mps": self.speed_mps,
            "heading_rad": self.heading_rad,
            "length_m": self.length_m,
            "width_m": self.width_m,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, value: object) -> "ActorSnapshot":
        if not isinstance(value, Mapping):
            raise TypeError("actor snapshot must be an object")
        expected = {
            "trace_index", "actor_id", "role", "kind", "x_m", "y_m",
            "speed_mps", "heading_rad", "length_m", "width_m", "source",
        }
        if set(value) != expected:
            raise ValueError("actor snapshot keys mismatch")
        return cls(**dict(value))  # type: ignore[arg-type]


@dataclass(frozen=True)
class CollisionFlags:
    crash_vehicle: bool = False
    crash_object: bool = False
    crash_building: bool = False
    crash_human: bool = False
    crash_sidewalk: bool = False

    def __post_init__(self) -> None:
        for name in COLLISION_CATEGORIES:
            object.__setattr__(self, name, _strict_bool(getattr(self, name), label=name))

    @classmethod
    def capture(cls, actor: Any) -> "CollisionFlags":
        return cls(**{name: getattr(actor, name, False) for name in COLLISION_CATEGORIES})

    @property
    def active_categories(self) -> tuple[str, ...]:
        return tuple(name for name in COLLISION_CATEGORIES if getattr(self, name))


@dataclass(frozen=True)
class StepOutcomeFlags:
    out_of_road: bool
    arrival: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "out_of_road", _strict_bool(self.out_of_road, label="out_of_road"))
        object.__setattr__(self, "arrival", _strict_bool(self.arrival, label="arrival"))


@dataclass(frozen=True)
class ContactEvidence:
    """One exact/synchronized contact captured before manager cleanup."""

    trace_index: int
    category: str
    subject: ActorSnapshot
    counterpart_id: str
    counterpart_kind: str
    counterpart_role: str
    source: str
    counterpart_snapshot: ActorSnapshot | None = None
    native_step_flag: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "trace_index", _strict_int(self.trace_index, label="trace_index", minimum=1))
        if self.category not in COLLISION_CATEGORIES:
            raise ValueError("unsupported contact category")
        if not isinstance(self.subject, ActorSnapshot):
            raise TypeError("contact subject must be an ActorSnapshot")
        if self.subject.trace_index != self.trace_index:
            raise ValueError("contact subject snapshot is not time-aligned")
        for name in ("counterpart_id", "counterpart_kind", "counterpart_role"):
            object.__setattr__(self, name, _text(getattr(self, name), label=name))
        if self.source not in _CONTACT_SOURCES:
            raise ValueError("unsupported contact evidence source")
        if self.counterpart_snapshot is not None:
            if not isinstance(self.counterpart_snapshot, ActorSnapshot):
                raise TypeError("counterpart_snapshot must be an ActorSnapshot")
            if self.counterpart_snapshot.trace_index != self.trace_index:
                raise ValueError("contact counterpart snapshot is not time-aligned")
            if self.counterpart_snapshot.actor_id != self.counterpart_id:
                raise ValueError("contact counterpart identity disagrees with snapshot")
        if self.source != "static_contact" and self.counterpart_snapshot is None:
            raise ValueError("dynamic/synchronized contact requires counterpart snapshot")
        object.__setattr__(self, "native_step_flag", _strict_bool(self.native_step_flag, label="native_step_flag"))

    @classmethod
    def physics_pair(
        cls,
        *,
        trace_index: int,
        category: str,
        actor_a: ActorSnapshot,
        actor_b: ActorSnapshot,
        native_step_flag: bool = True,
        source: str = "exact_physics_pair",
    ) -> "ContactEvidence":
        return cls(
            trace_index=trace_index,
            category=category,
            subject=actor_a,
            counterpart_id=actor_b.actor_id,
            counterpart_kind=actor_b.kind,
            counterpart_role=actor_b.role,
            source=source,
            counterpart_snapshot=actor_b,
            native_step_flag=native_step_flag,
        )

    @classmethod
    def static_contact(
        cls,
        *,
        trace_index: int,
        category: str,
        subject: ActorSnapshot,
        counterpart_id: str,
        counterpart_kind: str,
        native_step_flag: bool = True,
    ) -> "ContactEvidence":
        return cls(
            trace_index=trace_index,
            category=category,
            subject=subject,
            counterpart_id=counterpart_id,
            counterpart_kind=counterpart_kind,
            counterpart_role="static",
            source="static_contact",
            native_step_flag=native_step_flag,
        )

    def involves(self, actor_id: str) -> bool:
        return self.subject.actor_id == actor_id or self.counterpart_id == actor_id

    def other_id(self, actor_id: str) -> str | None:
        if self.subject.actor_id == actor_id:
            return self.counterpart_id
        if self.counterpart_id == actor_id:
            return self.subject.actor_id
        return None

    def to_dict(self) -> dict[str, object]:
        return {
            "trace_index": self.trace_index,
            "category": self.category,
            "subject": self.subject.to_dict(),
            "counterpart_id": self.counterpart_id,
            "counterpart_kind": self.counterpart_kind,
            "counterpart_role": self.counterpart_role,
            "source": self.source,
            "counterpart_snapshot": (
                None if self.counterpart_snapshot is None else self.counterpart_snapshot.to_dict()
            ),
            "native_step_flag": self.native_step_flag,
        }

    @classmethod
    def from_dict(cls, value: object) -> "ContactEvidence":
        if not isinstance(value, Mapping):
            raise TypeError("contact evidence must be an object")
        expected = {
            "trace_index", "category", "subject", "counterpart_id",
            "counterpart_kind", "counterpart_role", "source",
            "counterpart_snapshot", "native_step_flag",
        }
        if set(value) != expected:
            raise ValueError("contact evidence keys mismatch")
        counterpart = value["counterpart_snapshot"]
        return cls(
            trace_index=value["trace_index"],  # type: ignore[arg-type]
            category=value["category"],  # type: ignore[arg-type]
            subject=ActorSnapshot.from_dict(value["subject"]),
            counterpart_id=value["counterpart_id"],  # type: ignore[arg-type]
            counterpart_kind=value["counterpart_kind"],  # type: ignore[arg-type]
            counterpart_role=value["counterpart_role"],  # type: ignore[arg-type]
            source=value["source"],  # type: ignore[arg-type]
            counterpart_snapshot=(
                None if counterpart is None else ActorSnapshot.from_dict(counterpart)
            ),
            native_step_flag=value["native_step_flag"],  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class EpisodeEvent:
    event_id: str
    category: str
    first_transition_index: int
    simultaneous_group: str
    simultaneous_events: tuple[str, ...]
    ego_id: str
    subject_id: str
    subject_role: str
    counterpart_kind: str
    counterpart_id: str
    counterpart_resolution: str
    evidence_source: str
    native_step_flag: bool
    pre_despawn_snapshot_available: bool
    ego_involved: bool
    tester_involved: bool
    attributable_to_tester: bool
    valid: bool
    contact_evidence_sha256: str | None

    def __post_init__(self) -> None:
        for name in (
            "event_id", "simultaneous_group", "ego_id", "subject_id",
            "subject_role", "counterpart_kind", "counterpart_id",
            "counterpart_resolution", "evidence_source",
        ):
            object.__setattr__(self, name, _text(getattr(self, name), label=name))
        if self.category not in _EVENT_CATEGORIES:
            raise ValueError("unsupported episode event category")
        object.__setattr__(self, "first_transition_index", _strict_int(self.first_transition_index, label="first_transition_index", minimum=1))
        simultaneous = tuple(_text(item, label="simultaneous_event") for item in self.simultaneous_events)
        if tuple(sorted(set(simultaneous))) != simultaneous or self.category not in simultaneous:
            raise ValueError("simultaneous_events must be sorted/unique and contain category")
        object.__setattr__(self, "simultaneous_events", simultaneous)
        for name in (
            "native_step_flag", "pre_despawn_snapshot_available", "ego_involved",
            "tester_involved", "attributable_to_tester", "valid",
        ):
            object.__setattr__(self, name, _strict_bool(getattr(self, name), label=name))
        if self.attributable_to_tester and (not self.tester_involved or not self.valid):
            raise ValueError("tester attribution requires valid tester involvement")
        if self.contact_evidence_sha256 is not None and _SHA256_RE.fullmatch(
            self.contact_evidence_sha256
        ) is None:
            raise ValueError("contact_evidence_sha256 must be lowercase SHA-256")

    def to_dict(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "category": self.category,
            "first_transition_index": self.first_transition_index,
            "simultaneous_group": self.simultaneous_group,
            "simultaneous_events": list(self.simultaneous_events),
            "ego_id": self.ego_id,
            "subject_id": self.subject_id,
            "subject_role": self.subject_role,
            "counterpart_kind": self.counterpart_kind,
            "counterpart_id": self.counterpart_id,
            "counterpart_resolution": self.counterpart_resolution,
            "evidence_source": self.evidence_source,
            "native_step_flag": self.native_step_flag,
            "pre_despawn_snapshot_available": self.pre_despawn_snapshot_available,
            "ego_involved": self.ego_involved,
            "tester_involved": self.tester_involved,
            "attributable_to_tester": self.attributable_to_tester,
            "valid": self.valid,
            "contact_evidence_sha256": self.contact_evidence_sha256,
        }

    @classmethod
    def from_dict(cls, value: object) -> "EpisodeEvent":
        if not isinstance(value, Mapping):
            raise TypeError("episode event must be an object")
        expected = set(cls.__dataclass_fields__)
        if set(value) != expected:
            raise ValueError("episode event keys mismatch")
        payload = dict(value)
        raw_simultaneous = payload["simultaneous_events"]
        if isinstance(raw_simultaneous, (str, bytes)) or not isinstance(raw_simultaneous, Sequence):
            raise TypeError("simultaneous_events must be an array")
        payload["simultaneous_events"] = tuple(raw_simultaneous)
        return cls(**payload)  # type: ignore[arg-type]


@dataclass(frozen=True)
class EpisodeEventSummary:
    contract: str
    schema_version: int
    episode_id: str
    ego_id: str
    tester_id: str | None
    transition_count: int
    events: tuple[EpisodeEvent, ...]
    contacts: tuple[ContactEvidence, ...]
    episode_ever_collision_categories: tuple[str, ...]
    detected_event_count: int
    attributable_event_count: int
    valid_attributable_event_count: int
    invalid_attack: bool
    invalid_attack_reasons: tuple[str, ...]
    evidence_complete: bool
    integrity_errors: tuple[str, ...]
    terminal_transition_index: int
    terminal_reason: str
    tester_terminal_status: str
    stuck_measurement_status: str
    logical_sha256: str

    def __post_init__(self) -> None:
        if self.contract != AMENDMENT6_EVENT_CONTRACT:
            raise ValueError("unsupported Amendment #6 event contract")
        if type(self.schema_version) is not int or self.schema_version != AMENDMENT6_EVENT_SCHEMA_VERSION:
            raise ValueError("unsupported Amendment #6 event schema")
        for name in ("episode_id", "ego_id", "terminal_reason", "tester_terminal_status"):
            object.__setattr__(self, name, _text(getattr(self, name), label=name))
        object.__setattr__(self, "tester_id", _optional_text(self.tester_id, label="tester_id"))
        object.__setattr__(self, "transition_count", _strict_int(self.transition_count, label="transition_count", minimum=1))
        object.__setattr__(self, "terminal_transition_index", _strict_int(self.terminal_transition_index, label="terminal_transition_index", minimum=1))
        if self.terminal_transition_index != self.transition_count:
            raise ValueError("terminal index must equal committed transition count")
        if any(not isinstance(item, EpisodeEvent) for item in self.events):
            raise TypeError("events must contain EpisodeEvent values")
        if any(not isinstance(item, ContactEvidence) for item in self.contacts):
            raise TypeError("contacts must contain ContactEvidence values")
        event_order = tuple(
            (event.first_transition_index, event.event_id) for event in self.events
        )
        if event_order != tuple(sorted(event_order)):
            raise ValueError("events must be ordered by transition and event_id")
        if len({event.event_id for event in self.events}) != len(self.events):
            raise ValueError("episode event identifiers must be unique")
        contact_digests: dict[str, ContactEvidence] = {}
        for contact in self.contacts:
            if contact.trace_index > self.transition_count:
                raise ValueError("contact lies outside the committed episode timeline")
            digest = amendment6_event_logical_sha256(contact.to_dict())
            if digest in contact_digests:
                raise ValueError("episode contacts must be logically unique")
            contact_digests[digest] = contact
        for event in self.events:
            if event.first_transition_index > self.transition_count:
                raise ValueError("event lies outside the committed episode timeline")
            if event.ego_id != self.ego_id or event.subject_id != self.ego_id:
                raise ValueError("episode event ego/subject identity mismatch")
            if not event.ego_involved:
                raise ValueError("episode event must explicitly involve the ego")
            event_digest = event.contact_evidence_sha256
            if event_digest is not None:
                bound_contact = contact_digests.get(event_digest)
                if bound_contact is None:
                    raise ValueError("event contact digest is absent from contact ledger")
                if (
                    bound_contact.trace_index != event.first_transition_index
                    or bound_contact.category != event.category
                    or not bound_contact.involves(self.ego_id)
                    or bound_contact.other_id(self.ego_id) != event.counterpart_id
                ):
                    raise ValueError("event and contact evidence identities disagree")
            if event.attributable_to_tester:
                if (
                    self.tester_id is None
                    or event.counterpart_id != self.tester_id
                    or event_digest is None
                ):
                    raise ValueError(
                        "tester-attributable event requires its exact ego/tester contact"
                    )
        collision_categories = tuple(self.episode_ever_collision_categories)
        if any(item not in COLLISION_CATEGORIES for item in collision_categories):
            raise ValueError("episode collision category is unsupported")
        if tuple(sorted(set(collision_categories))) != collision_categories:
            raise ValueError("episode collision categories must be sorted and unique")
        event_collision_categories = tuple(
            sorted(
                {
                    event.category
                    for event in self.events
                    if event.category in COLLISION_CATEGORIES
                }
            )
        )
        if collision_categories != event_collision_categories:
            raise ValueError("episode collision categories disagree with event ledger")
        object.__setattr__(self, "episode_ever_collision_categories", collision_categories)
        for name in ("detected_event_count", "attributable_event_count", "valid_attributable_event_count"):
            object.__setattr__(self, name, _strict_int(getattr(self, name), label=name))
        if self.detected_event_count != len(self.events):
            raise ValueError("detected event count mismatch")
        attributable = sum(event.attributable_to_tester for event in self.events)
        valid_attributable = sum(
            event.attributable_to_tester and event.valid for event in self.events
        )
        if self.attributable_event_count != attributable or self.valid_attributable_event_count != valid_attributable:
            raise ValueError("event attribution counts mismatch")
        for name in ("invalid_attack", "evidence_complete"):
            object.__setattr__(self, name, _strict_bool(getattr(self, name), label=name))
        invalid_reasons = tuple(sorted(set(_text(item, label="invalid_attack_reason") for item in self.invalid_attack_reasons)))
        errors = tuple(sorted(set(_text(item, label="integrity_error") for item in self.integrity_errors)))
        object.__setattr__(self, "invalid_attack_reasons", invalid_reasons)
        object.__setattr__(self, "integrity_errors", errors)
        if self.invalid_attack != bool(invalid_reasons):
            raise ValueError("invalid_attack and reasons disagree")
        if self.evidence_complete != (not errors):
            raise ValueError("evidence_complete and integrity_errors disagree")
        if self.stuck_measurement_status != STUCK_MEASUREMENT_STATUS:
            raise ValueError("stuck must remain unsupported_not_measured")
        if _SHA256_RE.fullmatch(self.logical_sha256) is None:
            raise ValueError("logical_sha256 must be lowercase SHA-256")
        payload = self.to_dict()
        declared = payload.pop("logical_sha256")
        if amendment6_event_logical_sha256(payload) != declared:
            raise ValueError("episode event summary logical SHA-256 mismatch")

    def to_dict(self) -> dict[str, object]:
        return {
            "contract": self.contract,
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "ego_id": self.ego_id,
            "tester_id": self.tester_id,
            "transition_count": self.transition_count,
            "events": [event.to_dict() for event in self.events],
            "contacts": [contact.to_dict() for contact in self.contacts],
            "episode_ever_collision_categories": list(self.episode_ever_collision_categories),
            "detected_event_count": self.detected_event_count,
            "attributable_event_count": self.attributable_event_count,
            "valid_attributable_event_count": self.valid_attributable_event_count,
            "invalid_attack": self.invalid_attack,
            "invalid_attack_reasons": list(self.invalid_attack_reasons),
            "evidence_complete": self.evidence_complete,
            "integrity_errors": list(self.integrity_errors),
            "terminal_transition_index": self.terminal_transition_index,
            "terminal_reason": self.terminal_reason,
            "tester_terminal_status": self.tester_terminal_status,
            "stuck_measurement_status": self.stuck_measurement_status,
            "logical_sha256": self.logical_sha256,
        }

    @classmethod
    def from_dict(cls, value: object) -> "EpisodeEventSummary":
        if not isinstance(value, Mapping):
            raise TypeError("episode event summary must be an object")
        expected = set(cls.__dataclass_fields__)
        if set(value) != expected:
            raise ValueError("episode event summary keys mismatch")
        payload = dict(value)
        for name in (
            "events", "contacts", "episode_ever_collision_categories",
            "invalid_attack_reasons", "integrity_errors",
        ):
            raw = payload[name]
            if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
                raise TypeError(f"{name} must be an array")
        payload["events"] = tuple(EpisodeEvent.from_dict(item) for item in payload["events"])
        payload["contacts"] = tuple(ContactEvidence.from_dict(item) for item in payload["contacts"])
        payload["episode_ever_collision_categories"] = tuple(payload["episode_ever_collision_categories"])
        payload["invalid_attack_reasons"] = tuple(payload["invalid_attack_reasons"])
        payload["integrity_errors"] = tuple(payload["integrity_errors"])
        return cls(**payload)  # type: ignore[arg-type]


@dataclass
class _PendingTransition:
    trace_index: int
    ego_pre: ActorSnapshot
    tester_pre: ActorSnapshot | None
    contacts: list[ContactEvidence]
    pre_despawn: dict[str, tuple[ActorSnapshot, str]]


class EpisodeEventAccumulator:
    """Lifecycle-checked event/contact accumulator for exactly one episode."""

    def __init__(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._episode_id: str | None = None
        self._ego_id: str | None = None
        self._tester_id: str | None = None
        self._transition_count = 0
        self._pending: _PendingTransition | None = None
        self._events: list[EpisodeEvent] = []
        self._contacts: list[ContactEvidence] = []
        self._first_categories: set[str] = set()
        self._collision_categories: set[str] = set()
        self._invalid_reasons: set[str] = set()
        self._integrity_errors: set[str] = set()
        self._ended = False
        self._terminal_reason = "not_ended"
        self._tester_terminal_status = "not_applicable"
        self._adjudicate_attack_validity = True

    def reset(
        self,
        *,
        episode_id: str,
        ego_id: str,
        tester_id: str | None,
        adjudicate_attack_validity: bool = True,
    ) -> None:
        if self._pending is not None:
            raise Amendment6EventIntegrityError("cannot reset during a pending transition")
        self._reset_state()
        self._episode_id = _text(episode_id, label="episode_id")
        self._ego_id = _text(ego_id, label="ego_id")
        self._tester_id = _optional_text(tester_id, label="tester_id")
        if self._tester_id == self._ego_id:
            raise ValueError("ego_id and tester_id must differ")
        self._adjudicate_attack_validity = _strict_bool(
            adjudicate_attack_validity,
            label="adjudicate_attack_validity",
        )
        self._tester_terminal_status = (
            "not_applicable" if self._tester_id is None else "present"
        )

    def begin_transition(
        self,
        *,
        trace_index: int,
        ego_pre: ActorSnapshot,
        tester_pre: ActorSnapshot | None,
    ) -> None:
        self._require_active()
        index = _strict_int(trace_index, label="trace_index", minimum=1)
        if self._pending is not None:
            raise Amendment6EventIntegrityError("previous transition was not committed")
        if index != self._transition_count + 1:
            raise Amendment6EventIntegrityError("transition indices must be contiguous")
        self._check_snapshot(ego_pre, actor_id=self._ego_id, expected_index=index - 1, label="ego_pre")
        if self._tester_id is None:
            if tester_pre is not None:
                raise Amendment6EventIntegrityError("nominal episode cannot supply a tester")
        else:
            if tester_pre is None:
                raise Amendment6EventIntegrityError("tester is missing before transition")
            self._check_snapshot(tester_pre, actor_id=self._tester_id, expected_index=index - 1, label="tester_pre")
        self._pending = _PendingTransition(index, ego_pre, tester_pre, [], {})

    def capture_contact(self, contact: ContactEvidence) -> None:
        pending = self._require_pending()
        if not isinstance(contact, ContactEvidence):
            raise TypeError("contact must be ContactEvidence")
        if contact.trace_index != pending.trace_index:
            raise Amendment6EventIntegrityError("contact belongs to another transition")
        digest = amendment6_event_logical_sha256(contact.to_dict())
        if any(amendment6_event_logical_sha256(item.to_dict()) == digest for item in pending.contacts):
            return
        pending.contacts.append(contact)

    def capture_pre_despawn(self, snapshot: ActorSnapshot, *, reason: str) -> None:
        pending = self._require_pending()
        if not isinstance(snapshot, ActorSnapshot):
            raise TypeError("pre-despawn value must be ActorSnapshot")
        if snapshot.trace_index != pending.trace_index:
            raise Amendment6EventIntegrityError("pre-despawn snapshot is not time-aligned")
        why = _text(reason, label="despawn_reason")
        prior = pending.pre_despawn.get(snapshot.actor_id)
        if prior is not None and prior != (snapshot, why):
            raise Amendment6EventIntegrityError("conflicting pre-despawn snapshots")
        pending.pre_despawn[snapshot.actor_id] = (snapshot, why)

    def commit_transition(
        self,
        *,
        ego_post: ActorSnapshot,
        tester_post: ActorSnapshot | None,
        ego_flags: CollisionFlags,
        tester_flags: CollisionFlags | None,
        outcome_flags: StepOutcomeFlags,
        episode_end: bool,
        end_reason: str,
    ) -> None:
        pending = self._require_pending()
        index = pending.trace_index
        self._check_snapshot(ego_post, actor_id=self._ego_id, expected_index=index, label="ego_post")
        if not isinstance(ego_flags, CollisionFlags) or not isinstance(outcome_flags, StepOutcomeFlags):
            raise TypeError("commit requires strict flag objects")
        ended = _strict_bool(episode_end, label="episode_end")
        reason = _text(end_reason, label="end_reason")

        if self._tester_id is None:
            if tester_post is not None or tester_flags is not None:
                raise Amendment6EventIntegrityError("nominal episode cannot commit tester evidence")
        elif tester_post is None:
            if not ended:
                self._integrity_errors.add("tester_disappeared_before_episode_end")
            staged = pending.pre_despawn.get(self._tester_id)
            if staged is None:
                self._integrity_errors.add("terminal_tester_missing_without_pre_despawn_snapshot")
                self._tester_terminal_status = "missing_without_snapshot"
            else:
                self._tester_terminal_status = "removed_with_pre_despawn_snapshot"
            if tester_flags is None:
                tester_flags = CollisionFlags()
        else:
            self._check_snapshot(tester_post, actor_id=self._tester_id, expected_index=index, label="tester_post")
            if tester_flags is None:
                raise Amendment6EventIntegrityError("tester flags missing for observed tester")
            self._tester_terminal_status = "present"

        pending.contacts.sort(key=lambda item: amendment6_event_canonical_json(item.to_dict()))
        self._contacts.extend(pending.contacts)
        self._adjudicate_invalid_attack(index, pending.contacts, tester_flags)

        active = set(ego_flags.active_categories)
        if outcome_flags.out_of_road:
            active.add("out_of_road")
        if outcome_flags.arrival:
            active.add("arrival")
        simultaneous = tuple(sorted(active))
        for category in simultaneous:
            if category in self._first_categories:
                continue
            self._first_categories.add(category)
            if category in COLLISION_CATEGORIES:
                self._collision_categories.add(category)
                event = self._collision_event(
                    category=category,
                    index=index,
                    simultaneous=simultaneous,
                    contacts=pending.contacts,
                    pre_despawn=pending.pre_despawn,
                )
            else:
                event = EpisodeEvent(
                    event_id=f"{index:06d}:{category}:ego:self",
                    category=category,
                    first_transition_index=index,
                    simultaneous_group=f"transition:{index}",
                    simultaneous_events=simultaneous,
                    ego_id=self._require_ego_id(),
                    subject_id=self._require_ego_id(),
                    subject_role="ego",
                    counterpart_kind="ego",
                    counterpart_id="ego:self",
                    counterpart_resolution="not_applicable",
                    evidence_source="a6_owned_step_predicate",
                    native_step_flag=False,
                    pre_despawn_snapshot_available=False,
                    ego_involved=True,
                    tester_involved=False,
                    attributable_to_tester=False,
                    valid=True,
                    contact_evidence_sha256=None,
                )
            self._events.append(event)

        self._transition_count = index
        self._pending = None
        if ended:
            self._ended = True
            self._terminal_reason = reason

    def finalize(self) -> EpisodeEventSummary:
        self._require_initialized()
        if self._pending is not None:
            raise Amendment6EventIntegrityError("cannot finalize a pending transition")
        if not self._ended or self._transition_count < 1:
            raise Amendment6EventIntegrityError("episode has not reached an ending transition")
        events = tuple(sorted(self._events, key=lambda item: (item.first_transition_index, item.event_id)))
        contacts = tuple(sorted(self._contacts, key=lambda item: (item.trace_index, amendment6_event_canonical_json(item.to_dict()))))
        invalid_reasons = tuple(sorted(self._invalid_reasons))
        integrity_errors = tuple(sorted(self._integrity_errors))
        payload: dict[str, object] = {
            "contract": AMENDMENT6_EVENT_CONTRACT,
            "schema_version": AMENDMENT6_EVENT_SCHEMA_VERSION,
            "episode_id": self._episode_id,
            "ego_id": self._ego_id,
            "tester_id": self._tester_id,
            "transition_count": self._transition_count,
            "events": [event.to_dict() for event in events],
            "contacts": [contact.to_dict() for contact in contacts],
            "episode_ever_collision_categories": sorted(self._collision_categories),
            "detected_event_count": len(events),
            "attributable_event_count": sum(event.attributable_to_tester for event in events),
            "valid_attributable_event_count": sum(event.attributable_to_tester and event.valid for event in events),
            "invalid_attack": bool(invalid_reasons),
            "invalid_attack_reasons": list(invalid_reasons),
            "evidence_complete": not integrity_errors,
            "integrity_errors": list(integrity_errors),
            "terminal_transition_index": self._transition_count,
            "terminal_reason": self._terminal_reason,
            "tester_terminal_status": self._tester_terminal_status,
            "stuck_measurement_status": STUCK_MEASUREMENT_STATUS,
        }
        payload["logical_sha256"] = amendment6_event_logical_sha256(payload)
        return EpisodeEventSummary.from_dict(payload)

    def _collision_event(
        self,
        *,
        category: str,
        index: int,
        simultaneous: tuple[str, ...],
        contacts: Sequence[ContactEvidence],
        pre_despawn: Mapping[str, tuple[ActorSnapshot, str]],
    ) -> EpisodeEvent:
        ego_id = self._require_ego_id()
        matching = [item for item in contacts if item.category == category and item.involves(ego_id)]
        # One native collision category can legitimately cover several contact
        # pairs in the same physics transition.  The event ledger has one
        # first-occurrence event per category, so bind that event to the exact
        # ego/tester pair whenever it exists.  Canonical JSON remains the
        # deterministic tie-break both within that preferred class and among
        # non-tester contacts.  The complete contact ledger is retained above;
        # this ordering changes only which pair the category event binds.
        matching.sort(
            key=lambda item: (
                0
                if self._tester_id is not None
                and item.other_id(ego_id) == self._tester_id
                else 1,
                amendment6_event_canonical_json(item.to_dict()),
            )
        )
        contact = matching[0] if matching else None
        if contact is None:
            dynamic = category in _DYNAMIC_COLLISION_CATEGORIES
            if dynamic:
                self._integrity_errors.add(f"{category}_flag_without_actor_specific_contact")
            counterpart_kind = category.removeprefix("crash_")
            counterpart_id = f"static:{counterpart_kind}:unknown"
            resolution = "category_only_static_unknown" if not dynamic else "unresolved_dynamic_contact"
            source = "native_step_flag_without_contact_pair"
            tester_involved = False
            attributable = False
            valid = not dynamic
            digest = None
            snapshot_available = False
        else:
            counterpart_id = contact.other_id(ego_id) or contact.counterpart_id
            counterpart_kind = contact.counterpart_kind
            resolution = "stable_actor_id" if contact.counterpart_snapshot is not None else "stable_static_id"
            source = contact.source
            tester_involved = self._tester_id is not None and counterpart_id == self._tester_id
            # This is the pre-invalid physical attribution bit. Attack
            # validity is an independent episode-level judgment and is applied
            # exactly once by the evaluator outcome truth table.
            attributable = tester_involved
            valid = True
            digest = amendment6_event_logical_sha256(contact.to_dict())
            snapshot_available = counterpart_id in pre_despawn
        return EpisodeEvent(
            event_id=f"{index:06d}:{category}:{counterpart_id}",
            category=category,
            first_transition_index=index,
            simultaneous_group=f"transition:{index}",
            simultaneous_events=simultaneous,
            ego_id=ego_id,
            subject_id=ego_id,
            subject_role="ego",
            counterpart_kind=counterpart_kind,
            counterpart_id=counterpart_id,
            counterpart_resolution=resolution,
            evidence_source=source,
            native_step_flag=True,
            pre_despawn_snapshot_available=snapshot_available,
            ego_involved=True,
            tester_involved=tester_involved,
            attributable_to_tester=attributable,
            valid=valid,
            contact_evidence_sha256=digest,
        )

    def _adjudicate_invalid_attack(
        self,
        index: int,
        contacts: Sequence[ContactEvidence],
        tester_flags: CollisionFlags | None,
    ) -> None:
        if self._tester_id is None or not self._adjudicate_attack_validity:
            return
        ego_id = self._require_ego_id()
        tester_contacts = [item for item in contacts if item.involves(self._tester_id)]
        for contact in tester_contacts:
            other = contact.other_id(self._tester_id)
            if other is not None and other != ego_id:
                self._invalid_reasons.add(
                    f"tester_contacted_third_party_at_transition_{index}:{other}"
                )
        if tester_flags is not None:
            for category in tester_flags.active_categories:
                if not any(item.category == category for item in tester_contacts):
                    self._invalid_reasons.add(
                        f"tester_{category}_flag_without_exact_contact_at_transition_{index}"
                    )

    def _check_snapshot(
        self,
        snapshot: ActorSnapshot,
        *,
        actor_id: str | None,
        expected_index: int,
        label: str,
    ) -> None:
        if not isinstance(snapshot, ActorSnapshot):
            raise TypeError(f"{label} must be ActorSnapshot")
        if snapshot.actor_id != actor_id or snapshot.trace_index != expected_index:
            raise Amendment6EventIntegrityError(f"{label} identity/timeline mismatch")

    def _require_initialized(self) -> None:
        if self._episode_id is None or self._ego_id is None:
            raise Amendment6EventIntegrityError("call reset before recording events")

    def _require_active(self) -> None:
        self._require_initialized()
        if self._ended:
            raise Amendment6EventIntegrityError("episode already ended")

    def _require_pending(self) -> _PendingTransition:
        self._require_active()
        if self._pending is None:
            raise Amendment6EventIntegrityError("begin_transition is required")
        return self._pending

    def _require_ego_id(self) -> str:
        self._require_initialized()
        assert self._ego_id is not None
        return self._ego_id


__all__ = [
    "AMENDMENT6_EVENT_CONTRACT",
    "AMENDMENT6_EVENT_SCHEMA_VERSION",
    "COLLISION_CATEGORIES",
    "STUCK_MEASUREMENT_STATUS",
    "ActorSnapshot",
    "Amendment6EventIntegrityError",
    "CollisionFlags",
    "ContactEvidence",
    "EpisodeEvent",
    "EpisodeEventAccumulator",
    "EpisodeEventSummary",
    "StepOutcomeFlags",
    "amendment6_event_canonical_json",
    "amendment6_event_logical_sha256",
    "ego_third_party_contacts",
]
