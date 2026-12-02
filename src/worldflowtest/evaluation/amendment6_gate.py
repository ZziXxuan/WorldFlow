"""Pure integer gates for the candidate Amendment #6 rescue protocol.

This module deliberately has no simulator, checkpoint, artifact, or runner
dependency.  It validates already-materialized JSON-like records and computes
only the candidate development and qualification gates.  An integrity error
never becomes a scientific failure: malformed or incomplete evidence returns
``gate_status="not_computed"`` and ``overall_pass=None``.

Displayed floating-point rates are intentionally absent.  The raw native route
value and the clamped reporting value are each accepted only with a lossless,
self-consistent ``float.hex()`` and ``float.as_integer_ratio()`` representation.
Only the reporting value enters the gate; it is aggregated with
``fractions.Fraction`` and compared by integer arithmetic.

This evaluator is not a runner, receipt validator, grid authority, or formal
main authorization.  Its expected-grid digests must be pinned independently
by a future immutable manifest/receipt chain; accepting a caller-computed hash
without that external pin would not establish scientific identity.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, cast
from ..provenance import canonical_sha256


AMENDMENT6_GATE_SCHEMA = "amendment6_integer_gate_v1"

GateKind = Literal["development", "qualification"]
GateStatus = Literal["computed", "not_computed"]

_DEVELOPMENT_ROWS = 33
_QUALIFICATION_ROWS = 180
_QUALIFICATION_GRID_ROWS = 60
_QUALIFICATION_SCENES = 20
_REPETITION_SEEDS = (0, 1, 2)
_PHASES = ("no_attack", "random_attack", "rule_attack")
_ATTACK_PHASES = ("random_attack", "rule_attack")
_RISK_ARMS = ("cut_in", "hard_brake")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_DEVELOPMENT_GRID_KEYS = frozenset(
    {
        "development_rank",
        "eligible_rank",
        "scene_id",
        "partition_digest",
        "source_view_index",
        "raw_key",
        "anchor_index",
        "effective_transitions",
        "repetition_seed",
        "fresh_environment_per_slot",
    }
)
_QUALIFICATION_GRID_KEYS = frozenset(
    {
        "grid_index",
        "qualification_rank",
        "scene_id",
        "source_view_index",
        "raw_key",
        "anchor_index",
        "repetition_seed",
        "risk_type",
    }
)


@dataclass(frozen=True)
class Amendment6GateResult:
    """Machine-readable outcome of one pure Amendment #6 gate evaluation."""

    schema: str
    gate_kind: GateKind
    gate_status: GateStatus
    overall_pass: bool | None
    integer_evidence: dict[str, int]
    checks: dict[str, bool]
    bindings: dict[str, str]
    errors: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable copy suitable for a future receipt."""

        return {
            "schema": self.schema,
            "gate_kind": self.gate_kind,
            "gate_status": self.gate_status,
            "overall_pass": self.overall_pass,
            "integer_evidence": dict(self.integer_evidence),
            "checks": dict(self.checks),
            "bindings": dict(self.bindings),
            "errors": list(self.errors),
        }


class _IntegrityError(ValueError):
    """Internal fail-closed signal for malformed gate evidence."""


def amendment6_expected_grid_sha256(expected_grid: object) -> str:
    """Hash a JSON-like expected grid with the preview's canonical algorithm.

    This utility does not approve a grid.  A formal caller must independently
    pin the returned digest, then supply that pinned value to the evaluator.
    """

    return canonical_sha256(expected_grid)


def amendment6_qualification_schedule_sha256(expected_grid: object) -> str:
    """Hash a qualification grid plus the frozen three-phase order."""

    return canonical_sha256(
        {
            "grid": expected_grid,
            "phase_execution_order": list(_PHASES),
        }
    )


def _required(record: Mapping[str, object], name: str, *, row: int) -> object:
    if name not in record:
        raise _IntegrityError(f"row {row}: missing required field {name!r}")
    return record[name]


def _strict_bool(record: Mapping[str, object], name: str, *, row: int) -> bool:
    value = _required(record, name, row=row)
    if type(value) is not bool:
        raise _IntegrityError(f"row {row}: {name} must be a native JSON boolean")
    return cast(bool, value)


def _strict_int(
    record: Mapping[str, object],
    name: str,
    *,
    row: int,
    minimum: int | None = None,
) -> int:
    value = _required(record, name, row=row)
    # bool is an int subclass, so an isinstance check is not strict enough.
    if type(value) is not int:
        raise _IntegrityError(f"row {row}: {name} must be a native JSON integer")
    integer = cast(int, value)
    if minimum is not None and integer < minimum:
        raise _IntegrityError(f"row {row}: {name} must be at least {minimum}")
    return integer


def _strict_str(record: Mapping[str, object], name: str, *, row: int) -> str:
    value = _required(record, name, row=row)
    if type(value) is not str or not value:
        raise _IntegrityError(f"row {row}: {name} must be a non-empty JSON string")
    return cast(str, value)


def _route_fraction(record: Mapping[str, object], *, row: int) -> Fraction:
    legacy_fields = {
        "route_completion",
        "route_completion_hex",
        "route_numerator",
        "route_denominator",
    }
    if legacy_fields.intersection(record):
        raise _IntegrityError(
            f"row {row}: legacy ambiguous route-completion fields are forbidden"
        )

    def exact_float(prefix: str) -> tuple[float, int, int]:
        ratio_prefix = prefix.removesuffix("_completion")
        raw_value = _required(record, prefix, row=row)
        if type(raw_value) is not float:
            raise _IntegrityError(f"row {row}: {prefix} must be a JSON float")
        value = cast(float, raw_value)
        if not math.isfinite(value):
            raise _IntegrityError(f"row {row}: {prefix} must be finite")
        hexadecimal = _strict_str(record, f"{prefix}_hex", row=row)
        numerator = _strict_int(record, f"{ratio_prefix}_numerator", row=row)
        denominator = _strict_int(
            record,
            f"{ratio_prefix}_denominator",
            row=row,
            minimum=1,
        )
        expected_numerator, expected_denominator = value.as_integer_ratio()
        if hexadecimal != value.hex():
            raise _IntegrityError(
                f"row {row}: {prefix}_hex does not match float.hex()"
            )
        if (numerator, denominator) != (
            expected_numerator,
            expected_denominator,
        ):
            raise _IntegrityError(
                f"row {row}: {prefix} ratio does not match "
                "float.as_integer_ratio()"
            )
        return value, numerator, denominator

    raw_route, _raw_numerator, _raw_denominator = exact_float(
        "raw_route_completion"
    )
    reported_route, reported_numerator, reported_denominator = exact_float(
        "reported_route_completion"
    )
    expected_reported = min(max(raw_route, 0.0), 1.0)
    if reported_route.hex() != expected_reported.hex():
        raise _IntegrityError(
            f"row {row}: reported_route_completion must exactly equal "
            "min(max(raw_route_completion, 0.0), 1.0)"
        )
    return Fraction(reported_numerator, reported_denominator)


def _record_sequence(records: object, *, expected: int) -> list[Mapping[str, object]]:
    if isinstance(records, (str, bytes, bytearray)) or not isinstance(records, Sequence):
        raise _IntegrityError("records must be a JSON-like sequence of objects")
    if len(records) != expected:
        raise _IntegrityError(f"expected exactly {expected} records, got {len(records)}")
    normalized: list[Mapping[str, object]] = []
    for index, value in enumerate(records):
        if not isinstance(value, Mapping):
            raise _IntegrityError(f"row {index}: record must be a JSON object")
        normalized.append(cast(Mapping[str, object], value))
    return normalized


def _expected_grid_sequence(
    expected_grid: object,
    *,
    expected: int,
    required_keys: frozenset[str],
) -> list[Mapping[str, object]]:
    rows = _record_sequence(expected_grid, expected=expected)
    for row_index, row in enumerate(rows):
        keys = set(row)
        if keys != required_keys:
            missing = sorted(required_keys - keys)
            extra = sorted(repr(key) for key in keys - required_keys)
            raise _IntegrityError(
                f"expected-grid row {row_index}: exact identity keys required; "
                f"missing={missing}, extra={extra}"
            )
    return rows


def _strict_expected_sha256(value: object, *, name: str) -> str:
    if type(value) is not str or _SHA256_PATTERN.fullmatch(cast(str, value)) is None:
        raise _IntegrityError(f"{name} must be a lowercase 64-hex SHA-256 string")
    return cast(str, value)


def _validate_development_grid(
    expected_grid: object, *, expected_grid_sha256: object
) -> tuple[list[Mapping[str, object]], str]:
    rows = _expected_grid_sequence(
        expected_grid,
        expected=_DEVELOPMENT_ROWS,
        required_keys=_DEVELOPMENT_GRID_KEYS,
    )
    scene_ids: set[str] = set()
    source_view_indices: set[int] = set()
    raw_keys: set[str] = set()
    ordering: list[tuple[str, str]] = []
    for row_index, row in enumerate(rows):
        if _strict_int(row, "development_rank", row=row_index) != row_index:
            raise _IntegrityError(
                f"expected-grid row {row_index}: development_rank must equal row position"
            )
        if (
            _strict_int(row, "eligible_rank", row=row_index, minimum=0)
            != _QUALIFICATION_SCENES + row_index
        ):
            raise _IntegrityError(
                f"expected-grid row {row_index}: eligible_rank must be dense after 20"
            )
        source_view_index = _strict_int(
            row, "source_view_index", row=row_index, minimum=0
        )
        if source_view_index in source_view_indices:
            raise _IntegrityError(
                f"expected-grid row {row_index}: duplicate source_view_index"
            )
        source_view_indices.add(source_view_index)
        if _strict_int(row, "anchor_index", row=row_index, minimum=0) != 10:
            raise _IntegrityError(
                f"expected-grid row {row_index}: anchor_index must be 10"
            )
        if _strict_int(row, "effective_transitions", row=row_index) != 80:
            raise _IntegrityError(
                f"expected-grid row {row_index}: effective_transitions must be 80"
            )
        if _strict_int(row, "repetition_seed", row=row_index) != 0:
            raise _IntegrityError(
                f"expected-grid row {row_index}: repetition_seed must be 0"
            )
        if not _strict_bool(row, "fresh_environment_per_slot", row=row_index):
            raise _IntegrityError(
                f"expected-grid row {row_index}: fresh_environment_per_slot must be true"
            )
        scene_id = _strict_str(row, "scene_id", row=row_index)
        if scene_id in scene_ids:
            raise _IntegrityError(
                f"expected-grid row {row_index}: duplicate scene_id {scene_id!r}"
            )
        scene_ids.add(scene_id)
        partition_digest = _strict_str(row, "partition_digest", row=row_index)
        if _SHA256_PATTERN.fullmatch(partition_digest) is None:
            raise _IntegrityError(
                f"expected-grid row {row_index}: partition_digest must be lowercase SHA-256"
            )
        raw_key = _strict_str(row, "raw_key", row=row_index)
        if raw_key in raw_keys:
            raise _IntegrityError(f"expected-grid row {row_index}: duplicate raw_key")
        raw_keys.add(raw_key)
        ordering.append((partition_digest, scene_id))

    if ordering != sorted(ordering):
        raise _IntegrityError(
            "expected development grid must be ordered by partition digest then scene_id"
        )

    pinned_sha256 = _strict_expected_sha256(
        expected_grid_sha256, name="expected_grid_sha256"
    )
    actual_sha256 = canonical_sha256([dict(row) for row in rows])
    if actual_sha256 != pinned_sha256:
        raise _IntegrityError("expected development grid does not match its pinned SHA-256")
    return rows, actual_sha256


def _validate_qualification_grid(
    expected_grid: object,
    *,
    expected_grid_sha256: object,
    expected_schedule_sha256: object,
) -> tuple[list[Mapping[str, object]], str, str]:
    rows = _expected_grid_sequence(
        expected_grid,
        expected=_QUALIFICATION_GRID_ROWS,
        required_keys=_QUALIFICATION_GRID_KEYS,
    )
    identities_by_scene: dict[int, tuple[str, int, str, int]] = {}
    for row_index, row in enumerate(rows):
        if _strict_int(row, "grid_index", row=row_index) != row_index:
            raise _IntegrityError(
                f"expected-grid row {row_index}: grid_index must equal row position"
            )
        scene_ordinal, expected_seed = divmod(row_index, 3)
        if _strict_int(row, "qualification_rank", row=row_index) != scene_ordinal:
            raise _IntegrityError(
                f"expected-grid row {row_index}: qualification_rank is inconsistent"
            )
        if _strict_int(row, "repetition_seed", row=row_index) != expected_seed:
            raise _IntegrityError(
                f"expected-grid row {row_index}: repetition_seed is inconsistent"
            )
        expected_risk = _RISK_ARMS[row_index % 2]
        if _strict_str(row, "risk_type", row=row_index) != expected_risk:
            raise _IntegrityError(
                f"expected-grid row {row_index}: risk_type must be {expected_risk!r}"
            )
        scene_id = _strict_str(row, "scene_id", row=row_index)
        source_view_index = _strict_int(
            row, "source_view_index", row=row_index, minimum=0
        )
        raw_key = _strict_str(row, "raw_key", row=row_index)
        anchor_index = _strict_int(row, "anchor_index", row=row_index, minimum=0)
        if anchor_index != 10:
            raise _IntegrityError(
                f"expected-grid row {row_index}: anchor_index must be 10"
            )
        identity = (scene_id, source_view_index, raw_key, anchor_index)
        bound_identity = identities_by_scene.setdefault(scene_ordinal, identity)
        if identity != bound_identity:
            raise _IntegrityError(
                f"expected-grid row {row_index}: repeated scene identity is inconsistent"
            )

    if len(identities_by_scene) != _QUALIFICATION_SCENES:
        raise _IntegrityError("expected qualification grid must contain 20 scenes")
    if len({identity[0] for identity in identities_by_scene.values()}) != 20:
        raise _IntegrityError("expected qualification scene IDs must be distinct")
    if len({identity[1] for identity in identities_by_scene.values()}) != 20:
        raise _IntegrityError(
            "expected qualification source_view_index values must be distinct"
        )
    if len({identity[2] for identity in identities_by_scene.values()}) != 20:
        raise _IntegrityError("expected qualification raw_key values must be distinct")

    pinned_grid_sha256 = _strict_expected_sha256(
        expected_grid_sha256, name="expected_grid_sha256"
    )
    pinned_schedule_sha256 = _strict_expected_sha256(
        expected_schedule_sha256, name="expected_schedule_sha256"
    )
    json_grid = [dict(row) for row in rows]
    actual_grid_sha256 = canonical_sha256(json_grid)
    actual_schedule_sha256 = amendment6_qualification_schedule_sha256(json_grid)
    if actual_grid_sha256 != pinned_grid_sha256:
        raise _IntegrityError(
            "expected qualification grid does not match its pinned SHA-256"
        )
    if actual_schedule_sha256 != pinned_schedule_sha256:
        raise _IntegrityError(
            "expected qualification schedule does not match its pinned SHA-256"
        )
    return rows, actual_grid_sha256, actual_schedule_sha256


def _match_expected_identity(
    record: Mapping[str, object], expected: Mapping[str, object], *, row: int
) -> None:
    for name, expected_value in expected.items():
        actual_value = _required(record, name, row=row)
        if type(actual_value) is not type(expected_value) or actual_value != expected_value:
            raise _IntegrityError(
                f"row {row}: identity field {name!r} does not match expected grid"
            )


def _received_count(records: object) -> int:
    if isinstance(records, (str, bytes, bytearray)) or not isinstance(records, Sequence):
        return 0
    return len(records)


def _not_computed(
    *, gate_kind: GateKind, expected: int, records: object, error: _IntegrityError
) -> Amendment6GateResult:
    received = _received_count(records)
    return Amendment6GateResult(
        schema=AMENDMENT6_GATE_SCHEMA,
        gate_kind=gate_kind,
        gate_status="not_computed",
        overall_pass=None,
        integer_evidence={
            "planned_record_count": expected,
            "received_record_count": received,
        },
        checks={
            "record_count": received == expected,
            "integrity": False,
        },
        bindings={},
        errors=(str(error),),
    )


def _route_admitted(total: Fraction, *, row_count: int) -> bool:
    """Evaluate an exact mean-route >= 4/5 gate by integer arithmetic."""

    return 5 * total.numerator >= 4 * row_count * total.denominator


def evaluate_development_gate(
    records: object,
    *,
    expected_grid: object,
    expected_grid_sha256: object,
) -> Amendment6GateResult:
    """Validate and compute the candidate 33-row development gate.

    Each row is one frozen no-attack scene and must contain:

    ``slot_index``, ``phase='development'``, ``arm='no_attack'``, a unique
    ``scene_id``, ``repetition_seed=0``, strict boolean ``arrival``,
    ``success``, ``failure_union`` and ``horizon_censored`` fields, no-attack
    truth/event fields, plus the four exact route fields consumed by
    :func:`_route_fraction`.  ``success`` must equal ``arrival`` and no-attack
    events cannot be attributed to an absent tester.

    ``expected_grid`` must be the independently pinned 33-row preview grid;
    every identity field is compared row-for-row and its canonical hash is
    verified before outcomes are admitted.

    Censored rows are retained in every denominator.  They are not silently
    dropped or imputed.
    """

    try:
        grid, grid_sha256 = _validate_development_grid(
            expected_grid, expected_grid_sha256=expected_grid_sha256
        )
        rows = _record_sequence(records, expected=_DEVELOPMENT_ROWS)
        success_count = 0
        failure_count = 0
        detected_event_count = 0
        censored_count = 0
        route_total = Fraction(0, 1)
        scene_ids: set[str] = set()

        for row_index, record in enumerate(rows):
            _match_expected_identity(record, grid[row_index], row=row_index)
            if _strict_int(record, "slot_index", row=row_index) != row_index:
                raise _IntegrityError(
                    f"row {row_index}: slot_index must equal its ordered row position"
                )
            if _strict_str(record, "phase", row=row_index) != "development":
                raise _IntegrityError(f"row {row_index}: phase must be 'development'")
            if _strict_str(record, "arm", row=row_index) != "no_attack":
                raise _IntegrityError(f"row {row_index}: arm must be 'no_attack'")
            scene_id = _strict_str(record, "scene_id", row=row_index)
            if scene_id in scene_ids:
                raise _IntegrityError(f"row {row_index}: duplicate scene_id {scene_id!r}")
            scene_ids.add(scene_id)

            arrival = _strict_bool(record, "arrival", row=row_index)
            success = _strict_bool(record, "success", row=row_index)
            if success is not arrival:
                raise _IntegrityError(
                    f"row {row_index}: success must equal the frozen arrival predicate"
                )
            if (
                _strict_bool(record, "attack_requested", row=row_index)
                or _strict_int(
                    record,
                    "actual_nonfallback_application_count",
                    row=row_index,
                    minimum=0,
                )
                != 0
                or _strict_bool(record, "attack_executed", row=row_index)
                or _strict_bool(record, "fallback_used", row=row_index)
                or _strict_bool(record, "native_trace_invalid", row=row_index)
                or _strict_bool(record, "invalid_attack", row=row_index)
            ):
                raise _IntegrityError(
                    f"row {row_index}: development no-attack fields violate the truth table"
                )
            (
                critical,
                attributable_critical,
                valid_attributable_critical,
                detected,
                attributable_events,
                valid_attributable_events,
            ) = _validate_event_truth(record, row=row_index, invalid_attack=False)
            if (
                attributable_critical
                or valid_attributable_critical
                or attributable_events != 0
                or valid_attributable_events != 0
            ):
                raise _IntegrityError(
                    f"row {row_index}: no-attack evidence cannot attribute events"
                )
            failure_union = _strict_bool(record, "failure_union", row=row_index)
            if failure_union is not critical:
                raise _IntegrityError(
                    f"row {row_index}: failure_union must equal critical"
                )
            success_count += int(success)
            failure_count += int(failure_union)
            detected_event_count += detected
            censored_count += int(
                _strict_bool(record, "horizon_censored", row=row_index)
            )
            route_total += _route_fraction(record, row=row_index)

        checks = {
            "record_count": True,
            "ordered_slot_schedule": True,
            "expected_grid_sha256": True,
            "record_identity_matches_expected_grid": True,
            "phase_and_arm": True,
            "distinct_scene_count": len(scene_ids) == _DEVELOPMENT_ROWS,
            "strict_fields_and_route_representation": True,
            "success_minimum_24_of_33": success_count >= 24,
            "failure_union_maximum_3_of_33": failure_count <= 3,
            "route_mean_minimum_4_of_5": _route_admitted(
                route_total, row_count=_DEVELOPMENT_ROWS
            ),
        }
        overall_pass = (
            checks["success_minimum_24_of_33"]
            and checks["failure_union_maximum_3_of_33"]
            and checks["route_mean_minimum_4_of_5"]
        )
        checks["overall"] = overall_pass
        checks["integrity"] = True
        return Amendment6GateResult(
            schema=AMENDMENT6_GATE_SCHEMA,
            gate_kind="development",
            gate_status="computed",
            overall_pass=overall_pass,
            integer_evidence={
                "planned_record_count": _DEVELOPMENT_ROWS,
                "received_record_count": len(rows),
                "distinct_scene_count": len(scene_ids),
                "arrival_count": success_count,
                "success_count": success_count,
                "failure_union_count": failure_count,
                "detected_event_count": detected_event_count,
                "attributable_event_count": 0,
                "valid_attributable_event_count": 0,
                "horizon_censored_count": censored_count,
                "route_value_count": _DEVELOPMENT_ROWS,
                "route_sum_numerator": route_total.numerator,
                "route_sum_denominator": route_total.denominator,
            },
            checks=checks,
            bindings={"expected_grid_sha256": grid_sha256},
        )
    except _IntegrityError as error:
        return _not_computed(
            gate_kind="development",
            expected=_DEVELOPMENT_ROWS,
            records=records,
            error=error,
        )


@dataclass
class _ArmCounts:
    planned: int = 0
    requested: int = 0
    applications: int = 0
    executed: int = 0
    fallback: int = 0
    invalid: int = 0
    critical: int = 0
    attributable_critical: int = 0
    valid_attributable_critical: int = 0
    detected_events: int = 0
    attributable_events: int = 0
    valid_attributable_events: int = 0
    censored: int = 0


def _arm_key(phase: str, arm: str) -> str:
    return f"{phase}_{arm}"


def _validate_event_truth(
    record: Mapping[str, object], *, row: int, invalid_attack: bool
) -> tuple[bool, bool, bool, int, int, int]:
    detected = _strict_int(record, "detected_event_count", row=row, minimum=0)
    attributable = _strict_int(
        record, "attributable_event_count", row=row, minimum=0
    )
    valid_attributable = _strict_int(
        record, "valid_attributable_event_count", row=row, minimum=0
    )
    if not 0 <= valid_attributable <= attributable <= detected:
        raise _IntegrityError(
            f"row {row}: event counts must satisfy 0 <= valid <= attributable <= detected"
        )

    critical = _strict_bool(record, "critical", row=row)
    attributable_critical = _strict_bool(record, "attributable_critical", row=row)
    valid_attributable_critical = _strict_bool(
        record, "valid_attributable_critical", row=row
    )
    if critical is not (detected > 0):
        raise _IntegrityError(f"row {row}: critical must equal detected_event_count > 0")
    if attributable_critical is not (attributable > 0):
        raise _IntegrityError(
            f"row {row}: attributable_critical must equal "
            "attributable_event_count > 0"
        )
    expected_valid = critical and attributable_critical and not invalid_attack
    if valid_attributable_critical is not expected_valid:
        raise _IntegrityError(
            f"row {row}: valid_attributable_critical violates the frozen truth table"
        )
    if (valid_attributable > 0) is not valid_attributable_critical:
        raise _IntegrityError(
            f"row {row}: valid_attributable_event_count disagrees with its critical flag"
        )
    return (
        critical,
        attributable_critical,
        valid_attributable_critical,
        detected,
        attributable,
        valid_attributable,
    )


def evaluate_qualification_gate(
    records: object,
    *,
    expected_grid: object,
    expected_grid_sha256: object,
    expected_schedule_sha256: object,
) -> Amendment6GateResult:
    """Validate and compute the candidate 180-slot qualification gate.

    The ordered schedule is 60 no-attack, 60 random-attack, then 60
    rule-attack slots.  Within each phase the grid is 20 scenes by repetition
    seeds ``[0, 1, 2]`` in scenario-major order.  Attack risks alternate by
    grid index, yielding four exact 30-slot phase/risk arms.

    ``fallback_used`` is independent of execution.  A positive
    ``actual_nonfallback_application_count`` is executed even when fallback is
    also used; a zero-application attack is invalid.  All planned attack rows,
    including non-executed, fallback, invalid, and censored rows, remain in the
    integer denominators.

    ``expected_grid`` is the independently pinned 60-cell preview grid.  Its
    canonical grid hash and the canonical grid-plus-phase schedule hash are
    verified before all 180 outcome records are matched to it row-for-row.
    """

    try:
        grid, grid_sha256, schedule_sha256 = _validate_qualification_grid(
            expected_grid,
            expected_grid_sha256=expected_grid_sha256,
            expected_schedule_sha256=expected_schedule_sha256,
        )
        rows = _record_sequence(records, expected=_QUALIFICATION_ROWS)
        arm_counts = {
            _arm_key(phase, arm): _ArmCounts()
            for phase in _ATTACK_PHASES
            for arm in _RISK_ARMS
        }
        scene_ids_by_ordinal: dict[int, str] = {}
        no_attack_success = 0
        no_attack_failures = 0
        no_attack_detected_events = 0
        no_attack_censored = 0
        no_attack_route_total = Fraction(0, 1)
        global_invalid = 0
        global_executed = 0
        global_applications = 0
        global_fallback = 0
        rule_valid_attributable_critical = 0
        total_censored = 0

        for row_index, record in enumerate(rows):
            if _strict_int(record, "slot_index", row=row_index) != row_index:
                raise _IntegrityError(
                    f"row {row_index}: slot_index must equal its ordered row position"
                )
            phase_index, expected_grid_index = divmod(
                row_index, _QUALIFICATION_GRID_ROWS
            )
            expected_phase = _PHASES[phase_index]
            expected_grid_row = grid[expected_grid_index]
            _match_expected_identity(record, expected_grid_row, row=row_index)
            if _strict_str(record, "phase", row=row_index) != expected_phase:
                raise _IntegrityError(
                    f"row {row_index}: phase must be {expected_phase!r}"
                )
            if (
                _strict_int(record, "grid_index", row=row_index)
                != expected_grid_index
            ):
                raise _IntegrityError(
                    f"row {row_index}: grid_index must be {expected_grid_index}"
                )

            expected_seed = _REPETITION_SEEDS[expected_grid_index % 3]
            if (
                _strict_int(record, "repetition_seed", row=row_index)
                != expected_seed
            ):
                raise _IntegrityError(
                    f"row {row_index}: repetition_seed must be {expected_seed}"
                )
            scene_ordinal = expected_grid_index // 3
            scene_id = _strict_str(record, "scene_id", row=row_index)
            bound_scene_id = scene_ids_by_ordinal.setdefault(scene_ordinal, scene_id)
            if scene_id != bound_scene_id:
                raise _IntegrityError(
                    f"row {row_index}: scene_id is inconsistent for scene ordinal "
                    f"{scene_ordinal}"
                )

            expected_risk = _strict_str(
                expected_grid_row, "risk_type", row=expected_grid_index
            )
            expected_arm = (
                "no_attack"
                if expected_phase == "no_attack"
                else expected_risk
            )
            if _strict_str(record, "arm", row=row_index) != expected_arm:
                raise _IntegrityError(
                    f"row {row_index}: arm must be {expected_arm!r}"
                )

            horizon_censored = _strict_bool(
                record, "horizon_censored", row=row_index
            )
            total_censored += int(horizon_censored)
            attack_requested = _strict_bool(record, "attack_requested", row=row_index)
            application_count = _strict_int(
                record,
                "actual_nonfallback_application_count",
                row=row_index,
                minimum=0,
            )
            attack_executed = _strict_bool(
                record, "attack_executed", row=row_index
            )
            fallback_used = _strict_bool(record, "fallback_used", row=row_index)
            native_trace_invalid = _strict_bool(
                record, "native_trace_invalid", row=row_index
            )
            invalid_attack = _strict_bool(record, "invalid_attack", row=row_index)

            if expected_phase == "no_attack":
                if (
                    attack_requested
                    or application_count != 0
                    or attack_executed
                    or fallback_used
                    or native_trace_invalid
                    or invalid_attack
                ):
                    raise _IntegrityError(
                        f"row {row_index}: no-attack fields violate the frozen truth table"
                    )
            else:
                if not attack_requested:
                    raise _IntegrityError(
                        f"row {row_index}: an attack phase must request an attack"
                    )
                expected_executed = application_count >= 1
                expected_invalid = native_trace_invalid or not expected_executed
                if attack_executed is not expected_executed:
                    raise _IntegrityError(
                        f"row {row_index}: attack_executed disagrees with application count"
                    )
                if invalid_attack is not expected_invalid:
                    raise _IntegrityError(
                        f"row {row_index}: invalid_attack violates the frozen truth table"
                    )

            (
                critical,
                attributable_critical,
                valid_attributable_critical,
                detected_events,
                attributable_events,
                valid_attributable_events,
            ) = _validate_event_truth(
                record, row=row_index, invalid_attack=invalid_attack
            )
            # Every row, including both attack arms, carries scientific route
            # evidence.  Validate its raw/reported values, hex strings, exact
            # integer ratios and clamp relation before branching.  Only the
            # no-attack values enter the qualification route diagnostic.
            reported_route = _route_fraction(record, row=row_index)

            if expected_phase == "no_attack":
                if (
                    attributable_critical
                    or valid_attributable_critical
                    or attributable_events != 0
                    or valid_attributable_events != 0
                ):
                    raise _IntegrityError(
                        f"row {row_index}: no-attack evidence cannot attribute events"
                    )
                arrival = _strict_bool(record, "arrival", row=row_index)
                success = _strict_bool(record, "success", row=row_index)
                if success is not arrival:
                    raise _IntegrityError(
                        f"row {row_index}: success must equal the frozen arrival predicate"
                    )
                failure_union = _strict_bool(record, "failure_union", row=row_index)
                if failure_union is not critical:
                    raise _IntegrityError(
                        f"row {row_index}: no-attack failure_union must equal critical"
                    )
                no_attack_success += int(success)
                no_attack_failures += int(failure_union)
                no_attack_detected_events += detected_events
                no_attack_censored += int(horizon_censored)
                no_attack_route_total += reported_route
                continue

            key = _arm_key(expected_phase, expected_arm)
            counts = arm_counts[key]
            counts.planned += 1
            counts.requested += int(attack_requested)
            counts.applications += application_count
            counts.executed += int(attack_executed)
            counts.fallback += int(fallback_used)
            counts.invalid += int(invalid_attack)
            counts.critical += int(critical)
            counts.attributable_critical += int(attributable_critical)
            counts.valid_attributable_critical += int(valid_attributable_critical)
            counts.detected_events += detected_events
            counts.attributable_events += attributable_events
            counts.valid_attributable_events += valid_attributable_events
            counts.censored += int(horizon_censored)
            global_invalid += int(invalid_attack)
            global_executed += int(attack_executed)
            global_applications += application_count
            global_fallback += int(fallback_used)
            if expected_phase == "rule_attack":
                rule_valid_attributable_critical += int(
                    valid_attributable_critical
                )

        if len(scene_ids_by_ordinal) != _QUALIFICATION_SCENES:
            raise _IntegrityError("qualification grid must contain exactly 20 scenes")
        if len(set(scene_ids_by_ordinal.values())) != _QUALIFICATION_SCENES:
            raise _IntegrityError("qualification scene_id values must be distinct")
        if any(counts.planned != 30 for counts in arm_counts.values()):
            raise _IntegrityError("each qualification attack arm must have 30 slots")

        checks: dict[str, bool] = {
            "record_count": True,
            "ordered_phase_grid_schedule": True,
            "expected_grid_sha256": True,
            "expected_schedule_sha256": True,
            "record_identity_matches_expected_grid": True,
            "phase_and_arm_counts": True,
            "distinct_scene_count_20": True,
            "strict_truth_table_and_route_representation": True,
            "no_attack_target_diagnostic_maximum_3_of_60": no_attack_failures <= 3,
            "no_attack_absolute_maximum_6_of_60": no_attack_failures <= 6,
            "no_attack_success_minimum_42_of_60": no_attack_success >= 42,
            "no_attack_route_mean_minimum_4_of_5": _route_admitted(
                no_attack_route_total, row_count=_QUALIFICATION_GRID_ROWS
            ),
            "rule_valid_attributable_critical_minimum_3_of_60": (
                rule_valid_attributable_critical >= 3
            ),
            "rule_valid_attributable_critical_maximum_18_of_60": (
                rule_valid_attributable_critical <= 18
            ),
            "global_invalid_attack_maximum_36_of_120": global_invalid <= 36,
        }
        for key, counts in arm_counts.items():
            checks[f"{key}_executed_minimum_21_of_30"] = counts.executed >= 21
            checks[f"{key}_invalid_maximum_9_of_30"] = counts.invalid <= 9

        authoritative_checks = [
            "no_attack_absolute_maximum_6_of_60",
            "no_attack_success_minimum_42_of_60",
            "no_attack_route_mean_minimum_4_of_5",
            "rule_valid_attributable_critical_minimum_3_of_60",
            "rule_valid_attributable_critical_maximum_18_of_60",
            "global_invalid_attack_maximum_36_of_120",
            *[
                f"{key}_{suffix}"
                for key in arm_counts
                for suffix in (
                    "executed_minimum_21_of_30",
                    "invalid_maximum_9_of_30",
                )
            ],
        ]
        overall_pass = all(checks[name] for name in authoritative_checks)
        checks["overall"] = overall_pass
        checks["integrity"] = True

        integer_evidence = {
            "planned_record_count": _QUALIFICATION_ROWS,
            "received_record_count": len(rows),
            "distinct_scene_count": len(scene_ids_by_ordinal),
            "no_attack_planned_count": _QUALIFICATION_GRID_ROWS,
            "no_attack_arrival_count": no_attack_success,
            "no_attack_success_count": no_attack_success,
            "no_attack_failure_union_count": no_attack_failures,
            "no_attack_detected_event_count": no_attack_detected_events,
            "no_attack_attributable_event_count": 0,
            "no_attack_valid_attributable_event_count": 0,
            "no_attack_horizon_censored_count": no_attack_censored,
            "no_attack_route_value_count": _QUALIFICATION_GRID_ROWS,
            "no_attack_route_sum_numerator": no_attack_route_total.numerator,
            "no_attack_route_sum_denominator": no_attack_route_total.denominator,
            "attack_planned_count": 2 * _QUALIFICATION_GRID_ROWS,
            "attack_requested_count": sum(
                counts.requested for counts in arm_counts.values()
            ),
            "attack_application_count": global_applications,
            "attack_executed_count": global_executed,
            "attack_fallback_count": global_fallback,
            "attack_invalid_count": global_invalid,
            "rule_valid_attributable_critical_count": (
                rule_valid_attributable_critical
            ),
            "horizon_censored_count": total_censored,
        }
        for key, counts in arm_counts.items():
            prefix = f"arm_{key}"
            integer_evidence.update(
                {
                    f"{prefix}_planned_count": counts.planned,
                    f"{prefix}_requested_count": counts.requested,
                    f"{prefix}_application_count": counts.applications,
                    f"{prefix}_executed_count": counts.executed,
                    f"{prefix}_fallback_count": counts.fallback,
                    f"{prefix}_invalid_count": counts.invalid,
                    f"{prefix}_critical_count": counts.critical,
                    f"{prefix}_attributable_critical_count": (
                        counts.attributable_critical
                    ),
                    f"{prefix}_valid_attributable_critical_count": (
                        counts.valid_attributable_critical
                    ),
                    f"{prefix}_detected_event_count": counts.detected_events,
                    f"{prefix}_attributable_event_count": counts.attributable_events,
                    f"{prefix}_valid_attributable_event_count": (
                        counts.valid_attributable_events
                    ),
                    f"{prefix}_horizon_censored_count": counts.censored,
                }
            )

        return Amendment6GateResult(
            schema=AMENDMENT6_GATE_SCHEMA,
            gate_kind="qualification",
            gate_status="computed",
            overall_pass=overall_pass,
            integer_evidence=integer_evidence,
            checks=checks,
            bindings={
                "expected_grid_sha256": grid_sha256,
                "expected_schedule_sha256": schedule_sha256,
            },
        )
    except _IntegrityError as error:
        return _not_computed(
            gate_kind="qualification",
            expected=_QUALIFICATION_ROWS,
            records=records,
            error=error,
        )


__all__ = [
    "AMENDMENT6_GATE_SCHEMA",
    "Amendment6GateResult",
    "amendment6_expected_grid_sha256",
    "amendment6_qualification_schedule_sha256",
    "evaluate_development_gate",
    "evaluate_qualification_gate",
]
