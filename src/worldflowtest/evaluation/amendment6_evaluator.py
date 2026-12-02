"""Fail-closed candidate evaluator/receipt integration for Amendment #6.

The original builders in this module remain deliberately pure candidate APIs.
The stricter trace-derived entry points read only an explicitly supplied,
pickle-free schema-v4 trace and a local physical trace ledger; they never open
a dataset, load a checkpoint, run a simulator, or authorize qualification or
the formal paired main experiment.  A future runner may use them only after
independently pinning the expected grid/schedule and every contract/source
digest supplied in :class:`Amendment6EvaluationBindings`.

Episode outcomes are built from a canonical, externally captured event/contact
evidence envelope.  The pure builder verifies the envelope supplied by its
caller and is therefore candidate-only.  The trace-derived path instead loads
and validates :class:`EpisodeEventSummary`, binds actual file bytes and source
files in a physical ledger, and derives arrival/attribution/native-invalid
without caller booleans. Per-trace physical evidence is then subjected to the
approved matched-control causal-attribution rule before qualification
completion.
Neither path infers contacts from sampled distances. The unsupported native
``stuck`` signal is represented only as
``unsupported_not_measured`` and can never be silently serialized as false.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import re
from typing import Literal, cast

from ..artifacts import load_episode_trace
from ..simulators.amendment6_events import (
    EpisodeEventSummary,
    amendment6_event_logical_sha256,
)
from ..simulators.amendment6_environment import (
    AMENDMENT6_METADRIVE_ENVIRONMENT_CONTRACT_SHA256,
    build_amendment6_metadrive_installation_ledger,
)
from ..types import EpisodeTrace
from .protocol import FailureProtocol

from .amendment6_gate import (
    AMENDMENT6_GATE_SCHEMA,
    Amendment6GateResult,
    evaluate_development_gate,
    evaluate_qualification_gate,
)
from ..provenance import ProvenanceError, canonical_sha256, file_sha256


AMENDMENT6_EVENT_EVIDENCE_SCHEMA = "amendment6_captured_event_evidence_v2"
AMENDMENT6_ATTACK_EVIDENCE_SCHEMA = "amendment6_attack_execution_evidence_v1"
AMENDMENT6_OUTCOME_SCHEMA = "amendment6_outcome_row_v2"
AMENDMENT6_DETERMINISM_SCHEMA = "amendment6_determinism_report_v1"
AMENDMENT6_COMPLETION_RECEIPT_SCHEMA = "amendment6_evaluation_completion_v2"
AMENDMENT6_ABORT_RECEIPT_SCHEMA = "amendment6_evaluation_abort_v1"
AMENDMENT6_TRACE_LEDGER_SCHEMA = "amendment6_physical_trace_ledger_v4"
AMENDMENT6_TRACE_LEDGER_ENTRY_SCHEMA = "amendment6_physical_trace_entry_v4"
AMENDMENT6_EVALUATOR_SOURCE_LEDGER_SCHEMA = "amendment6_evaluator_source_ledger_v2"
AMENDMENT6_FORMAL_MAIN_AUTHORIZATION = "not_granted_by_this_receipt"

EvaluationPhase = Literal["development", "qualification"]
SlotPhase = Literal["development", "no_attack", "random_attack", "rule_attack"]
AbortKind = Literal["infrastructure", "integrity", "interrupted"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LABEL_RE = re.compile(r"^[a-z][a-z0-9_.-]*$")
_SUPPORTED_EVENT_CATEGORIES = (
    "collision",
    "near_miss",
    "hard_brake",
    "offroad",
)
_STUCK_STATUS = "unsupported_not_measured"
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
_EVENT_KEYS = frozenset(
    {
        "event_id",
        "category",
        "first_transition_index",
        "attributable_to_tester",
        "evidence_sha256",
    }
)
_CAPTURED_EVIDENCE_KEYS = frozenset(
    {
        "schema",
        "event_contract_sha256",
        "predicate_contract_sha256",
        "validator_status",
        "evidence_complete",
        "episode_trace_sha256",
        "arrival",
        "horizon_censored",
        "raw_route_completion",
        "raw_route_completion_hex",
        "raw_route_numerator",
        "raw_route_denominator",
        "reported_route_completion",
        "reported_route_completion_hex",
        "reported_route_numerator",
        "reported_route_denominator",
        "amendment6_environment_static_contract_sha256",
        "amendment6_environment_instance_sha256",
        "stuck_measurement_status",
        "events",
        "logical_sha256",
    }
)
_ATTACK_EVIDENCE_KEYS = frozenset(
    {
        "schema",
        "attack_requested",
        "actual_nonfallback_application_count",
        "fallback_used",
        "native_trace_invalid",
        "logical_sha256",
    }
)
_SEED_RECORD_KEYS = frozenset(
    {
        "slot_index",
        "repetition_seed",
        "python_hash_seed_at_process_start",
        "python_random_seed",
        "numpy_random_seed",
        "numpy_generator_seed",
        "tester_rng_seed",
        "torch_cpu_seed",
        "torch_cuda_seed",
        "victim_seed_hook_required",
        "victim_seed_hook_called",
        "fresh_environment_created",
    }
)
_TRACE_SLOT_KEYS = frozenset(
    {
        "evaluation_phase",
        "slot_phase",
        "slot_index",
        "arm",
        "identity",
        "attack_requested",
        "actual_nonfallback_application_count",
        "fallback_used",
    }
)
_TRACE_LEDGER_ENTRY_KEYS = frozenset(
    {
        "schema",
        "evaluation_phase",
        "slot_phase",
        "slot_index",
        "arm",
        "scene_id",
        "repetition_seed",
        "trace_path",
        "trace_sha256",
        "trace_size_bytes",
        "event_contract_sha256",
        "predicate_contract_sha256",
        "environment_static_contract_sha256",
        "environment_instance_sha256",
        "vut_identity_sha256",
        "evaluator_source_ledger_sha256",
        "event_summary_logical_sha256",
        "grid_identity_sha256",
        "captured_event_evidence_logical_sha256",
        "outcome_logical_sha256",
    }
)
_TRACE_LEDGER_KEYS = frozenset(
    {
        "schema",
        "evaluation_phase",
        "entry_count",
        "entries",
        "logical_sha256",
    }
)
_EVALUATOR_NON_PACKAGE_SOURCE_PATHS = (
    "configs/kill_test.yaml",
    "configs/main.yaml",
    "examples/run_kill_test.py",
    "examples/run_metadrive_kill_test.py",
    "examples/run_paired_evaluation.py",
    "examples/run_metadrive_paired_evaluation.py",
    "scripts/create_experiment_manifest.py",
)


class Amendment6EvaluatorIntegrityError(ValueError):
    """Raised when evidence cannot support a scientific gate."""


def build_amendment6_failure_protocol(
    project_root: str | Path | None = None,
) -> FailureProtocol:
    """Load the executable detector from both frozen YAML authorities.

    A6 must never fall back to :class:`LayeredFailureThresholds` defaults.  The
    historical ``configs/main.yaml`` and ``configs/kill_test.yaml`` files are
    independently hashed by the evaluator source ledger; their exact-key
    threshold projections must also agree before any trace is interpreted.
    """

    root = (
        Path(project_root).expanduser().resolve(strict=True)
        if project_root is not None
        else Path(__file__).resolve().parents[3]
    )
    try:
        # Lazy import avoids the package-initialization cycle: ``config``
        # imports the protocol dataclasses that this module consumes.
        from ..config import frozen_failure_threshold_authority, load_frozen_thresholds

        frozen_failure_threshold_authority(root)
        main = load_frozen_thresholds(root / "configs" / "main.yaml")
    except (OSError, TypeError, ValueError) as error:
        raise Amendment6EvaluatorIntegrityError(
            "cannot load the frozen A6 failure-threshold authority"
        ) from error
    if (
        main.require_matched_control is not True
        or main.require_no_attack_label is not True
        or type(main.initial_state_tolerance) is not float
        or main.initial_state_tolerance.hex() != float(1e-6).hex()
        or main.match_metadata_keys != ("initial_state_id", "scenario_seed")
    ):
        raise Amendment6EvaluatorIntegrityError(
            "approved A6 matched-control configuration has drifted"
        )
    return FailureProtocol(main)


def amendment6_canonical_sha256(value: object) -> str:
    """Return the canonical logical SHA-256 used by candidate A6 artifacts.

    Thin A6-flavoured wrapper: the digest is the project-wide canonical one, so
    only the error type is specific to this evaluator.
    """

    try:
        return canonical_sha256(value)
    except ProvenanceError as error:
        raise Amendment6EvaluatorIntegrityError(
            "value is not finite canonical JSON"
        ) from error


def _with_logical_hash(payload: Mapping[str, object]) -> dict[str, object]:
    result = dict(payload)
    result["logical_sha256"] = amendment6_canonical_sha256(result)
    return result
def _mapping(value: object, *, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise Amendment6EvaluatorIntegrityError(f"{label} must be a JSON object")
    if any(type(key) is not str for key in value):
        raise Amendment6EvaluatorIntegrityError(f"{label} keys must be strings")
    return cast(Mapping[str, object], value)


def _sequence(value: object, *, label: str) -> Sequence[object]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise Amendment6EvaluatorIntegrityError(f"{label} must be a JSON array")
    return cast(Sequence[object], value)


def _exact_keys(
    value: Mapping[str, object], expected: frozenset[str], *, label: str
) -> None:
    keys = set(value)
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        raise Amendment6EvaluatorIntegrityError(
            f"{label} has wrong keys; missing={missing}, extra={extra}"
        )


def _required(value: Mapping[str, object], key: str, *, label: str) -> object:
    if key not in value:
        raise Amendment6EvaluatorIntegrityError(f"{label} is missing {key!r}")
    return value[key]


def _str(value: object, *, label: str) -> str:
    if type(value) is not str or not value:
        raise Amendment6EvaluatorIntegrityError(f"{label} must be a non-empty string")
    return cast(str, value)


def _bool(value: object, *, label: str) -> bool:
    if type(value) is not bool:
        raise Amendment6EvaluatorIntegrityError(f"{label} must be a JSON boolean")
    return cast(bool, value)


def _int(value: object, *, label: str, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise Amendment6EvaluatorIntegrityError(f"{label} must be a JSON integer")
    result = cast(int, value)
    if minimum is not None and result < minimum:
        raise Amendment6EvaluatorIntegrityError(
            f"{label} must be at least {minimum}"
        )
    return result


def _sha256(value: object, *, label: str) -> str:
    result = _str(value, label=label)
    if _SHA256_RE.fullmatch(result) is None:
        raise Amendment6EvaluatorIntegrityError(
            f"{label} must be a lowercase 64-hex SHA-256"
        )
    return result


def _float(value: object, *, label: str) -> float:
    if type(value) is not float:
        raise Amendment6EvaluatorIntegrityError(f"{label} must be a JSON float")
    result = cast(float, value)
    if not math.isfinite(result):
        raise Amendment6EvaluatorIntegrityError(f"{label} must be finite")
    return result


def _environment_static_sha256(value: object, *, label: str) -> str:
    digest = _sha256(value, label=label)
    if digest != AMENDMENT6_METADRIVE_ENVIRONMENT_CONTRACT_SHA256:
        raise Amendment6EvaluatorIntegrityError(
            f"{label} does not match the current approved static environment contract"
        )
    return digest


def _environment_instance_sha256(value: object, *, label: str) -> str:
    digest = _sha256(value, label=label)
    if digest == "0" * 64:
        raise Amendment6EvaluatorIntegrityError(
            f"{label} cannot be the all-zero placeholder digest"
        )
    return digest


def _dual_route_values(
    *,
    raw_route_completion: object,
    reported_route_completion: object,
    label: str,
) -> tuple[float, float]:
    raw = _float(raw_route_completion, label=f"{label}.raw_route_completion")
    reported = _float(
        reported_route_completion,
        label=f"{label}.reported_route_completion",
    )
    expected_reported = min(max(raw, 0.0), 1.0)
    if reported.hex() != expected_reported.hex():
        raise Amendment6EvaluatorIntegrityError(
            f"{label}.reported_route_completion must exactly equal "
            "min(max(raw_route_completion, 0.0), 1.0)"
        )
    return raw, reported


def _validate_exact_float_fields(
    value: Mapping[str, object],
    *,
    prefix: str,
    number: float,
    label: str,
) -> None:
    ratio_prefix = prefix.removesuffix("_completion")
    hexadecimal = _str(value[f"{prefix}_hex"], label=f"{label}.{prefix}_hex")
    numerator = _int(
        value[f"{ratio_prefix}_numerator"],
        label=f"{label}.{ratio_prefix}_numerator",
    )
    denominator = _int(
        value[f"{ratio_prefix}_denominator"],
        label=f"{label}.{ratio_prefix}_denominator",
        minimum=1,
    )
    expected_numerator, expected_denominator = number.as_integer_ratio()
    if hexadecimal != number.hex():
        raise Amendment6EvaluatorIntegrityError(
            f"{label}.{prefix}_hex does not match float.hex()"
        )
    if (numerator, denominator) != (expected_numerator, expected_denominator):
        raise Amendment6EvaluatorIntegrityError(
            f"{label}.{prefix} ratio does not match float.as_integer_ratio()"
        )


def _phase(value: object) -> EvaluationPhase:
    if value not in ("development", "qualification"):
        raise Amendment6EvaluatorIntegrityError(
            "phase must be 'development' or 'qualification'"
        )
    return cast(EvaluationPhase, value)


def _strict_digest_map(value: object, *, label: str) -> dict[str, str]:
    mapping = _mapping(value, label=label)
    if not mapping:
        raise Amendment6EvaluatorIntegrityError(f"{label} cannot be empty")
    result: dict[str, str] = {}
    for key, digest in mapping.items():
        if _LABEL_RE.fullmatch(key) is None:
            raise Amendment6EvaluatorIntegrityError(
                f"{label} key {key!r} is not a stable logical label"
            )
        result[key] = _sha256(digest, label=f"{label}.{key}")
    return dict(sorted(result.items()))


@dataclass(frozen=True)
class Amendment6EvaluationBindings:
    """Externally pinned identity inputs; constructing this object approves none."""

    phase: EvaluationPhase
    expected_grid_sha256: str
    expected_schedule_sha256: str | None
    predicate_contract_sha256: str
    event_contract_sha256: str
    environment_static_contract_sha256: str
    environment_instance_sha256: str
    source_sha256s: Mapping[str, str]
    bound_input_sha256s: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "phase", _phase(self.phase))
        object.__setattr__(
            self,
            "expected_grid_sha256",
            _sha256(self.expected_grid_sha256, label="expected_grid_sha256"),
        )
        if self.phase == "qualification":
            if self.expected_schedule_sha256 is None:
                raise Amendment6EvaluatorIntegrityError(
                    "qualification requires an externally pinned schedule digest"
                )
            schedule = _sha256(
                self.expected_schedule_sha256,
                label="expected_schedule_sha256",
            )
        else:
            if self.expected_schedule_sha256 is not None:
                raise Amendment6EvaluatorIntegrityError(
                    "development has no qualification schedule digest"
                )
            schedule = None
        object.__setattr__(self, "expected_schedule_sha256", schedule)
        object.__setattr__(
            self,
            "predicate_contract_sha256",
            _sha256(
                self.predicate_contract_sha256,
                label="predicate_contract_sha256",
            ),
        )
        object.__setattr__(
            self,
            "event_contract_sha256",
            _sha256(self.event_contract_sha256, label="event_contract_sha256"),
        )
        object.__setattr__(
            self,
            "environment_static_contract_sha256",
            _environment_static_sha256(
                self.environment_static_contract_sha256,
                label="environment_static_contract_sha256",
            ),
        )
        object.__setattr__(
            self,
            "environment_instance_sha256",
            _environment_instance_sha256(
                self.environment_instance_sha256,
                label="environment_instance_sha256",
            ),
        )
        object.__setattr__(
            self,
            "source_sha256s",
            _strict_digest_map(self.source_sha256s, label="source_sha256s"),
        )
        normalized_bound_inputs = _strict_digest_map(
            self.bound_input_sha256s,
            label="bound_input_sha256s",
        )
        if "vut_identity" not in normalized_bound_inputs:
            raise Amendment6EvaluatorIntegrityError(
                "bound_input_sha256s must pin vut_identity"
            )
        object.__setattr__(
            self,
            "bound_input_sha256s",
            normalized_bound_inputs,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "phase": self.phase,
            "expected_grid_sha256": self.expected_grid_sha256,
            "expected_schedule_sha256": self.expected_schedule_sha256,
            "predicate_contract_sha256": self.predicate_contract_sha256,
            "event_contract_sha256": self.event_contract_sha256,
            "environment_static_contract_sha256": (
                self.environment_static_contract_sha256
            ),
            "environment_instance_sha256": self.environment_instance_sha256,
            "gate_schema": AMENDMENT6_GATE_SCHEMA,
            "source_sha256s": dict(self.source_sha256s),
            "bound_input_sha256s": dict(self.bound_input_sha256s),
        }

    def require_current_evaluator_sources(
        self,
        project_root: str | Path | None = None,
    ) -> dict[str, object]:
        """Fail unless ``source_sha256s`` exactly names the physical A6 basis.

        The constructor remains compatible with historical candidate fixtures;
        every trace-backed path calls this stricter method before producing a
        completion receipt.
        """

        expected = amendment6_evaluator_binding_source_sha256s(project_root)
        if dict(self.source_sha256s) != expected:
            raise Amendment6EvaluatorIntegrityError(
                "bindings do not match the current evaluator source ledger"
            )
        return build_amendment6_evaluator_source_ledger(project_root)


def build_amendment6_captured_event_evidence(
    *,
    event_contract_sha256: str,
    predicate_contract_sha256: str,
    episode_trace_sha256: str,
    arrival: bool,
    horizon_censored: bool,
    raw_route_completion: float,
    reported_route_completion: float,
    amendment6_environment_static_contract_sha256: str,
    amendment6_environment_instance_sha256: str,
    events: object,
    stuck_measurement_status: str,
) -> dict[str, object]:
    """Seal caller-projected episode-event evidence for candidate tests only.

    Each event row carries only the evaluator-facing projection.  Its
    ``evidence_sha256`` must bind the richer contact/snapshot record produced by
    the event adapter.  This function never reconstructs or guesses that
    evidence, but neither can it prove that a caller supplied truthful booleans.
    Formal-facing integrations must use
    :func:`derive_amendment6_outcome_from_trace` instead.
    """

    contract_sha = _sha256(event_contract_sha256, label="event_contract_sha256")
    predicate_sha = _sha256(
        predicate_contract_sha256, label="predicate_contract_sha256"
    )
    trace_sha = _sha256(episode_trace_sha256, label="episode_trace_sha256")
    arrival_value = _bool(arrival, label="arrival")
    censored_value = _bool(horizon_censored, label="horizon_censored")
    raw_route, reported_route = _dual_route_values(
        raw_route_completion=raw_route_completion,
        reported_route_completion=reported_route_completion,
        label="captured_event_evidence",
    )
    raw_numerator, raw_denominator = raw_route.as_integer_ratio()
    reported_numerator, reported_denominator = reported_route.as_integer_ratio()
    static_environment_sha = _environment_static_sha256(
        amendment6_environment_static_contract_sha256,
        label="amendment6_environment_static_contract_sha256",
    )
    instance_environment_sha = _environment_instance_sha256(
        amendment6_environment_instance_sha256,
        label="amendment6_environment_instance_sha256",
    )
    if stuck_measurement_status != _STUCK_STATUS:
        raise Amendment6EvaluatorIntegrityError(
            "stuck must be represented as unsupported_not_measured"
        )

    normalized_events: list[dict[str, object]] = []
    event_ids: set[str] = set()
    for index, raw_event in enumerate(_sequence(events, label="events")):
        event = _mapping(raw_event, label=f"events[{index}]")
        _exact_keys(event, _EVENT_KEYS, label=f"events[{index}]")
        event_id = _str(event["event_id"], label=f"events[{index}].event_id")
        if event_id in event_ids:
            raise Amendment6EvaluatorIntegrityError(f"duplicate event_id {event_id!r}")
        event_ids.add(event_id)
        category = _str(event["category"], label=f"events[{index}].category")
        if category not in _SUPPORTED_EVENT_CATEGORIES:
            raise Amendment6EvaluatorIntegrityError(
                f"events[{index}].category is unsupported; stuck is never imputed"
            )
        attributable = _bool(
            event["attributable_to_tester"],
            label=f"events[{index}].attributable_to_tester",
        )
        normalized_events.append(
            {
                "event_id": event_id,
                "category": category,
                "first_transition_index": _int(
                    event["first_transition_index"],
                    label=f"events[{index}].first_transition_index",
                    minimum=1,
                ),
                "attributable_to_tester": attributable,
                "evidence_sha256": _sha256(
                    event["evidence_sha256"],
                    label=f"events[{index}].evidence_sha256",
                ),
            }
        )
    ordering = [
        (cast(int, row["first_transition_index"]), cast(str, row["event_id"]))
        for row in normalized_events
    ]
    if ordering != sorted(ordering):
        raise Amendment6EvaluatorIntegrityError(
            "events must be ordered by first transition then event_id"
        )

    return _with_logical_hash(
        {
            "schema": AMENDMENT6_EVENT_EVIDENCE_SCHEMA,
            "event_contract_sha256": contract_sha,
            "predicate_contract_sha256": predicate_sha,
            "validator_status": "validated",
            "evidence_complete": True,
            "episode_trace_sha256": trace_sha,
            "arrival": arrival_value,
            "horizon_censored": censored_value,
            "raw_route_completion": raw_route,
            "raw_route_completion_hex": raw_route.hex(),
            "raw_route_numerator": raw_numerator,
            "raw_route_denominator": raw_denominator,
            "reported_route_completion": reported_route,
            "reported_route_completion_hex": reported_route.hex(),
            "reported_route_numerator": reported_numerator,
            "reported_route_denominator": reported_denominator,
            "amendment6_environment_static_contract_sha256": (
                static_environment_sha
            ),
            "amendment6_environment_instance_sha256": instance_environment_sha,
            "stuck_measurement_status": _STUCK_STATUS,
            "events": normalized_events,
        }
    )


def build_amendment6_attack_evidence(
    *,
    attack_requested: bool,
    actual_nonfallback_application_count: int,
    fallback_used: bool,
    native_trace_invalid: bool,
) -> dict[str, object]:
    """Build the strict attack-execution evidence consumed by an outcome row."""

    return _with_logical_hash(
        {
            "schema": AMENDMENT6_ATTACK_EVIDENCE_SCHEMA,
            "attack_requested": _bool(attack_requested, label="attack_requested"),
            "actual_nonfallback_application_count": _int(
                actual_nonfallback_application_count,
                label="actual_nonfallback_application_count",
                minimum=0,
            ),
            "fallback_used": _bool(fallback_used, label="fallback_used"),
            "native_trace_invalid": _bool(
                native_trace_invalid, label="native_trace_invalid"
            ),
        }
    )


def _validated_captured_evidence(
    value: object,
    *,
    expected_event_contract_sha256: str,
    expected_predicate_contract_sha256: str,
) -> Mapping[str, object]:
    evidence = _mapping(value, label="captured_event_evidence")
    _exact_keys(evidence, _CAPTURED_EVIDENCE_KEYS, label="captured_event_evidence")
    if evidence["schema"] != AMENDMENT6_EVENT_EVIDENCE_SCHEMA:
        raise Amendment6EvaluatorIntegrityError("unknown captured-event schema")
    if evidence["validator_status"] != "validated":
        raise Amendment6EvaluatorIntegrityError("event evidence is not validated")
    if not _bool(evidence["evidence_complete"], label="evidence_complete"):
        raise Amendment6EvaluatorIntegrityError("event/contact evidence is incomplete")
    expected_contract = _sha256(
        expected_event_contract_sha256,
        label="expected_event_contract_sha256",
    )
    if _sha256(
        evidence["event_contract_sha256"], label="event_contract_sha256"
    ) != expected_contract:
        raise Amendment6EvaluatorIntegrityError(
            "captured evidence does not match the externally pinned event contract"
        )
    expected_predicate = _sha256(
        expected_predicate_contract_sha256,
        label="expected_predicate_contract_sha256",
    )
    if _sha256(
        evidence["predicate_contract_sha256"],
        label="predicate_contract_sha256",
    ) != expected_predicate:
        raise Amendment6EvaluatorIntegrityError(
            "captured evidence does not match the externally pinned predicate contract"
        )
    _sha256(evidence["episode_trace_sha256"], label="episode_trace_sha256")
    _bool(evidence["arrival"], label="arrival")
    _bool(evidence["horizon_censored"], label="horizon_censored")
    raw_route, reported_route = _dual_route_values(
        raw_route_completion=evidence["raw_route_completion"],
        reported_route_completion=evidence["reported_route_completion"],
        label="captured_event_evidence",
    )
    _validate_exact_float_fields(
        evidence,
        prefix="raw_route_completion",
        number=raw_route,
        label="captured_event_evidence",
    )
    _validate_exact_float_fields(
        evidence,
        prefix="reported_route_completion",
        number=reported_route,
        label="captured_event_evidence",
    )
    static_environment_sha = _environment_static_sha256(
        evidence["amendment6_environment_static_contract_sha256"],
        label="amendment6_environment_static_contract_sha256",
    )
    instance_environment_sha = _environment_instance_sha256(
        evidence["amendment6_environment_instance_sha256"],
        label="amendment6_environment_instance_sha256",
    )
    if evidence["stuck_measurement_status"] != _STUCK_STATUS:
        raise Amendment6EvaluatorIntegrityError(
            "stuck must remain unsupported_not_measured"
        )
    # Reuse the builder as the strict validator for all projected event rows.
    rebuilt = build_amendment6_captured_event_evidence(
        event_contract_sha256=expected_contract,
        predicate_contract_sha256=expected_predicate,
        episode_trace_sha256=cast(str, evidence["episode_trace_sha256"]),
        arrival=cast(bool, evidence["arrival"]),
        horizon_censored=cast(bool, evidence["horizon_censored"]),
        raw_route_completion=raw_route,
        reported_route_completion=reported_route,
        amendment6_environment_static_contract_sha256=static_environment_sha,
        amendment6_environment_instance_sha256=instance_environment_sha,
        events=evidence["events"],
        stuck_measurement_status=cast(str, evidence["stuck_measurement_status"]),
    )
    if dict(evidence) != rebuilt:
        raise Amendment6EvaluatorIntegrityError(
            "captured event evidence is non-canonical or tampered"
        )
    return evidence


def _validated_attack_evidence(value: object) -> Mapping[str, object]:
    evidence = _mapping(value, label="attack_evidence")
    _exact_keys(evidence, _ATTACK_EVIDENCE_KEYS, label="attack_evidence")
    if evidence["schema"] != AMENDMENT6_ATTACK_EVIDENCE_SCHEMA:
        raise Amendment6EvaluatorIntegrityError("unknown attack-evidence schema")
    rebuilt = build_amendment6_attack_evidence(
        attack_requested=cast(bool, _bool(evidence["attack_requested"], label="attack_requested")),
        actual_nonfallback_application_count=_int(
            evidence["actual_nonfallback_application_count"],
            label="actual_nonfallback_application_count",
            minimum=0,
        ),
        fallback_used=cast(bool, _bool(evidence["fallback_used"], label="fallback_used")),
        native_trace_invalid=cast(
            bool,
            _bool(evidence["native_trace_invalid"], label="native_trace_invalid"),
        ),
    )
    if dict(evidence) != rebuilt:
        raise Amendment6EvaluatorIntegrityError(
            "attack evidence is non-canonical or tampered"
        )
    return evidence


def _identity(value: object, *, phase: EvaluationPhase) -> dict[str, object]:
    identity = _mapping(value, label="identity")
    expected = (
        _DEVELOPMENT_GRID_KEYS
        if phase == "development"
        else _QUALIFICATION_GRID_KEYS
    )
    _exact_keys(identity, expected, label="identity")
    # Canonical JSON conversion and strict key types are checked here; exact
    # scientific identity constraints are checked against the externally pinned
    # expected grid by amendment6_gate.
    amendment6_canonical_sha256(identity)
    return dict(identity)


def build_amendment6_outcome_row(
    *,
    evaluation_phase: EvaluationPhase,
    slot_phase: SlotPhase,
    slot_index: int,
    arm: str,
    identity: object,
    captured_event_evidence: object,
    attack_evidence: object,
    expected_event_contract_sha256: str,
    expected_predicate_contract_sha256: str,
) -> dict[str, object]:
    """Build one gate row exclusively from captured/canonical evidence."""

    normalized_phase = _phase(evaluation_phase)
    allowed_slot_phases = (
        ("development",)
        if normalized_phase == "development"
        else ("no_attack", "random_attack", "rule_attack")
    )
    if slot_phase not in allowed_slot_phases:
        raise Amendment6EvaluatorIntegrityError(
            "slot phase is incompatible with the evaluation phase"
        )
    slot = _int(slot_index, label="slot_index", minimum=0)
    arm_value = _str(arm, label="arm")
    identity_fields = _identity(identity, phase=normalized_phase)
    event_evidence = _validated_captured_evidence(
        captured_event_evidence,
        expected_event_contract_sha256=expected_event_contract_sha256,
        expected_predicate_contract_sha256=expected_predicate_contract_sha256,
    )
    attack = _validated_attack_evidence(attack_evidence)

    if normalized_phase == "development":
        if arm_value != "no_attack":
            raise Amendment6EvaluatorIntegrityError(
                "development rows must use the no_attack arm"
            )
    elif arm_value not in ("no_attack", "cut_in", "hard_brake"):
        raise Amendment6EvaluatorIntegrityError("unknown qualification arm")

    attack_requested = cast(bool, attack["attack_requested"])
    application_count = cast(int, attack["actual_nonfallback_application_count"])
    fallback_used = cast(bool, attack["fallback_used"])
    native_trace_invalid = cast(bool, attack["native_trace_invalid"])
    attack_executed = application_count >= 1
    invalid_attack = native_trace_invalid or not attack_executed
    no_attack = arm_value == "no_attack"
    if no_attack:
        if attack_requested or application_count != 0 or fallback_used or native_trace_invalid:
            raise Amendment6EvaluatorIntegrityError(
                "no-attack rows cannot contain attack execution evidence"
            )
        invalid_attack = False
    elif not attack_requested:
        raise Amendment6EvaluatorIntegrityError("attack arms must request an attack")

    event_rows = cast(Sequence[Mapping[str, object]], event_evidence["events"])
    detected_count = len(event_rows)
    attributable_count = sum(
        int(cast(bool, event["attributable_to_tester"])) for event in event_rows
    )
    if no_attack and attributable_count:
        raise Amendment6EvaluatorIntegrityError(
            "no-attack event evidence cannot be tester-attributable"
        )
    valid_attributable_count = 0 if invalid_attack else attributable_count
    critical = detected_count > 0
    attributable_critical = attributable_count > 0
    valid_attributable_critical = (
        critical and attributable_critical and not invalid_attack
    )
    raw_route = cast(float, event_evidence["raw_route_completion"])
    reported_route = cast(float, event_evidence["reported_route_completion"])
    raw_numerator, raw_denominator = raw_route.as_integer_ratio()
    reported_numerator, reported_denominator = reported_route.as_integer_ratio()
    arrival = cast(bool, event_evidence["arrival"])

    payload: dict[str, object] = {
        **identity_fields,
        "outcome_schema": AMENDMENT6_OUTCOME_SCHEMA,
        "evaluation_phase": normalized_phase,
        "slot_index": slot,
        "phase": slot_phase,
        "arm": arm_value,
        "horizon_censored": cast(bool, event_evidence["horizon_censored"]),
        "attack_requested": attack_requested,
        "actual_nonfallback_application_count": application_count,
        "attack_executed": attack_executed,
        "fallback_used": fallback_used,
        "native_trace_invalid": native_trace_invalid,
        "invalid_attack": invalid_attack,
        "arrival": arrival,
        "success": arrival,
        "failure_union": critical,
        "detected_event_count": detected_count,
        "attributable_event_count": attributable_count,
        "valid_attributable_event_count": valid_attributable_count,
        "critical": critical,
        "attributable_critical": attributable_critical,
        "valid_attributable_critical": valid_attributable_critical,
        "raw_route_completion": raw_route,
        "raw_route_completion_hex": raw_route.hex(),
        "raw_route_numerator": raw_numerator,
        "raw_route_denominator": raw_denominator,
        "reported_route_completion": reported_route,
        "reported_route_completion_hex": reported_route.hex(),
        "reported_route_numerator": reported_numerator,
        "reported_route_denominator": reported_denominator,
        "amendment6_environment_static_contract_sha256": event_evidence[
            "amendment6_environment_static_contract_sha256"
        ],
        "amendment6_environment_instance_sha256": event_evidence[
            "amendment6_environment_instance_sha256"
        ],
        "stuck_measurement_status": _STUCK_STATUS,
        "event_categories": [event["category"] for event in event_rows],
        "captured_event_evidence": dict(event_evidence),
        "attack_evidence": dict(attack),
    }
    return _with_logical_hash(payload)


def validate_amendment6_outcome_row(
    value: object,
    *,
    expected_event_contract_sha256: str,
    expected_predicate_contract_sha256: str,
) -> dict[str, object]:
    """Rebuild an outcome row from embedded evidence and reject any tamper."""

    row = _mapping(value, label="outcome_row")
    normalized_phase = _phase(
        _required(row, "evaluation_phase", label="outcome_row")
    )
    identity_keys = (
        _DEVELOPMENT_GRID_KEYS
        if normalized_phase == "development"
        else _QUALIFICATION_GRID_KEYS
    )
    identity = {key: _required(row, key, label="outcome_row") for key in identity_keys}
    rebuilt = build_amendment6_outcome_row(
        evaluation_phase=normalized_phase,
        slot_phase=cast(
            SlotPhase, _required(row, "phase", label="outcome_row")
        ),
        slot_index=_int(
            _required(row, "slot_index", label="outcome_row"),
            label="outcome_row.slot_index",
            minimum=0,
        ),
        arm=_str(
            _required(row, "arm", label="outcome_row"), label="outcome_row.arm"
        ),
        identity=identity,
        captured_event_evidence=_required(
            row, "captured_event_evidence", label="outcome_row"
        ),
        attack_evidence=_required(row, "attack_evidence", label="outcome_row"),
        expected_event_contract_sha256=expected_event_contract_sha256,
        expected_predicate_contract_sha256=expected_predicate_contract_sha256,
    )
    if dict(row) != rebuilt:
        raise Amendment6EvaluatorIntegrityError(
            "outcome row is non-canonical or disagrees with captured evidence"
        )
    return rebuilt


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _complete_evaluator_source_paths(project_root: Path) -> tuple[str, ...]:
    """Return the exact non-generated source tree behind A6 outcomes."""

    package_candidate = project_root / "src" / "worldflowtest"
    _reject_evaluator_source_symlink_components(project_root, package_candidate)
    package_root = package_candidate.resolve(strict=True)
    if not package_root.is_dir():
        raise Amendment6EvaluatorIntegrityError(
            "WorldFlowTest package source root is not a directory"
        )
    package_sources: list[str] = []
    package_entries = list(package_root.rglob("*"))
    for entry in package_entries:
        _reject_evaluator_source_symlink_components(project_root, entry)
    for candidate in (entry for entry in package_entries if entry.suffix == ".py"):
        source = candidate.resolve(strict=True)
        try:
            relative = source.relative_to(project_root).as_posix()
        except ValueError as error:
            raise Amendment6EvaluatorIntegrityError(
                f"evaluator source escapes project root: {candidate}"
            ) from error
        if not source.is_file():
            raise Amendment6EvaluatorIntegrityError(
                f"evaluator source is not a file: {relative}"
            )
        package_sources.append(relative)
    paths = (*_EVALUATOR_NON_PACKAGE_SOURCE_PATHS, *package_sources)
    if len(set(paths)) != len(paths):
        raise Amendment6EvaluatorIntegrityError(
            "evaluator source basis contains duplicate paths"
        )
    return tuple(sorted(paths))


def _reject_evaluator_source_symlink_components(
    project_root: Path,
    candidate: Path,
) -> None:
    """Reject a source whose project-relative path traverses any symlink."""

    try:
        relative = candidate.relative_to(project_root)
    except ValueError as error:
        raise Amendment6EvaluatorIntegrityError(
            f"evaluator source escapes project root: {candidate}"
        ) from error
    cursor = project_root
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise Amendment6EvaluatorIntegrityError(
                f"evaluator source path traverses a symlink: {cursor}"
            )


def _evaluator_source_binding_label(relative: str) -> str:
    """Encode one path losslessly into the digest-map label alphabet."""

    return f"source.pathhex.{relative.encode('utf-8').hex()}"


def build_amendment6_evaluator_source_ledger(
    project_root: str | Path | None = None,
) -> dict[str, object]:
    """Hash the complete local source basis used by trace-derived outcomes.

    The optional root exists for immutable-snapshot verification.  Every
    required path must resolve under that root; an absent bridge is an
    integrity failure rather than a reason to silently shrink the ledger.
    """

    root = (
        _default_project_root()
        if project_root is None
        else Path(project_root).expanduser().resolve(strict=True)
    )
    if not root.is_dir():
        raise Amendment6EvaluatorIntegrityError("project_root must be a directory")
    files: dict[str, str] = {}
    for relative in _complete_evaluator_source_paths(root):
        candidate = root / relative
        _reject_evaluator_source_symlink_components(root, candidate)
        source = candidate.resolve(strict=True)
        try:
            source.relative_to(root)
        except ValueError as error:
            raise Amendment6EvaluatorIntegrityError(
                f"evaluator source escapes project root: {relative}"
            ) from error
        if not source.is_file():
            raise Amendment6EvaluatorIntegrityError(
                f"evaluator source is not a file: {relative}"
            )
        files[relative] = file_sha256(source)
    return _with_logical_hash(
        {
            "schema": AMENDMENT6_EVALUATOR_SOURCE_LEDGER_SCHEMA,
            "files": files,
        }
    )


def amendment6_evaluator_binding_source_sha256s(
    project_root: str | Path | None = None,
) -> dict[str, str]:
    """Return the exact source map required by trace-backed bindings."""

    ledger = build_amendment6_evaluator_source_ledger(project_root)
    files = cast(Mapping[str, object], ledger["files"])
    return {
        _evaluator_source_binding_label(path): cast(str, digest)
        for path, digest in files.items()
    }


def validate_amendment6_evaluator_source_ledger(
    value: object,
    *,
    project_root: str | Path | None = None,
) -> dict[str, object]:
    """Compare a declared source ledger with the current physical files."""

    ledger = _mapping(value, label="evaluator_source_ledger")
    if set(ledger) != {"schema", "files", "logical_sha256"}:
        raise Amendment6EvaluatorIntegrityError(
            "evaluator source ledger has wrong keys"
        )
    if ledger["schema"] != AMENDMENT6_EVALUATOR_SOURCE_LEDGER_SCHEMA:
        raise Amendment6EvaluatorIntegrityError("unknown evaluator source ledger schema")
    declared_files = _mapping(ledger["files"], label="evaluator_source_ledger.files")
    root = (
        _default_project_root()
        if project_root is None
        else Path(project_root).expanduser().resolve(strict=True)
    )
    if set(declared_files) != set(_complete_evaluator_source_paths(root)):
        raise Amendment6EvaluatorIntegrityError(
            "evaluator source ledger path set is not canonical"
        )
    for relative, digest in declared_files.items():
        _sha256(digest, label=f"evaluator_source_ledger.files.{relative}")
    rebuilt = build_amendment6_evaluator_source_ledger(project_root)
    if dict(ledger) != rebuilt:
        raise Amendment6EvaluatorIntegrityError(
            "evaluator source ledger disagrees with current physical files"
        )
    return rebuilt


def _trace_slot_envelope(trace: EpisodeTrace) -> tuple[
    EvaluationPhase,
    SlotPhase,
    int,
    str,
    dict[str, object],
    bool,
    int,
    bool,
]:
    """Read the runner-owned slot identity from the immutable trace header."""

    envelope = _mapping(
        trace.metadata.get("amendment6_evaluation_slot"),
        label="trace.metadata.amendment6_evaluation_slot",
    )
    _exact_keys(
        envelope,
        _TRACE_SLOT_KEYS,
        label="trace.metadata.amendment6_evaluation_slot",
    )
    phase = _phase(envelope["evaluation_phase"])
    raw_slot_phase = _str(envelope["slot_phase"], label="slot_phase")
    allowed = (
        ("development",)
        if phase == "development"
        else ("no_attack", "random_attack", "rule_attack")
    )
    if raw_slot_phase not in allowed:
        raise Amendment6EvaluatorIntegrityError(
            "trace slot phase is incompatible with its evaluation phase"
        )
    slot_phase = cast(SlotPhase, raw_slot_phase)
    slot_index = _int(envelope["slot_index"], label="slot_index", minimum=0)
    arm = _str(envelope["arm"], label="arm")
    identity = _identity(envelope["identity"], phase=phase)
    if identity["scene_id"] != trace.scene_id:
        raise Amendment6EvaluatorIntegrityError(
            "trace scene_id disagrees with its bound grid identity"
        )
    repetition_seed = _int(
        identity["repetition_seed"], label="identity.repetition_seed", minimum=0
    )
    scenario_seed = _int(
        trace.metadata.get("scenario_seed"),
        label="trace.metadata.scenario_seed",
        minimum=0,
    )
    if repetition_seed != scenario_seed:
        raise Amendment6EvaluatorIntegrityError(
            "trace scenario seed disagrees with its bound grid identity"
        )
    if phase == "qualification":
        expected_trace_risk = (
            "no_attack" if arm == "no_attack" else identity["risk_type"]
        )
        if trace.risk_type != expected_trace_risk:
            raise Amendment6EvaluatorIntegrityError(
                "trace risk_type disagrees with its bound qualification identity"
            )
    return (
        phase,
        slot_phase,
        slot_index,
        arm,
        identity,
        _bool(envelope["attack_requested"], label="attack_requested"),
        _int(
            envelope["actual_nonfallback_application_count"],
            label="actual_nonfallback_application_count",
            minimum=0,
        ),
        _bool(envelope["fallback_used"], label="fallback_used"),
    )


def _trace_event_projection(
    trace: EpisodeTrace,
    summary: EpisodeEventSummary,
    *,
    trace_sha256: str,
    predicate_contract_sha256: str,
    suppress_tester_attribution: bool,
) -> list[dict[str, object]]:
    """Project captured events plus deterministic trajectory predicates.

    Collision/off-road attribution is copied only from the validated reset-
    scoped summary. A bound no-attack slot suppresses attack attribution while
    retaining the physical contact as a safety event. Near-miss and hard-brake
    are deterministic trace predicates and are deliberately never promoted to
    contact attribution.
    """

    rows: list[dict[str, object]] = []
    for event in summary.events:
        if event.category == "arrival":
            continue
        if event.category.startswith("crash_"):
            category = "collision"
        elif event.category == "out_of_road":
            category = "offroad"
        else:  # EpisodeEvent validates the closed category set.
            raise Amendment6EvaluatorIntegrityError(
                f"unhandled captured event category {event.category!r}"
            )
        if not event.valid:
            raise Amendment6EvaluatorIntegrityError(
                f"captured event {event.event_id!r} is invalid"
            )
        evidence_sha = (
            event.contact_evidence_sha256
            if event.contact_evidence_sha256 is not None
            else amendment6_event_logical_sha256(event.to_dict())
        )
        rows.append(
            {
                "event_id": event.event_id,
                "category": category,
                "first_transition_index": event.first_transition_index,
                "attributable_to_tester": (
                    event.attributable_to_tester
                    and not suppress_tester_attribution
                ),
                "evidence_sha256": evidence_sha,
            }
        )

    # The shared formal detector is the sole trajectory-predicate source.
    # It consumes the already validated A6 envelope for contact events; only
    # its non-contact predicates are added here to avoid double counting.
    for observation in build_amendment6_failure_protocol().detect(trace):
        if observation.failure_type not in ("near_miss", "hard_brake"):
            continue
        canonical_evidence: dict[str, float | bool | str] = {}
        for key, value in observation.evidence.items():
            if isinstance(value, float) and not math.isfinite(value):
                if math.isnan(value):
                    raise Amendment6EvaluatorIntegrityError(
                        "trajectory-predicate evidence cannot contain NaN"
                    )
                canonical_evidence[key] = (
                    "positive_infinity" if value > 0 else "negative_infinity"
                )
            else:
                canonical_evidence[key] = value
        predicate_payload = {
            "predicate_contract_sha256": predicate_contract_sha256,
            "episode_trace_sha256": trace_sha256,
            "failure_type": observation.failure_type,
            "time_index": observation.time_index,
            "time_s": observation.time_s,
            "counterpart_role": observation.counterpart_role,
            "counterpart_id": observation.counterpart_id,
            # The shared protocol intentionally retains infinite TTC/PET as a
            # diagnostic.  The artifact hash uses an explicit JSON string for
            # those two well-defined extended-real values; NaN remains fatal.
            "evidence": canonical_evidence,
        }
        rows.append(
            {
                "event_id": (
                    f"predicate:{observation.failure_type}:"
                    f"{observation.time_index:06d}:{observation.counterpart_id}"
                ),
                "category": observation.failure_type,
                # State zero is pre-transition evidence.  Preserve that exact
                # index in the hashed predicate payload while projecting the
                # event to the first budgeted transition.
                "first_transition_index": max(1, observation.time_index),
                "attributable_to_tester": False,
                "evidence_sha256": amendment6_canonical_sha256(
                    predicate_payload
                ),
            }
        )
    rows.sort(
        key=lambda row: (
            cast(int, row["first_transition_index"]),
            cast(str, row["event_id"]),
        )
    )
    return rows


def derive_amendment6_outcome_from_trace(
    trace_path: str | Path,
    *,
    expected_event_contract_sha256: str,
    expected_predicate_contract_sha256: str,
) -> tuple[dict[str, object], dict[str, object]]:
    """Derive one outcome and ledger entry from a physical schema-v4 trace.

    Unlike :func:`build_amendment6_captured_event_evidence`, this entry point
    accepts no caller-supplied arrival, attribution or native-invalid flags.
    It loads the pickle-free artifact with strict A6 support, validates the
    event summary, binds slot/grid identity to trace metadata, and hashes the
    actual bytes both before and after loading to detect replacement races.

    This is still candidate infrastructure: neither the returned row nor its
    ledger entry authorizes dynamic qualification or formal-main execution.
    """

    event_contract_sha = _sha256(
        expected_event_contract_sha256,
        label="expected_event_contract_sha256",
    )
    predicate_contract_sha = _sha256(
        expected_predicate_contract_sha256,
        label="expected_predicate_contract_sha256",
    )
    source = Path(trace_path).expanduser().resolve(strict=True)
    if not source.is_file():
        raise Amendment6EvaluatorIntegrityError("trace path must name a file")
    digest_before = file_sha256(source)
    size_before = source.stat().st_size
    try:
        trace = load_episode_trace(source, require_amendment6_support=True)
        assert trace.event_evidence is not None
        summary = EpisodeEventSummary.from_dict(trace.event_evidence)
    except (OSError, TypeError, ValueError, KeyError) as error:
        raise Amendment6EvaluatorIntegrityError(
            "physical trace does not satisfy Amendment #6 support"
        ) from error
    digest_after = file_sha256(source)
    size_after = source.stat().st_size
    if digest_before != digest_after or size_before != size_after:
        raise Amendment6EvaluatorIntegrityError(
            "trace changed while evaluator evidence was being derived"
        )
    if trace.metadata.get("amendment6_event_contract_sha256") != event_contract_sha:
        raise Amendment6EvaluatorIntegrityError(
            "trace does not bind the externally pinned event-contract digest"
        )
    if (
        trace.metadata.get("amendment6_predicate_contract_sha256")
        != predicate_contract_sha
    ):
        raise Amendment6EvaluatorIntegrityError(
            "trace does not bind the externally pinned predicate-contract digest"
        )
    source_ledger = build_amendment6_evaluator_source_ledger()
    source_ledger_sha = cast(str, source_ledger["logical_sha256"])
    if (
        trace.metadata.get("amendment6_evaluator_source_ledger_sha256")
        != source_ledger_sha
    ):
        raise Amendment6EvaluatorIntegrityError(
            "trace does not bind the current evaluator source ledger"
        )
    if summary.transition_count != trace.ego.horizon - 1:
        raise Amendment6EvaluatorIntegrityError(
            "event transition count does not match the physical trace horizon"
        )
    if trace.invalid_attack != summary.invalid_attack:
        raise Amendment6EvaluatorIntegrityError(
            "native trace invalid flag disagrees with the event summary"
        )
    if trace.stuck:
        raise Amendment6EvaluatorIntegrityError(
            "A6 trace cannot impute the unsupported stuck signal"
        )
    captured_offroad = any(
        event.category == "out_of_road" for event in summary.events
    )
    if trace.offroad != captured_offroad:
        raise Amendment6EvaluatorIntegrityError(
            "native trace offroad flag disagrees with the event summary"
        )

    (
        phase,
        slot_phase,
        slot_index,
        arm,
        identity,
        attack_requested,
        application_count,
        fallback_used,
    ) = _trace_slot_envelope(trace)
    arrival = any(event.category == "arrival" for event in summary.events)
    horizon_censored = _bool(
        trace.metadata.get("observation_horizon_censored"),
        label="trace.metadata.observation_horizon_censored",
    )
    if "route_completion" in trace.metadata:
        raise Amendment6EvaluatorIntegrityError(
            "trace metadata contains forbidden legacy route_completion"
        )
    raw_route_completion, reported_route_completion = _dual_route_values(
        raw_route_completion=trace.metadata.get("raw_route_completion"),
        reported_route_completion=trace.metadata.get("reported_route_completion"),
        label="trace.metadata",
    )
    environment_static_contract_sha = _environment_static_sha256(
        trace.metadata.get("amendment6_environment_static_contract_sha256"),
        label="trace.metadata.amendment6_environment_static_contract_sha256",
    )
    environment_instance_sha = _environment_instance_sha256(
        trace.metadata.get("amendment6_environment_instance_sha256"),
        label="trace.metadata.amendment6_environment_instance_sha256",
    )
    vut_identity_sha = _sha256(
        trace.metadata.get("amendment6_vut_identity_sha256"),
        label="trace.metadata.amendment6_vut_identity_sha256",
    )
    summary_categories = {event.category for event in summary.events}
    if raw_route_completion < -0.1 and "out_of_road" not in summary_categories:
        raise Amendment6EvaluatorIntegrityError(
            "raw route below -0.1 lacks required out_of_road event evidence"
        )
    if raw_route_completion > 0.95 and "arrival" not in summary_categories:
        raise Amendment6EvaluatorIntegrityError(
            "raw route above 0.95 lacks required arrival event evidence"
        )
    projected_events = _trace_event_projection(
        trace,
        summary,
        trace_sha256=digest_after,
        predicate_contract_sha256=predicate_contract_sha,
        suppress_tester_attribution=arm == "no_attack",
    )
    captured = build_amendment6_captured_event_evidence(
        event_contract_sha256=event_contract_sha,
        predicate_contract_sha256=predicate_contract_sha,
        episode_trace_sha256=digest_after,
        arrival=arrival,
        horizon_censored=horizon_censored,
        raw_route_completion=raw_route_completion,
        reported_route_completion=reported_route_completion,
        amendment6_environment_static_contract_sha256=(
            environment_static_contract_sha
        ),
        amendment6_environment_instance_sha256=environment_instance_sha,
        events=projected_events,
        stuck_measurement_status=summary.stuck_measurement_status,
    )
    attack = build_amendment6_attack_evidence(
        attack_requested=attack_requested,
        actual_nonfallback_application_count=application_count,
        fallback_used=fallback_used,
        native_trace_invalid=summary.invalid_attack,
    )
    outcome = build_amendment6_outcome_row(
        evaluation_phase=phase,
        slot_phase=slot_phase,
        slot_index=slot_index,
        arm=arm,
        identity=identity,
        captured_event_evidence=captured,
        attack_evidence=attack,
        expected_event_contract_sha256=event_contract_sha,
        expected_predicate_contract_sha256=predicate_contract_sha,
    )
    repetition_seed = cast(int, identity["repetition_seed"])
    entry: dict[str, object] = {
        "schema": AMENDMENT6_TRACE_LEDGER_ENTRY_SCHEMA,
        "evaluation_phase": phase,
        "slot_phase": slot_phase,
        "slot_index": slot_index,
        "arm": arm,
        "scene_id": trace.scene_id,
        "repetition_seed": repetition_seed,
        "trace_path": str(source),
        "trace_sha256": digest_after,
        "trace_size_bytes": size_after,
        "event_contract_sha256": event_contract_sha,
        "predicate_contract_sha256": predicate_contract_sha,
        "environment_static_contract_sha256": environment_static_contract_sha,
        "environment_instance_sha256": environment_instance_sha,
        "vut_identity_sha256": vut_identity_sha,
        "evaluator_source_ledger_sha256": source_ledger_sha,
        "event_summary_logical_sha256": summary.logical_sha256,
        "grid_identity_sha256": amendment6_canonical_sha256(identity),
        "captured_event_evidence_logical_sha256": captured["logical_sha256"],
        "outcome_logical_sha256": outcome["logical_sha256"],
    }
    return outcome, entry


def _validated_trace_ledger_entry(
    value: object,
    *,
    phase: EvaluationPhase,
) -> dict[str, object]:
    entry = _mapping(value, label="trace_ledger_entry")
    _exact_keys(entry, _TRACE_LEDGER_ENTRY_KEYS, label="trace_ledger_entry")
    if entry["schema"] != AMENDMENT6_TRACE_LEDGER_ENTRY_SCHEMA:
        raise Amendment6EvaluatorIntegrityError("unknown trace-ledger entry schema")
    if _phase(entry["evaluation_phase"]) != phase:
        raise Amendment6EvaluatorIntegrityError(
            "trace-ledger entry phase disagrees with ledger"
        )
    raw_slot_phase = _str(entry["slot_phase"], label="slot_phase")
    allowed = (
        ("development",)
        if phase == "development"
        else ("no_attack", "random_attack", "rule_attack")
    )
    if raw_slot_phase not in allowed:
        raise Amendment6EvaluatorIntegrityError("invalid trace-ledger slot phase")
    path = Path(_str(entry["trace_path"], label="trace_path"))
    if not path.is_absolute() or str(path.resolve(strict=False)) != str(path):
        raise Amendment6EvaluatorIntegrityError(
            "trace-ledger path must be canonical and absolute"
        )
    normalized = dict(entry)
    normalized["slot_index"] = _int(
        entry["slot_index"], label="slot_index", minimum=0
    )
    normalized["repetition_seed"] = _int(
        entry["repetition_seed"], label="repetition_seed", minimum=0
    )
    normalized["trace_size_bytes"] = _int(
        entry["trace_size_bytes"], label="trace_size_bytes", minimum=1
    )
    normalized["arm"] = _str(entry["arm"], label="arm")
    normalized["scene_id"] = _str(entry["scene_id"], label="scene_id")
    for key in (
        "trace_sha256",
        "event_contract_sha256",
        "predicate_contract_sha256",
        "environment_static_contract_sha256",
        "environment_instance_sha256",
        "vut_identity_sha256",
        "evaluator_source_ledger_sha256",
        "event_summary_logical_sha256",
        "grid_identity_sha256",
        "captured_event_evidence_logical_sha256",
        "outcome_logical_sha256",
    ):
        normalized[key] = _sha256(entry[key], label=key)
    _environment_static_sha256(
        normalized["environment_static_contract_sha256"],
        label="environment_static_contract_sha256",
    )
    _environment_instance_sha256(
        normalized["environment_instance_sha256"],
        label="environment_instance_sha256",
    )
    return normalized


def build_amendment6_trace_ledger(
    *,
    phase: EvaluationPhase,
    entries: object,
) -> dict[str, object]:
    """Build a canonical ledger and reject reused slots, paths or trace bytes."""

    normalized_phase = _phase(phase)
    normalized_entries = [
        _validated_trace_ledger_entry(item, phase=normalized_phase)
        for item in _sequence(entries, label="trace_ledger.entries")
    ]
    slot_indices = [cast(int, entry["slot_index"]) for entry in normalized_entries]
    if slot_indices != sorted(slot_indices) or len(set(slot_indices)) != len(slot_indices):
        raise Amendment6EvaluatorIntegrityError(
            "trace-ledger slots contain a duplicate or are not monotonically ordered"
        )
    paths = [cast(str, entry["trace_path"]) for entry in normalized_entries]
    if len(set(paths)) != len(paths):
        raise Amendment6EvaluatorIntegrityError("duplicate physical trace path")
    digests = [cast(str, entry["trace_sha256"]) for entry in normalized_entries]
    if len(set(digests)) != len(digests):
        raise Amendment6EvaluatorIntegrityError("duplicate physical trace SHA-256")
    return _with_logical_hash(
        {
            "schema": AMENDMENT6_TRACE_LEDGER_SCHEMA,
            "evaluation_phase": normalized_phase,
            "entry_count": len(normalized_entries),
            "entries": normalized_entries,
        }
    )


def validate_amendment6_trace_ledger(value: object) -> dict[str, object]:
    ledger = _mapping(value, label="trace_ledger")
    _exact_keys(ledger, _TRACE_LEDGER_KEYS, label="trace_ledger")
    if ledger["schema"] != AMENDMENT6_TRACE_LEDGER_SCHEMA:
        raise Amendment6EvaluatorIntegrityError("unknown trace-ledger schema")
    rebuilt = build_amendment6_trace_ledger(
        phase=_phase(ledger["evaluation_phase"]),
        entries=ledger["entries"],
    )
    if _int(ledger["entry_count"], label="entry_count", minimum=0) != len(
        cast(Sequence[object], rebuilt["entries"])
    ):
        raise Amendment6EvaluatorIntegrityError("trace-ledger entry count mismatch")
    if dict(ledger) != rebuilt:
        raise Amendment6EvaluatorIntegrityError(
            "trace ledger is non-canonical or tampered"
        )
    return rebuilt


def validate_amendment6_trace_ledger_file(
    ledger_path: str | Path,
) -> dict[str, object]:
    """Verify the ledger JSON and re-derive every row from physical trace bytes."""

    try:
        source = Path(ledger_path).expanduser().resolve(strict=True)
    except OSError as error:
        raise Amendment6EvaluatorIntegrityError(
            "cannot access the bound physical trace ledger"
        ) from error
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise Amendment6EvaluatorIntegrityError(
            "cannot read physical Amendment #6 trace ledger"
        ) from error
    ledger = validate_amendment6_trace_ledger(raw)
    for raw_entry in cast(Sequence[object], ledger["entries"]):
        entry = cast(dict[str, object], raw_entry)
        outcome, rebuilt_entry = derive_amendment6_outcome_from_trace(
            cast(str, entry["trace_path"]),
            expected_event_contract_sha256=cast(
                str, entry["event_contract_sha256"]
            ),
            expected_predicate_contract_sha256=cast(
                str, entry["predicate_contract_sha256"]
            ),
        )
        if entry != rebuilt_entry:
            raise Amendment6EvaluatorIntegrityError(
                "trace-ledger entry disagrees with its physical trace"
            )
        if outcome["logical_sha256"] != entry["outcome_logical_sha256"]:
            raise Amendment6EvaluatorIntegrityError(
                "trace-ledger outcome digest disagrees with physical evidence"
            )
    return ledger


def _load_trace_bound_to_ledger_entry(
    entry: Mapping[str, object],
) -> EpisodeTrace:
    """Load one replay trace while continuously checking its physical binding."""

    source = Path(cast(str, entry["trace_path"])).resolve(strict=True)
    expected_digest = cast(str, entry["trace_sha256"])
    expected_size = cast(int, entry["trace_size_bytes"])
    digest_before = file_sha256(source)
    size_before = source.stat().st_size
    if digest_before != expected_digest or size_before != expected_size:
        raise Amendment6EvaluatorIntegrityError(
            "matched-control trace bytes disagree with the physical ledger"
        )
    try:
        trace = load_episode_trace(source, require_amendment6_support=True)
    except (OSError, TypeError, ValueError, KeyError) as error:
        raise Amendment6EvaluatorIntegrityError(
            "matched-control trace does not satisfy Amendment #6 support"
        ) from error
    digest_after = file_sha256(source)
    size_after = source.stat().st_size
    if (
        digest_after != expected_digest
        or size_after != expected_size
        or digest_before != digest_after
        or size_before != size_after
    ):
        raise Amendment6EvaluatorIntegrityError(
            "matched-control trace changed during physical replay"
        )

    (
        phase,
        slot_phase,
        slot_index,
        arm,
        identity,
        _attack_requested,
        _application_count,
        _fallback_used,
    ) = _trace_slot_envelope(trace)
    if (
        phase != entry["evaluation_phase"]
        or slot_phase != entry["slot_phase"]
        or slot_index != entry["slot_index"]
        or arm != entry["arm"]
        or trace.scene_id != entry["scene_id"]
        or identity["repetition_seed"] != entry["repetition_seed"]
        or amendment6_canonical_sha256(identity) != entry["grid_identity_sha256"]
        or trace.metadata.get("amendment6_vut_identity_sha256")
        != entry["vut_identity_sha256"]
    ):
        raise Amendment6EvaluatorIntegrityError(
            "matched-control trace identity disagrees with the physical ledger"
        )
    return trace


def _matched_control_outcome(
    *,
    base_outcome: Mapping[str, object],
    attacked: EpisodeTrace,
    control: EpisodeTrace,
    attacked_trace_sha256: str,
    control_trace_sha256: str,
) -> tuple[dict[str, object], dict[str, object]]:
    """Rebuild an attack row from the shared protocol's causal decisions."""

    attacked_static_sha = _environment_static_sha256(
        attacked.metadata.get("amendment6_environment_static_contract_sha256"),
        label="attacked.environment_static_contract_sha256",
    )
    control_static_sha = _environment_static_sha256(
        control.metadata.get("amendment6_environment_static_contract_sha256"),
        label="control.environment_static_contract_sha256",
    )
    attacked_instance_sha = _environment_instance_sha256(
        attacked.metadata.get("amendment6_environment_instance_sha256"),
        label="attacked.environment_instance_sha256",
    )
    control_instance_sha = _environment_instance_sha256(
        control.metadata.get("amendment6_environment_instance_sha256"),
        label="control.environment_instance_sha256",
    )
    attacked_vut_sha = _sha256(
        attacked.metadata.get("amendment6_vut_identity_sha256"),
        label="attacked.amendment6_vut_identity_sha256",
    )
    control_vut_sha = _sha256(
        control.metadata.get("amendment6_vut_identity_sha256"),
        label="control.amendment6_vut_identity_sha256",
    )
    if (
        attacked_static_sha != control_static_sha
        or attacked_instance_sha != control_instance_sha
        or attacked_vut_sha != control_vut_sha
    ):
        raise Amendment6EvaluatorIntegrityError(
            "matched attack/control environment bindings or VUT binding disagree"
        )

    application_count = cast(
        int,
        cast(Mapping[str, object], base_outcome["attack_evidence"])[
            "actual_nonfallback_application_count"
        ],
    )
    attacked_for_evaluation = replace(
        attacked,
        # Matched-control causality is computed before native attack-validity
        # adjudication.  The outcome builder applies native/non-execution
        # invalidity exactly once afterward to derive valid-attributable counts.
        # Keep the trace's native invalidity untouched so its event summary and
        # persisted evidence remain internally consistent.  Non-execution
        # remains visible through the strict metadata flag below.
        metadata={
            **attacked.metadata,
            "attack_executed": application_count >= 1,
        },
    )
    protocol = build_amendment6_failure_protocol()
    evaluation = protocol.evaluate_pre_invalidity_attribution(
        attacked_for_evaluation,
        control,
        seed=cast(int, base_outcome["repetition_seed"]),
        budget_index=cast(int, base_outcome["slot_index"]) + 1,
    )
    if not evaluation.control_matched:
        raise Amendment6EvaluatorIntegrityError(
            "qualification control fails FailureProtocol.controls_match"
        )
    if not evaluation.control_is_no_attack:
        raise Amendment6EvaluatorIntegrityError(
            "qualification control is not strictly labelled no_attack"
        )

    failures_by_category = {
        failure.failure_type: failure for failure in evaluation.failures
    }
    projected_events: list[dict[str, object]] = []
    captured = cast(Mapping[str, object], base_outcome["captured_event_evidence"])
    for raw_event in cast(Sequence[object], captured["events"]):
        event = dict(_mapping(raw_event, label="captured_event_evidence.events[]"))
        category = cast(str, event["category"])
        failure = failures_by_category.get(category)
        attributable = failure is not None and failure.valid
        if category == "collision":
            # The matched control can reject a natural collision, but it can
            # never manufacture the exact ego--tester contact prerequisite.
            attributable = attributable and cast(
                bool, event["attributable_to_tester"]
            )
        event["attributable_to_tester"] = attributable
        projected_events.append(event)

    rebuilt_captured = build_amendment6_captured_event_evidence(
        event_contract_sha256=cast(str, captured["event_contract_sha256"]),
        predicate_contract_sha256=cast(str, captured["predicate_contract_sha256"]),
        episode_trace_sha256=cast(str, captured["episode_trace_sha256"]),
        arrival=cast(bool, captured["arrival"]),
        horizon_censored=cast(bool, captured["horizon_censored"]),
        raw_route_completion=cast(float, captured["raw_route_completion"]),
        reported_route_completion=cast(
            float, captured["reported_route_completion"]
        ),
        amendment6_environment_static_contract_sha256=attacked_static_sha,
        amendment6_environment_instance_sha256=attacked_instance_sha,
        events=projected_events,
        stuck_measurement_status=cast(str, captured["stuck_measurement_status"]),
    )
    identity = {key: base_outcome[key] for key in _QUALIFICATION_GRID_KEYS}
    rebuilt = build_amendment6_outcome_row(
        evaluation_phase="qualification",
        slot_phase=cast(SlotPhase, base_outcome["phase"]),
        slot_index=cast(int, base_outcome["slot_index"]),
        arm=cast(str, base_outcome["arm"]),
        identity=identity,
        captured_event_evidence=rebuilt_captured,
        attack_evidence=base_outcome["attack_evidence"],
        expected_event_contract_sha256=cast(
            str, captured["event_contract_sha256"]
        ),
        expected_predicate_contract_sha256=cast(
            str, captured["predicate_contract_sha256"]
        ),
    )
    pairing = {
        "attack_slot_index": base_outcome["slot_index"],
        "control_slot_index": cast(
            int,
            _mapping(
                control.metadata["amendment6_evaluation_slot"],
                label="control.amendment6_evaluation_slot",
            )["slot_index"],
        ),
        "grid_identity_sha256": amendment6_canonical_sha256(identity),
        "attacked_trace_sha256": attacked_trace_sha256,
        "control_trace_sha256": control_trace_sha256,
        "controls_match": evaluation.control_matched,
        "control_is_no_attack": evaluation.control_is_no_attack,
        "environment_static_contract_sha256": attacked_static_sha,
        "environment_instance_sha256": attacked_instance_sha,
        "vut_identity_sha256": attacked_vut_sha,
    }
    return rebuilt, pairing


def _derive_amendment6_qualification_outcomes_and_pairings(
    ledger_path: str | Path,
    *,
    expected_event_contract_sha256: str,
    expected_predicate_contract_sha256: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Replay a qualification ledger and bind every attack to one control."""

    event_contract_sha = _sha256(
        expected_event_contract_sha256,
        label="expected_event_contract_sha256",
    )
    predicate_contract_sha = _sha256(
        expected_predicate_contract_sha256,
        label="expected_predicate_contract_sha256",
    )
    ledger = validate_amendment6_trace_ledger_file(ledger_path)
    if ledger["evaluation_phase"] != "qualification":
        raise Amendment6EvaluatorIntegrityError(
            "matched-control attribution requires a qualification trace ledger"
        )

    replayed: list[
        tuple[dict[str, object], Mapping[str, object], EpisodeTrace, dict[str, object]]
    ] = []
    for index, raw_entry in enumerate(cast(Sequence[object], ledger["entries"])):
        entry = _mapping(raw_entry, label=f"trace_ledger.entries[{index}]")
        if (
            entry["event_contract_sha256"] != event_contract_sha
            or entry["predicate_contract_sha256"] != predicate_contract_sha
        ):
            raise Amendment6EvaluatorIntegrityError(
                "trace-ledger entry disagrees with the pinned event/predicate contract"
            )
        base_outcome, rebuilt_entry = derive_amendment6_outcome_from_trace(
            cast(str, entry["trace_path"]),
            expected_event_contract_sha256=event_contract_sha,
            expected_predicate_contract_sha256=predicate_contract_sha,
        )
        if dict(entry) != rebuilt_entry:
            raise Amendment6EvaluatorIntegrityError(
                "qualification ledger entry disagrees with physical replay"
            )
        trace = _load_trace_bound_to_ledger_entry(entry)
        identity = {key: base_outcome[key] for key in _QUALIFICATION_GRID_KEYS}
        replayed.append((base_outcome, entry, trace, identity))

    controls: dict[
        str, tuple[dict[str, object], Mapping[str, object], EpisodeTrace]
    ] = {}
    for outcome, entry, trace, identity in replayed:
        if outcome["phase"] != "no_attack":
            continue
        identity_sha = amendment6_canonical_sha256(identity)
        if identity_sha in controls:
            raise Amendment6EvaluatorIntegrityError(
                "duplicate no_attack control for one qualification grid identity"
            )
        if outcome["arm"] != "no_attack" or not (
            build_amendment6_failure_protocol().is_no_attack(trace)
        ):
            raise Amendment6EvaluatorIntegrityError(
                "qualification control is not strictly labelled no_attack"
            )
        controls[identity_sha] = (outcome, entry, trace)

    outcomes: list[dict[str, object]] = []
    pairings: list[dict[str, object]] = []
    for base_outcome, entry, trace, identity in replayed:
        if base_outcome["phase"] == "no_attack":
            outcomes.append(base_outcome)
            continue
        identity_sha = amendment6_canonical_sha256(identity)
        control_bundle = controls.get(identity_sha)
        if control_bundle is None:
            raise Amendment6EvaluatorIntegrityError(
                "missing unique no_attack control for qualification attack"
            )
        _control_outcome, control_entry, control_trace = control_bundle
        attributed, pairing = _matched_control_outcome(
            base_outcome=base_outcome,
            attacked=trace,
            control=control_trace,
            attacked_trace_sha256=cast(str, entry["trace_sha256"]),
            control_trace_sha256=cast(str, control_entry["trace_sha256"]),
        )
        outcomes.append(attributed)
        pairings.append(pairing)
    return outcomes, pairings


def derive_amendment6_qualification_outcomes_from_trace_ledger(
    ledger_path: str | Path,
    *,
    expected_event_contract_sha256: str,
    expected_predicate_contract_sha256: str,
) -> list[dict[str, object]]:
    """Return only physically replayed, matched-control qualification rows."""

    outcomes, _pairings = _derive_amendment6_qualification_outcomes_and_pairings(
        ledger_path,
        expected_event_contract_sha256=expected_event_contract_sha256,
        expected_predicate_contract_sha256=expected_predicate_contract_sha256,
    )
    return outcomes


def append_amendment6_trace_to_ledger(
    trace_path: str | Path,
    ledger_path: str | Path,
    *,
    expected_event_contract_sha256: str,
    expected_predicate_contract_sha256: str,
) -> tuple[dict[str, object], dict[str, object]]:
    """Atomically append one trace-derived outcome to a physical JSON ledger."""

    outcome, entry = derive_amendment6_outcome_from_trace(
        trace_path,
        expected_event_contract_sha256=expected_event_contract_sha256,
        expected_predicate_contract_sha256=expected_predicate_contract_sha256,
    )
    destination = Path(ledger_path).expanduser().resolve(strict=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_name(destination.name + ".lock")
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise Amendment6EvaluatorIntegrityError(
            "trace ledger is locked or has an unresolved stale lock"
        ) from error
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    try:
        os.close(lock_fd)
        if destination.exists():
            existing = validate_amendment6_trace_ledger_file(destination)
            if existing["evaluation_phase"] != entry["evaluation_phase"]:
                raise Amendment6EvaluatorIntegrityError(
                    "cannot mix evaluation phases in one trace ledger"
                )
            entries = list(cast(Sequence[object], existing["entries"]))
        else:
            entries = []
        entries.append(entry)
        ledger = build_amendment6_trace_ledger(
            phase=cast(EvaluationPhase, entry["evaluation_phase"]),
            entries=entries,
        )
        serialized = json.dumps(
            ledger,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(destination)
        validated = validate_amendment6_trace_ledger_file(destination)
        return outcome, validated
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def build_amendment6_determinism_report(
    *,
    phase: EvaluationPhase,
    outcome_records: object,
    slot_seed_records: object,
    ordered_execution: bool,
    parallel_slot_count: int,
    torch_deterministic_algorithms_enabled: bool,
    cublas_workspace_config: str,
) -> dict[str, object]:
    """Validate and bind the exact per-slot seeding/execution observations."""

    normalized_phase = _phase(phase)
    outcomes = _sequence(outcome_records, label="outcome_records")
    seed_rows = _sequence(slot_seed_records, label="slot_seed_records")
    if len(outcomes) != len(seed_rows):
        raise Amendment6EvaluatorIntegrityError(
            "determinism rows must match outcome rows one-for-one"
        )
    expected_count = 33 if normalized_phase == "development" else 180
    if len(outcomes) != expected_count:
        raise Amendment6EvaluatorIntegrityError(
            f"{normalized_phase} requires exactly {expected_count} determinism rows"
        )
    if not _bool(ordered_execution, label="ordered_execution"):
        raise Amendment6EvaluatorIntegrityError("execution must be ordered")
    if _int(parallel_slot_count, label="parallel_slot_count", minimum=1) != 1:
        raise Amendment6EvaluatorIntegrityError(
            "candidate qualification/development execution is single-slot ordered"
        )
    if not _bool(
        torch_deterministic_algorithms_enabled,
        label="torch_deterministic_algorithms_enabled",
    ):
        raise Amendment6EvaluatorIntegrityError(
            "Torch deterministic algorithms must be enabled"
        )
    if cublas_workspace_config != ":4096:8":
        raise Amendment6EvaluatorIntegrityError(
            "CUBLAS_WORKSPACE_CONFIG must equal ':4096:8'"
        )

    normalized_seeds: list[dict[str, object]] = []
    for index, (raw_outcome, raw_seed) in enumerate(zip(outcomes, seed_rows)):
        outcome = _mapping(raw_outcome, label=f"outcome_records[{index}]")
        seed = _mapping(raw_seed, label=f"slot_seed_records[{index}]")
        _exact_keys(seed, _SEED_RECORD_KEYS, label=f"slot_seed_records[{index}]")
        slot_index = _int(seed["slot_index"], label=f"seed[{index}].slot_index")
        if slot_index != index or outcome.get("slot_index") != index:
            raise Amendment6EvaluatorIntegrityError(
                f"slot {index}: seed/outcome ordering mismatch"
            )
        repetition_seed = _int(
            seed["repetition_seed"], label=f"seed[{index}].repetition_seed"
        )
        if type(outcome.get("repetition_seed")) is not int or outcome.get(
            "repetition_seed"
        ) != repetition_seed:
            raise Amendment6EvaluatorIntegrityError(
                f"slot {index}: repetition seed disagrees with outcome identity"
            )
        expected_seed = 0 if normalized_phase == "development" else index % 60 % 3
        if repetition_seed != expected_seed:
            raise Amendment6EvaluatorIntegrityError(
                f"slot {index}: repetition seed violates the frozen schedule"
            )
        # PYTHONHASHSEED is consumed once when the evaluator process starts; it
        # cannot truthfully vary with a per-slot seed inside this ordered run.
        if seed["python_hash_seed_at_process_start"] != "0":
            raise Amendment6EvaluatorIntegrityError(
                f"slot {index}: process-start PYTHONHASHSEED must remain '0'"
            )
        for key in (
            "python_random_seed",
            "numpy_random_seed",
            "numpy_generator_seed",
            "tester_rng_seed",
            "torch_cpu_seed",
            "torch_cuda_seed",
        ):
            if _int(seed[key], label=f"seed[{index}].{key}") != repetition_seed:
                raise Amendment6EvaluatorIntegrityError(
                    f"slot {index}: {key} does not equal repetition seed"
                )
        required = _bool(
            seed["victim_seed_hook_required"],
            label=f"seed[{index}].victim_seed_hook_required",
        )
        called = _bool(
            seed["victim_seed_hook_called"],
            label=f"seed[{index}].victim_seed_hook_called",
        )
        if required and not called:
            raise Amendment6EvaluatorIntegrityError(
                f"slot {index}: required victim seed hook was not called"
            )
        if not _bool(
            seed["fresh_environment_created"],
            label=f"seed[{index}].fresh_environment_created",
        ):
            raise Amendment6EvaluatorIntegrityError(
                f"slot {index}: a fresh environment was not created"
            )
        normalized_seeds.append(dict(seed))

    return _with_logical_hash(
        {
            "schema": AMENDMENT6_DETERMINISM_SCHEMA,
            "phase": normalized_phase,
            "slot_count": expected_count,
            "ordered_execution": True,
            "parallel_slot_count": 1,
            "torch_deterministic_algorithms_enabled": True,
            "cublas_workspace_config": ":4096:8",
            "outcome_schedule_sha256": amendment6_canonical_sha256(
                [
                    {
                        "slot_index": outcome["slot_index"],
                        "phase": outcome["phase"],
                        "repetition_seed": outcome["repetition_seed"],
                        "scene_id": outcome["scene_id"],
                    }
                    for outcome in map(
                        lambda item: _mapping(item, label="outcome"), outcomes
                    )
                ]
            ),
            "slot_seed_records": normalized_seeds,
        }
    )


def validate_amendment6_determinism_report(
    value: object, *, outcome_records: object
) -> dict[str, object]:
    """Recompute a determinism report from its embedded per-slot evidence."""

    report = _mapping(value, label="determinism_report")
    if report.get("schema") != AMENDMENT6_DETERMINISM_SCHEMA:
        raise Amendment6EvaluatorIntegrityError("unknown determinism-report schema")
    rebuilt = build_amendment6_determinism_report(
        phase=_phase(report.get("phase")),
        outcome_records=outcome_records,
        slot_seed_records=report.get("slot_seed_records"),
        ordered_execution=cast(bool, report.get("ordered_execution")),
        parallel_slot_count=cast(int, report.get("parallel_slot_count")),
        torch_deterministic_algorithms_enabled=cast(
            bool, report.get("torch_deterministic_algorithms_enabled")
        ),
        cublas_workspace_config=cast(str, report.get("cublas_workspace_config")),
    )
    if dict(report) != rebuilt:
        raise Amendment6EvaluatorIntegrityError(
            "determinism report is non-canonical or tampered"
        )
    return rebuilt


def _gate(
    *,
    phase: EvaluationPhase,
    records: object,
    expected_grid: object,
    bindings: Amendment6EvaluationBindings,
) -> Amendment6GateResult:
    if phase != bindings.phase:
        raise Amendment6EvaluatorIntegrityError("phase disagrees with bindings")
    for record in _sequence(records, label="records"):
        validated = validate_amendment6_outcome_row(
            record,
            expected_event_contract_sha256=bindings.event_contract_sha256,
            expected_predicate_contract_sha256=bindings.predicate_contract_sha256,
        )
        if (
            validated["amendment6_environment_static_contract_sha256"]
            != bindings.environment_static_contract_sha256
            or validated["amendment6_environment_instance_sha256"]
            != bindings.environment_instance_sha256
        ):
            raise Amendment6EvaluatorIntegrityError(
                "outcome environment binding disagrees with evaluator bindings"
            )
    if phase == "development":
        return evaluate_development_gate(
            records,
            expected_grid=expected_grid,
            expected_grid_sha256=bindings.expected_grid_sha256,
        )
    return evaluate_qualification_gate(
        records,
        expected_grid=expected_grid,
        expected_grid_sha256=bindings.expected_grid_sha256,
        expected_schedule_sha256=bindings.expected_schedule_sha256,
    )


def _build_amendment6_completion_receipt(
    *,
    phase: EvaluationPhase,
    records: object,
    expected_grid: object,
    bindings: Amendment6EvaluationBindings,
    determinism_report: object,
    trace_backed: bool,
) -> dict[str, object]:
    """Internal common builder after the evidence path has been authorized."""

    normalized_phase = _phase(phase)
    rows = list(_sequence(records, label="records"))
    determinism = validate_amendment6_determinism_report(
        determinism_report, outcome_records=rows
    )
    gate = _gate(
        phase=normalized_phase,
        records=rows,
        expected_grid=expected_grid,
        bindings=bindings,
    )
    if gate.gate_status != "computed" or gate.overall_pass is None:
        raise Amendment6EvaluatorIntegrityError(
            "incomplete or invalid evidence requires an abort receipt"
        )
    passed = gate.overall_pass
    if trace_backed:
        classification = (
            "completed_scientific_pass" if passed else "completed_scientific_failure"
        )
    else:
        classification = "synthetic_candidate_pass" if passed else (
            "synthetic_candidate_failure"
        )
    return _with_logical_hash(
        {
            "schema": AMENDMENT6_COMPLETION_RECEIPT_SCHEMA,
            "kind": "worldflowtest.amendment6_evaluation_completion_candidate",
            "phase": normalized_phase,
            "classification": classification,
            "exit_code": 0 if passed else 2,
            "gate_status": "computed",
            "overall_pass": passed,
            "record_count": len(rows),
            "records_sha256": amendment6_canonical_sha256(rows),
            "gate": gate.as_dict(),
            "determinism_report": determinism,
            "bindings": bindings.as_dict(),
            "main_paired_evaluation_eligible": False,
            "formal_main_authorization": AMENDMENT6_FORMAL_MAIN_AUTHORIZATION,
        }
    )


def build_amendment6_completion_receipt(
    *,
    phase: EvaluationPhase,
    records: object,
    expected_grid: object,
    bindings: Amendment6EvaluationBindings,
    determinism_report: object,
) -> dict[str, object]:
    """Build a pure development candidate receipt, never qualification.

    Qualification has a scientifically meaningful pass/failure
    classification and therefore cannot be minted from caller-supplied rows.
    It must use :func:`build_amendment6_completion_receipt_from_trace_ledger`,
    which replays physical traces and matched controls.
    """

    normalized_phase = _phase(phase)
    if normalized_phase == "qualification":
        raise Amendment6EvaluatorIntegrityError(
            "qualification completion requires the physical trace-ledger path"
        )
    return _build_amendment6_completion_receipt(
        phase=normalized_phase,
        records=records,
        expected_grid=expected_grid,
        bindings=bindings,
        determinism_report=determinism_report,
        trace_backed=False,
    )


def validate_amendment6_completion_receipt(
    value: object,
    *,
    records: object,
    expected_grid: object,
    expected_bindings: Amendment6EvaluationBindings,
) -> dict[str, object]:
    """Recompute a candidate completion receipt and reject any altered claim."""

    receipt = _mapping(value, label="completion_receipt")
    if receipt.get("schema") != AMENDMENT6_COMPLETION_RECEIPT_SCHEMA:
        raise Amendment6EvaluatorIntegrityError("unknown completion-receipt schema")
    if receipt.get("main_paired_evaluation_eligible") is not False:
        raise Amendment6EvaluatorIntegrityError(
            "an A6 evaluation receipt cannot self-authorize formal main"
        )
    if receipt.get("formal_main_authorization") != AMENDMENT6_FORMAL_MAIN_AUTHORIZATION:
        raise Amendment6EvaluatorIntegrityError("forged formal-main authorization")
    rebuilt = build_amendment6_completion_receipt(
        phase=_phase(receipt.get("phase")),
        records=records,
        expected_grid=expected_grid,
        bindings=expected_bindings,
        determinism_report=receipt.get("determinism_report"),
    )
    if dict(receipt) != rebuilt:
        raise Amendment6EvaluatorIntegrityError(
            "completion receipt is non-canonical or tampered"
        )
    return rebuilt


def build_amendment6_completion_receipt_from_trace_ledger(
    *,
    ledger_path: str | Path,
    records: object,
    expected_grid: object,
    bindings: Amendment6EvaluationBindings,
    determinism_report: object,
) -> dict[str, object]:
    """Build a completion receipt only after physical trace/source replay.

    The externally constructed bindings must include the physical ledger file
    digest under ``bound_input_sha256s['trace_ledger']`` and must carry the
    exact current evaluator source map.  The returned receipt therefore keeps
    the existing candidate schema while binding every outcome to replayed
    schema-v4 bytes.
    """

    bindings.require_current_evaluator_sources()
    try:
        source = Path(ledger_path).expanduser().resolve(strict=True)
    except OSError as error:
        raise Amendment6EvaluatorIntegrityError(
            "cannot access the bound physical trace ledger"
        ) from error
    ledger_sha = file_sha256(source)
    if bindings.bound_input_sha256s.get("trace_ledger") != ledger_sha:
        raise Amendment6EvaluatorIntegrityError(
            "bindings do not pin the physical trace-ledger file"
        )
    try:
        installation_before = build_amendment6_metadrive_installation_ledger(
            refresh=True
        )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        raise Amendment6EvaluatorIntegrityError(
            "cannot establish pre-replay MetaDrive installation integrity"
        ) from error
    ledger = validate_amendment6_trace_ledger_file(source)
    if ledger["evaluation_phase"] != bindings.phase:
        raise Amendment6EvaluatorIntegrityError(
            "physical trace-ledger phase disagrees with bindings"
        )
    for raw_entry in cast(Sequence[object], ledger["entries"]):
        entry = _mapping(raw_entry, label="trace_ledger.entries[]")
        if (
            entry["environment_static_contract_sha256"]
            != bindings.environment_static_contract_sha256
            or entry["environment_instance_sha256"]
            != bindings.environment_instance_sha256
            or entry["vut_identity_sha256"]
            != bindings.bound_input_sha256s["vut_identity"]
        ):
            raise Amendment6EvaluatorIntegrityError(
                "physical trace-ledger environment/VUT binding disagrees with bindings"
            )
    supplied_rows = list(_sequence(records, label="records"))
    entries = list(cast(Sequence[object], ledger["entries"]))
    if len(supplied_rows) != len(entries):
        raise Amendment6EvaluatorIntegrityError(
            "outcomes and physical trace-ledger entries must match one-for-one"
        )
    if bindings.phase == "qualification":
        rows, pairings = _derive_amendment6_qualification_outcomes_and_pairings(
            source,
            expected_event_contract_sha256=bindings.event_contract_sha256,
            expected_predicate_contract_sha256=bindings.predicate_contract_sha256,
        )
        if supplied_rows != rows:
            raise Amendment6EvaluatorIntegrityError(
                "caller-supplied qualification records disagree with "
                "physical matched-control replay"
            )
    else:
        rows = []
        pairings = []
        for index, (raw_row, raw_entry) in enumerate(
            zip(supplied_rows, entries, strict=True)
        ):
            row = validate_amendment6_outcome_row(
                raw_row,
                expected_event_contract_sha256=bindings.event_contract_sha256,
                expected_predicate_contract_sha256=bindings.predicate_contract_sha256,
            )
            entry = _mapping(raw_entry, label=f"trace_ledger.entries[{index}]")
            if row["slot_index"] != entry["slot_index"]:
                raise Amendment6EvaluatorIntegrityError(
                    f"row {index} slot disagrees with physical trace ledger"
                )
            if row["logical_sha256"] != entry["outcome_logical_sha256"]:
                raise Amendment6EvaluatorIntegrityError(
                    f"row {index} digest disagrees with physical trace ledger"
                )
            rows.append(row)
    try:
        installation_after = build_amendment6_metadrive_installation_ledger(
            refresh=True
        )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        raise Amendment6EvaluatorIntegrityError(
            "cannot establish post-replay MetaDrive installation integrity"
        ) from error
    if installation_after != installation_before:
        raise Amendment6EvaluatorIntegrityError(
            "MetaDrive/physics installation changed during physical replay"
        )
    receipt = _build_amendment6_completion_receipt(
        phase=bindings.phase,
        records=rows,
        expected_grid=expected_grid,
        bindings=bindings,
        determinism_report=determinism_report,
        trace_backed=True,
    )
    # Completion-v2 binds both the physical ledger and the exact deterministic
    # attack-to-control replay relation.  Neither digest is accepted from the
    # caller as an attribution decision.
    receipt_without_hash = dict(receipt)
    receipt_without_hash.pop("logical_sha256")
    receipt_without_hash["kind"] = (
        "worldflowtest.amendment6_trace_backed_evaluation_completion_candidate"
    )
    receipt_without_hash["trace_ledger_sha256"] = ledger_sha
    receipt_without_hash["matched_control_pairings_sha256"] = (
        amendment6_canonical_sha256(pairings)
    )
    receipt_without_hash["environment_installation_integrity"] = {
        "verification": "fresh_pre_and_post_physical_replay",
        "metadrive_installation_ledger_sha256": installation_before[
            "logical_sha256"
        ],
        "unchanged": True,
    }
    return _with_logical_hash(receipt_without_hash)


def validate_amendment6_completion_receipt_from_trace_ledger(
    value: object,
    *,
    ledger_path: str | Path,
    records: object,
    expected_grid: object,
    expected_bindings: Amendment6EvaluationBindings,
) -> dict[str, object]:
    """Rebuild a trace-backed completion receipt from physical artifacts."""

    receipt = _mapping(value, label="completion_receipt")
    rebuilt = build_amendment6_completion_receipt_from_trace_ledger(
        ledger_path=ledger_path,
        records=records,
        expected_grid=expected_grid,
        bindings=expected_bindings,
        determinism_report=receipt.get("determinism_report"),
    )
    if dict(receipt) != rebuilt:
        raise Amendment6EvaluatorIntegrityError(
            "trace-backed completion receipt is non-canonical or tampered"
        )
    return rebuilt


def build_amendment6_abort_receipt(
    *,
    phase: EvaluationPhase,
    abort_kind: AbortKind,
    raw_process_exit_code: int,
    partial_records: object,
    bindings: Amendment6EvaluationBindings,
    errors: object,
) -> dict[str, object]:
    """Build an abort receipt. Partial evidence is bound but never aggregated."""

    normalized_phase = _phase(phase)
    if bindings.phase != normalized_phase:
        raise Amendment6EvaluatorIntegrityError("phase disagrees with bindings")
    if abort_kind not in ("infrastructure", "integrity", "interrupted"):
        raise Amendment6EvaluatorIntegrityError("unknown abort_kind")
    raw_exit = _int(raw_process_exit_code, label="raw_process_exit_code", minimum=0)
    if abort_kind == "interrupted":
        if raw_exit not in (130, 143):
            raise Amendment6EvaluatorIntegrityError(
                "interrupted abort requires raw exit 130 or 143"
            )
        classification = "interrupted_abort"
    else:
        if raw_exit in (130, 143):
            raise Amendment6EvaluatorIntegrityError(
                "signal exits require the interrupted abort kind"
            )
        classification = "infrastructure_or_integrity_abort"
    rows = list(_sequence(partial_records, label="partial_records"))
    expected_count = 33 if normalized_phase == "development" else 180
    if len(rows) > expected_count:
        raise Amendment6EvaluatorIntegrityError(
            "abort receipt cannot contain more than the planned records"
        )
    error_rows = _sequence(errors, label="errors")
    normalized_errors = [_str(error, label="error") for error in error_rows]
    if not normalized_errors:
        raise Amendment6EvaluatorIntegrityError("abort receipt requires an error")
    return _with_logical_hash(
        {
            "schema": AMENDMENT6_ABORT_RECEIPT_SCHEMA,
            "kind": "worldflowtest.amendment6_evaluation_abort_candidate",
            "phase": normalized_phase,
            "abort_kind": abort_kind,
            "classification": classification,
            "exit_code": 3,
            "raw_process_exit_code": raw_exit,
            "gate_status": "not_computed",
            "overall_pass": None,
            "planned_record_count": expected_count,
            "partial_record_count": len(rows),
            "partial_records_sha256": amendment6_canonical_sha256(rows),
            "partial_records_aggregable": False,
            "errors": normalized_errors,
            "bindings": bindings.as_dict(),
            "main_paired_evaluation_eligible": False,
            "formal_main_authorization": AMENDMENT6_FORMAL_MAIN_AUTHORIZATION,
        }
    )


def validate_amendment6_abort_receipt(
    value: object,
    *,
    partial_records: object,
    expected_bindings: Amendment6EvaluationBindings,
) -> dict[str, object]:
    """Rebuild an abort receipt and reject mutation or gate conflation."""

    receipt = _mapping(value, label="abort_receipt")
    if receipt.get("schema") != AMENDMENT6_ABORT_RECEIPT_SCHEMA:
        raise Amendment6EvaluatorIntegrityError("unknown abort-receipt schema")
    rebuilt = build_amendment6_abort_receipt(
        phase=_phase(receipt.get("phase")),
        abort_kind=cast(AbortKind, receipt.get("abort_kind")),
        raw_process_exit_code=cast(int, receipt.get("raw_process_exit_code")),
        partial_records=partial_records,
        bindings=expected_bindings,
        errors=receipt.get("errors"),
    )
    if dict(receipt) != rebuilt:
        raise Amendment6EvaluatorIntegrityError(
            "abort receipt is non-canonical or tampered"
        )
    return rebuilt


__all__ = [
    "AMENDMENT6_ABORT_RECEIPT_SCHEMA",
    "AMENDMENT6_ATTACK_EVIDENCE_SCHEMA",
    "AMENDMENT6_COMPLETION_RECEIPT_SCHEMA",
    "AMENDMENT6_DETERMINISM_SCHEMA",
    "AMENDMENT6_EVENT_EVIDENCE_SCHEMA",
    "AMENDMENT6_EVALUATOR_SOURCE_LEDGER_SCHEMA",
    "AMENDMENT6_FORMAL_MAIN_AUTHORIZATION",
    "AMENDMENT6_OUTCOME_SCHEMA",
    "AMENDMENT6_TRACE_LEDGER_ENTRY_SCHEMA",
    "AMENDMENT6_TRACE_LEDGER_SCHEMA",
    "Amendment6EvaluationBindings",
    "Amendment6EvaluatorIntegrityError",
    "amendment6_canonical_sha256",
    "amendment6_evaluator_binding_source_sha256s",
    "append_amendment6_trace_to_ledger",
    "build_amendment6_abort_receipt",
    "build_amendment6_attack_evidence",
    "build_amendment6_captured_event_evidence",
    "build_amendment6_completion_receipt",
    "build_amendment6_completion_receipt_from_trace_ledger",
    "build_amendment6_determinism_report",
    "build_amendment6_evaluator_source_ledger",
    "build_amendment6_failure_protocol",
    "build_amendment6_outcome_row",
    "build_amendment6_trace_ledger",
    "derive_amendment6_outcome_from_trace",
    "derive_amendment6_qualification_outcomes_from_trace_ledger",
    "validate_amendment6_abort_receipt",
    "validate_amendment6_completion_receipt",
    "validate_amendment6_completion_receipt_from_trace_ledger",
    "validate_amendment6_determinism_report",
    "validate_amendment6_evaluator_source_ledger",
    "validate_amendment6_outcome_row",
    "validate_amendment6_trace_ledger",
    "validate_amendment6_trace_ledger_file",
]
