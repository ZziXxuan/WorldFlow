"""Fail-closed Phase-2 labels from native-planner MetaDrive evidence.

This bridge never runs MetaDrive and never reconstructs events from trajectory
proximity, speed differences, legacy booleans, or world-model predictions.  It
accepts only an already completed :class:`EpisodeTrace` whose full Amendment-6
contract validates against the native evaluation adapter.

The current A6 event contract can prove two entries in the PCWM failure order:
an exact ego--designated-attacker vehicle contact and the ego's native
``out_of_road`` step event.  It does not carry native near-miss, hard-brake, or
route-failure events, so those masks deliberately remain false.  Raw physical
outcomes are stored separately from matched-control attribution evidence.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .geometry import world_to_local
from .planner_response_buffer import PlannerResponseBuffer
from .simulators.amendment6_events import EpisodeEventSummary
from .simulators.phase2_native import (
    PHASE2_NATIVE_METADRIVE_ADAPTER_CONTRACT,
    PHASE2_NATIVE_TRACE_CONTRACT,
    Phase2NativeEventSummary,
    validate_phase2_native_trace_support,
)
from .types import (
    AMENDMENT6_TRACE_SUPPORT_CONTRACT,
    CandidateTrajectory,
    EpisodeTrace,
    SceneObservation,
    validate_amendment6_trace_support,
)

PHASE2_FAILURE_TYPES = (
    "ego_attacker_collision",
    "ego_offroad",
    "near_miss",
    "hard_brake",
    "route_failure",
)
PHASE2_NATIVE_LABEL_SCHEMA = "worldflowtest.phase2_native_metadrive_labels_v1"
_NATIVE_ADAPTER_CONTRACT = "worldflowtest.amendment6_metadrive_evaluation_adapter_v1"
_ACTIVE_MAPV2_SDF_SOURCE = "scenarionet_lane_width_fixed_missing_width_fallback_union_sdf"
_ACTIVE_MAPV2_GRID_ORIGIN_XY = np.asarray([-60.0, -80.0], dtype=np.float32)
_ACTIVE_MAPV2_GRID_RESOLUTION_M = 0.5
_ACTIVE_MAPV2_GRID_SHAPE = (321, 421)
_ACTIVE_MAPV2_MISSING_WIDTH_POLICY = "fixed_half_width"
_ACTIVE_MAPV2_FIXED_HALF_WIDTH_M = 1.8
_CLEAN_PHASE2_CONTROL_INITIAL_STATE_TOLERANCE = 1e-5
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class NativeFailureEvidence:
    """Horizon-aligned raw outcomes plus explicit evidence masks/provenance."""

    labels: NDArray[np.float32]
    label_mask: NDArray[np.bool_]
    label_sources: tuple[str, ...]
    label_time_indices: NDArray[np.int64]
    label_time_mask: NDArray[np.bool_]
    failure_time_index: int | None
    failure_time_mask: bool
    episode_id: str
    attacker_id: str
    event_evidence_sha256: str | None
    evidence_complete: bool
    gap_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        labels = np.asarray(self.labels, dtype=np.float32)
        mask = np.asarray(self.label_mask)
        times = np.asarray(self.label_time_indices, dtype=np.int64)
        time_mask = np.asarray(self.label_time_mask)
        expected = (len(PHASE2_FAILURE_TYPES),)
        if labels.shape != expected or not np.all(np.isfinite(labels)):
            raise ValueError("native failure labels must be finite and match failure order")
        if mask.dtype.kind != "b" or mask.shape != expected:
            raise ValueError("native failure label mask must be boolean and match failure order")
        if times.shape != expected:
            raise ValueError("native failure label times must match failure order")
        if time_mask.dtype.kind != "b" or time_mask.shape != expected:
            raise ValueError("native failure label time mask must be boolean")
        if np.any(labels[~mask] != 0.0) or np.any(times[~time_mask] != -1):
            raise ValueError("unknown native labels/times must use zero/-1 placeholders")
        if len(self.label_sources) != len(PHASE2_FAILURE_TYPES) or any(
            not str(value).strip() for value in self.label_sources
        ):
            raise ValueError("every native failure type requires an evidence source")
        if self.failure_time_mask != (self.failure_time_index is not None):
            raise ValueError("failure time value and mask disagree")
        if self.failure_time_index is not None and self.failure_time_index < 0:
            raise ValueError("known failure time must be non-negative")
        if not self.episode_id or not self.attacker_id:
            raise ValueError("episode and attacker identities must be non-empty")
        if (
            self.event_evidence_sha256 is not None
            and _SHA256_RE.fullmatch(self.event_evidence_sha256) is None
        ):
            raise ValueError("event evidence digest must be lowercase SHA-256")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "label_mask", mask.astype(bool, copy=True))
        object.__setattr__(self, "label_time_indices", times)
        object.__setattr__(self, "label_time_mask", time_mask.astype(bool, copy=True))
        object.__setattr__(self, "failure_time_mask", bool(self.failure_time_mask))
        object.__setattr__(self, "gap_reasons", tuple(sorted(set(self.gap_reasons))))


def _trace_identity(
    trace: EpisodeTrace, *, attribution_actor_id: str | None = None
) -> tuple[str, str]:
    episode_id = trace.metadata.get("episode_id")
    if not isinstance(episode_id, str) or not episode_id.strip():
        episode_id = "unknown_episode"
    attacker_id = (
        trace.observed_adversary.identifier
        if attribution_actor_id is None
        else attribution_actor_id
    )
    return episode_id, attacker_id


NativeEventSummary = EpisodeEventSummary | Phase2NativeEventSummary


def _unknown_evidence(
    trace: EpisodeTrace,
    reasons: list[str],
    *,
    summary: NativeEventSummary | None = None,
    attribution_actor_id: str | None = None,
) -> NativeFailureEvidence:
    episode_id, attacker_id = _trace_identity(
        trace, attribution_actor_id=attribution_actor_id
    )
    sources = (
        "unknown_no_exact_native_collision_evidence",
        "unknown_no_native_ego_out_of_road_evidence",
        "unknown_a6_contract_has_no_native_near_miss_event",
        "unknown_a6_contract_has_no_native_hard_brake_event",
        "unknown_a6_contract_has_no_native_route_failure_event",
    )
    return NativeFailureEvidence(
        labels=np.zeros(len(PHASE2_FAILURE_TYPES), dtype=np.float32),
        label_mask=np.zeros(len(PHASE2_FAILURE_TYPES), dtype=bool),
        label_sources=sources,
        label_time_indices=np.full(len(PHASE2_FAILURE_TYPES), -1, dtype=np.int64),
        label_time_mask=np.zeros(len(PHASE2_FAILURE_TYPES), dtype=bool),
        failure_time_index=None,
        failure_time_mask=False,
        episode_id=episode_id,
        attacker_id=attacker_id,
        event_evidence_sha256=(None if summary is None else summary.logical_sha256),
        evidence_complete=False,
        gap_reasons=tuple(reasons),
    )


def _validated_summary(trace: EpisodeTrace) -> tuple[NativeEventSummary | None, list[str]]:
    gaps: list[str] = []
    if trace.metadata.get("pcwm_phase2_trace_contract") == PHASE2_NATIVE_TRACE_CONTRACT:
        try:
            validate_phase2_native_trace_support(trace)
        except (ImportError, RuntimeError, TypeError, ValueError) as error:
            gaps.append(f"phase2_native_trace_validation_failed:{type(error).__name__}")
            return None, gaps
        if (
            trace.metadata.get("pcwm_phase2_evaluation_adapter_contract")
            != PHASE2_NATIVE_METADRIVE_ADAPTER_CONTRACT
        ):
            gaps.append("missing_native_metadrive_evaluation_adapter_contract")
            return None, gaps
        try:
            summary = Phase2NativeEventSummary.from_dict(trace.event_evidence)
        except (KeyError, TypeError, ValueError) as error:
            gaps.append(f"invalid_episode_event_evidence:{type(error).__name__}")
            return None, gaps
        return summary, gaps

    try:
        validate_amendment6_trace_support(trace)
    except (ImportError, RuntimeError, TypeError, ValueError) as error:
        gaps.append(f"amendment6_trace_validation_failed:{type(error).__name__}")
        return None, gaps
    if trace.metadata.get("amendment6_trace_support_contract") != AMENDMENT6_TRACE_SUPPORT_CONTRACT:
        gaps.append("missing_amendment6_trace_contract")
        return None, gaps
    if trace.metadata.get("amendment6_evaluation_adapter_contract") != _NATIVE_ADAPTER_CONTRACT:
        gaps.append("missing_native_metadrive_evaluation_adapter_contract")
        return None, gaps
    if trace.event_evidence is None:
        gaps.append("missing_episode_event_evidence")
        return None, gaps
    try:
        summary = EpisodeEventSummary.from_dict(trace.event_evidence)
    except (KeyError, TypeError, ValueError) as error:
        gaps.append(f"invalid_episode_event_evidence:{type(error).__name__}")
        return None, gaps
    if not summary.evidence_complete or summary.integrity_errors:
        gaps.append("incomplete_episode_event_evidence")
        return summary, gaps
    if (
        summary.episode_id != trace.metadata.get("episode_id")
        or summary.ego_id != trace.metadata.get("ego_id")
        or summary.tester_id != trace.observed_adversary.identifier
        or summary.transition_count != trace.ego.horizon - 1
    ):
        gaps.append("episode_event_identity_or_timeline_mismatch")
        return summary, gaps
    return summary, gaps


def _execution_is_bound(
    trace: EpisodeTrace,
    role: Literal["attacked", "matched_control"],
) -> tuple[bool, str | None]:
    slot = trace.metadata.get("pcwm_phase2_execution")
    if slot is None:
        slot = trace.metadata.get("amendment6_evaluation_slot")
    if not isinstance(slot, Mapping):
        return False, "missing_amendment6_evaluation_slot"
    requested = slot.get("attack_requested")
    application_count = slot.get("actual_nonfallback_application_count")
    if type(requested) is not bool or type(application_count) is not int:
        return False, "malformed_attack_execution_evidence"
    if role == "attacked":
        if trace.metadata.get("is_no_attack") is not False:
            return False, "attacked_trace_not_explicitly_marked"
        if requested is not True or application_count <= 0:
            return False, "attack_not_executed"
    elif (
        trace.metadata.get("is_no_attack") is not True
        or requested is not False
        or application_count != 0
    ):
        return False, "control_not_native_no_attack"
    return True, None


def extract_native_failure_evidence(
    trace: EpisodeTrace,
    *,
    trace_start_index: int,
    response_horizon: int | None = None,
    role: Literal["attacked", "matched_control"] = "attacked",
    attribution_actor_id: str | None = None,
) -> NativeFailureEvidence:
    """Map only native, provenance-bound event evidence into PCWM label order.

    A completed no-attack trace contains the exact ego contact ledger for every
    traffic actor observed by the native adapter, not only its designated
    tester.  ``attribution_actor_id`` exposes that already-recorded evidence to
    the new single-probe, multi-actor runtime.  It is deliberately restricted
    to matched controls: an attacked trace may only attribute the actor that
    was actually designated and injected by the simulator.
    """

    if not isinstance(trace, EpisodeTrace):
        raise TypeError("trace must be an EpisodeTrace")
    if trace_start_index < 0 or trace_start_index >= trace.ego.horizon:
        raise ValueError("trace_start_index must reference a trace state")
    remaining = trace.ego.horizon - trace_start_index - 1
    horizon = remaining if response_horizon is None else int(response_horizon)
    if horizon <= 0:
        raise ValueError("response_horizon must contain at least one future transition")
    horizon = min(horizon, remaining)

    if attribution_actor_id is not None:
        attribution_actor_id = str(attribution_actor_id).strip()
        if not attribution_actor_id:
            raise ValueError("attribution_actor_id must be non-empty")
        if role != "matched_control":
            raise ValueError(
                "an alternate attribution actor is allowed only for matched controls"
            )
    attacker_id = (
        trace.observed_adversary.identifier
        if attribution_actor_id is None
        else attribution_actor_id
    )
    observed_actors = (trace.observed_adversary, *trace.observed_neighbors)
    actor_matches = [
        actor for actor in observed_actors if actor.identifier == attacker_id
    ]
    if len(actor_matches) != 1:
        raise ValueError(
            "matched-control attribution actor is absent or ambiguous in the "
            "native trace"
        )
    actor = actor_matches[0]
    end_state = trace_start_index + horizon
    if (
        not actor.timeline_reliable
        or actor.horizon != trace.ego.horizon
        or not actor.valid[trace_start_index : end_state + 1].all()
    ):
        raise ValueError(
            "matched-control attribution actor lacks complete reliable time support"
        )

    summary, gaps = _validated_summary(trace)
    if summary is None or gaps:
        return _unknown_evidence(
            trace,
            gaps,
            summary=summary,
            attribution_actor_id=attribution_actor_id,
        )
    execution_bound, execution_gap = _execution_is_bound(trace, role)
    if not execution_bound:
        assert execution_gap is not None
        return _unknown_evidence(
            trace,
            [execution_gap],
            summary=summary,
            attribution_actor_id=attribution_actor_id,
        )
    if trace.invalid_attack or summary.invalid_attack:
        return _unknown_evidence(
            trace,
            ["invalid_attack"],
            summary=summary,
            attribution_actor_id=attribution_actor_id,
        )

    labels = np.zeros(len(PHASE2_FAILURE_TYPES), dtype=np.float32)
    mask = np.zeros(len(PHASE2_FAILURE_TYPES), dtype=bool)
    times = np.full(len(PHASE2_FAILURE_TYPES), -1, dtype=np.int64)
    time_mask = np.zeros(len(PHASE2_FAILURE_TYPES), dtype=bool)
    clean_phase2 = isinstance(summary, Phase2NativeEventSummary)
    sources = (
        [
            "pcwm_phase2_complete_exact_contact_ledger_negative",
            "pcwm_phase2_complete_native_out_of_road_ledger_negative",
            "unknown_phase2_contract_has_no_native_near_miss_event",
            "unknown_phase2_contract_has_no_native_hard_brake_event",
            "unknown_phase2_contract_has_no_native_route_failure_event",
        ]
        if clean_phase2
        else [
            "a6_complete_exact_contact_ledger_no_ego_attacker_contact",
            "a6_complete_native_out_of_road_event_ledger_negative",
            "unknown_a6_contract_has_no_native_near_miss_event",
            "unknown_a6_contract_has_no_native_hard_brake_event",
            "unknown_a6_contract_has_no_native_route_failure_event",
        ]
    )
    mask[:2] = True
    end_transition = trace_start_index + horizon

    shared_nominal_actor = attacker_id != trace.observed_adversary.identifier
    if shared_nominal_actor:
        sources[0] = (
            "pcwm_phase2_shared_nominal_complete_exact_ego_contact_ledger_negative"
            if clean_phase2
            else "a6_shared_nominal_complete_exact_ego_contact_ledger_negative"
        )

    exact_contacts = [
        contact
        for contact in summary.contacts
        if contact.category == "crash_vehicle"
        and contact.source == "exact_physics_pair"
        and contact.native_step_flag
        and contact.involves(summary.ego_id)
        and contact.other_id(summary.ego_id) == attacker_id
    ]
    earlier_contacts = [
        contact for contact in exact_contacts if contact.trace_index <= trace_start_index
    ]
    window_contacts = [
        contact
        for contact in exact_contacts
        if trace_start_index < contact.trace_index <= end_transition
    ]
    non_exact_attacker_contacts = [
        contact
        for contact in summary.contacts
        if contact.category == "crash_vehicle"
        and contact.involves(summary.ego_id)
        and contact.other_id(summary.ego_id) == attacker_id
        and contact.source != "exact_physics_pair"
    ]
    if earlier_contacts:
        mask[0] = False
        sources[0] = "unknown_ego_attacker_contact_precedes_response_anchor"
        gaps.append("ego_attacker_contact_precedes_response_anchor")
    elif window_contacts:
        chosen = min(window_contacts, key=lambda contact: contact.trace_index)
        labels[0] = 1.0
        times[0] = chosen.trace_index - trace_start_index - 1
        time_mask[0] = True
        sources[0] = (
            "pcwm_phase2_shared_nominal_exact_physics_ego_actor_contact"
            if clean_phase2 and shared_nominal_actor
            else "a6_shared_nominal_exact_physics_ego_actor_contact"
            if shared_nominal_actor
            else "pcwm_phase2_exact_physics_ego_attacker_contact"
            if clean_phase2
            else "a6_exact_physics_ego_attacker_contact"
        )
    elif non_exact_attacker_contacts:
        mask[0] = False
        sources[0] = "unknown_non_exact_ego_attacker_contact_source"
        gaps.append("non_exact_ego_attacker_contact_source")

    if clean_phase2:
        outroad_events = [
            event for event in summary.events if event.category == "ego_offroad"
        ]
        trusted_outroad = [
            event
            for event in outroad_events
            if event.native_step_flag
            and event.evidence_source == "pcwm_phase2_native_metadrive_step_info"
        ]
    else:
        outroad_events = [
            event for event in summary.events if event.category == "out_of_road"
        ]
        trusted_outroad = [
            event
            for event in outroad_events
            if event.valid
            and event.ego_id == summary.ego_id
            and event.subject_id == summary.ego_id
            and event.subject_role == "ego"
            and event.counterpart_id == "ego:self"
            and event.evidence_source == "a6_owned_step_predicate"
        ]
    if outroad_events and not trusted_outroad:
        mask[1] = False
        sources[1] = "unknown_non_native_or_malformed_out_of_road_event"
        gaps.append("non_native_or_malformed_out_of_road_event")
    elif trusted_outroad:
        chosen = min(trusted_outroad, key=lambda event: event.first_transition_index)
        if chosen.first_transition_index <= trace_start_index:
            mask[1] = False
            sources[1] = "unknown_ego_out_of_road_precedes_response_anchor"
            gaps.append("ego_out_of_road_precedes_response_anchor")
        elif chosen.first_transition_index <= end_transition:
            labels[1] = 1.0
            times[1] = chosen.first_transition_index - trace_start_index - 1
            time_mask[1] = True
            sources[1] = (
                "pcwm_phase2_native_metadrive_ego_out_of_road_step_flag"
                if clean_phase2
                else "a6_native_metadrive_ego_out_of_road_step_flag"
            )

    positive_times = times[(labels > 0.5) & mask & time_mask]
    failure_time = int(positive_times.min()) if positive_times.size else None
    return NativeFailureEvidence(
        labels=labels,
        label_mask=mask,
        label_sources=tuple(sources),
        label_time_indices=times,
        label_time_mask=time_mask,
        failure_time_index=failure_time,
        failure_time_mask=failure_time is not None,
        episode_id=summary.episode_id,
        attacker_id=attacker_id,
        event_evidence_sha256=summary.logical_sha256,
        evidence_complete=True,
        gap_reasons=tuple(gaps),
    )


def _trace_planner_identity_sha256(trace: EpisodeTrace) -> str | None:
    generic = trace.metadata.get("planner_identity_sha256")
    direct = trace.metadata.get("planner_checkpoint_sha256")
    binding = trace.metadata.get("amendment6_vut_identity_binding")
    bound = binding.get("checkpoint_sha256") if isinstance(binding, Mapping) else None
    values = [value for value in (generic, direct, bound) if value is not None]
    if len(set(values)) > 1:
        raise ValueError("trace planner checkpoint and VUT binding disagree")
    value = generic if generic is not None else (direct if direct is not None else bound)
    return value if isinstance(value, str) else None


def _control_audit(
    attacked: EpisodeTrace,
    attacked_evidence: NativeFailureEvidence,
    control: EpisodeTrace | None,
    *,
    trace_start_index: int,
    response_horizon: int,
    initial_state_tolerance_override: float | None = None,
) -> dict[str, np.ndarray]:
    empty_labels = np.zeros(len(PHASE2_FAILURE_TYPES), dtype=np.float32)
    empty_mask = np.zeros(len(PHASE2_FAILURE_TYPES), dtype=bool)
    if control is None:
        return {
            "matched_control_present": np.asarray(False),
            "matched_control_matched": np.asarray(False),
            "matched_control_is_no_attack": np.asarray(False),
            "matched_control_episode_id": np.asarray("unavailable"),
            "matched_control_event_evidence_sha256": np.asarray("unavailable"),
            "matched_control_failure_labels": empty_labels,
            "matched_control_failure_label_mask": empty_mask,
            "matched_control_same_failure": np.zeros_like(empty_mask),
            "matched_control_same_failure_mask": empty_mask,
            "matched_control_attributable_labels": empty_labels,
            "matched_control_attributable_label_mask": empty_mask,
            "matched_control_gap_reason": np.asarray("control_not_provided"),
        }

    control_remaining = control.ego.horizon - trace_start_index - 1
    if trace_start_index < 0 or control_remaining < response_horizon:
        return {
            "matched_control_present": np.asarray(True),
            "matched_control_matched": np.asarray(False),
            "matched_control_is_no_attack": np.asarray(
                control.metadata.get("is_no_attack") is True
            ),
            "matched_control_episode_id": np.asarray(
                str(control.metadata.get("episode_id", "unavailable"))
            ),
            "matched_control_event_evidence_sha256": np.asarray("unavailable"),
            "matched_control_failure_labels": empty_labels,
            "matched_control_failure_label_mask": empty_mask,
            "matched_control_same_failure": np.zeros_like(empty_mask),
            "matched_control_same_failure_mask": empty_mask,
            "matched_control_attributable_labels": empty_labels,
            "matched_control_attributable_label_mask": empty_mask,
            "matched_control_gap_reason": np.asarray(
                "control_horizon_does_not_cover_attacked_response_window"
            ),
        }

    from .evaluation.protocol import FailureProtocol, FailureProtocolConfig

    control_evidence = extract_native_failure_evidence(
        control,
        trace_start_index=trace_start_index,
        response_horizon=response_horizon,
        role="matched_control",
    )
    clean_phase2_pair = (
        attacked.metadata.get("pcwm_phase2_trace_contract")
        == PHASE2_NATIVE_TRACE_CONTRACT
        and control.metadata.get("pcwm_phase2_trace_contract")
        == PHASE2_NATIVE_TRACE_CONTRACT
    )
    tolerance = (
        initial_state_tolerance_override
        if initial_state_tolerance_override is not None
        else (
            _CLEAN_PHASE2_CONTROL_INITIAL_STATE_TOLERANCE
            if clean_phase2_pair
            else FailureProtocolConfig().initial_state_tolerance
        )
    )
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("matched-control initial-state tolerance must be non-negative")
    protocol = FailureProtocol(
        FailureProtocolConfig(initial_state_tolerance=tolerance)
    )
    matched = protocol.controls_match(attacked, control)
    is_no_attack = protocol.is_no_attack(control) and (control.metadata.get("is_no_attack") is True)
    common_mask = (
        attacked_evidence.label_mask & control_evidence.label_mask & matched & is_no_attack
    )
    same = (attacked_evidence.labels > 0.5) & (control_evidence.labels > 0.5) & common_mask
    attributable = (
        (attacked_evidence.labels > 0.5) & ~(control_evidence.labels > 0.5) & common_mask
    ).astype(np.float32)
    return {
        "matched_control_present": np.asarray(True),
        "matched_control_matched": np.asarray(matched),
        "matched_control_is_no_attack": np.asarray(is_no_attack),
        "matched_control_episode_id": np.asarray(control_evidence.episode_id),
        "matched_control_event_evidence_sha256": np.asarray(
            control_evidence.event_evidence_sha256 or "unavailable"
        ),
        "matched_control_failure_labels": control_evidence.labels,
        "matched_control_failure_label_mask": control_evidence.label_mask,
        "matched_control_same_failure": same,
        "matched_control_same_failure_mask": common_mask,
        "matched_control_attributable_labels": attributable,
        "matched_control_attributable_label_mask": common_mask,
        "matched_control_gap_reason": np.asarray(
            "none" if matched and is_no_attack else "control_not_strictly_matched_no_attack"
        ),
        "matched_control_initial_state_tolerance": np.asarray(
            tolerance, dtype=np.float64
        ),
    }


def _metadata_scalar(value: object, *, name: str) -> object:
    array = np.asarray(value)
    if array.shape != ():
        raise ValueError(f"Phase-2 {name} must be a scalar")
    return array.item()


def _require_training_sdf(observation: SceneObservation) -> dict[str, np.ndarray]:
    metadata = observation.metadata
    required = {
        "drivable_sdf_grid",
        "drivable_grid_origin_xy",
        "drivable_grid_resolution_m",
        "drivable_geometry_source",
        "drivable_geometry_valid",
        "drivable_polygon_sha256",
        "drivable_polygon_count",
        "drivable_geometry_audit_json",
        "drivable_geometry_frame_source",
    }
    missing = required.difference(metadata)
    if missing:
        raise ValueError(f"Phase-2 response requires complete map-v2 SDF: {sorted(missing)}")

    geometry_valid = _metadata_scalar(
        metadata["drivable_geometry_valid"], name="drivable_geometry_valid"
    )
    if not isinstance(geometry_valid, (bool, np.bool_)) or not bool(geometry_valid):
        raise ValueError("Phase-2 response requires drivable_geometry_valid=true")
    source = _metadata_scalar(metadata["drivable_geometry_source"], name="drivable_geometry_source")
    if source != _ACTIVE_MAPV2_SDF_SOURCE:
        raise ValueError(f"Phase-2 response has unapproved SDF provenance: {source!r}")
    frame_source = _metadata_scalar(
        metadata["drivable_geometry_frame_source"],
        name="drivable_geometry_frame_source",
    )
    if frame_source != "live_metadrive_ego_at_attack_anchor":
        raise ValueError("Phase-2 SDF must be constructed in the live MetaDrive ego frame")

    grid = np.asarray(metadata["drivable_sdf_grid"])
    origin = np.asarray(metadata["drivable_grid_origin_xy"])
    resolution = np.asarray(metadata["drivable_grid_resolution_m"])
    if grid.shape != _ACTIVE_MAPV2_GRID_SHAPE or not np.all(np.isfinite(grid)):
        raise ValueError(
            f"Phase-2 drivable_sdf_grid must be finite shape {_ACTIVE_MAPV2_GRID_SHAPE}"
        )
    if origin.shape != (2,) or not np.array_equal(
        origin.astype(np.float32), _ACTIVE_MAPV2_GRID_ORIGIN_XY
    ):
        raise ValueError("Phase-2 drivable_grid_origin_xy must equal [-60,-80]")
    if (
        resolution.shape != ()
        or not np.isfinite(resolution)
        or float(resolution).hex() != float(_ACTIVE_MAPV2_GRID_RESOLUTION_M).hex()
    ):
        raise ValueError("Phase-2 drivable_grid_resolution_m must equal 0.5")

    polygon_sha = _metadata_scalar(
        metadata["drivable_polygon_sha256"], name="drivable_polygon_sha256"
    )
    if (
        not isinstance(polygon_sha, str)
        or _SHA256_RE.fullmatch(polygon_sha) is None
        or polygon_sha == "0" * 64
    ):
        raise ValueError("Phase-2 drivable_polygon_sha256 must be a non-zero SHA-256")
    polygon_count = _metadata_scalar(
        metadata["drivable_polygon_count"], name="drivable_polygon_count"
    )
    if isinstance(polygon_count, (bool, np.bool_)) or not isinstance(
        polygon_count, (int, np.integer)
    ):
        raise TypeError("Phase-2 drivable_polygon_count must be an integer")
    if int(polygon_count) <= 0:
        raise ValueError("Phase-2 drivable_polygon_count must be positive")

    audit_text = _metadata_scalar(
        metadata["drivable_geometry_audit_json"], name="drivable_geometry_audit_json"
    )
    if not isinstance(audit_text, str):
        raise TypeError("Phase-2 drivable_geometry_audit_json must be a JSON string")
    try:
        audit = json.loads(audit_text)
    except json.JSONDecodeError as error:
        raise ValueError("Phase-2 drivable_geometry_audit_json is invalid JSON") from error
    if not isinstance(audit, dict):
        raise TypeError("Phase-2 drivable geometry audit must be a JSON object")
    if audit.get("missing_width_policy") != _ACTIVE_MAPV2_MISSING_WIDTH_POLICY:
        raise ValueError("Phase-2 audit must declare missing_width_policy=fixed_half_width")
    fixed_half_width = audit.get("fixed_half_width_m")
    if isinstance(fixed_half_width, bool) or not isinstance(fixed_half_width, (int, float)):
        raise TypeError("Phase-2 audit fixed_half_width_m must be numeric")
    if float(fixed_half_width).hex() != float(_ACTIVE_MAPV2_FIXED_HALF_WIDTH_M).hex():
        raise ValueError("Phase-2 audit fixed_half_width_m must equal 1.8")

    return {
        "drivable_polygon_sha256": np.asarray(polygon_sha),
        "drivable_polygon_count": np.asarray(int(polygon_count), dtype=np.int64),
        "drivable_geometry_audit_json": np.asarray(audit_text),
        "drivable_geometry_frame_source": np.asarray(frame_source),
    }


def add_native_metadrive_response(
    buffer: PlannerResponseBuffer,
    *,
    observation: SceneObservation,
    candidate: CandidateTrajectory,
    trace: EpisodeTrace,
    trace_start_index: int,
    planner_id: int,
    replan_index: int,
    planner_identity_sha256: str | None = None,
    planner_identity_kind: str | None = None,
    planner_checkpoint_sha256: str | None = None,
    control_trace: EpisodeTrace | None = None,
    candidate_id: str | None = None,
    additional_evidence_metadata: Mapping[str, object] | None = None,
    planner_behavior_probe_override: np.ndarray | None = None,
    planner_behavior_probe_episode_id_override: str | None = None,
    planner_behavior_probe_source_override: str | None = None,
    matched_control_initial_state_tolerance: float | None = None,
) -> NativeFailureEvidence:
    """Extract strict native labels and append one auditable buffer record."""

    if tuple(buffer.failure_types) != PHASE2_FAILURE_TYPES:
        raise ValueError("PlannerResponseBuffer failure order differs from Phase-2 contract")
    sdf_provenance = _require_training_sdf(observation)
    if planner_id not in (1, 2, 3, 4, 5, 6):
        raise ValueError(
            "Phase-2 native planner_id must be one of 1, 2, 3, 4, 5, or 6"
        )
    resolved_identity = planner_identity_sha256 or planner_checkpoint_sha256
    if not isinstance(resolved_identity, str) or _SHA256_RE.fullmatch(resolved_identity) is None or (
        resolved_identity == "0" * 64
    ):
        raise ValueError("planner identity must be a non-zero lowercase SHA-256")
    if (
        planner_identity_sha256 is not None
        and planner_checkpoint_sha256 is not None
        and planner_identity_sha256 != planner_checkpoint_sha256
    ):
        raise ValueError("planner checkpoint and generic identity SHA-256 disagree")
    bound_identity = _trace_planner_identity_sha256(trace)
    if bound_identity != resolved_identity:
        raise ValueError("planner identity is not bound to the native trace")
    trace_identity_kind = trace.metadata.get("planner_identity_kind")
    resolved_identity_kind = planner_identity_kind or (
        trace_identity_kind
        if isinstance(trace_identity_kind, str)
        else ("checkpoint_sha256" if planner_checkpoint_sha256 is not None else "unknown")
    )
    if (
        isinstance(trace_identity_kind, str)
        and trace_identity_kind != resolved_identity_kind
    ):
        raise ValueError("planner identity kind disagrees with native trace")
    declared_planner_id = trace.metadata.get("planner_id")
    if declared_planner_id is not None and declared_planner_id != planner_id:
        raise ValueError("planner_id disagrees with native trace metadata")
    if observation.scene_id != trace.scene_id:
        raise ValueError("observation and native trace scene_id disagree")
    scenario_seed = trace.metadata.get("scenario_seed")
    if type(scenario_seed) is not int or scenario_seed < 0:
        raise ValueError("native trace requires a non-negative scenario_seed")

    evidence = extract_native_failure_evidence(
        trace,
        trace_start_index=trace_start_index,
        response_horizon=candidate.trajectory.horizon,
        role="attacked",
    )
    effective_response_horizon = min(
        candidate.trajectory.horizon,
        trace.ego.horizon - trace_start_index - 1,
    )
    control_audit = _control_audit(
        trace,
        evidence,
        control_trace,
        trace_start_index=trace_start_index,
        response_horizon=effective_response_horizon,
        initial_state_tolerance_override=matched_control_initial_state_tolerance,
    )
    audit_metadata: dict[str, object] = {
        "phase2_native_label_schema": np.asarray(PHASE2_NATIVE_LABEL_SCHEMA),
        "raw_failure_label_semantics": np.asarray(
            "native_physical_outcome_not_matched_control_attribution"
        ),
        "native_event_evidence_sha256": np.asarray(evidence.event_evidence_sha256 or "unavailable"),
        "native_event_evidence_complete": np.asarray(evidence.evidence_complete),
        "native_failure_label_time_indices": evidence.label_time_indices,
        "native_failure_label_time_mask": evidence.label_time_mask,
        "native_failure_gap_reasons_json": np.asarray(
            json.dumps(list(evidence.gap_reasons), separators=(",", ":"))
        ),
        "native_designated_attacker_id": np.asarray(evidence.attacker_id),
        "native_attack_invalid": np.asarray(trace.invalid_attack),
        "planner_provenance_source": np.asarray(
            "phase2_bridge_argument_bound_to_trace_planner_identity"
        ),
        **sdf_provenance,
        **control_audit,
    }
    if additional_evidence_metadata is not None:
        overlap = set(audit_metadata).intersection(additional_evidence_metadata)
        if overlap:
            raise ValueError(
                "additional evidence metadata cannot replace native audit fields: "
                f"{sorted(overlap)}"
            )
        audit_metadata.update(additional_evidence_metadata)
    override_values = (
        planner_behavior_probe_override,
        planner_behavior_probe_episode_id_override,
        planner_behavior_probe_source_override,
    )
    if any(value is not None for value in override_values) and not all(
        value is not None for value in override_values
    ):
        raise ValueError("behavior probe override requires trajectory, episode id, and source")
    behavior_probe = planner_behavior_probe_override
    behavior_probe_episode_id = planner_behavior_probe_episode_id_override
    behavior_probe_source = planner_behavior_probe_source_override
    if behavior_probe is not None:
        behavior_probe = np.asarray(behavior_probe, dtype=np.float64)
        if behavior_probe.ndim != 2 or behavior_probe.shape[1] != 4:
            raise ValueError("behavior probe override must have shape [T,4]")
        # The nominal probe is a property of (scene, planner), not of the
        # attacked rollout.  Truncating it at an attacked terminal event leaks
        # the outcome through the behavior mask and makes the same planner
        # appear to have different nominal behavior across candidates.
        behavior_probe = behavior_probe[: candidate.trajectory.horizon]
    elif control_trace is not None:
        behavior_probe = world_to_local(
            control_trace.ego.states[1 : candidate.trajectory.horizon + 1],
            observation.frame_origin,
            observation.frame_yaw,
        )
        behavior_probe_episode_id = str(control_trace.metadata["episode_id"])
        behavior_probe_source = "native_metadrive_no_attack_observed_trace"
    added = buffer.add_verified_rollout(
        observation=observation,
        candidate=candidate,
        trace=trace,
        trace_start_index=trace_start_index,
        planner_id=planner_id,
        episode_id=evidence.episode_id,
        replan_index=replan_index,
        failure_labels=evidence.labels,
        failure_label_mask=evidence.label_mask,
        failure_label_sources=evidence.label_sources,
        failure_time_index=evidence.failure_time_index,
        failure_time_mask=evidence.failure_time_mask,
        candidate_id=candidate_id,
        planner_checkpoint_sha256=planner_checkpoint_sha256,
        planner_identity_sha256=resolved_identity,
        planner_identity_kind=resolved_identity_kind,
        seed=scenario_seed,
        planner_behavior_probe=behavior_probe,
        planner_behavior_probe_episode_id=behavior_probe_episode_id,
        planner_behavior_probe_source=behavior_probe_source,
        evidence_metadata=audit_metadata,
    )
    if not added:
        raise ValueError("native trace contains no executed response after trace_start_index")
    return evidence


__all__ = [
    "PHASE2_FAILURE_TYPES",
    "PHASE2_NATIVE_LABEL_SCHEMA",
    "NativeFailureEvidence",
    "add_native_metadrive_response",
    "extract_native_failure_evidence",
]
