"""Strict native-evidence adapter for low-dimensional Flow acquisition."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .amortized_contact_flow import (
    CONTACT_MANIFOLD_COORDINATE_FIELDS,
    MOTION_PRIMITIVE_FIELDS,
    AmortizedContactFlowConfig,
)
from .contact_decoder_acquisition import CONTACT_DECODER_CONTRACT
from .g8.dynamics import G8DynamicsConfig

DIRECT_CEM_ACQUISITION_SCHEMA = "worldflowtest.g10_actor_bound_eight_direction_direct_cem_v1"


@dataclass(frozen=True)
class NativePrimitiveSupervision:
    """One executed attack joined to its pre-execution primitive coordinates."""

    scene_id: str
    candidate_id: str
    actor_id: str
    mechanism_id: int
    requested_direction_id: int
    target_contact_step: int
    parameters: tuple[float, float, float, float, float]
    native_collision: bool
    native_direction_id: int | None
    native_invalid: bool
    native_offroad: bool
    native_evidence_complete: bool
    flow_supervision: bool


def _candidate_index(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for slot in row.get("schedule", []):
        if not slot.get("selected_for_execution", False):
            continue
        direction = slot.get("requested_direction_id")
        actor_id = slot.get("assigned_actor_id")
        contact_step = slot.get("target_contact_step")
        if (
            isinstance(direction, bool)
            or not isinstance(direction, int)
            or not 0 <= direction < 8
            or not isinstance(actor_id, str)
            or not actor_id
            or isinstance(contact_step, bool)
            or not isinstance(contact_step, int)
            or contact_step < 1
        ):
            raise ValueError("Direct-CEM schedule has an invalid executed slot")
        for candidate in slot.get("candidates", []):
            candidate_id = candidate.get("candidate_id")
            risk_type = candidate.get("risk_type")
            parameters = candidate.get("motion_primitive_parameters")
            if not isinstance(candidate_id, str) or not candidate_id:
                raise ValueError("Direct-CEM candidate lacks an identity")
            if candidate_id in indexed:
                raise ValueError("Direct-CEM candidate identity is duplicated")
            if risk_type not in {"cut-in", "hard-brake"}:
                raise ValueError("Direct-CEM candidate mechanism is unsupported")
            if (
                not isinstance(parameters, list)
                or len(parameters) != len(MOTION_PRIMITIVE_FIELDS)
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    or not 0.0 <= float(value) <= 1.0
                    for value in parameters
                )
            ):
                raise ValueError("Direct-CEM candidate lacks finite five-D parameters")
            indexed[candidate_id] = {
                "actor_id": actor_id,
                "mechanism_id": 0 if risk_type == "cut-in" else 1,
                "requested_direction_id": direction,
                "target_contact_step": contact_step,
                "parameters": tuple(float(value) for value in parameters),
            }
    return indexed


def native_primitive_supervision(
    report: dict[str, Any],
) -> tuple[NativePrimitiveSupervision, ...]:
    """Retain every executed row and mark, rather than filter, Flow support."""

    if report.get("schema") != DIRECT_CEM_ACQUISITION_SCHEMA:
        raise ValueError("not an actor-bound eight-direction Direct-CEM report")
    contract = report.get("decoder_contract")
    if contract is not None:
        if not isinstance(contract, dict) or contract.get("schema") != CONTACT_DECODER_CONTRACT:
            raise ValueError("unknown acquisition decoder contract")
        if (
            contract.get("contact_steps_are_one_based") is not True
            or contract.get("second_legacy_projection_applied") is not False
        ):
            raise ValueError("acquisition decoder execution semantics differ")
        AmortizedContactFlowConfig(**contract["model_config"])
        G8DynamicsConfig(**contract["dynamics_config"])
        expected_fields = CONTACT_MANIFOLD_COORDINATE_FIELDS
    else:
        expected_fields = MOTION_PRIMITIVE_FIELDS
    if report.get("motion_primitive_fields") != list(expected_fields):
        raise ValueError("Direct-CEM report does not bind the five-D primitive semantics")
    if report.get("fixed_world_source") != "waymo_train_runtime_view":
        raise PermissionError("primitive acquisition must use the train runtime view")
    if any(
        report.get(name) is not False
        for name in ("validation_split_accessed", "sealed_test_accessed")
    ):
        raise PermissionError("primitive acquisition cannot consume validation or sealed data")
    if report.get("baseline_uses_attacked_outcomes_for_generation") is not False:
        raise ValueError("primitive acquisition generation must be outcome-blind")
    output: list[NativePrimitiveSupervision] = []
    seen: set[str] = set()
    for row in report.get("rows", []):
        scene_id = row.get("scene_id")
        if not isinstance(scene_id, str) or not scene_id:
            raise ValueError("Direct-CEM row lacks a scene identity")
        candidates = _candidate_index(row)
        native_results = row.get("native_results", [])
        if len(native_results) != row.get("native_requests"):
            raise ValueError("Direct-CEM native request/result counts differ")
        for result in native_results:
            candidate_id = result.get("candidate_id")
            if candidate_id not in candidates:
                raise ValueError("native result is absent from the pre-execution schedule")
            if candidate_id in seen:
                raise ValueError("native result identity is duplicated")
            seen.add(candidate_id)
            if result.get("scene_id") != scene_id:
                raise ValueError("native result moved to another scene")
            candidate = candidates[candidate_id]
            metadata = result.get("metadata")
            if not isinstance(metadata, dict):
                raise TypeError("native result lacks evidence metadata")
            if metadata.get("predictions_used_as_labels") is not False:
                raise ValueError("model predictions cannot be native labels")
            evidence_complete = metadata.get("native_event_evidence_complete") is True
            native_collision = result.get("collision") is True
            native_invalid = result.get("invalid_attack") is True
            native_offroad = result.get("offroad") is True
            direction = result.get("semantic_mode")
            if direction is not None and (
                isinstance(direction, bool)
                or not isinstance(direction, int)
                or not 0 <= direction < 8
            ):
                raise ValueError("native direction lies outside the eight-contact taxonomy")
            flow_support = bool(
                evidence_complete
                and native_collision
                and not native_invalid
                and not native_offroad
                and direction == candidate["requested_direction_id"]
            )
            output.append(
                NativePrimitiveSupervision(
                    scene_id=scene_id,
                    candidate_id=candidate_id,
                    actor_id=candidate["actor_id"],
                    mechanism_id=candidate["mechanism_id"],
                    requested_direction_id=candidate["requested_direction_id"],
                    target_contact_step=candidate["target_contact_step"],
                    parameters=candidate["parameters"],
                    native_collision=native_collision,
                    native_direction_id=direction,
                    native_invalid=native_invalid,
                    native_offroad=native_offroad,
                    native_evidence_complete=evidence_complete,
                    flow_supervision=flow_support,
                )
            )
    reported_rollouts = report.get("native_summary", {}).get("native_rollouts")
    if reported_rollouts != len(output):
        raise ValueError("primitive acquisition rows do not replay the native summary")
    return tuple(output)


def primitive_acquisition_summary(
    rows: tuple[NativePrimitiveSupervision, ...],
) -> dict[str, Any]:
    """Summarize support without changing the executed data population."""

    supported = [row for row in rows if row.flow_supervision]
    directions = sorted({row.native_direction_id for row in supported})
    return {
        "executed_rows_retained": len(rows),
        "flow_supervision_rows": len(supported),
        "flow_supervision_fraction": len(supported) / len(rows) if rows else 0.0,
        "native_direction_ids_with_flow_supervision": directions,
        "native_direction_coverage": len(directions),
        "outcome_rows_filtered": 0,
    }


__all__ = [
    "DIRECT_CEM_ACQUISITION_SCHEMA",
    "NativePrimitiveSupervision",
    "native_primitive_supervision",
    "primitive_acquisition_summary",
]
