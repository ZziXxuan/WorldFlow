"""Shared, auditable serialization for Contact-Flow native training evidence."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .geometry import world_to_local
from .phase2_native_labels import extract_native_failure_evidence
from .provenance import file_sha256

ONPOLICY_CONTACT_ACQUISITION_SCHEMA = (
    "worldflowtest.amortized_contact_onpolicy_acquisition_v1"
)
GUIDED_RESPONSE_ACQUISITION_SCHEMA = (
    "worldflowtest.guided_contact_native_response_acquisition_v1"
)


def write_amortized_contact_context(
    path: Path,
    *,
    scene_id: str,
    planner_probe: NDArray[np.float32],
    bank: Any,
    scene: Any,
) -> dict[str, object]:
    """Atomically store the exact world/planner context used for generation."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    if (
        scene.ego_history_mask is None
        or scene.map_mask is None
        or scene.drivable_sdf is None
        or scene.ego_size_m is None
    ):
        raise ValueError("structured scene lacks required context tensors")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            schema=np.asarray("worldflowtest.amortized_contact_context_v1"),
            scene_id=np.asarray(scene_id),
            actor_ids=np.asarray(bank.actor_ids, dtype=np.str_),
            actor_history=bank.history,
            actor_history_mask=bank.history_mask,
            actor_nominal_future=bank.nominal_future,
            actor_nominal_future_mask=bank.nominal_future_mask,
            actor_size_m=bank.size_m,
            ego_history=scene.ego_history[0].cpu().numpy(),
            ego_history_mask=scene.ego_history_mask[0].cpu().numpy(),
            ego_size_m=scene.ego_size_m[0].cpu().numpy(),
            planner_probe=planner_probe,
            map_context=scene.map_context[0].cpu().numpy(),
            map_mask=scene.map_mask[0].cpu().numpy(),
            drivable_sdf_grid=scene.drivable_sdf.grid[0, 0].cpu().numpy(),
            drivable_grid_origin_xy=scene.drivable_sdf.origin_xy[0].cpu().numpy(),
            drivable_grid_resolution_m=scene.drivable_sdf.resolution_m[0].cpu().numpy(),
            native_event_evidence_sha256=np.asarray(bank.native_event_evidence_sha256),
        )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return {
        "path": str(Path(path.parent.name) / path.name),
        "sha256": file_sha256(path),
        "actor_count": len(bank.actor_ids),
        "nominal_future_source": bank.nominal_future_source,
    }


def native_attack_trace_payload(trace: Any, *, observation: Any) -> dict[str, object]:
    """Serialize one native trace and its exact event-evidence labels."""

    origin = np.asarray(observation.frame_origin, dtype=np.float64)
    yaw = float(observation.frame_yaw)
    evidence = extract_native_failure_evidence(
        trace,
        trace_start_index=0,
        response_horizon=30,
        role="attacked",
    )
    return {
        "ego_states_local": world_to_local(trace.ego.states, origin, yaw).tolist(),
        "attacker_states_local": world_to_local(
            trace.observed_adversary.states, origin, yaw
        ).tolist(),
        "attacker_valid": trace.observed_adversary.valid.tolist(),
        "dt": trace.ego.dt,
        "native_failure_labels": evidence.labels.tolist(),
        "native_failure_label_mask": evidence.label_mask.tolist(),
        "native_failure_time_indices": evidence.label_time_indices.tolist(),
        "native_failure_time_mask": evidence.label_time_mask.tolist(),
        "native_evidence_complete": evidence.evidence_complete,
        "event_evidence_sha256": (
            None
            if trace.event_evidence is None
            else trace.event_evidence.get("logical_sha256")
        ),
    }


__all__ = [
    "GUIDED_RESPONSE_ACQUISITION_SCHEMA",
    "ONPOLICY_CONTACT_ACQUISITION_SCHEMA",
    "native_attack_trace_payload",
    "write_amortized_contact_context",
]
