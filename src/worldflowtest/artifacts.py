"""Lossless, pickle-free storage for simulator traces and protocol evidence.

Persisting the real attacked and no-attack trajectories makes every verified
failure auditable after the run. The format stores arrays plus a JSON header,
avoids executable pickle payloads, and returns a SHA-256 content fingerprint.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from .types import (
    AMENDMENT6_TRACE_SUPPORT_CONTRACT,
    FORMAL_TRACE_SUPPORT_CONTRACT,
    EpisodeTrace,
    ObservedVehicleTrajectory,
    VehicleTrajectory,
    validate_amendment6_trace_support,
    validate_formal_trace_support,
)
from .provenance import atomic_bytes


# Schema v2 added neighbor identity/masks, while v3 added the designated
# adversary's identity/support.  Schema v4 is the first format with an explicit
# reset-scoped event/contact envelope.  The stronger v5 *semantic* support
# declaration adds dual-route/environment metadata without changing the
# pickle-free array layout, so the numeric artifact schema remains v4.  Never
# rewrite old traces in place merely because newer code can read the arrays.
TRACE_SCHEMA_VERSION = 4
FORMAL_ACTOR_TIME_MINIMUM_SCHEMA_VERSION = 3
AMENDMENT6_TRACE_SCHEMA_VERSION = 4
SUPPORTED_TRACE_SCHEMA_VERSIONS = (1, 2, 3, TRACE_SCHEMA_VERSION)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return repr(value)


def save_episode_trace(trace: EpisodeTrace, path: str | Path) -> tuple[Path, str]:
    """Atomically save one simulator trace and return its content fingerprint.

    Saving a trace does not itself declare a failure; it preserves the evidence
    later consumed by the matched-control protocol. The temporary-file replace
    avoids leaving a partially written artifact after interruption.
    """

    if trace.metadata.get("trace_support_contract") == FORMAL_TRACE_SUPPORT_CONTRACT:
        validate_formal_trace_support(trace)
    if (
        trace.metadata.get("amendment6_trace_support_contract")
        == AMENDMENT6_TRACE_SUPPORT_CONTRACT
    ):
        validate_amendment6_trace_support(trace)

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "schema_version": TRACE_SCHEMA_VERSION,
        "scene_id": trace.scene_id,
        "map_cluster": trace.map_cluster,
        "risk_type": trace.risk_type,
        "wall_time_s": trace.wall_time_s,
        # Raw timing samples remain in the pickle-free JSON header.  The unit
        # is seconds (documented by EpisodeTrace); downstream runners may then
        # compute their preregistered mean/p50/p95 without losing information.
        "planner_step_times": list(trace.planner_step_times),
        "simulator_step_times": list(trace.simulator_step_times),
        "tester_step_times": list(trace.tester_step_times),
        "invalid_attack": trace.invalid_attack,
        "attributable": trace.attributable,
        "route_deviation": trace.route_deviation,
        "stuck": trace.stuck,
        "offroad": trace.offroad,
        # ``None`` is intentionally distinct from an empty, validated A6
        # event-free episode.  Only the event adapter may produce the latter.
        "event_evidence": (
            dict(trace.event_evidence) if trace.event_evidence is not None else None
        ),
        "metadata": dict(trace.metadata),
        "ego": {
            "dt": trace.ego.dt,
            "length": trace.ego.length,
            "width": trace.ego.width,
        },
        "adversary": {
            "dt": trace.observed_adversary.dt,
            "length": trace.observed_adversary.length,
            "width": trace.observed_adversary.width,
            "identifier": trace.observed_adversary.identifier,
            "start_index": trace.observed_adversary.start_index,
            "timeline_reliable": trace.observed_adversary.timeline_reliable,
        },
        "neighbors": [
            {
                "dt": item.dt,
                "length": item.length,
                "width": item.width,
                "identifier": item.identifier,
                "start_index": item.start_index,
                "timeline_reliable": item.timeline_reliable,
            }
            for item in trace.observed_neighbors
        ],
    }
    arrays = {
        "header_json": np.asarray(
            json.dumps(header, default=_json_default, sort_keys=True)
        ),
        "ego": trace.ego.states,
        "adversary": trace.observed_adversary.states,
        "adversary_valid": trace.observed_adversary.valid,
        **{
            f"neighbor_{index:03d}": neighbor.states
            for index, neighbor in enumerate(trace.observed_neighbors)
        },
        **{
            f"neighbor_valid_{index:03d}": neighbor.valid
            for index, neighbor in enumerate(trace.observed_neighbors)
        },
    }
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)  # type: ignore[arg-type]
    atomic_bytes(destination, buffer.getvalue())
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    return destination, digest


def load_episode_trace(
    path: str | Path,
    *,
    require_formal_support: bool = False,
    require_amendment6_support: bool = False,
) -> EpisodeTrace:
    """Reconstruct a trace without enabling executable deserialization.

    Schema-v1/v2 artifacts remain readable for historical inspection.  A
    formal caller must opt into ``require_formal_support``; that path accepts
    schema v3+ and validates concrete actor/time support rather than trusting a
    metadata declaration.  ``require_amendment6_support`` is stronger: it
    accepts only schema v4 and validates the event/contact envelope as well.
    """

    source = Path(path)
    with np.load(source, allow_pickle=False) as data:
        header = json.loads(str(data["header_json"].item()))
        schema_version = header.get("schema_version")
        if (
            isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version not in SUPPORTED_TRACE_SCHEMA_VERSIONS
        ):
            raise ValueError(f"unsupported trace schema: {header.get('schema_version')!r}")
        if (
            require_formal_support
            and schema_version < FORMAL_ACTOR_TIME_MINIMUM_SCHEMA_VERSION
        ):
            raise ValueError(
                "formal trace evidence requires schema "
                f"{FORMAL_ACTOR_TIME_MINIMUM_SCHEMA_VERSION}, got {schema_version}"
            )
        if require_amendment6_support and schema_version != AMENDMENT6_TRACE_SCHEMA_VERSION:
            raise ValueError(
                "Amendment #6 trace evidence requires schema "
                f"{AMENDMENT6_TRACE_SCHEMA_VERSION}, got {schema_version}"
            )
        boolean_fields = (
            "invalid_attack",
            "attributable",
            "route_deviation",
            "stuck",
            "offroad",
        )
        for field_name in boolean_fields:
            if not isinstance(header.get(field_name), bool):
                raise ValueError(
                    f"trace header {field_name} must be a native JSON boolean"
                )
        raw_metadata = header.get("metadata")
        if not isinstance(raw_metadata, dict):
            raise ValueError("trace header metadata must be a JSON object")
        for field_name in (
            "is_no_attack",
            "attack_executed",
            "observation_horizon_censored",
        ):
            if field_name in raw_metadata and not isinstance(
                raw_metadata[field_name], bool
            ):
                raise ValueError(
                    "trace metadata "
                    f"{field_name} must be a native JSON boolean when present"
                )

        if schema_version >= AMENDMENT6_TRACE_SCHEMA_VERSION:
            if "event_evidence" not in header:
                raise ValueError("trace schema-v4 missing event_evidence field")
            raw_event_evidence = header["event_evidence"]
            if raw_event_evidence is not None and not isinstance(
                raw_event_evidence, dict
            ):
                raise ValueError("trace schema-v4 event_evidence must be an object or null")
        else:
            raw_event_evidence = None

        def trajectory(name: str, specification: dict[str, Any]) -> VehicleTrajectory:
            return VehicleTrajectory(
                np.asarray(data[name], dtype=np.float64),
                dt=float(specification["dt"]),
                length=float(specification["length"]),
                width=float(specification["width"]),
            )

        ego = trajectory("ego", header["ego"])
        stored_adversary = trajectory("adversary", header["adversary"])
        if schema_version < 3:
            adversary: VehicleTrajectory = stored_adversary
        else:
            adversary_specification = header["adversary"]
            adversary_validity_name = "adversary_valid"
            if adversary_validity_name not in data:
                raise ValueError("trace schema-v3 missing adversary validity array")
            raw_identifier = adversary_specification.get("identifier")
            raw_reliable = adversary_specification.get("timeline_reliable")
            raw_start = adversary_specification.get("start_index")
            raw_validity = np.asarray(data[adversary_validity_name])
            if not isinstance(raw_identifier, str) or not raw_identifier.strip():
                raise ValueError("trace schema-v3 adversary identifier must be non-empty")
            if not isinstance(raw_reliable, bool):
                raise ValueError("trace schema-v3 adversary timeline_reliable must be boolean")
            if isinstance(raw_start, bool) or not isinstance(raw_start, int):
                raise ValueError("trace schema-v3 adversary start_index must be an integer")
            if raw_validity.dtype.kind != "b":
                raise ValueError("trace schema-v3 adversary validity must be boolean")
            observed_adversary = ObservedVehicleTrajectory(
                states=stored_adversary.states,
                dt=stored_adversary.dt,
                length=stored_adversary.length,
                width=stored_adversary.width,
                identifier=raw_identifier,
                valid=np.asarray(raw_validity, dtype=np.bool_),
                timeline_reliable=raw_reliable,
            )
            if raw_start != observed_adversary.start_index:
                raise ValueError(
                    "adversary start_index does not match its validity mask: "
                    f"{observed_adversary.identifier!r}"
                )
            adversary = observed_adversary
        neighbors_list: list[ObservedVehicleTrajectory] = []
        for index, specification in enumerate(header["neighbors"]):
            stored = trajectory(f"neighbor_{index:03d}", specification)
            if schema_version == 1:
                # Schema-v1 stored neither an identifier nor any absolute-time
                # support.  It remains readable for provenance/debugging, but
                # formal evaluation must not infer a zero start offset.
                neighbor = ObservedVehicleTrajectory(
                    states=stored.states,
                    dt=stored.dt,
                    length=stored.length,
                    width=stored.width,
                    identifier=f"legacy-neighbor-{index:03d}",
                    valid=np.ones(stored.horizon, dtype=np.bool_),
                    timeline_reliable=False,
                )
            else:
                validity_name = f"neighbor_valid_{index:03d}"
                if validity_name not in data:
                    raise ValueError(
                        f"trace schema-v2 missing neighbor validity array {validity_name!r}"
                    )
                raw_identifier = specification.get("identifier")
                raw_reliable = specification.get("timeline_reliable")
                raw_start = specification.get("start_index")
                raw_validity = np.asarray(data[validity_name])
                if not isinstance(raw_identifier, str) or not raw_identifier.strip():
                    raise ValueError("trace schema-v2 neighbor identifier must be non-empty")
                if not isinstance(raw_reliable, bool):
                    raise ValueError("trace schema-v2 timeline_reliable must be boolean")
                if isinstance(raw_start, bool) or not isinstance(raw_start, int):
                    raise ValueError("trace schema-v2 neighbor start_index must be an integer")
                if raw_validity.dtype.kind != "b":
                    raise ValueError("trace schema-v2 neighbor validity must be boolean")
                neighbor = ObservedVehicleTrajectory(
                    states=stored.states,
                    dt=stored.dt,
                    length=stored.length,
                    width=stored.width,
                    identifier=raw_identifier,
                    valid=np.asarray(raw_validity, dtype=np.bool_),
                    timeline_reliable=raw_reliable,
                )
                if raw_start != neighbor.start_index:
                    raise ValueError(
                        "neighbor start_index does not match its validity mask: "
                        f"{neighbor.identifier!r}"
                    )
            neighbors_list.append(neighbor)
        neighbors = tuple(neighbors_list)
    trace = EpisodeTrace(
        ego=ego,
        adversary=adversary,
        neighbors=neighbors,
        scene_id=str(header["scene_id"]),
        map_cluster=str(header["map_cluster"]),
        risk_type=str(header["risk_type"]),
        wall_time_s=float(header["wall_time_s"]),
        # Missing fields keep older schema-v1 artifacts readable.  New traces
        # always write all three lists, and the round-trip test guards them.
        planner_step_times=tuple(
            float(value) for value in header.get("planner_step_times", ())
        ),
        simulator_step_times=tuple(
            float(value) for value in header.get("simulator_step_times", ())
        ),
        tester_step_times=tuple(
            float(value) for value in header.get("tester_step_times", ())
        ),
        invalid_attack=header["invalid_attack"],
        attributable=header["attributable"],
        route_deviation=header["route_deviation"],
        stuck=header["stuck"],
        offroad=header["offroad"],
        event_evidence=(
            dict(raw_event_evidence)
            if isinstance(raw_event_evidence, dict)
            else None
        ),
        metadata=dict(raw_metadata),
    )
    if require_formal_support:
        validate_formal_trace_support(trace)
    if require_amendment6_support:
        validate_amendment6_trace_support(trace)
    return trace
