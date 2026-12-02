"""Canonical digests for what was *asked* of the simulator and what it *answered*.

The v36 execution journal used to bind candidate ids and nothing else.  That
made the batch boundaries and the candidate order unforgeable, and left the
contents of every attack editable: keeping the journal, the ids and the order
untouched while rewriting ``collision`` and ``semantic_mode`` -- then rebuilding
the discovery curve, the endpoints and the summary fields around the new
outcomes -- produced a chain that verified end to end with a different
attack-rollout speedup.  A candidate id says *which* candidate; it says nothing
about which trajectory was injected or what the simulator reported back.

This module defines the two canonical mappings that close that gap, in one
place, so the guard that writes a digest and the verifier that recomputes it
cannot drift apart:

:func:`request_canonical_mapping`
    everything that determines what was executed -- including the trajectory
    states, bound by dtype, shape and the SHA-256 of their canonical float64
    bytes rather than by a float-by-float transcription;
:func:`outcome_canonical_mapping`
    everything the simulator established, including the whole audit metadata
    block, so a rewritten drift, a flipped evidence flag or an invented
    semantic mode changes the digest.

Both are pure: ``hashlib`` and ``numpy`` only.  The verifier rebuilds the
request digest from the frozen candidate pool it already re-hashed, and the
outcome digest from the report rows it is being asked to believe, so neither
side is trusted to report its own digest.

Numbers are normalised to Python ``int``/``float`` before hashing.  The guard
digests live objects that may carry numpy scalars; the verifier digests the
same values after a JSON round trip.  Normalising both to the same primitives
is what makes the two digests comparable at all.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .provenance import canonical_sha256

__all__ = [
    "OUTCOME_DIGEST_SCHEMA",
    "REQUEST_DIGEST_SCHEMA",
    "outcome_canonical_mapping",
    "outcome_digest",
    "outcome_digest_from_mapping",
    "request_canonical_mapping",
    "request_digest",
    "request_digest_from_pool_record",
    "states_identity",
]

REQUEST_DIGEST_SCHEMA = "worldflowtest.v36_attack_request_digest_v1"
OUTCOME_DIGEST_SCHEMA = "worldflowtest.v36_attack_outcome_digest_v1"


class ExecutionDigestError(ValueError):
    """A request or outcome could not be reduced to a canonical digest."""


def _normalise(value: Any) -> Any:
    """Reduce one value to the primitives both sides can agree on.

    Anything that is not portable JSON after normalisation is a refusal rather
    than a stringification: a digest that silently absorbed a repr would be
    canonical in name only.
    """

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ExecutionDigestError("non-finite values cannot be digested")
        return number
    if isinstance(value, Mapping):
        return {str(key): _normalise(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return [_normalise(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_normalise(item) for item in value]
    raise ExecutionDigestError(
        f"value of type {type(value).__name__!r} has no canonical form"
    )


def states_identity(states: Any) -> dict[str, Any]:
    """Bind a trajectory by dtype, shape and the digest of its canonical bytes.

    Hashing the bytes rather than transcribing the floats keeps the mapping a
    fixed size whatever the horizon, and pins the array exactly: a single
    perturbed waypoint changes the digest.
    """

    array = np.ascontiguousarray(np.asarray(states, dtype=np.float64))
    return {
        "dtype": "float64",
        "shape": [int(value) for value in array.shape],
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
    }


def request_canonical_mapping(
    *,
    candidate_id: str,
    scene_id: str,
    risk_type: str,
    states: Any,
    predicted_collision_probability: Any,
    predicted_mode_probability: Sequence[Any],
    predicted_execution_validity: Any,
    predicted_geometry_offroad_probability: Any,
    predicted_uncertainty: Any,
) -> dict[str, Any]:
    """Everything that determines what one attack actually executed."""

    return {
        "schema": REQUEST_DIGEST_SCHEMA,
        "candidate_id": str(candidate_id),
        "scene_id": str(scene_id),
        "risk_type": str(risk_type),
        "states": states_identity(states),
        "predicted_collision_probability": _normalise(
            predicted_collision_probability
        ),
        "predicted_mode_probability": _normalise(
            list(predicted_mode_probability)
        ),
        "predicted_execution_validity": _normalise(predicted_execution_validity),
        "predicted_geometry_offroad_probability": _normalise(
            predicted_geometry_offroad_probability
        ),
        "predicted_uncertainty": _normalise(predicted_uncertainty),
    }


def request_digest(request: Any) -> str:
    """Digest a live :class:`AttackExecutionRequest`, by attribute."""

    return canonical_sha256(
        request_canonical_mapping(
            candidate_id=request.candidate_id,
            scene_id=request.scene_id,
            risk_type=request.risk_type,
            states=request.states,
            predicted_collision_probability=(
                request.predicted_collision_probability
            ),
            predicted_mode_probability=request.predicted_mode_probability,
            predicted_execution_validity=request.predicted_execution_validity,
            predicted_geometry_offroad_probability=(
                request.predicted_geometry_offroad_probability
            ),
            predicted_uncertainty=request.predicted_uncertainty,
        )
    )


def request_digest_from_pool_record(record: Any, states: Any) -> str:
    """Rebuild the expected request digest from the frozen pool.

    This is the verifier's side.  The pool was loaded from the manifest the
    phase-A commitment pinned and re-hashed against it, so a digest rebuilt
    here is anchored to phase A rather than to the result being checked.
    """

    return canonical_sha256(
        request_canonical_mapping(
            candidate_id=record.candidate_id,
            scene_id=record.scene_id,
            risk_type=record.risk_type,
            states=states,
            predicted_collision_probability=(
                record.predicted_collision_probability
            ),
            predicted_mode_probability=record.predicted_mode_probability,
            predicted_execution_validity=record.predicted_execution_validity,
            predicted_geometry_offroad_probability=(
                record.predicted_geometry_offroad_probability
            ),
            predicted_uncertainty=record.predicted_uncertainty,
        )
    )


def outcome_canonical_mapping(
    *,
    candidate_id: str,
    scene_id: str,
    collision: Any,
    semantic_mode: Any,
    invalid_attack: Any,
    offroad: Any,
    simulator_steps: Any,
    metadata: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Everything the simulator established about one executed attack.

    The whole ``metadata`` block is covered, not a chosen subset: the native
    evidence flags, the matched-control comparison and the replay drift are all
    audit inputs, and a digest over only the headline booleans would leave them
    editable for exactly the same reason the headline booleans used to be.
    """

    if not isinstance(collision, bool) or not isinstance(invalid_attack, bool):
        raise ExecutionDigestError("collision and invalid_attack must be booleans")
    if not isinstance(offroad, bool):
        raise ExecutionDigestError("offroad must be a boolean")
    if isinstance(simulator_steps, bool) or not isinstance(
        simulator_steps, (int, np.integer)
    ):
        raise ExecutionDigestError("simulator_steps must be an integer")
    if semantic_mode is not None and (
        isinstance(semantic_mode, bool)
        or not isinstance(semantic_mode, (int, np.integer))
    ):
        raise ExecutionDigestError("semantic_mode must be an integer or null")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise ExecutionDigestError("metadata must be a mapping")
    return {
        "schema": OUTCOME_DIGEST_SCHEMA,
        "candidate_id": str(candidate_id),
        "scene_id": str(scene_id),
        "collision": bool(collision),
        "semantic_mode": None if semantic_mode is None else int(semantic_mode),
        "invalid_attack": bool(invalid_attack),
        "offroad": bool(offroad),
        "simulator_steps": int(simulator_steps),
        "metadata": _normalise(dict(metadata or {})),
    }


def outcome_digest(outcome: Any) -> str:
    """Digest a live :class:`VerifiedAttackResult`, by attribute."""

    return canonical_sha256(
        outcome_canonical_mapping(
            candidate_id=outcome.candidate_id,
            scene_id=outcome.scene_id,
            collision=outcome.collision,
            semantic_mode=outcome.semantic_mode,
            invalid_attack=outcome.invalid_attack,
            offroad=outcome.offroad,
            simulator_steps=outcome.simulator_steps,
            metadata=outcome.metadata,
        )
    )


def outcome_digest_from_mapping(row: Mapping[str, Any]) -> str:
    """Rebuild an outcome digest from one ``verified_results`` row.

    This is the verifier's side.  Every field the comparison later consumes
    comes through here, so a report row that was edited after execution cannot
    reproduce the digest the guard wrote before the batch closed.
    """

    if not isinstance(row, Mapping):
        raise ExecutionDigestError("a verified result row must be a mapping")
    missing = {
        "candidate_id",
        "scene_id",
        "collision",
        "semantic_mode",
        "invalid_attack",
        "offroad",
        "simulator_steps",
    } - set(row)
    if missing:
        raise ExecutionDigestError(
            f"verified result row lacks {sorted(missing)}"
        )
    return canonical_sha256(
        outcome_canonical_mapping(
            candidate_id=row["candidate_id"],
            scene_id=row["scene_id"],
            collision=row["collision"],
            semantic_mode=row["semantic_mode"],
            invalid_attack=row["invalid_attack"],
            offroad=row["offroad"],
            simulator_steps=row["simulator_steps"],
            metadata=row.get("metadata"),
        )
    )
