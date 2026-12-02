"""Freeze a v36 block's candidate universe before any native attack is executed.

The v35.1 balanced pilot burned half its attack budget before anyone could see
that the budget was unspendable: the scenes were selected, the pool was
generated and the attacks were fired in one pass, so the first evidence that a
block could not reach its endpoint arrived after the rollouts were already
spent.  Sealed-residual scenes cannot be re-run, which makes that ordering
unacceptable for v36.

This module is the analysis half of a two-phase split.  Phase A generates the
candidate pool once per block, freezes it to disk, and answers a purely
arithmetic question -- *can each method spend exactly the frozen attack budget
on this pool?* -- with zero native attacks.  Phase B loads the frozen pool and
is forbidden from generating anything.

Everything here is pure: numpy, hashlib and json only.  It does not import the
world model, the simulator or torch, so the budget contract is unit-testable
without a GPU.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .provenance import atomic_bytes, atomic_json, canonical_json, file_sha256

__all__ = [
    "BlockBudgetPlan",
    "FrozenCandidatePool",
    "FrozenCandidateRecord",
    "plan_block_budget",
    "require_identical_candidate_universe",
]

POOL_SCHEMA = "worldflowtest.v36_frozen_candidate_pool_v1"


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _finite_number(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _probability(value: object, *, field: str) -> float:
    number = _finite_number(value, field=field)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{field} must lie in [0, 1]")
    return number


def _strict_int(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    return value


def _nonempty_string(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


@dataclass(frozen=True)
class FrozenCandidateRecord:
    """One executable candidate, with every quantity the selectors rank on."""

    candidate_id: str
    scene_id: str
    risk_type: str
    predicted_collision_probability: float
    predicted_execution_validity: float
    predicted_geometry_offroad_probability: float
    predicted_uncertainty: float
    predicted_mode_probability: tuple[float, ...]
    mode_mass: tuple[float, ...]

    def __post_init__(self) -> None:
        for field in ("candidate_id", "scene_id", "risk_type"):
            _nonempty_string(getattr(self, field), field=field)
        _probability(
            self.predicted_collision_probability,
            field="predicted_collision_probability",
        )
        validity = _probability(
            self.predicted_execution_validity,
            field="predicted_execution_validity",
        )
        offroad = _probability(
            self.predicted_geometry_offroad_probability,
            field="predicted_geometry_offroad_probability",
        )
        uncertainty = _finite_number(
            self.predicted_uncertainty, field="predicted_uncertainty"
        )
        if uncertainty < 0.0:
            raise ValueError("predicted_uncertainty must be non-negative")
        if not isinstance(self.predicted_mode_probability, tuple) or not (
            self.predicted_mode_probability
        ):
            raise TypeError("predicted_mode_probability must be a non-empty tuple")
        if not isinstance(self.mode_mass, tuple) or len(self.mode_mass) != len(
            self.predicted_mode_probability
        ):
            raise ValueError("mode_mass must match the non-empty mode vector")
        probabilities = np.asarray(
            [
                _probability(value, field="predicted_mode_probability")
                for value in self.predicted_mode_probability
            ],
            dtype=np.float64,
        )
        # ``collision_mode_probability`` is the collision-class slice of one
        # softmax whose class zero is "no collision".  It is therefore joint
        # probability mass, not P(mode | collision), and its sum must reproduce
        # P(collision).  Requiring a unit sum silently reinterprets it as a
        # conditional distribution and invites a second collision multiplier.
        if not np.isclose(
            probabilities.sum(),
            self.predicted_collision_probability,
            rtol=1e-6,
            atol=1e-7,
        ):
            raise ValueError(
                "predicted_mode_probability must sum to "
                "predicted_collision_probability"
            )
        observed_mass = np.asarray(
            [_probability(value, field="mode_mass") for value in self.mode_mass],
            dtype=np.float64,
        )
        expected_mass = probabilities * validity * (1.0 - offroad)
        # Phase A computes this product in float32 before serializing it.  The
        # components are then promoted to Python floats, so exact bit equality
        # would reject a genuine pool; this tolerance covers only that cast.
        if not np.allclose(observed_mass, expected_mass, rtol=1e-6, atol=1e-8):
            raise ValueError(
                "mode_mass must equal predicted_mode_probability * "
                "predicted_execution_validity * "
                "(1 - predicted_geometry_offroad_probability)"
            )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "scene_id": self.scene_id,
            "risk_type": self.risk_type,
            "predicted_collision_probability": self.predicted_collision_probability,
            "predicted_execution_validity": self.predicted_execution_validity,
            "predicted_geometry_offroad_probability": (
                self.predicted_geometry_offroad_probability
            ),
            "predicted_uncertainty": self.predicted_uncertainty,
            "predicted_mode_probability": list(self.predicted_mode_probability),
            "mode_mass": list(self.mode_mass),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> FrozenCandidateRecord:
        return cls(
            candidate_id=_nonempty_string(
                value["candidate_id"], field="candidate_id"
            ),
            scene_id=_nonempty_string(value["scene_id"], field="scene_id"),
            risk_type=_nonempty_string(value["risk_type"], field="risk_type"),
            predicted_collision_probability=_finite_number(
                value["predicted_collision_probability"],
                field="predicted_collision_probability",
            ),
            predicted_execution_validity=_finite_number(
                value["predicted_execution_validity"],
                field="predicted_execution_validity",
            ),
            predicted_geometry_offroad_probability=_finite_number(
                value["predicted_geometry_offroad_probability"],
                field="predicted_geometry_offroad_probability",
            ),
            predicted_uncertainty=_finite_number(
                value["predicted_uncertainty"], field="predicted_uncertainty"
            ),
            predicted_mode_probability=tuple(
                _finite_number(item, field="predicted_mode_probability")
                for item in value["predicted_mode_probability"]
            ),
            mode_mass=tuple(
                _finite_number(item, field="mode_mass") for item in value["mode_mass"]
            ),
        )


@dataclass(frozen=True)
class FrozenCandidatePool:
    """One block's complete, immutable candidate universe.

    ``candidate_universe_sha256`` is the digest the validator itself computes
    over the projected bank; ``pool_sha256`` additionally covers the decoded
    physical states and every predicted quantity actually written to disk, so a
    pool reloaded in phase B is verifiably the pool phase A froze.
    """

    block_id: int
    generation_seed: int
    candidate_universe_sha256: str
    scene_ids_in_frozen_order: tuple[str, ...]
    records: tuple[FrozenCandidateRecord, ...]
    states: NDArray[np.float64]
    neural_candidates_screened: int
    neural_candidates_rejected_preexecution: int

    def __post_init__(self) -> None:
        if isinstance(self.block_id, bool) or not isinstance(self.block_id, int):
            raise TypeError("block_id must be an integer")
        if self.block_id < 0:
            raise ValueError("block_id must be non-negative")
        if (
            isinstance(self.generation_seed, bool)
            or not isinstance(self.generation_seed, int)
        ):
            raise TypeError("generation_seed must be an integer")
        if not _is_sha256(self.candidate_universe_sha256):
            raise ValueError("candidate_universe_sha256 must be a lowercase SHA-256")
        if not self.scene_ids_in_frozen_order:
            raise ValueError("a frozen pool needs at least one scene")
        if any(
            not isinstance(scene_id, str) or not scene_id
            for scene_id in self.scene_ids_in_frozen_order
        ):
            raise ValueError("frozen scene ids must be non-empty strings")
        if len(set(self.scene_ids_in_frozen_order)) != len(
            self.scene_ids_in_frozen_order
        ):
            raise ValueError("frozen scene order contains duplicates")
        if not self.records:
            raise ValueError("a frozen pool needs at least one candidate")
        identifiers = [row.candidate_id for row in self.records]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("frozen pool contains duplicate candidate ids")
        known = set(self.scene_ids_in_frozen_order)
        stray = sorted({row.scene_id for row in self.records} - known)
        if stray:
            raise ValueError(f"frozen pool references unfrozen scenes: {stray}")
        states = np.asarray(self.states)
        if states.dtype != np.float64:
            raise TypeError("frozen candidate states must be float64")
        if states.ndim != 3 or states.shape[0] != len(self.records):
            raise ValueError(
                "frozen candidate states must be (candidates, horizon, dim)"
            )
        if states.shape[1] <= 0 or states.shape[2] <= 0:
            raise ValueError(
                "frozen candidate horizon and state dimension must be positive"
            )
        if not np.isfinite(states).all():
            raise ValueError("frozen candidate states contain NaN or infinity")
        screened = _strict_int(
            self.neural_candidates_screened, field="neural_candidates_screened"
        )
        rejected = _strict_int(
            self.neural_candidates_rejected_preexecution,
            field="neural_candidates_rejected_preexecution",
        )
        if screened < 0 or rejected < 0 or rejected > screened:
            raise ValueError("frozen candidate accounting is outside its legal range")
        if screened - rejected != len(self.records):
            raise ValueError(
                "screened minus rejected candidates must equal the frozen record count"
            )
        # A frozen dataclass does not make an ndarray immutable.  Own and lock
        # the bytes so its identity cannot be changed through an external view.
        immutable_states = np.array(states, dtype=np.float64, order="C", copy=True)
        immutable_states.setflags(write=False)
        object.__setattr__(self, "states", immutable_states)

    # -- identity ---------------------------------------------------------

    def manifest(self) -> dict[str, Any]:
        """The JSON half of the pool, without its own digest."""

        return {
            "schema": POOL_SCHEMA,
            "block_id": self.block_id,
            "generation_seed": self.generation_seed,
            "candidate_universe_sha256": self.candidate_universe_sha256,
            "scene_ids_in_frozen_order": list(self.scene_ids_in_frozen_order),
            "candidate_count": len(self.records),
            "state_shape": list(self.states.shape),
            "neural_candidates_screened": self.neural_candidates_screened,
            "neural_candidates_rejected_preexecution": (
                self.neural_candidates_rejected_preexecution
            ),
            "records": [row.to_mapping() for row in self.records],
        }

    @property
    def pool_sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(canonical_json(self.manifest()).encode("utf-8"))
        digest.update(np.ascontiguousarray(self.states, dtype=np.float64).tobytes())
        return digest.hexdigest()

    @property
    def candidate_ids(self) -> tuple[str, ...]:
        return tuple(row.candidate_id for row in self.records)

    # -- budget arithmetic ------------------------------------------------

    def per_scene_candidate_counts(self) -> dict[str, int]:
        counts = {scene_id: 0 for scene_id in self.scene_ids_in_frozen_order}
        for row in self.records:
            counts[row.scene_id] += 1
        return counts

    def attack_capacity(self, per_scene_attack_cap: int) -> int:
        """How many attacks one method could execute before running dry.

        The validator draws without replacement and refuses more than
        ``per_scene_attack_cap`` attacks on any one scene, so the ceiling is the
        sum of the per-scene minima -- not the raw candidate count.
        """

        if isinstance(per_scene_attack_cap, bool) or per_scene_attack_cap <= 0:
            raise ValueError("per_scene_attack_cap must be a positive integer")
        return sum(
            min(count, per_scene_attack_cap)
            for count in self.per_scene_candidate_counts().values()
        )

    # -- persistence ------------------------------------------------------

    def save(self, manifest_path: Path, states_path: Path) -> dict[str, Any]:
        """Write the pool atomically and return its provenance record."""

        payload = self.manifest()
        payload["states_file"] = states_path.name
        payload["states_sha256"] = hashlib.sha256(
            np.ascontiguousarray(self.states, dtype=np.float64).tobytes()
        ).hexdigest()
        payload["pool_sha256"] = self.pool_sha256
        buffer = _npy_bytes(self.states)
        atomic_bytes(states_path, buffer)
        atomic_json(manifest_path, payload)
        return {
            "manifest_path": str(manifest_path),
            "manifest_file_sha256": file_sha256(manifest_path),
            "states_path": str(states_path),
            "states_file_sha256": file_sha256(states_path),
            "pool_sha256": payload["pool_sha256"],
            "candidate_universe_sha256": self.candidate_universe_sha256,
        }

    @classmethod
    def load(cls, manifest_path: Path) -> FrozenCandidatePool:
        """Reload a frozen pool and refuse it unless its digest reproduces."""

        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError(
                f"frozen candidate pool manifest is not an object: {manifest_path}"
            )
        if payload.get("schema") != POOL_SCHEMA:
            raise ValueError(f"not a v36 frozen candidate pool: {manifest_path}")
        states_file = _nonempty_string(payload["states_file"], field="states_file")
        if Path(states_file).name != states_file:
            raise ValueError("frozen candidate states_file must be a local basename")
        states_path = manifest_path.parent / states_file
        states = np.load(states_path, allow_pickle=False)
        if not isinstance(states, np.ndarray) or states.dtype != np.float64:
            raise TypeError("frozen candidate state file must store float64")
        records_payload = payload["records"]
        if not isinstance(records_payload, list) or not all(
            isinstance(row, Mapping) for row in records_payload
        ):
            raise TypeError("frozen candidate records must be a list of objects")
        pool = cls(
            block_id=_strict_int(payload["block_id"], field="block_id"),
            generation_seed=_strict_int(
                payload["generation_seed"], field="generation_seed"
            ),
            candidate_universe_sha256=_nonempty_string(
                payload["candidate_universe_sha256"],
                field="candidate_universe_sha256",
            ),
            scene_ids_in_frozen_order=tuple(
                _nonempty_string(value, field="scene_ids_in_frozen_order")
                for value in payload["scene_ids_in_frozen_order"]
            ),
            records=tuple(
                FrozenCandidateRecord.from_mapping(row) for row in records_payload
            ),
            states=states,
            neural_candidates_screened=_strict_int(
                payload["neural_candidates_screened"],
                field="neural_candidates_screened",
            ),
            neural_candidates_rejected_preexecution=_strict_int(
                payload["neural_candidates_rejected_preexecution"],
                field="neural_candidates_rejected_preexecution",
            ),
        )
        if _strict_int(payload["candidate_count"], field="candidate_count") != len(
            pool.records
        ):
            raise ValueError("frozen candidate_count does not match the records")
        state_shape = payload["state_shape"]
        if not isinstance(state_shape, list) or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in state_shape
        ):
            raise TypeError("frozen state_shape must be a list of integers")
        if tuple(state_shape) != pool.states.shape:
            raise ValueError("frozen state_shape does not match the state array")
        states_sha256 = _nonempty_string(
            payload["states_sha256"], field="states_sha256"
        )
        if states_sha256 != hashlib.sha256(pool.states.tobytes()).hexdigest():
            raise ValueError("frozen candidate states digest changed")
        if pool.pool_sha256 != str(payload["pool_sha256"]):
            raise ValueError(f"frozen candidate pool digest changed: {manifest_path}")
        return pool


def _npy_bytes(states: NDArray[np.float64]) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(states, dtype=np.float64), allow_pickle=False)
    return buffer.getvalue()


@dataclass(frozen=True)
class BlockBudgetPlan:
    """Whether one block can spend exactly its frozen attack budget."""

    block_id: int
    frozen_attack_rollouts_per_method: int
    total_rollout_budget_per_method: int
    nominal_probe_rollouts: int
    per_scene_attack_cap: int
    attack_capacity: int
    shortfall: int
    budget_arithmetic_consistent: bool
    support_sufficient: bool
    per_scene_candidate_counts: Mapping[str, int]
    scenes_below_cap: tuple[str, ...]

    @property
    def native_attacks_authorized(self) -> bool:
        """Phase B may run only when the budget is both exact and reachable."""

        return self.budget_arithmetic_consistent and self.support_sufficient

    def to_mapping(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "frozen_attack_rollouts_per_method": (
                self.frozen_attack_rollouts_per_method
            ),
            "total_rollout_budget_per_method": self.total_rollout_budget_per_method,
            "nominal_probe_rollouts": self.nominal_probe_rollouts,
            "per_scene_attack_cap": self.per_scene_attack_cap,
            "attack_capacity": self.attack_capacity,
            "shortfall": self.shortfall,
            "budget_arithmetic_consistent": self.budget_arithmetic_consistent,
            "support_sufficient": self.support_sufficient,
            "native_attacks_authorized": self.native_attacks_authorized,
            "per_scene_candidate_counts": dict(
                sorted(self.per_scene_candidate_counts.items())
            ),
            "scenes_below_cap": list(self.scenes_below_cap),
        }


def plan_block_budget(
    pool: FrozenCandidatePool,
    *,
    total_rollout_budget_per_method: int,
    nominal_probe_rollouts: int,
    per_scene_attack_cap: int,
    frozen_attack_rollouts_per_method: int,
) -> BlockBudgetPlan:
    """Decide, before any native attack, whether the budget is exactly spendable.

    Two independent things can go wrong and are reported separately:

    ``budget_arithmetic_consistent``
        the protocol's own numbers must close --
        ``total budget - nominal probes == frozen attack budget``.  The
        validator charges nominal probes against the same ledger, so a protocol
        whose three numbers disagree silently truncates the attack budget;

    ``support_sufficient``
        the frozen pool must hold enough per-scene candidates for a method to
        reach that budget under the per-scene cap.  When it does not, the block
        must terminate at zero native attacks: partial spending on an
        unreachable endpoint consumes irreplaceable scenes for nothing.
    """

    for value, label in (
        (total_rollout_budget_per_method, "total_rollout_budget_per_method"),
        (per_scene_attack_cap, "per_scene_attack_cap"),
        (frozen_attack_rollouts_per_method, "frozen_attack_rollouts_per_method"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{label} must be a positive integer")
    if (
        isinstance(nominal_probe_rollouts, bool)
        or not isinstance(nominal_probe_rollouts, int)
        or nominal_probe_rollouts < 0
    ):
        raise ValueError("nominal_probe_rollouts must be a non-negative integer")

    capacity = pool.attack_capacity(per_scene_attack_cap)
    counts = pool.per_scene_candidate_counts()
    consistent = (
        total_rollout_budget_per_method - nominal_probe_rollouts
        == frozen_attack_rollouts_per_method
    )
    shortfall = max(0, frozen_attack_rollouts_per_method - capacity)
    return BlockBudgetPlan(
        block_id=pool.block_id,
        frozen_attack_rollouts_per_method=frozen_attack_rollouts_per_method,
        total_rollout_budget_per_method=total_rollout_budget_per_method,
        nominal_probe_rollouts=nominal_probe_rollouts,
        per_scene_attack_cap=per_scene_attack_cap,
        attack_capacity=capacity,
        shortfall=shortfall,
        budget_arithmetic_consistent=consistent,
        support_sufficient=shortfall == 0,
        per_scene_candidate_counts=counts,
        scenes_below_cap=tuple(
            scene_id
            for scene_id in pool.scene_ids_in_frozen_order
            if counts[scene_id] < per_scene_attack_cap
        ),
    )


def require_identical_candidate_universe(
    universes_by_method: Mapping[str, str],
    *,
    expected: str | None = None,
    methods: Sequence[str] | None = None,
) -> str:
    """Refuse a comparison in which the selectors saw different candidates.

    A selector comparison over unequal candidate universes measures the pools,
    not the selectors.  This is checked in phase A -- before any native attack --
    and again in phase B against the frozen digest.
    """

    if methods is not None:
        missing = sorted(set(methods) - set(universes_by_method))
        if missing:
            raise ValueError(f"no candidate universe reported for {missing}")
    if not universes_by_method:
        raise ValueError("at least one method must report a candidate universe")
    observed = {str(value) for value in universes_by_method.values()}
    if len(observed) != 1:
        raise ValueError(
            "selection methods did not share one candidate universe: "
            f"{dict(sorted(universes_by_method.items()))}"
        )
    resolved = observed.pop()
    if expected is not None and resolved != expected:
        raise ValueError(
            f"candidate universe {resolved} differs from the frozen {expected}"
        )
    return resolved
