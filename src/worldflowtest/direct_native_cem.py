"""Strong direct-native CEM baseline for end-to-end acceleration tests.

This baseline deliberately has no learned generator and no learned world model.
It observes the same black-box planner nominal responses as WorldFlow, searches
bounded attacker controls with the cross-entropy method (CEM), ranks candidates
with nominal-response OBB geometry, and lets the native simulator establish all
failure labels.  Its candidate universe is independent from the Flow/PCWM
candidate universe.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from .budget import BudgetLedger
from .end_to_end_acceleration import (
    WORLDFLOW_SYSTEM,
    EndToEndMethodResult,
    MethodExecutionDiagnostics,
)
from .models.planner_conditioned_flow_world_model import (
    PlannerConditionedFlowWorldModelV33,
)
from .provenance import canonical_sha256
from .validation_api import (
    AttackExecutionRequest,
    NominalProbeResult,
    PlannerValidationReport,
    ValidationConfig,
    ValidationDatasetAdapter,
    ValidationSimulatorAdapter,
    VerifiedAttackResult,
)
from .validation_v34 import JointOutcomeWorldFlowValidatorV34

DIRECT_CEM_SYSTEM = "direct_native_nominal_response_cem"


@dataclass(frozen=True)
class DirectCEMConfig:
    """Frozen conventional-search effort, separate from native rollouts."""

    population_size: int = 128
    iterations: int = 6
    elite_fraction: float = 0.125
    minimum_std: float = 0.035
    candidates_per_scene_risk: int = 4

    def __post_init__(self) -> None:
        integers = (
            self.population_size,
            self.iterations,
            self.candidates_per_scene_risk,
        )
        if any(isinstance(value, bool) or value <= 0 for value in integers):
            raise ValueError("CEM integer settings must be positive")
        if self.population_size < 8:
            raise ValueError("CEM population_size must be at least eight")
        if not math.isfinite(self.elite_fraction) or not 0.0 < self.elite_fraction < 0.5:
            raise ValueError("CEM elite_fraction must lie in (0, 0.5)")
        if not math.isfinite(self.minimum_std) or not 0.0 < self.minimum_std < 0.5:
            raise ValueError("CEM minimum_std must lie in (0, 0.5)")


@dataclass(frozen=True)
class DirectCEMCandidate:
    """One executable candidate scored only against the nominal response."""

    states: NDArray[np.float64]
    nominal_collision_margin_m: float
    nominal_semantic_mode: int
    parameters: tuple[float, ...]

    def __post_init__(self) -> None:
        states = np.asarray(self.states, dtype=np.float64)
        if states.ndim != 2 or states.shape[1] != 4 or not np.isfinite(states).all():
            raise ValueError("CEM candidate states must have finite shape [T,4]")
        if not math.isfinite(self.nominal_collision_margin_m):
            raise ValueError("nominal collision margin must be finite")
        if isinstance(self.nominal_semantic_mode, bool) or self.nominal_semantic_mode < 0:
            raise ValueError("nominal semantic mode must be non-negative")
        if not self.parameters or any(not math.isfinite(value) for value in self.parameters):
            raise ValueError("CEM parameters must be finite and non-empty")
        states = states.copy()
        states.setflags(write=False)
        object.__setattr__(self, "states", states)
        object.__setattr__(
            self, "parameters", tuple(float(value) for value in self.parameters)
        )


@dataclass(frozen=True)
class DirectCEMCandidateBatch:
    """Auditable accounting for all proposals and selected feasible candidates."""

    candidates: tuple[DirectCEMCandidate, ...]
    proposed_count: int
    feasible_count: int
    rejected_preexecution: int

    def __post_init__(self) -> None:
        counts = (
            self.proposed_count,
            self.feasible_count,
            self.rejected_preexecution,
        )
        if any(isinstance(value, bool) or value < 0 for value in counts):
            raise ValueError("CEM accounting counts must be non-negative integers")
        if self.proposed_count <= 0:
            raise ValueError("CEM must evaluate at least one proposal")
        if self.proposed_count != self.feasible_count + self.rejected_preexecution:
            raise ValueError("CEM proposal accounting does not close")
        if len(self.candidates) > self.feasible_count:
            raise ValueError("CEM cannot return more candidates than feasible proposals")
        if len({candidate.states.shape for candidate in self.candidates}) > 1:
            raise ValueError("CEM candidates must share one trajectory shape")


class DirectCEMAttackDatasetAdapter(Protocol):
    """Dataset capability needed by the non-neural CEM baseline."""

    @property
    def identity(self) -> str: ...

    @property
    def risk_type_names(self) -> tuple[str, ...]: ...

    def scene_ids(self) -> Sequence[str]: ...

    def sample_direct_cem_attacks(
        self,
        scene_id: str,
        *,
        risk_type: str,
        count: int,
        seed: int,
        config: DirectCEMConfig,
    ) -> DirectCEMCandidateBatch: ...


@dataclass(frozen=True)
class CEMEndToEndAccelerationComparison:
    """WorldFlow versus a strong, independently generated direct baseline."""

    planner_identity: str
    dataset_identity: str
    total_native_rollout_budget_per_method: int
    target_verified_collision_modes: int
    parallel_slots: int
    method_execution_order: tuple[str, str]
    worldflow: EndToEndMethodResult
    direct_native_cem: EndToEndMethodResult
    worldflow_reached_target: bool
    baseline_reached_target: bool
    worldflow_censored_rounds_to_target: int
    baseline_censored_rounds_to_target: int
    worldflow_censored_attack_rollouts_to_target: int
    baseline_censored_attack_rollouts_to_target: int
    rounds_speedup_baseline_over_worldflow: float
    attack_rollouts_speedup_baseline_over_worldflow: float
    paired_endpoint_fully_observed: bool
    scientific_acceleration_claim_available: bool = False

    def to_mapping(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": "worldflowtest.cem_end_to_end_acceleration_comparison_v1",
            "planner_identity": self.planner_identity,
            "dataset_identity": self.dataset_identity,
            "total_native_rollout_budget_per_method": self.total_native_rollout_budget_per_method,
            "target_verified_collision_modes": self.target_verified_collision_modes,
            "parallel_slots": self.parallel_slots,
            "method_execution_order": list(self.method_execution_order),
            "methods": {
                WORLDFLOW_SYSTEM: self.worldflow.to_mapping(),
                DIRECT_CEM_SYSTEM: self.direct_native_cem.to_mapping(),
            },
            "endpoints": {
                "worldflow_reached_target": self.worldflow_reached_target,
                "baseline_reached_target": self.baseline_reached_target,
                "worldflow_censored_rounds_to_target": self.worldflow_censored_rounds_to_target,
                "baseline_censored_rounds_to_target": self.baseline_censored_rounds_to_target,
                "worldflow_censored_attack_rollouts_to_target": self.worldflow_censored_attack_rollouts_to_target,
                "baseline_censored_attack_rollouts_to_target": self.baseline_censored_attack_rollouts_to_target,
                "rounds_speedup_baseline_over_worldflow": self.rounds_speedup_baseline_over_worldflow,
                "attack_rollouts_speedup_baseline_over_worldflow": self.attack_rollouts_speedup_baseline_over_worldflow,
                "paired_endpoint_fully_observed": self.paired_endpoint_fully_observed,
            },
            "candidate_universes_must_be_independent": True,
            "candidate_pool_ranking_comparison_only": False,
            "baseline_uses_flow_matching": False,
            "baseline_uses_planner_conditioned_world_model": False,
            "native_rounds_are_primary_endpoint": True,
            "gpu_generation_counts_as_native_rollout": False,
            "scientific_acceleration_claim_available": self.scientific_acceleration_claim_available,
        }
        payload["logical_sha256"] = canonical_sha256(payload)
        return payload


def _scene_ids(
    dataset: DirectCEMAttackDatasetAdapter,
    config: ValidationConfig,
    budget: int,
) -> tuple[str, ...]:
    available = tuple(str(value) for value in dataset.scene_ids())
    if not available or len(set(available)) != len(available):
        raise ValueError("dataset must expose unique non-empty scene ids")
    limit = min(len(available), config.max_nominal_scenes, max(1, budget // 2))
    return available[:limit]


def _seed(seed: int, scene_id: str, risk_type: str) -> int:
    digest = hashlib.sha256(f"cem:{seed}:{scene_id}:{risk_type}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _summarize(
    outcomes: Sequence[VerifiedAttackResult],
    batches: Sequence[Sequence[str]],
) -> tuple[Counter[int], tuple[dict[str, int], ...], dict[int, int], dict[int, int]]:
    rows = tuple(outcomes)
    expected = tuple(candidate for batch in batches for candidate in batch)
    if tuple(row.candidate_id for row in rows) != expected:
        raise ValueError("CEM native result order differs from request order")
    modes: Counter[int] = Counter()
    curve: list[dict[str, int]] = []
    rounds_to: dict[int, int] = {}
    rollouts_to: dict[int, int] = {}
    consumed = 0
    for round_index, batch in enumerate(batches, start=1):
        for row in rows[consumed : consumed + len(batch)]:
            consumed += 1
            if row.collision and not row.invalid_attack:
                if row.semantic_mode is None:
                    raise ValueError("valid CEM collision has no semantic mode")
                before = len(modes)
                modes[int(row.semantic_mode)] += 1
                after = len(modes)
                if after > before:
                    rounds_to[after] = round_index
                    rollouts_to[after] = consumed
        curve.append(
            {
                "parallel_round": round_index,
                "attack_rollouts": consumed,
                "distinct_collision_modes": len(modes),
                "valid_collisions": sum(modes.values()),
                "invalid_attacks": sum(row.invalid_attack for row in rows[:consumed]),
            }
        )
    return modes, tuple(curve), rounds_to, rollouts_to


def validate_direct_native_cem(
    planner: Any,
    dataset: DirectCEMAttackDatasetAdapter,
    budget: int,
    *,
    simulator: ValidationSimulatorAdapter,
    config: ValidationConfig,
    collision_mode_count: int,
    cem_config: DirectCEMConfig | None = None,
) -> tuple[PlannerValidationReport, MethodExecutionDiagnostics]:
    """Run nominal-response CEM and charge only real native interactions."""

    if isinstance(budget, bool) or budget <= 1:
        raise ValueError("budget must exceed one rollout")
    if isinstance(collision_mode_count, bool) or collision_mode_count <= 0:
        raise ValueError("collision_mode_count must be positive")
    sampler = getattr(dataset, "sample_direct_cem_attacks", None)
    if not callable(sampler):
        raise TypeError("direct CEM requires sample_direct_cem_attacks on the adapter")
    search = cem_config or DirectCEMConfig()
    scene_ids = _scene_ids(dataset, config, budget)
    start_time = time.perf_counter()
    probes = tuple(simulator.collect_nominal_probes(planner, scene_ids))
    if tuple(row.scene_id for row in probes) != scene_ids:
        raise ValueError("simulator changed nominal probe scene order")
    ledger = BudgetLedger(total=budget)
    nominal_rollouts = 0
    for probe in probes:
        if probe.simulator_rollout_executed:
            ledger.consume(
                "planner_calibration",
                interaction_id=f"cem-nominal:{probe.scene_id}",
                metadata={"scene_id": probe.scene_id},
            )
            nominal_rollouts += 1
    attack_budget = ledger.remaining
    if len(scene_ids) * config.per_scene_attack_cap < attack_budget:
        raise ValueError("CEM scene cap cannot fill the native budget")

    risk_names = tuple(str(value) for value in dataset.risk_type_names)
    if not risk_names or len(set(risk_names)) != len(risk_names):
        raise ValueError("CEM requires unique risk type names")
    pool: list[tuple[AttackExecutionRequest, float, int]] = []
    generated = feasible = rejected = 0
    universe = hashlib.sha256()
    ordinal = 0
    for scene_id in scene_ids:
        for risk_type in risk_names:
            batch = sampler(
                scene_id,
                risk_type=risk_type,
                count=search.candidates_per_scene_risk,
                seed=_seed(config.seed, scene_id, risk_type),
                config=search,
            )
            if not isinstance(batch, DirectCEMCandidateBatch):
                raise TypeError("direct CEM adapter returned the wrong batch type")
            generated += batch.proposed_count
            feasible += batch.feasible_count
            rejected += batch.rejected_preexecution
            for candidate in batch.candidates:
                states = np.asarray(candidate.states, dtype=np.float64)
                state_sha = hashlib.sha256(states.tobytes(order="C")).hexdigest()
                candidate_id = (
                    f"{scene_id}:direct-cem:{risk_type}:{ordinal:05d}:"
                    f"m{candidate.nominal_semantic_mode}:{state_sha[:12]}"
                )
                request = AttackExecutionRequest(
                    candidate_id=candidate_id,
                    scene_id=scene_id,
                    risk_type=risk_type,
                    states=states,
                    predicted_collision_probability=0.0,
                    predicted_mode_probability=tuple(0.0 for _ in range(collision_mode_count)),
                    predicted_execution_validity=0.0,
                    predicted_geometry_offroad_probability=0.0,
                    predicted_uncertainty=0.0,
                )
                pool.append(
                    (
                        request,
                        float(candidate.nominal_collision_margin_m),
                        int(candidate.nominal_semantic_mode),
                    )
                )
                universe.update(candidate_id.encode())
                universe.update(states.tobytes(order="C"))
                universe.update(np.asarray(candidate.parameters, dtype=np.float64).tobytes())
                ordinal += 1
    ranked = sorted(pool, key=lambda row: (-row[1], row[0].candidate_id))
    selected: list[tuple[AttackExecutionRequest, float, int]] = []
    selected_ids: set[str] = set()
    scene_counts: Counter[str] = Counter()
    predicted_modes: set[int] = set()
    # A positive OBB margin is an actual nominal-response contact.  Spend first
    # on distinct positive-margin modes, then positive-margin repeats.  Only
    # after exhausting them may near misses enter to fill the fixed budget.
    for positive_margin_only, require_new_mode in (
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    ):
        for row in ranked:
            request, margin, mode = row
            if request.candidate_id in selected_ids:
                continue
            if scene_counts[request.scene_id] >= config.per_scene_attack_cap:
                continue
            if positive_margin_only and margin <= 0.0:
                continue
            if require_new_mode and mode in predicted_modes:
                continue
            selected.append(row)
            selected_ids.add(request.candidate_id)
            scene_counts[request.scene_id] += 1
            predicted_modes.add(mode)
            if len(selected) == attack_budget:
                break
        if len(selected) == attack_budget:
            break
    if len(selected) != attack_budget:
        raise RuntimeError(
            "direct CEM universe cannot fill the native budget: "
            f"required={attack_budget}, returned={len(pool)}, selected={len(selected)}"
        )

    outcomes: list[VerifiedAttackResult] = []
    batches: list[tuple[str, ...]] = []
    native_wall_time = 0.0
    for start_index in range(0, len(selected), config.parallel_slots):
        requests = tuple(row[0] for row in selected[start_index : start_index + config.parallel_slots])
        native_start = time.perf_counter()
        batch_outcomes = tuple(simulator.execute_attacks(planner, requests))
        native_wall_time += time.perf_counter() - native_start
        expected_ids = tuple(request.candidate_id for request in requests)
        if len(batch_outcomes) != len(requests) or tuple(
            row.candidate_id for row in batch_outcomes
        ) != expected_ids:
            raise ValueError("simulator changed the CEM attack batch")
        round_index = len(batches) + 1
        for outcome in batch_outcomes:
            ledger.consume(
                "planner_validation",
                interaction_id=f"cem-attack:{outcome.candidate_id}",
                metadata={"scene_id": outcome.scene_id, "parallel_round": round_index},
            )
        outcomes.extend(batch_outcomes)
        batches.append(expected_ids)

    modes, curve, rounds_to, rollouts_to = _summarize(outcomes, batches)
    report = PlannerValidationReport(
        planner_identity=simulator.planner_identity(planner),
        dataset_identity=dataset.identity,
        model_version="no_neural_model_nominal_response_cem_v1",
        selection_method=DIRECT_CEM_SYSTEM,
        budget=ledger.summary(),
        nominal_probe_rollouts=nominal_rollouts,
        attack_rollouts=len(outcomes),
        parallel_rounds=len(batches),
        neural_candidates_screened=0,
        neural_candidates_executable=0,
        neural_candidates_rejected_preexecution=0,
        candidate_universe_sha256=universe.hexdigest(),
        distinct_collision_modes=tuple(sorted(modes)),
        collision_mode_counts=dict(sorted(modes.items())),
        discovery_curve=curve,
        rounds_to_mode_count=dict(sorted(rounds_to.items())),
        rollouts_to_mode_count=dict(sorted(rollouts_to.items())),
        verified_results=tuple(outcomes),
    )
    diagnostics = MethodExecutionDiagnostics(
        system_name=DIRECT_CEM_SYSTEM,
        candidate_source=(
            "nominal_planner_response_conditioned_cem_exact_obb_geometry_"
            "with_kinematic_map_third_party_hard_guards"
        ),
        uses_flow_matching=False,
        uses_planner_conditioned_world_model=False,
        generated_candidates=generated,
        executable_candidates=feasible,
        rejected_preexecution=rejected,
        wall_time_s=time.perf_counter() - start_time,
        native_execution_wall_time_s=native_wall_time,
    )
    return report, diagnostics


def validate_direct_native_cem_fixed_domain(
    planner: Any,
    dataset: DirectCEMAttackDatasetAdapter,
    probes: Sequence[NominalProbeResult],
    attack_budget: int,
    *,
    simulator: ValidationSimulatorAdapter,
    config: ValidationConfig,
    collision_mode_count: int,
    cem_config: DirectCEMConfig | None = None,
) -> tuple[PlannerValidationReport, MethodExecutionDiagnostics]:
    """Run direct CEM on an already collected complete fixed-domain session.

    Unlike :func:`validate_direct_native_cem`, nominal coverage and attack
    budget are deliberately separated.  Every successful fixed-domain probe
    participates in CEM generation, while exactly ``attack_budget`` native
    attacks are charged.  This matches the planner-centric WorldFlow protocol
    and prevents the attack budget from truncating the scene domain.
    """

    if isinstance(attack_budget, bool) or attack_budget <= 0:
        raise ValueError("attack_budget must be positive")
    if isinstance(collision_mode_count, bool) or collision_mode_count <= 0:
        raise ValueError("collision_mode_count must be positive")
    sampler = getattr(dataset, "sample_direct_cem_attacks", None)
    if not callable(sampler):
        raise TypeError("direct CEM requires sample_direct_cem_attacks on the adapter")
    search = cem_config or DirectCEMConfig()
    available = tuple(map(str, dataset.scene_ids()))
    scene_ids = tuple(str(probe.scene_id) for probe in probes)
    if not scene_ids or len(set(scene_ids)) != len(scene_ids):
        raise ValueError("fixed-domain CEM probes must be unique and non-empty")
    probe_set = set(scene_ids)
    if tuple(scene for scene in available if scene in probe_set) != scene_ids:
        raise ValueError("fixed-domain CEM probes changed dataset order or membership")
    if any(np.asarray(probe.states).ndim != 2 for probe in probes):
        raise ValueError("fixed-domain CEM probe trajectory has invalid shape")

    start_time = time.perf_counter()
    ledger = BudgetLedger(total=attack_budget)
    nominal_rollouts = sum(bool(probe.simulator_rollout_executed) for probe in probes)
    if len(scene_ids) * config.per_scene_attack_cap < attack_budget:
        raise ValueError("CEM fixed-domain scene cap cannot fill the attack budget")
    risk_names = tuple(str(value) for value in dataset.risk_type_names)
    if not risk_names or len(set(risk_names)) != len(risk_names):
        raise ValueError("CEM requires unique risk type names")

    pool: list[tuple[AttackExecutionRequest, float, int]] = []
    generated = feasible = rejected = 0
    universe = hashlib.sha256()
    ordinal = 0
    for scene_id in scene_ids:
        for risk_type in risk_names:
            batch = sampler(
                scene_id,
                risk_type=risk_type,
                count=search.candidates_per_scene_risk,
                seed=_seed(config.seed, scene_id, risk_type),
                config=search,
            )
            if not isinstance(batch, DirectCEMCandidateBatch):
                raise TypeError("direct CEM adapter returned the wrong batch type")
            generated += batch.proposed_count
            feasible += batch.feasible_count
            rejected += batch.rejected_preexecution
            for candidate in batch.candidates:
                states = np.asarray(candidate.states, dtype=np.float64)
                state_sha = hashlib.sha256(states.tobytes(order="C")).hexdigest()
                candidate_id = (
                    f"{scene_id}:direct-cem:{risk_type}:{ordinal:05d}:"
                    f"m{candidate.nominal_semantic_mode}:{state_sha[:12]}"
                )
                request = AttackExecutionRequest(
                    candidate_id=candidate_id,
                    scene_id=scene_id,
                    risk_type=risk_type,
                    states=states,
                    predicted_collision_probability=0.0,
                    predicted_mode_probability=tuple(
                        0.0 for _ in range(collision_mode_count)
                    ),
                    predicted_execution_validity=0.0,
                    predicted_geometry_offroad_probability=0.0,
                    predicted_uncertainty=0.0,
                )
                pool.append(
                    (
                        request,
                        float(candidate.nominal_collision_margin_m),
                        int(candidate.nominal_semantic_mode),
                    )
                )
                universe.update(candidate_id.encode())
                universe.update(states.tobytes(order="C"))
                universe.update(
                    np.asarray(candidate.parameters, dtype=np.float64).tobytes()
                )
                ordinal += 1

    ranked = sorted(pool, key=lambda row: (-row[1], row[0].candidate_id))
    selected: list[tuple[AttackExecutionRequest, float, int]] = []
    selected_ids: set[str] = set()
    scene_counts: Counter[str] = Counter()
    predicted_modes: set[int] = set()
    for positive_margin_only, require_new_mode in (
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    ):
        for row in ranked:
            request, margin, mode = row
            if request.candidate_id in selected_ids:
                continue
            if scene_counts[request.scene_id] >= config.per_scene_attack_cap:
                continue
            if positive_margin_only and margin <= 0.0:
                continue
            if require_new_mode and mode in predicted_modes:
                continue
            selected.append(row)
            selected_ids.add(request.candidate_id)
            scene_counts[request.scene_id] += 1
            predicted_modes.add(mode)
            if len(selected) == attack_budget:
                break
        if len(selected) == attack_budget:
            break
    if len(selected) != attack_budget:
        raise RuntimeError(
            "direct CEM fixed-domain universe cannot fill the attack budget: "
            f"required={attack_budget}, returned={len(pool)}, selected={len(selected)}"
        )

    outcomes: list[VerifiedAttackResult] = []
    batches: list[tuple[str, ...]] = []
    native_wall_time = 0.0
    for start_index in range(0, len(selected), config.parallel_slots):
        requests = tuple(
            row[0] for row in selected[start_index : start_index + config.parallel_slots]
        )
        native_start = time.perf_counter()
        batch_outcomes = tuple(simulator.execute_attacks(planner, requests))
        native_wall_time += time.perf_counter() - native_start
        expected_ids = tuple(request.candidate_id for request in requests)
        if len(batch_outcomes) != len(requests) or tuple(
            row.candidate_id for row in batch_outcomes
        ) != expected_ids:
            raise ValueError("simulator changed the fixed-domain CEM attack batch")
        round_index = len(batches) + 1
        for outcome in batch_outcomes:
            ledger.consume(
                "planner_validation",
                interaction_id=f"cem-fixed-attack:{outcome.candidate_id}",
                metadata={
                    "scene_id": outcome.scene_id,
                    "parallel_round": round_index,
                },
            )
        outcomes.extend(batch_outcomes)
        batches.append(expected_ids)

    modes, curve, rounds_to, rollouts_to = _summarize(outcomes, batches)
    report = PlannerValidationReport(
        planner_identity=simulator.planner_identity(planner),
        dataset_identity=dataset.identity,
        model_version="no_neural_model_nominal_response_cem_fixed_domain_v1",
        selection_method=DIRECT_CEM_SYSTEM,
        budget=ledger.summary(),
        nominal_probe_rollouts=nominal_rollouts,
        attack_rollouts=len(outcomes),
        parallel_rounds=len(batches),
        neural_candidates_screened=0,
        neural_candidates_executable=0,
        neural_candidates_rejected_preexecution=0,
        candidate_universe_sha256=universe.hexdigest(),
        distinct_collision_modes=tuple(sorted(modes)),
        collision_mode_counts=dict(sorted(modes.items())),
        discovery_curve=curve,
        rounds_to_mode_count=dict(sorted(rounds_to.items())),
        rollouts_to_mode_count=dict(sorted(rollouts_to.items())),
        verified_results=tuple(outcomes),
    )
    diagnostics = MethodExecutionDiagnostics(
        system_name=DIRECT_CEM_SYSTEM,
        candidate_source=(
            "fixed_domain_nominal_planner_response_cem_exact_obb_geometry_"
            "with_kinematic_map_third_party_hard_guards"
        ),
        uses_flow_matching=False,
        uses_planner_conditioned_world_model=False,
        generated_candidates=generated,
        executable_candidates=feasible,
        rejected_preexecution=rejected,
        wall_time_s=time.perf_counter() - start_time,
        native_execution_wall_time_s=native_wall_time,
    )
    return report, diagnostics


def _endpoint(
    report: PlannerValidationReport,
    target: int,
    *,
    maximum_rounds: int,
    maximum_attack_rollouts: int,
) -> tuple[bool, int, int]:
    round_value = report.rounds_to_mode_count.get(target)
    rollout_value = report.rollouts_to_mode_count.get(target)
    if (round_value is None) != (rollout_value is None):
        raise ValueError("round and rollout target endpoints disagree")
    if round_value is None or rollout_value is None:
        return False, maximum_rounds + 1, maximum_attack_rollouts + 1
    return True, int(round_value), int(rollout_value)


def compare_worldflow_to_direct_cem(
    planner: Any,
    dataset: ValidationDatasetAdapter,
    budget: int,
    *,
    model: PlannerConditionedFlowWorldModelV33,
    simulator: ValidationSimulatorAdapter,
    config: ValidationConfig,
    cem_config: DirectCEMConfig | None = None,
    target_verified_collision_modes: int = 4,
    device: torch.device | str | None = None,
    method_execution_order: tuple[str, str] = (WORLDFLOW_SYSTEM, DIRECT_CEM_SYSTEM),
    method_completed: Callable[[str, EndToEndMethodResult], None] | None = None,
) -> CEMEndToEndAccelerationComparison:
    """Run both independent systems with identical nominal/native budgets."""

    if set(method_execution_order) != {WORLDFLOW_SYSTEM, DIRECT_CEM_SYSTEM}:
        raise ValueError("method_execution_order must contain WorldFlow and direct CEM")
    if (
        isinstance(target_verified_collision_modes, bool)
        or target_verified_collision_modes <= 0
        or target_verified_collision_modes > model.config.collision_mode_count
    ):
        raise ValueError("target collision-mode count is outside the model taxonomy")
    results: dict[str, EndToEndMethodResult] = {}
    for method in method_execution_order:
        begin_method = getattr(simulator, "begin_selection_method", None)
        if callable(begin_method):
            begin_method(method)
        if method == WORLDFLOW_SYSTEM:
            start_time = time.perf_counter()
            report = JointOutcomeWorldFlowValidatorV34(
                model, simulator, config=config, device=device
            ).validate(planner, dataset, budget)
            result = EndToEndMethodResult(
                report,
                MethodExecutionDiagnostics(
                    system_name=WORLDFLOW_SYSTEM,
                    candidate_source="planner_conditioned_flow_matching_plus_pcwm_screening",
                    uses_flow_matching=True,
                    uses_planner_conditioned_world_model=True,
                    generated_candidates=report.neural_candidates_screened,
                    executable_candidates=report.neural_candidates_executable,
                    rejected_preexecution=report.neural_candidates_rejected_preexecution,
                    wall_time_s=time.perf_counter() - start_time,
                    native_execution_wall_time_s=None,
                ),
            )
        else:
            report, diagnostics = validate_direct_native_cem(
                planner,
                dataset,  # type: ignore[arg-type]
                budget,
                simulator=simulator,
                config=config,
                collision_mode_count=model.config.collision_mode_count,
                cem_config=cem_config,
            )
            result = EndToEndMethodResult(report, diagnostics)
        results[method] = result
        if method_completed is not None:
            method_completed(method, result)

    worldflow = results[WORLDFLOW_SYSTEM]
    baseline = results[DIRECT_CEM_SYSTEM]
    reports = (worldflow.report, baseline.report)
    if len({row.planner_identity for row in reports}) != 1:
        raise RuntimeError("end-to-end methods tested different planners")
    if len({row.dataset_identity for row in reports}) != 1:
        raise RuntimeError("end-to-end methods tested different datasets")
    if len({row.nominal_probe_rollouts for row in reports}) != 1:
        raise RuntimeError("end-to-end methods paid different nominal budgets")
    if any(row.budget.get("used") != budget for row in reports):
        raise RuntimeError("an end-to-end method did not spend its exact native budget")
    attack_rollouts = budget - worldflow.report.nominal_probe_rollouts
    if any(row.attack_rollouts != attack_rollouts for row in reports):
        raise RuntimeError("end-to-end methods spent different attack budgets")
    maximum_rounds = math.ceil(attack_rollouts / config.parallel_slots)
    wf_reached, wf_rounds, wf_rollouts = _endpoint(
        worldflow.report,
        target_verified_collision_modes,
        maximum_rounds=maximum_rounds,
        maximum_attack_rollouts=attack_rollouts,
    )
    base_reached, base_rounds, base_rollouts = _endpoint(
        baseline.report,
        target_verified_collision_modes,
        maximum_rounds=maximum_rounds,
        maximum_attack_rollouts=attack_rollouts,
    )
    return CEMEndToEndAccelerationComparison(
        planner_identity=worldflow.report.planner_identity,
        dataset_identity=worldflow.report.dataset_identity,
        total_native_rollout_budget_per_method=budget,
        target_verified_collision_modes=target_verified_collision_modes,
        parallel_slots=config.parallel_slots,
        method_execution_order=method_execution_order,
        worldflow=worldflow,
        direct_native_cem=baseline,
        worldflow_reached_target=wf_reached,
        baseline_reached_target=base_reached,
        worldflow_censored_rounds_to_target=wf_rounds,
        baseline_censored_rounds_to_target=base_rounds,
        worldflow_censored_attack_rollouts_to_target=wf_rollouts,
        baseline_censored_attack_rollouts_to_target=base_rollouts,
        rounds_speedup_baseline_over_worldflow=base_rounds / wf_rounds,
        attack_rollouts_speedup_baseline_over_worldflow=base_rollouts / wf_rollouts,
        paired_endpoint_fully_observed=wf_reached and base_reached,
    )


__all__ = [
    "DIRECT_CEM_SYSTEM",
    "CEMEndToEndAccelerationComparison",
    "DirectCEMAttackDatasetAdapter",
    "DirectCEMCandidate",
    "DirectCEMCandidateBatch",
    "DirectCEMConfig",
    "compare_worldflow_to_direct_cem",
    "validate_direct_native_cem",
    "validate_direct_native_cem_fixed_domain",
]
