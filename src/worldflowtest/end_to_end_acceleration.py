"""End-to-end planner validation against an independent native-search baseline.

The public :mod:`worldflowtest.validation_api` already implements the complete
WorldFlow path: a planner-specific nominal probe conditions Flow Matching,
the planner-conditioned world model scores the generated attacks, and only a
small selected subset is executed by the native simulator.  Comparing two
orders of that *same* generated pool measures ranking quality, not end-to-end
testing acceleration.

This module closes that distinction.  It compares the complete WorldFlow path
with a bounded random-kinematic baseline that creates its own candidates and
submits them directly to the native simulator without Flow Matching or PCWM
screening.  Both methods pay the same nominal-probe and native-attack budget.
The primary endpoint is simulator rounds to ``K`` verified semantic collision
modes; wall-clock time and generated-candidate counts are diagnostics only.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from .budget import BudgetLedger
from .models.planner_conditioned_flow_world_model import (
    PlannerConditionedFlowWorldModelV33,
)
from .provenance import canonical_sha256
from .validation_api import (
    AttackExecutionRequest,
    PlannerValidationReport,
    ValidationConfig,
    ValidationDatasetAdapter,
    ValidationSimulatorAdapter,
    VerifiedAttackResult,
)
from .validation_v34 import JointOutcomeWorldFlowValidatorV34

WORLDFLOW_SYSTEM = "worldflow_flow_pcwm_accelerator"
DIRECT_BASELINE_SYSTEM = "direct_native_bounded_random_search"


@dataclass(frozen=True)
class DirectRandomCandidateBatch:
    """Outcome-blind candidate proposals returned by a dataset adapter."""

    states: tuple[NDArray[np.float64], ...]
    proposed_count: int
    rejected_preexecution: int

    def __post_init__(self) -> None:
        if isinstance(self.proposed_count, bool) or self.proposed_count <= 0:
            raise ValueError("proposed_count must be a positive integer")
        if (
            isinstance(self.rejected_preexecution, bool)
            or self.rejected_preexecution < 0
        ):
            raise ValueError("rejected_preexecution must be a non-negative integer")
        if self.proposed_count != len(self.states) + self.rejected_preexecution:
            raise ValueError("direct candidate accounting does not close")
        if not self.states:
            return
        expected_shape = np.asarray(self.states[0]).shape
        if len(expected_shape) != 2 or expected_shape[1] != 4:
            raise ValueError("direct candidates must have shape [T,4]")
        normalized: list[NDArray[np.float64]] = []
        for value in self.states:
            states = np.asarray(value, dtype=np.float64)
            if states.shape != expected_shape or not np.isfinite(states).all():
                raise ValueError("direct candidate states must be finite and aligned")
            states = states.copy()
            states.setflags(write=False)
            normalized.append(states)
        object.__setattr__(self, "states", tuple(normalized))


class DirectRandomAttackDatasetAdapter(Protocol):
    """Extra adapter capability required by the independent baseline."""

    @property
    def identity(self) -> str: ...

    @property
    def risk_type_names(self) -> tuple[str, ...]: ...

    def scene_ids(self) -> Sequence[str]: ...

    def sample_direct_random_attacks(
        self,
        scene_id: str,
        *,
        risk_type: str,
        count: int,
        seed: int,
        max_proposals: int,
    ) -> DirectRandomCandidateBatch: ...


@dataclass(frozen=True)
class MethodExecutionDiagnostics:
    """System-level facts that do not belong in simulator outcome metrics."""

    system_name: str
    candidate_source: str
    uses_flow_matching: bool
    uses_planner_conditioned_world_model: bool
    generated_candidates: int
    executable_candidates: int
    rejected_preexecution: int
    wall_time_s: float
    native_execution_wall_time_s: float | None

    def __post_init__(self) -> None:
        counts = (
            self.generated_candidates,
            self.executable_candidates,
            self.rejected_preexecution,
        )
        if any(isinstance(value, bool) or value < 0 for value in counts):
            raise ValueError("candidate diagnostics must be non-negative integers")
        if self.generated_candidates != (
            self.executable_candidates + self.rejected_preexecution
        ):
            raise ValueError("candidate diagnostics do not close")
        if not math.isfinite(self.wall_time_s) or self.wall_time_s < 0.0:
            raise ValueError("wall_time_s must be finite and non-negative")
        native = self.native_execution_wall_time_s
        if native is not None and (not math.isfinite(native) or native < 0.0):
            raise ValueError(
                "native_execution_wall_time_s must be finite and non-negative"
            )


@dataclass(frozen=True)
class EndToEndMethodResult:
    """One complete method run, including its native evidence and diagnostics."""

    report: PlannerValidationReport
    diagnostics: MethodExecutionDiagnostics

    def to_mapping(self) -> dict[str, Any]:
        return {
            "report": self.report.to_mapping(),
            "diagnostics": asdict(self.diagnostics),
        }


@dataclass(frozen=True)
class EndToEndAccelerationComparison:
    """Fair WorldFlow-versus-direct-native comparison under one budget."""

    planner_identity: str
    dataset_identity: str
    total_native_rollout_budget_per_method: int
    target_verified_collision_modes: int
    parallel_slots: int
    method_execution_order: tuple[str, str]
    worldflow: EndToEndMethodResult
    direct_native_baseline: EndToEndMethodResult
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
    comparison_scope: str = (
        "complete_worldflow_pipeline_vs_independently_generated_direct_native_search"
    )

    def to_mapping(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": "worldflowtest.end_to_end_acceleration_comparison_v1",
            "planner_identity": self.planner_identity,
            "dataset_identity": self.dataset_identity,
            "total_native_rollout_budget_per_method": (
                self.total_native_rollout_budget_per_method
            ),
            "target_verified_collision_modes": self.target_verified_collision_modes,
            "parallel_slots": self.parallel_slots,
            "method_execution_order": list(self.method_execution_order),
            "methods": {
                WORLDFLOW_SYSTEM: self.worldflow.to_mapping(),
                DIRECT_BASELINE_SYSTEM: self.direct_native_baseline.to_mapping(),
            },
            "endpoints": {
                "worldflow_reached_target": self.worldflow_reached_target,
                "baseline_reached_target": self.baseline_reached_target,
                "worldflow_censored_rounds_to_target": (
                    self.worldflow_censored_rounds_to_target
                ),
                "baseline_censored_rounds_to_target": (
                    self.baseline_censored_rounds_to_target
                ),
                "worldflow_censored_attack_rollouts_to_target": (
                    self.worldflow_censored_attack_rollouts_to_target
                ),
                "baseline_censored_attack_rollouts_to_target": (
                    self.baseline_censored_attack_rollouts_to_target
                ),
                "rounds_speedup_baseline_over_worldflow": (
                    self.rounds_speedup_baseline_over_worldflow
                ),
                "attack_rollouts_speedup_baseline_over_worldflow": (
                    self.attack_rollouts_speedup_baseline_over_worldflow
                ),
                "paired_endpoint_fully_observed": (
                    self.paired_endpoint_fully_observed
                ),
            },
            "comparison_scope": self.comparison_scope,
            "candidate_pool_ranking_comparison_only": False,
            "gpu_generation_counts_as_native_rollout": False,
            "wall_clock_is_primary_endpoint": False,
            "scientific_acceleration_claim_available": (
                self.scientific_acceleration_claim_available
            ),
        }
        payload["logical_sha256"] = canonical_sha256(payload)
        return payload


def _scene_ids(
    dataset: DirectRandomAttackDatasetAdapter,
    config: ValidationConfig,
    budget: int,
) -> tuple[str, ...]:
    available = tuple(str(value) for value in dataset.scene_ids())
    if not available or len(set(available)) != len(available):
        raise ValueError("dataset must expose unique non-empty scene ids")
    limit = min(len(available), config.max_nominal_scenes, max(1, budget // 2))
    return available[:limit]


def _direct_seed(seed: int, scene_id: str, risk_type: str, ordinal: int) -> int:
    digest = hashlib.sha256(
        f"{seed}:{scene_id}:{risk_type}:{ordinal}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "big")


def _summarize_direct_outcomes(
    outcomes: Sequence[VerifiedAttackResult],
    *,
    batches: Sequence[Sequence[str]],
) -> tuple[
    Counter[int],
    tuple[dict[str, int], ...],
    dict[int, int],
    dict[int, int],
]:
    rows = tuple(outcomes)
    expected = tuple(candidate for batch in batches for candidate in batch)
    if tuple(row.candidate_id for row in rows) != expected:
        raise ValueError("direct native result order differs from request order")
    mode_counts: Counter[int] = Counter()
    curve: list[dict[str, int]] = []
    rounds_to: dict[int, int] = {}
    rollouts_to: dict[int, int] = {}
    consumed = 0
    for round_index, batch in enumerate(batches, start=1):
        for row in rows[consumed : consumed + len(batch)]:
            if row.collision and not row.invalid_attack:
                if row.semantic_mode is None:
                    raise ValueError("valid direct collision has no semantic mode")
                before = len(mode_counts)
                mode_counts[int(row.semantic_mode)] += 1
                after = len(mode_counts)
                if after > before:
                    rounds_to[after] = round_index
                    rollouts_to[after] = consumed + 1
            consumed += 1
        curve.append(
            {
                "parallel_round": round_index,
                "attack_rollouts": consumed,
                "distinct_collision_modes": len(mode_counts),
                "valid_collisions": sum(mode_counts.values()),
                "invalid_attacks": sum(row.invalid_attack for row in rows[:consumed]),
            }
        )
    return mode_counts, tuple(curve), rounds_to, rollouts_to


def validate_direct_native_random(
    planner: Any,
    dataset: DirectRandomAttackDatasetAdapter,
    budget: int,
    *,
    simulator: ValidationSimulatorAdapter,
    config: ValidationConfig,
    collision_mode_count: int,
    max_proposals_per_attack: int = 64,
) -> tuple[PlannerValidationReport, MethodExecutionDiagnostics]:
    """Run bounded random kinematic attacks without Flow or PCWM screening."""

    if isinstance(budget, bool) or budget <= 1:
        raise ValueError("budget must exceed one rollout")
    if isinstance(collision_mode_count, bool) or collision_mode_count <= 0:
        raise ValueError("collision_mode_count must be positive")
    if isinstance(max_proposals_per_attack, bool) or max_proposals_per_attack <= 0:
        raise ValueError("max_proposals_per_attack must be positive")
    sampler = getattr(dataset, "sample_direct_random_attacks", None)
    if not callable(sampler):
        raise TypeError(
            "end-to-end baseline requires sample_direct_random_attacks on the adapter"
        )
    scene_ids = _scene_ids(dataset, config, budget)
    start = time.perf_counter()
    probes = tuple(simulator.collect_nominal_probes(planner, scene_ids))
    if tuple(row.scene_id for row in probes) != scene_ids:
        raise ValueError("simulator changed nominal probe scene order")
    ledger = BudgetLedger(total=budget)
    nominal_rollouts = 0
    for probe in probes:
        if probe.simulator_rollout_executed:
            ledger.consume(
                "planner_calibration",
                interaction_id=f"direct-nominal:{probe.scene_id}",
                metadata={"scene_id": probe.scene_id},
            )
            nominal_rollouts += 1
    attack_budget = ledger.remaining
    if len(scene_ids) * config.per_scene_attack_cap < attack_budget:
        raise ValueError("direct baseline scene cap cannot fill the native budget")

    scene_order = tuple(
        sorted(
            scene_ids,
            key=lambda value: hashlib.sha256(
                f"{config.seed}:{value}".encode()
            ).hexdigest(),
        )
    )
    risk_names = tuple(str(value) for value in dataset.risk_type_names)
    if not risk_names or len(set(risk_names)) != len(risk_names):
        raise ValueError("direct baseline requires unique risk type names")
    outcomes: list[VerifiedAttackResult] = []
    batches: list[tuple[str, ...]] = []
    proposed_count = 0
    rejected_count = 0
    native_wall_time = 0.0
    universe = hashlib.sha256()
    pool: list[AttackExecutionRequest] = []
    ordinal = 0
    for scene_id in scene_order:
        for risk_type in risk_names:
            batch = sampler(
                scene_id,
                risk_type=risk_type,
                count=config.per_scene_attack_cap,
                seed=_direct_seed(config.seed, scene_id, risk_type, ordinal),
                max_proposals=(
                    max_proposals_per_attack * config.per_scene_attack_cap
                ),
            )
            if not isinstance(batch, DirectRandomCandidateBatch):
                raise TypeError("direct adapter returned the wrong candidate batch type")
            proposed_count += batch.proposed_count
            rejected_count += batch.rejected_preexecution
            for states_value in batch.states:
                states = np.asarray(states_value, dtype=np.float64)
                state_sha = hashlib.sha256(states.tobytes(order="C")).hexdigest()
                candidate_id = (
                    f"{scene_id}:direct-random:{risk_type}:"
                    f"{ordinal:05d}:{state_sha[:12]}"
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
                pool.append(request)
                universe.update(candidate_id.encode())
                universe.update(states.tobytes(order="C"))
                ordinal += 1
    scene_counts: Counter[str] = Counter()
    selected: list[AttackExecutionRequest] = []
    for request in sorted(
        pool,
        key=lambda row: hashlib.sha256(
            f"{config.seed}:{row.candidate_id}".encode()
        ).hexdigest(),
    ):
        if scene_counts[request.scene_id] >= config.per_scene_attack_cap:
            continue
        selected.append(request)
        scene_counts[request.scene_id] += 1
        if len(selected) == attack_budget:
            break
    if len(selected) != attack_budget:
        raise RuntimeError(
            "direct baseline candidate universe cannot fill the native budget: "
            f"required={attack_budget}, executable={len(pool)}, selected={len(selected)}"
        )

    for start_index in range(0, len(selected), config.parallel_slots):
        requests = selected[start_index : start_index + config.parallel_slots]
        native_start = time.perf_counter()
        batch_outcomes = tuple(simulator.execute_attacks(planner, tuple(requests)))
        native_wall_time += time.perf_counter() - native_start
        if len(batch_outcomes) != len(requests):
            raise ValueError("simulator changed the direct attack batch size")
        expected_ids = tuple(request.candidate_id for request in requests)
        if tuple(row.candidate_id for row in batch_outcomes) != expected_ids:
            raise ValueError("simulator changed direct attack identities")
        round_index = len(batches) + 1
        for outcome in batch_outcomes:
            ledger.consume(
                "planner_validation",
                interaction_id=f"direct-attack:{outcome.candidate_id}",
                metadata={
                    "scene_id": outcome.scene_id,
                    "parallel_round": round_index,
                },
            )
        outcomes.extend(batch_outcomes)
        batches.append(expected_ids)

    mode_counts, curve, rounds_to, rollouts_to = _summarize_direct_outcomes(
        outcomes, batches=batches
    )
    report = PlannerValidationReport(
        planner_identity=simulator.planner_identity(planner),
        dataset_identity=dataset.identity,
        model_version="no_neural_model_direct_native_random_v1",
        selection_method=DIRECT_BASELINE_SYSTEM,
        budget=ledger.summary(),
        nominal_probe_rollouts=nominal_rollouts,
        attack_rollouts=len(outcomes),
        parallel_rounds=len(batches),
        neural_candidates_screened=0,
        neural_candidates_executable=0,
        neural_candidates_rejected_preexecution=0,
        candidate_universe_sha256=universe.hexdigest(),
        distinct_collision_modes=tuple(sorted(mode_counts)),
        collision_mode_counts=dict(sorted(mode_counts.items())),
        discovery_curve=curve,
        rounds_to_mode_count=dict(sorted(rounds_to.items())),
        rollouts_to_mode_count=dict(sorted(rollouts_to.items())),
        verified_results=tuple(outcomes),
    )
    diagnostics = MethodExecutionDiagnostics(
        system_name=DIRECT_BASELINE_SYSTEM,
        candidate_source=(
            "nominal_replay_bounded_random_control_perturbations_"
            "without_neural_screening"
        ),
        uses_flow_matching=False,
        uses_planner_conditioned_world_model=False,
        generated_candidates=proposed_count,
        executable_candidates=len(pool),
        rejected_preexecution=rejected_count,
        wall_time_s=time.perf_counter() - start,
        native_execution_wall_time_s=native_wall_time,
    )
    return report, diagnostics


def _censored_endpoint(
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


def compare_end_to_end_acceleration(
    planner: Any,
    dataset: ValidationDatasetAdapter,
    budget: int,
    *,
    model: PlannerConditionedFlowWorldModelV33,
    simulator: ValidationSimulatorAdapter,
    config: ValidationConfig,
    target_verified_collision_modes: int = 4,
    device: torch.device | str | None = None,
    method_execution_order: tuple[str, str] = (
        WORLDFLOW_SYSTEM,
        DIRECT_BASELINE_SYSTEM,
    ),
    method_completed: Callable[[str, EndToEndMethodResult], None] | None = None,
) -> EndToEndAccelerationComparison:
    """Compare the full neural accelerator with independent direct search.

    This function deliberately performs two complete nominal-probe/attack
    lifecycles.  Physical probe reuse is an engineering optimization, but the
    first end-to-end claim should keep the execution accounting literal: each
    method receives and pays for its own identical scientific budget.
    """

    if set(method_execution_order) != {WORLDFLOW_SYSTEM, DIRECT_BASELINE_SYSTEM}:
        raise ValueError("method_execution_order must contain both frozen systems")
    if (
        isinstance(target_verified_collision_modes, bool)
        or target_verified_collision_modes <= 0
        or target_verified_collision_modes > model.config.collision_mode_count
    ):
        raise ValueError("target collision-mode count is outside the model taxonomy")

    direct_dataset = dataset
    results: dict[str, EndToEndMethodResult] = {}
    for method in method_execution_order:
        begin_method = getattr(simulator, "begin_selection_method", None)
        if callable(begin_method):
            begin_method(method)
        if method == WORLDFLOW_SYSTEM:
            start = time.perf_counter()
            validator = JointOutcomeWorldFlowValidatorV34(
                model,
                simulator,
                config=config,
                device=device,
            )
            report = validator.validate(planner, dataset, budget)
            elapsed = time.perf_counter() - start
            results[method] = EndToEndMethodResult(
                report=report,
                diagnostics=MethodExecutionDiagnostics(
                    system_name=WORLDFLOW_SYSTEM,
                    candidate_source=(
                        "planner_conditioned_flow_matching_plus_pcwm_screening"
                    ),
                    uses_flow_matching=True,
                    uses_planner_conditioned_world_model=True,
                    generated_candidates=report.neural_candidates_screened,
                    executable_candidates=report.neural_candidates_executable,
                    rejected_preexecution=(
                        report.neural_candidates_rejected_preexecution
                    ),
                    wall_time_s=elapsed,
                    native_execution_wall_time_s=None,
                ),
            )
        else:
            direct_report, diagnostics = validate_direct_native_random(
                planner,
                direct_dataset,  # type: ignore[arg-type]
                budget,
                simulator=simulator,
                config=config,
                collision_mode_count=model.config.collision_mode_count,
            )
            results[method] = EndToEndMethodResult(direct_report, diagnostics)
        if method_completed is not None:
            method_completed(method, results[method])

    worldflow = results[WORLDFLOW_SYSTEM]
    baseline = results[DIRECT_BASELINE_SYSTEM]
    reports = (worldflow.report, baseline.report)
    if len({row.planner_identity for row in reports}) != 1:
        raise RuntimeError("end-to-end methods tested different planners")
    if len({row.dataset_identity for row in reports}) != 1:
        raise RuntimeError("end-to-end methods tested different datasets")
    if len({row.nominal_probe_rollouts for row in reports}) != 1:
        raise RuntimeError("end-to-end methods paid different nominal budgets")
    if any(row.budget.get("used") != budget for row in reports):
        raise RuntimeError("an end-to-end method did not spend the exact native budget")
    attack_rollouts = budget - worldflow.report.nominal_probe_rollouts
    if any(row.attack_rollouts != attack_rollouts for row in reports):
        raise RuntimeError("end-to-end methods spent different attack budgets")
    maximum_rounds = math.ceil(attack_rollouts / config.parallel_slots)
    wf_reached, wf_rounds, wf_rollouts = _censored_endpoint(
        worldflow.report,
        target_verified_collision_modes,
        maximum_rounds=maximum_rounds,
        maximum_attack_rollouts=attack_rollouts,
    )
    base_reached, base_rounds, base_rollouts = _censored_endpoint(
        baseline.report,
        target_verified_collision_modes,
        maximum_rounds=maximum_rounds,
        maximum_attack_rollouts=attack_rollouts,
    )
    return EndToEndAccelerationComparison(
        planner_identity=worldflow.report.planner_identity,
        dataset_identity=worldflow.report.dataset_identity,
        total_native_rollout_budget_per_method=budget,
        target_verified_collision_modes=target_verified_collision_modes,
        parallel_slots=config.parallel_slots,
        method_execution_order=method_execution_order,
        worldflow=worldflow,
        direct_native_baseline=baseline,
        worldflow_reached_target=wf_reached,
        baseline_reached_target=base_reached,
        worldflow_censored_rounds_to_target=wf_rounds,
        baseline_censored_rounds_to_target=base_rounds,
        worldflow_censored_attack_rollouts_to_target=wf_rollouts,
        baseline_censored_attack_rollouts_to_target=base_rollouts,
        rounds_speedup_baseline_over_worldflow=base_rounds / wf_rounds,
        attack_rollouts_speedup_baseline_over_worldflow=(
            base_rollouts / wf_rollouts
        ),
        paired_endpoint_fully_observed=wf_reached and base_reached,
    )


__all__ = [
    "DIRECT_BASELINE_SYSTEM",
    "WORLDFLOW_SYSTEM",
    "DirectRandomAttackDatasetAdapter",
    "DirectRandomCandidateBatch",
    "EndToEndAccelerationComparison",
    "EndToEndMethodResult",
    "MethodExecutionDiagnostics",
    "compare_end_to_end_acceleration",
    "validate_direct_native_random",
]
