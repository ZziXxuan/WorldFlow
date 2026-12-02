"""Planner-centric closed-loop stress testing with a fixed scene domain.

This is the deployment-facing WorldFlow contract.  The system is configured
once with a frozen world model, simulator bridge, and default Waymo adapter;
the caller supplies only a planner.  A different dataset is an optional
adapter replacement, not a different algorithm.

The scene domain is never ranked or filtered.  Every scene exposed by the
adapter remains in the denominator.  Model predictions are used only to rank
generated *attack candidates* inside that fixed domain, while native simulator
outcomes are the sole source of collision labels and semantic modes.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from .budget import BudgetLedger
from .models.planner_conditioned_flow_world_model import (
    PlannerConditionedFlowWorldModelV33,
)
from .provenance import canonical_sha256
from .selector_replay import candidate_priority
from .validation_api import (
    AttackExecutionRequest,
    AttackPreexecutionUnavailable,
    NominalProbeResult,
    PlannerValidationReport,
    ProjectedAttackBatchTransform,
    ValidationConfig,
    ValidationDatasetAdapter,
    ValidationSimulatorAdapter,
    VerifiedAttackResult,
    WorldFlowValidator,
    _next_round_selector_switch_active,
    _round_aware_selector_mode_mass,
    _selector_allows_candidate_branch,
    _selector_required_source_branch,
    _selector_scene_attack_cap,
)


class CandidateModeCalibrator(Protocol):
    """Outcome-blind calibration applied to one complete generated pool."""

    @property
    def identity(self) -> str: ...

    @property
    def prior_temperature(self) -> float: ...

    def calibrate_mode_mass(
        self,
        requests: Sequence[AttackExecutionRequest],
        nominal_response_by_scene: Mapping[str, NDArray[np.float64]],
        mode_mass: NDArray[np.float64],
    ) -> NDArray[np.float64]: ...


@dataclass(frozen=True)
class PlannerTestConfig:
    """Frozen compute contract for one planner test.

    ``attack_rollout_budget`` excludes nominal probes.  This separation is
    deliberate: changing the number of scenes must not silently change the
    attack budget or the reported rounds-to-K endpoint.
    """

    attack_rollout_budget: int = 128
    candidates_per_risk: int = 64
    flow_integration_steps: int = 8
    flow_method: str = "heun"
    guidance_scale: float = 1.0
    parallel_slots: int = 8
    per_scene_attack_cap: int = 4
    uncertainty_weight: float = 0.02
    joint_outcome_temperature: float = 1.0
    selection_method: str = "worldflow_mode_coverage"
    target_mode_prior_weight: float = 0.10
    target_mode_online_max_weight: float = 0.50
    target_mode_online_pseudocount: float = 4.0
    target_mode_guidance_anneal_start: float = 24.0
    target_mode_guidance_anneal_end: float = 24.0
    retained_source_fraction: float = 0.0
    scene_generation_batch_size: int = 16
    stop_after_distinct_collision_modes: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        positive_integers = (
            self.attack_rollout_budget,
            self.candidates_per_risk,
            self.flow_integration_steps,
            self.parallel_slots,
            self.per_scene_attack_cap,
            self.scene_generation_batch_size,
        )
        if any(isinstance(value, bool) or value <= 0 for value in positive_integers):
            raise ValueError("planner-test integer settings must be positive")
        if self.flow_method not in {"euler", "heun"}:
            raise ValueError("flow_method must be euler or heun")
        if self.selection_method not in {
            "worldflow_mode_coverage",
            "collision_probability",
            "random",
            "direct_native_random",
            "direct_native_cem",
        }:
            raise ValueError("unknown attack-candidate selection method")
        if not math.isfinite(self.guidance_scale) or self.guidance_scale < 0.0:
            raise ValueError("guidance_scale must be finite and non-negative")
        if not math.isfinite(self.uncertainty_weight) or self.uncertainty_weight < 0.0:
            raise ValueError("uncertainty_weight must be finite and non-negative")
        if (
            not math.isfinite(self.joint_outcome_temperature)
            or self.joint_outcome_temperature < 1.0
        ):
            raise ValueError("joint-outcome temperature must be finite and at least one")
        bounded_weights = (
            self.target_mode_prior_weight,
            self.target_mode_online_max_weight,
        )
        if any(
            not math.isfinite(value) or not 0.0 <= value <= 1.0
            for value in bounded_weights
        ):
            raise ValueError("target-mode selector weights must lie in [0,1]")
        if sum(bounded_weights) > 1.0:
            raise ValueError("target-mode selector weights cannot sum above one")
        if (
            not math.isfinite(self.target_mode_online_pseudocount)
            or self.target_mode_online_pseudocount <= 0.0
        ):
            raise ValueError("target-mode online pseudocount must be positive")
        anneal_bounds = (
            self.target_mode_guidance_anneal_start,
            self.target_mode_guidance_anneal_end,
        )
        if any(
            not math.isfinite(value) or not 0.0 <= value <= 24.0
            for value in anneal_bounds
        ):
            raise ValueError("target-mode guidance annealing must lie in [0,24]")
        if (
            self.target_mode_guidance_anneal_start
            > self.target_mode_guidance_anneal_end
        ):
            raise ValueError("target-mode guidance annealing bounds are reversed")
        if (
            not math.isfinite(self.retained_source_fraction)
            or not 0.0 <= self.retained_source_fraction <= 1.0
        ):
            raise ValueError("retained source fraction must lie in [0,1]")
        if isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.stop_after_distinct_collision_modes is not None and (
            isinstance(self.stop_after_distinct_collision_modes, bool)
            or self.stop_after_distinct_collision_modes <= 0
        ):
            raise ValueError(
                "stop_after_distinct_collision_modes must be a positive integer or None"
            )

    def validation_config(self, *, scene_count: int, chunk_seed: int) -> ValidationConfig:
        """Translate to the internal candidate-generation contract."""

        return ValidationConfig(
            candidates_per_risk=self.candidates_per_risk,
            flow_integration_steps=self.flow_integration_steps,
            flow_method=self.flow_method,
            guidance_scale=self.guidance_scale,
            parallel_slots=self.parallel_slots,
            max_nominal_scenes=scene_count,
            per_scene_attack_cap=self.per_scene_attack_cap,
            uncertainty_weight=self.uncertainty_weight,
            joint_outcome_temperature=self.joint_outcome_temperature,
            selection_method=self.selection_method,
            stop_after_distinct_collision_modes=(
                self.stop_after_distinct_collision_modes
            ),
            seed=chunk_seed,
        )


def _online_target_mode_mass(
    row: Any,
    confusion_counts: NDArray[np.float64],
    config: PlannerTestConfig,
    *,
    expected_covered: NDArray[np.float64] | None = None,
    base_mode_mass: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Mix model mass with a conservative hierarchical physical posterior.

    A dense 24-by-24 target-to-native table is too sparse for the small native
    rollout budget used by planner testing.  The taxonomy is structured as
    ``risk x contact-sector x event-time``.  We therefore share observations
    across target modes that request the same sector or the same time bin,
    then form a factorized posterior inside the requested risk stratum.  The
    native outcomes already spent by earlier rounds are the only observations
    used here.
    """

    base = np.asarray(
        row.mode_mass if base_mode_mass is None else base_mode_mass,
        dtype=np.float64,
    )
    target = row.target_mode
    if target is None or config.selection_method != "worldflow_mode_coverage":
        return base
    if base.ndim != 1 or confusion_counts.shape != (base.size, base.size):
        raise ValueError("online target calibration taxonomy changed")
    if not 0 <= target < base.size:
        raise ValueError("candidate target mode lies outside the taxonomy")
    quality = float(base.sum())
    if quality <= 0.0:
        return base
    base_distribution = base / quality
    target_prior = np.zeros_like(base_distribution)
    target_prior[target] = 1.0
    risk = target // 12
    local_target = target % 12
    target_sector = local_target // 3
    target_time = local_target % 3
    risk_offset = risk * 12

    sector_target_rows = tuple(
        risk_offset + target_sector * 3 + time for time in range(3)
    )
    time_target_rows = tuple(
        risk_offset + sector * 3 + target_time for sector in range(4)
    )
    risk_actual = confusion_counts[:, risk_offset : risk_offset + 12]
    sector_actual_counts = np.asarray(
        [
            risk_actual[sector_target_rows, sector * 3 : (sector + 1) * 3].sum()
            for sector in range(4)
        ],
        dtype=np.float64,
    )
    time_actual_counts = np.asarray(
        [
            risk_actual[time_target_rows, time::3].sum()
            for time in range(3)
        ],
        dtype=np.float64,
    )
    sector_observations = float(sector_actual_counts.sum())
    time_observations = float(time_actual_counts.sum())
    sector_posterior = np.zeros(4, dtype=np.float64)
    time_posterior = np.zeros(3, dtype=np.float64)
    if sector_observations == 0.0:
        sector_posterior[target_sector] = 1.0
    else:
        sector_posterior = sector_actual_counts / sector_observations
    if time_observations == 0.0:
        time_posterior[target_time] = 1.0
    else:
        time_posterior = time_actual_counts / time_observations
    factor_observations = min(sector_observations, time_observations)
    guidance_scale = 1.0
    if expected_covered is not None:
        covered_mass = float(
            np.clip(np.asarray(expected_covered, dtype=np.float64), 0.0, 1.0).sum()
        )
        start = config.target_mode_guidance_anneal_start
        end = config.target_mode_guidance_anneal_end
        if covered_mass >= end:
            guidance_scale = 0.0
        elif covered_mass > start and end > start:
            guidance_scale = (end - covered_mass) / (end - start)
    online_weight = guidance_scale * config.target_mode_online_max_weight * (
        factor_observations
        / (factor_observations + config.target_mode_online_pseudocount)
    )
    prior_weight = guidance_scale * config.target_mode_prior_weight
    base_weight = 1.0 - prior_weight - online_weight
    if base_weight < 0.0:
        raise ValueError("online target calibration produced a negative base weight")
    posterior = np.zeros_like(base_distribution)
    posterior[risk_offset : risk_offset + 12] = np.outer(
        sector_posterior, time_posterior
    ).reshape(-1)
    mixture = (
        base_weight * base_distribution
        + prior_weight * target_prior
        + online_weight * posterior
    )
    calibrated: NDArray[np.float64] = quality * mixture
    return calibrated


def _source_branch_slot(slot: int, width: int, fraction: float) -> bool:
    """Evenly interleave a frozen number of retained-source selections."""

    if not 0 <= slot < width or width <= 0:
        raise ValueError("branch slot lies outside the parallel round")
    source_slots = round(width * fraction)
    if source_slots <= 0:
        return False
    if source_slots >= width:
        return True
    return ((slot + 1) * source_slots) // width > (slot * source_slots) // width


def _with_v25_selection_evidence(
    outcome: VerifiedAttackResult,
    row: Any,
    transform: ProjectedAttackBatchTransform | None,
    *,
    parallel_round: int,
    selector_switch_active: bool,
) -> VerifiedAttackResult:
    """Attach outcome-independent v25 selection provenance to a native result."""

    enabled = bool(
        getattr(
            transform,
            "stall_switched_confusion_calibrated_support_selector",
            False,
        )
    )
    if not enabled:
        return outcome
    key = "worldflow_v25_selection"
    metadata = dict(outcome.metadata)
    if key in metadata:
        raise ValueError("simulator metadata collides with v25 selection provenance")
    target = row.target_mode
    if target is not None and (
        isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < 24
    ):
        raise ValueError("v25 target mode lies outside the collision taxonomy")
    metadata[key] = {
        "parallel_round": parallel_round,
        "selector_switch_active": selector_switch_active,
        "source_branch": bool(row.source_branch),
        "target_mode": target,
        "target_time_bin": None if target is None else target % 3,
    }
    return replace(outcome, metadata=metadata)


@dataclass(frozen=True)
class UnavailableScene:
    """A retained domain member that could not enter native attack execution."""

    scene_id: str
    stage: str
    error_type: str
    message: str
    domain_included: bool = True


@dataclass(frozen=True)
class NominalProbeCoverageResult:
    """All successful probes plus retained fixed-domain execution failures."""

    probes: tuple[NominalProbeResult, ...]
    unavailable_scenes: tuple[UnavailableScene, ...]


@dataclass(frozen=True)
class PlannerTestSession:
    """One planner's reusable nominal responses and retained scene denominator."""

    planner_identity: str
    scene_domain: FixedSceneDomain
    probes: tuple[NominalProbeResult, ...]
    unavailable_scenes: tuple[UnavailableScene, ...]


@dataclass(frozen=True)
class WorldFlowCandidatePreflight:
    """Fixed-domain candidate capacity measured before native attacks."""

    planner_identity: str
    scene_domain_logical_sha256: str
    scene_domain_count: int
    nominal_probe_scene_count: int
    candidate_scene_count: int
    neural_candidates_screened: int
    neural_candidates_executable: int
    neural_candidates_rejected_preexecution: int
    per_scene_capped_capacity: int
    attack_rollout_budget: int
    candidate_universe_sha256: str
    unavailable_scenes: tuple[UnavailableScene, ...]
    can_fill_attack_budget: bool
    native_attack_rollouts: int = 0
    scene_selection_performed: bool = False
    all_scenes_retained_in_denominator: bool = True

    def to_mapping(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PreparedWorldFlowPool:
    """Outcome-blind WorldFlow candidates retained from preflight to execution.

    Keeping the actual rows, rather than only their digest, prevents the formal
    runner from generating one universe during preflight and executing another.
    """

    planner_identity: str
    scene_domain_logical_sha256: str
    config_logical_sha256: str
    candidate_generation_identity: str
    rows: tuple[Any, ...]
    neural_candidates_screened: int
    neural_candidates_rejected_preexecution: int
    candidate_universe_sha256: str
    unavailable_scenes: tuple[UnavailableScene, ...]

    def __post_init__(self) -> None:
        if (
            not self.planner_identity
            or not self.scene_domain_logical_sha256
            or not self.candidate_generation_identity
        ):
            raise ValueError("prepared WorldFlow pool has an empty binding")
        candidate_ids = tuple(row.request.candidate_id for row in self.rows)
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("prepared WorldFlow candidate ids are not unique")
        if self.neural_candidates_screened < len(self.rows):
            raise ValueError("WorldFlow executable count exceeds screened count")
        if (
            self.neural_candidates_screened
            != len(self.rows) + self.neural_candidates_rejected_preexecution
        ):
            raise ValueError("WorldFlow candidate accounting does not close")


@dataclass(frozen=True)
class FixedSceneDomain:
    """The immutable scene denominator shared by every tested planner."""

    dataset_identity: str
    scene_ids: tuple[str, ...]
    logical_sha256: str

    @classmethod
    def from_dataset(cls, dataset: ValidationDatasetAdapter) -> FixedSceneDomain:
        scene_ids = tuple(str(value) for value in dataset.scene_ids())
        if not scene_ids or len(set(scene_ids)) != len(scene_ids):
            raise ValueError("dataset must expose unique non-empty scene ids")
        dataset_identity = str(dataset.identity)
        if not dataset_identity:
            raise ValueError("dataset identity must be non-empty")
        digest = canonical_sha256(
            {
                "dataset_identity": dataset_identity,
                "scene_ids_in_fixed_order": list(scene_ids),
            }
        )
        return cls(dataset_identity, scene_ids, digest)


@dataclass(frozen=True)
class PlannerTestReport:
    """One planner's result over the complete fixed scene denominator."""

    scene_domain: FixedSceneDomain
    test_config: PlannerTestConfig
    evaluation: PlannerValidationReport
    nominal_probe_scene_ids: tuple[str, ...]
    nominal_status_by_scene: Mapping[str, tuple[str, ...]]
    attack_capable_scene_ids: tuple[str, ...]
    attacked_scene_ids: tuple[str, ...]
    unavailable_scenes: tuple[UnavailableScene, ...]
    scene_selection_performed: bool = False
    all_scenes_retained_in_denominator: bool = True
    model_predictions_may_rank_attack_candidates: bool = True
    planner_specific_attack_generation: bool = True
    world_model_parameters_updated: bool = False

    def __post_init__(self) -> None:
        domain = set(self.scene_domain.scene_ids)
        nominal = set(self.nominal_probe_scene_ids)
        capable = set(self.attack_capable_scene_ids)
        attacked = set(self.attacked_scene_ids)
        nominal_unavailable = {
            row.scene_id
            for row in self.unavailable_scenes
            if row.stage == "nominal_probe"
        }
        generation_unavailable = {
            row.scene_id
            for row in self.unavailable_scenes
            if row.stage in {"candidate_generation", "matched_control"}
        }
        if self.scene_selection_performed:
            raise ValueError("planner-centric testing forbids scene selection")
        if not self.all_scenes_retained_in_denominator:
            raise ValueError("the complete scene domain must remain in the denominator")
        if not nominal.issubset(domain) or not capable.issubset(nominal):
            raise ValueError("nominal/capable scenes must belong to the fixed domain")
        if not attacked.issubset(capable):
            raise ValueError("attacked scenes must have an executable candidate")
        if nominal & nominal_unavailable:
            raise ValueError("a scene cannot be both probed and unavailable")
        if nominal | nominal_unavailable != domain:
            raise ValueError("every fixed-domain scene must be accounted for")
        if set(self.nominal_status_by_scene) != nominal:
            raise ValueError("nominal status must account for every successful probe")
        if any(not labels for labels in self.nominal_status_by_scene.values()):
            raise ValueError("nominal status labels must be non-empty")
        if capable != nominal - generation_unavailable:
            raise ValueError("candidate-generation coverage accounting differs")
        if self.evaluation.dataset_identity != self.scene_domain.dataset_identity:
            raise ValueError("evaluation dataset differs from the fixed scene domain")
        if self.evaluation.selection_method != self.test_config.selection_method:
            raise ValueError("evaluation selection method differs from the test config")
        if self.evaluation.budget["total"] != self.test_config.attack_rollout_budget:
            raise ValueError("evaluation attack budget differs from the test config")
        if self.evaluation.attack_rollouts > self.evaluation.budget["total"]:
            raise ValueError("attack execution exceeded the frozen attack budget")
        stop_target = self.test_config.stop_after_distinct_collision_modes
        if (
            stop_target is not None
            and len(self.evaluation.distinct_collision_modes) >= stop_target
        ):
            curve = self.evaluation.discovery_curve
            if not curve or curve[-1]["distinct_collision_modes"] < stop_target:
                raise ValueError("mode-target stop is inconsistent with the final batch")
            if any(
                row["distinct_collision_modes"] >= stop_target for row in curve[:-1]
            ):
                raise ValueError("attack execution continued after reaching its mode target")
            if (
                self.evaluation.parallel_rounds != curve[-1]["parallel_round"]
                or self.evaluation.attack_rollouts != curve[-1]["attack_rollouts"]
            ):
                raise ValueError("mode-target stop does not end at a real batch boundary")

    @property
    def planner_identity(self) -> str:
        return self.evaluation.planner_identity

    def to_mapping(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": "worldflowtest.planner_centric_test_report_v1",
            "planner_identity": self.planner_identity,
            "scene_domain": asdict(self.scene_domain),
            "test_config": asdict(self.test_config),
            "coverage": {
                "scene_count": len(self.scene_domain.scene_ids),
                "nominal_probe_scene_count": len(self.nominal_probe_scene_ids),
                "attack_capable_scene_count": len(self.attack_capable_scene_ids),
                "attacked_scene_count": len(self.attacked_scene_ids),
                "unavailable_scene_count": len(self.unavailable_scenes),
                "nominal_probe_scene_ids": list(self.nominal_probe_scene_ids),
                "nominal_status_by_scene": {
                    scene_id: list(labels)
                    for scene_id, labels in self.nominal_status_by_scene.items()
                },
                "attack_capable_scene_ids": list(self.attack_capable_scene_ids),
                "attacked_scene_ids": list(self.attacked_scene_ids),
                "unavailable_scenes": [asdict(row) for row in self.unavailable_scenes],
                "scene_selection_performed": self.scene_selection_performed,
                "all_scenes_retained_in_denominator": (
                    self.all_scenes_retained_in_denominator
                ),
            },
            "method_contract": {
                "test_subject": "planner",
                "dataset_role": "fixed_world_source_and_optional_adapter",
                "model_predictions_may_rank_attack_candidates": (
                    self.model_predictions_may_rank_attack_candidates
                ),
                "model_predictions_may_filter_scenes": False,
                "planner_specific_attack_generation": (
                    self.planner_specific_attack_generation
                ),
                "world_model_parameters_updated": self.world_model_parameters_updated,
                "native_simulator_outcomes_are_authoritative": True,
            },
            "evaluation": self.evaluation.to_mapping(),
            "scientific_acceleration_claim_available": False,
            "claim_boundary": (
                "one method/planner report cannot establish acceleration; compare "
                "rounds_to_mode_count and rollouts_to_mode_count against an "
                "independent baseline on this exact scene-domain digest"
            ),
        }
        payload["logical_sha256"] = canonical_sha256(payload)
        return payload

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> PlannerTestReport:
        """Rebuild and semantically validate a persisted report."""

        payload = dict(value)
        unsigned = dict(payload)
        declared = unsigned.pop("logical_sha256", None)
        if (
            payload.get("schema") != "worldflowtest.planner_centric_test_report_v1"
            or not isinstance(declared, str)
            or canonical_sha256(unsigned) != declared
        ):
            raise ValueError("planner-test report logical identity differs")
        domain_raw = payload.get("scene_domain")
        config_raw = payload.get("test_config")
        coverage = payload.get("coverage")
        evaluation_raw = payload.get("evaluation")
        if not all(
            isinstance(item, Mapping)
            for item in (domain_raw, config_raw, coverage, evaluation_raw)
        ):
            raise TypeError("planner-test report contains a malformed mapping")
        assert isinstance(domain_raw, Mapping)
        assert isinstance(config_raw, Mapping)
        assert isinstance(coverage, Mapping)
        assert isinstance(evaluation_raw, Mapping)
        domain = FixedSceneDomain(
            dataset_identity=str(domain_raw["dataset_identity"]),
            scene_ids=tuple(map(str, domain_raw["scene_ids"])),
            logical_sha256=str(domain_raw["logical_sha256"]),
        )
        expected_domain = canonical_sha256(
            {
                "dataset_identity": domain.dataset_identity,
                "scene_ids_in_fixed_order": list(domain.scene_ids),
            }
        )
        if domain.logical_sha256 != expected_domain:
            raise ValueError("persisted fixed scene-domain identity differs")
        config = PlannerTestConfig(**dict(config_raw))
        verified_raw = evaluation_raw.get("verified_results")
        if not isinstance(verified_raw, list):
            raise TypeError("evaluation verified_results must be a list")
        verified = tuple(
            VerifiedAttackResult(
                candidate_id=str(row["candidate_id"]),
                scene_id=str(row["scene_id"]),
                collision=bool(row["collision"]),
                semantic_mode=(
                    None
                    if row.get("semantic_mode") is None
                    else int(row["semantic_mode"])
                ),
                invalid_attack=bool(row["invalid_attack"]),
                offroad=bool(row["offroad"]),
                simulator_steps=int(row["simulator_steps"]),
                metadata=dict(row.get("metadata", {})),
            )
            for row in verified_raw
            if isinstance(row, Mapping)
        )
        if len(verified) != len(verified_raw):
            raise TypeError("verified result rows must be mappings")

        def integer_mapping(name: str) -> dict[int, int]:
            raw = evaluation_raw.get(name)
            if not isinstance(raw, Mapping):
                raise TypeError(f"evaluation {name} must be a mapping")
            return {int(key): int(item) for key, item in raw.items()}

        curve_raw = evaluation_raw.get("discovery_curve")
        if not isinstance(curve_raw, list) or not all(
            isinstance(row, Mapping) for row in curve_raw
        ):
            raise TypeError("evaluation discovery_curve must be a list of mappings")
        evaluation = PlannerValidationReport(
            planner_identity=str(evaluation_raw["planner_identity"]),
            dataset_identity=str(evaluation_raw["dataset_identity"]),
            model_version=str(evaluation_raw["model_version"]),
            selection_method=str(evaluation_raw["selection_method"]),
            budget=dict(evaluation_raw["budget"]),
            nominal_probe_rollouts=int(evaluation_raw["nominal_probe_rollouts"]),
            attack_rollouts=int(evaluation_raw["attack_rollouts"]),
            parallel_rounds=int(evaluation_raw["parallel_rounds"]),
            neural_candidates_screened=int(
                evaluation_raw["neural_candidates_screened"]
            ),
            neural_candidates_executable=int(
                evaluation_raw["neural_candidates_executable"]
            ),
            neural_candidates_rejected_preexecution=int(
                evaluation_raw["neural_candidates_rejected_preexecution"]
            ),
            candidate_universe_sha256=str(
                evaluation_raw["candidate_universe_sha256"]
            ),
            distinct_collision_modes=tuple(
                map(int, evaluation_raw["distinct_collision_modes"])
            ),
            collision_mode_counts=integer_mapping("collision_mode_counts"),
            discovery_curve=tuple(dict(row) for row in curve_raw),
            rounds_to_mode_count=integer_mapping("rounds_to_mode_count"),
            rollouts_to_mode_count=integer_mapping("rollouts_to_mode_count"),
            verified_results=verified,
            speedup_claim_available=bool(
                evaluation_raw.get("speedup_claim_available", False)
            ),
            claim_boundary=str(evaluation_raw["claim_boundary"]),
        )
        unavailable_raw = coverage.get("unavailable_scenes")
        if not isinstance(unavailable_raw, list) or not all(
            isinstance(row, Mapping) for row in unavailable_raw
        ):
            raise TypeError("coverage unavailable_scenes must be a list of mappings")
        report = cls(
            scene_domain=domain,
            test_config=config,
            evaluation=evaluation,
            nominal_probe_scene_ids=tuple(
                map(str, coverage["nominal_probe_scene_ids"])
            ),
            nominal_status_by_scene={
                str(scene_id): tuple(map(str, labels))
                for scene_id, labels in coverage["nominal_status_by_scene"].items()
            },
            attack_capable_scene_ids=tuple(
                map(str, coverage["attack_capable_scene_ids"])
            ),
            attacked_scene_ids=tuple(map(str, coverage["attacked_scene_ids"])),
            unavailable_scenes=tuple(
                UnavailableScene(
                    scene_id=str(row["scene_id"]),
                    stage=str(row["stage"]),
                    error_type=str(row["error_type"]),
                    message=str(row["message"]),
                    domain_included=bool(row["domain_included"]),
                )
                for row in unavailable_raw
            ),
            scene_selection_performed=bool(
                coverage["scene_selection_performed"]
            ),
            all_scenes_retained_in_denominator=bool(
                coverage["all_scenes_retained_in_denominator"]
            ),
            planner_specific_attack_generation=bool(
                payload["method_contract"]["planner_specific_attack_generation"]
            ),
            model_predictions_may_rank_attack_candidates=bool(
                payload["method_contract"][
                    "model_predictions_may_rank_attack_candidates"
                ]
            ),
            world_model_parameters_updated=bool(
                payload["method_contract"]["world_model_parameters_updated"]
            ),
        )
        if canonical_sha256(report.to_mapping()) != canonical_sha256(payload):
            raise ValueError("planner-test report contains unreplayed fields")
        return report


@dataclass(frozen=True)
class PlannerPortfolioTestReport:
    """Results for multiple planners under one identical scene contract."""

    scene_domain: FixedSceneDomain
    planner_reports: Mapping[str, PlannerTestReport]

    def __post_init__(self) -> None:
        if not self.planner_reports:
            raise ValueError("at least one planner result is required")
        identities: set[str] = set()
        expected_config: dict[str, Any] | None = None
        for key, report in self.planner_reports.items():
            if not key:
                raise ValueError("planner keys must be non-empty")
            if report.scene_domain.logical_sha256 != self.scene_domain.logical_sha256:
                raise ValueError("all planners must use the same fixed scene domain")
            if report.planner_identity in identities:
                raise ValueError("planner identities must be unique")
            identities.add(report.planner_identity)
            config = asdict(report.test_config)
            if expected_config is None:
                expected_config = config
            elif config != expected_config:
                raise ValueError("all planners must use the same testing config")

    def to_mapping(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": "worldflowtest.planner_centric_portfolio_report_v1",
            "test_axis": "planner",
            "scene_axis": "fixed_control_variable",
            "scene_domain": asdict(self.scene_domain),
            "planner_reports": {
                key: report.to_mapping()
                for key, report in self.planner_reports.items()
            },
            "scene_selection_performed": False,
            "world_model_retrained_between_planners": False,
        }
        payload["logical_sha256"] = canonical_sha256(payload)
        return payload


class PlannerTestEngine:
    """Test caller-supplied planners with one frozen WorldFlow model."""

    def __init__(
        self,
        model: PlannerConditionedFlowWorldModelV33,
        simulator: ValidationSimulatorAdapter,
        waymo_dataset: ValidationDatasetAdapter,
        *,
        config: PlannerTestConfig | None = None,
        device: torch.device | str | None = None,
        projected_attack_transform: ProjectedAttackBatchTransform | None = None,
        candidate_mode_calibrator: CandidateModeCalibrator | None = None,
    ) -> None:
        if not isinstance(model, PlannerConditionedFlowWorldModelV33):
            raise TypeError("model must be PlannerConditionedFlowWorldModelV33")
        self.model = model
        self.simulator = simulator
        self.waymo_dataset = waymo_dataset
        self.config = config or PlannerTestConfig()
        self.projected_attack_transform = projected_attack_transform
        self.candidate_mode_calibrator = candidate_mode_calibrator
        if self.config.selection_method not in {
            "worldflow_mode_coverage",
            "collision_probability",
            "random",
        }:
            raise ValueError("PlannerTestEngine requires a WorldFlow selector")
        if (
            candidate_mode_calibrator is not None
            and not math.isclose(
                self.config.joint_outcome_temperature,
                candidate_mode_calibrator.prior_temperature,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
        ):
            raise ValueError(
                "candidate calibrator and joint-outcome temperature differ"
            )
        self.device = (
            next(model.parameters()).device if device is None else torch.device(device)
        )
        self.model.to(self.device)

    @property
    def candidate_generation_identity(self) -> str:
        """Bind prepared pools to the exact post-projection model component."""

        if self.projected_attack_transform is None:
            return "worldflowtest.v33_projection_identity_v1"
        return self.projected_attack_transform.identity

    def _prepared_config_identity(self) -> str:
        return canonical_sha256(
            {
                "planner_test_config": asdict(self.config),
                "candidate_generation_identity": self.candidate_generation_identity,
                "candidate_mode_calibrator_identity": (
                    None
                    if self.candidate_mode_calibrator is None
                    else self.candidate_mode_calibrator.identity
                ),
            }
        )

    def _calibrate_candidate_pool(
        self,
        rows: list[Any],
        probes: Sequence[NominalProbeResult],
    ) -> list[Any]:
        if self.candidate_mode_calibrator is None or not rows:
            return rows
        requests = tuple(row.request for row in rows)
        nominal = {
            probe.scene_id: np.asarray(probe.states, dtype=np.float64)
            for probe in probes
        }
        mode_mass = np.stack(
            [np.asarray(row.mode_mass, dtype=np.float64) for row in rows]
        )
        attacked_response_calibrator = getattr(
            self.candidate_mode_calibrator,
            "calibrate_mode_mass_with_attacked_response",
            None,
        )
        if callable(attacked_response_calibrator):
            predicted_attacked: dict[str, NDArray[np.float64]] = {}
            for row in rows:
                response = row.predicted_planner_response
                if response is None:
                    raise ValueError(
                        "attacked-response calibrator lacks a world-model forecast"
                    )
                predicted_attacked[row.request.candidate_id] = np.asarray(
                    response, dtype=np.float64
                )
            if len(predicted_attacked) != len(rows):
                raise ValueError("candidate ids are not unique in the prepared pool")
            calibrated = attacked_response_calibrator(
                requests,
                nominal,
                predicted_attacked,
                mode_mass,
            )
        else:
            calibrated = self.candidate_mode_calibrator.calibrate_mode_mass(
                requests, nominal, mode_mass
            )
        if (
            calibrated.shape != mode_mass.shape
            or not np.isfinite(calibrated).all()
            or np.any(calibrated < 0.0)
            or np.any(calibrated.sum(axis=1) > 1.0 + 1.0e-6)
        ):
            raise ValueError("candidate calibrator returned invalid mode mass")
        return [
            replace(row, mode_mass=calibrated[index].copy())
            for index, row in enumerate(rows)
        ]

    def _collect_all_nominal_probes(
        self,
        planner: Any,
        domain: FixedSceneDomain,
    ) -> tuple[tuple[NominalProbeResult, ...], tuple[UnavailableScene, ...]]:
        coverage_method = getattr(
            self.simulator, "collect_nominal_probes_with_coverage", None
        )
        if callable(coverage_method):
            result = coverage_method(planner, domain.scene_ids)
            if not isinstance(result, NominalProbeCoverageResult):
                raise TypeError("coverage-aware simulator returned the wrong type")
            probes = result.probes
            unavailable = result.unavailable_scenes
        else:
            # One batch is required for adapters such as MetaDrive whose
            # nominal call constructs and owns a complete anchor dictionary.
            # Calling them scene-by-scene would silently erase old anchors.
            probes = tuple(
                self.simulator.collect_nominal_probes(planner, domain.scene_ids)
            )
            unavailable = ()
        probe_ids = tuple(row.scene_id for row in probes)
        unavailable_ids = tuple(row.scene_id for row in unavailable)
        if (
            len(set(probe_ids)) != len(probe_ids)
            or len(set(unavailable_ids)) != len(unavailable_ids)
            or set(probe_ids) & set(unavailable_ids)
            or set(probe_ids) | set(unavailable_ids) != set(domain.scene_ids)
        ):
            raise ValueError("nominal coverage does not account for the fixed domain")
        expected_probe_order = tuple(
            scene_id for scene_id in domain.scene_ids if scene_id in set(probe_ids)
        )
        if probe_ids != expected_probe_order:
            raise ValueError("nominal probes changed fixed-domain order")
        if any(
            row.stage != "nominal_probe" or not row.domain_included
            for row in unavailable
        ):
            raise ValueError("nominal unavailable rows have the wrong semantics")
        return probes, unavailable

    def _generate_pool(
        self,
        planner: Any,
        dataset: ValidationDatasetAdapter,
        probes: Sequence[NominalProbeResult],
    ) -> tuple[list[Any], int, int, str, tuple[UnavailableScene, ...]]:
        del planner
        pool: list[Any] = []
        screened = 0
        rejected = 0
        chunks: list[dict[str, Any]] = []
        unavailable: list[UnavailableScene] = []
        size = self.config.scene_generation_batch_size

        def generate_chunk(rows: tuple[NominalProbeResult, ...]) -> None:
            nonlocal screened, rejected
            if not rows:
                return
            scene_ids = tuple(row.scene_id for row in rows)
            seed_payload = {
                "root_seed": self.config.seed,
                "scene_ids": list(scene_ids),
            }
            chunk_seed = int(canonical_sha256(seed_payload)[:15], 16)
            validator = WorldFlowValidator(
                self.model,
                self.simulator,
                config=self.config.validation_config(
                    scene_count=len(scene_ids), chunk_seed=chunk_seed
                ),
                device=self.device,
                projected_attack_transform=self.projected_attack_transform,
            )
            try:
                generated, chunk_screened, chunk_rejected, digest = (
                    validator._candidate_pool(dataset, scene_ids, rows)
                )
            except (KeyError, RuntimeError, TypeError, ValueError) as error:
                if len(rows) > 1:
                    midpoint = len(rows) // 2
                    generate_chunk(rows[:midpoint])
                    generate_chunk(rows[midpoint:])
                    return
                unavailable.append(
                    UnavailableScene(
                        scene_id=scene_ids[0],
                        stage="candidate_generation",
                        error_type=type(error).__name__,
                        message=str(error),
                    )
                )
                return
            pool.extend(generated)
            screened += chunk_screened
            rejected += chunk_rejected
            chunks.append(
                {
                    "scene_ids": list(scene_ids),
                    "chunk_seed": chunk_seed,
                    "candidate_universe_sha256": digest,
                }
            )

        for offset in range(0, len(probes), size):
            generate_chunk(tuple(probes[offset : offset + size]))
        candidate_scene_ids = {row.request.scene_id for row in pool}
        already_unavailable = {row.scene_id for row in unavailable}
        for probe in probes:
            if (
                probe.scene_id not in candidate_scene_ids
                and probe.scene_id not in already_unavailable
            ):
                unavailable.append(
                    UnavailableScene(
                        scene_id=probe.scene_id,
                        stage="candidate_generation",
                        error_type="NoExecutableCandidate",
                        message=(
                            "WorldFlow generated no executable candidate for this "
                            "fixed-domain scene"
                        ),
                    )
                )
        universe = canonical_sha256(
            {
                "schema": "worldflowtest.planner_candidate_universe_v1",
                "chunks_in_generation_order": chunks,
                "candidate_ids_in_order": [row.request.candidate_id for row in pool],
            }
        )
        return pool, screened, rejected, universe, tuple(unavailable)

    def prepare(
        self,
        planner: Any,
        *,
        dataset: ValidationDatasetAdapter | None = None,
    ) -> PlannerTestSession:
        """Collect the fixed-domain probes once for all compared methods."""

        active_dataset = self.waymo_dataset if dataset is None else dataset
        domain = FixedSceneDomain.from_dataset(active_dataset)
        probes, unavailable = self._collect_all_nominal_probes(planner, domain)
        return PlannerTestSession(
            planner_identity=self.simulator.planner_identity(planner),
            scene_domain=domain,
            probes=probes,
            unavailable_scenes=unavailable,
        )

    def preflight(
        self,
        planner: Any,
        *,
        dataset: ValidationDatasetAdapter | None = None,
        session: PlannerTestSession | None = None,
    ) -> WorldFlowCandidatePreflight:
        """Generate and count WorldFlow candidates while executing zero attacks."""

        active_dataset = self.waymo_dataset if dataset is None else dataset
        active_session = (
            self.prepare(planner, dataset=active_dataset)
            if session is None
            else session
        )
        domain = FixedSceneDomain.from_dataset(active_dataset)
        if (
            active_session.planner_identity != self.simulator.planner_identity(planner)
            or active_session.scene_domain.logical_sha256 != domain.logical_sha256
        ):
            raise ValueError("candidate preflight session differs")
        prepared = self.prepare_candidates(
            planner,
            dataset=active_dataset,
            session=active_session,
        )
        candidate_counts = Counter(row.request.scene_id for row in prepared.rows)
        candidate_scene_ids = set(candidate_counts)
        capacity = sum(
            min(self.config.per_scene_attack_cap, count)
            for count in candidate_counts.values()
        )
        return WorldFlowCandidatePreflight(
            planner_identity=active_session.planner_identity,
            scene_domain_logical_sha256=domain.logical_sha256,
            scene_domain_count=len(domain.scene_ids),
            nominal_probe_scene_count=len(active_session.probes),
            candidate_scene_count=len(candidate_scene_ids),
            neural_candidates_screened=prepared.neural_candidates_screened,
            neural_candidates_executable=len(prepared.rows),
            neural_candidates_rejected_preexecution=(
                prepared.neural_candidates_rejected_preexecution
            ),
            per_scene_capped_capacity=capacity,
            attack_rollout_budget=self.config.attack_rollout_budget,
            candidate_universe_sha256=prepared.candidate_universe_sha256,
            unavailable_scenes=prepared.unavailable_scenes,
            can_fill_attack_budget=capacity >= self.config.attack_rollout_budget,
        )

    def prepare_candidates(
        self,
        planner: Any,
        *,
        dataset: ValidationDatasetAdapter | None = None,
        session: PlannerTestSession | None = None,
    ) -> PreparedWorldFlowPool:
        """Generate one frozen in-memory universe without native attacks."""

        active_dataset = self.waymo_dataset if dataset is None else dataset
        domain = FixedSceneDomain.from_dataset(active_dataset)
        active_session = (
            self.prepare(planner, dataset=active_dataset)
            if session is None
            else session
        )
        identity = self.simulator.planner_identity(planner)
        if (
            active_session.planner_identity != identity
            or active_session.scene_domain.logical_sha256 != domain.logical_sha256
        ):
            raise ValueError("candidate preparation session differs")
        rows, screened, rejected, universe, unavailable = self._generate_pool(
            planner, active_dataset, active_session.probes
        )
        rows = self._calibrate_candidate_pool(rows, active_session.probes)
        return PreparedWorldFlowPool(
            planner_identity=identity,
            scene_domain_logical_sha256=domain.logical_sha256,
            config_logical_sha256=self._prepared_config_identity(),
            candidate_generation_identity=self.candidate_generation_identity,
            rows=tuple(rows),
            neural_candidates_screened=screened,
            neural_candidates_rejected_preexecution=rejected,
            candidate_universe_sha256=universe,
            unavailable_scenes=unavailable,
        )

    def test(
        self,
        planner: Any,
        *,
        dataset: ValidationDatasetAdapter | None = None,
        session: PlannerTestSession | None = None,
        prepared_pool: PreparedWorldFlowPool | None = None,
    ) -> PlannerTestReport:
        """Test one planner; the configured Waymo adapter is the default dataset."""

        active_dataset = self.waymo_dataset if dataset is None else dataset
        domain = FixedSceneDomain.from_dataset(active_dataset)
        active_session = self.prepare(planner, dataset=active_dataset) if session is None else session
        if (
            active_session.planner_identity != self.simulator.planner_identity(planner)
            or active_session.scene_domain.logical_sha256 != domain.logical_sha256
        ):
            raise ValueError("planner-test session differs from planner or scene domain")
        probes = active_session.probes
        nominal_unavailable = active_session.unavailable_scenes
        prepared = (
            self.prepare_candidates(
                planner,
                dataset=active_dataset,
                session=active_session,
            )
            if prepared_pool is None
            else prepared_pool
        )
        if (
            prepared.planner_identity != active_session.planner_identity
            or prepared.scene_domain_logical_sha256 != domain.logical_sha256
            or prepared.config_logical_sha256
            != self._prepared_config_identity()
            or prepared.candidate_generation_identity
            != self.candidate_generation_identity
        ):
            raise ValueError("prepared WorldFlow pool differs from this test")
        pool = prepared.rows
        screened = prepared.neural_candidates_screened
        rejected = prepared.neural_candidates_rejected_preexecution
        universe_sha256 = prepared.candidate_universe_sha256
        generation_unavailable = list(prepared.unavailable_scenes)
        generation_unavailable_ids = {row.scene_id for row in generation_unavailable}

        ledger = BudgetLedger(total=self.config.attack_rollout_budget)
        selected: set[str] = set()
        per_scene: Counter[str] = Counter()
        mode_counts: Counter[int] = Counter()
        verified: list[VerifiedAttackResult] = []
        curve: list[dict[str, int]] = []
        rounds_to: dict[int, int] = {}
        rollouts_to: dict[int, int] = {}
        target_confusion = np.zeros(
            (
                self.model.config.collision_mode_count,
                self.model.config.collision_mode_count,
            ),
            dtype=np.float64,
        )
        parallel_round = 0
        selector_switch_active = False
        first_batch_new_distinct_modes: int | None = None
        while ledger.remaining > 0:
            batch: list[Any] = []
            observed_distinct_modes = len(mode_counts)
            active_scene_cap = _selector_scene_attack_cap(
                self.projected_attack_transform,
                self.config.per_scene_attack_cap,
                selector_switch_active,
                parallel_round,
                first_batch_new_distinct_modes,
            )
            expected_covered = np.asarray(
                [
                    1.0 if mode_counts[index] else 0.0
                    for index in range(self.model.config.collision_mode_count)
                ],
                dtype=np.float64,
            )
            round_width = min(self.config.parallel_slots, ledger.remaining)
            for slot in range(round_width):
                eligible = [
                    row
                    for row in pool
                    if row.request.candidate_id not in selected
                    and row.request.scene_id not in generation_unavailable_ids
                    and per_scene[row.request.scene_id] < active_scene_cap
                    and _selector_allows_candidate_branch(
                        row,
                        self.projected_attack_transform,
                        selector_switch_active,
                    )
                ]
                if not eligible:
                    break
                required_source = _selector_required_source_branch(
                    self.projected_attack_transform,
                    slot=slot,
                    width=round_width,
                    selector_switch_active=selector_switch_active,
                )
                if required_source is not None:
                    branch_eligible = [
                        row
                        for row in eligible
                        if bool(row.source_branch) is required_source
                    ]
                    if branch_eligible:
                        eligible = branch_eligible
                if self.config.retained_source_fraction > 0.0:
                    want_source = _source_branch_slot(
                        slot,
                        round_width,
                        self.config.retained_source_fraction,
                    )
                    branch_eligible = [
                        row
                        for row in eligible
                        if bool(row.source_branch) is want_source
                    ]
                    if branch_eligible:
                        eligible = branch_eligible

                def priority(
                    row: Any,
                    covered: NDArray[np.float64] = expected_covered,
                    observed: int = observed_distinct_modes,
                    switch_active: bool = selector_switch_active,
                ) -> tuple[float, str]:
                    round_mass = _round_aware_selector_mode_mass(
                        row,
                        self.projected_attack_transform,
                        observed,
                        switch_active,
                    )
                    calibrated_mass = _online_target_mode_mass(
                        row,
                        target_confusion,
                        self.config,
                        expected_covered=covered,
                        base_mode_mass=round_mass,
                    )
                    return candidate_priority(
                        selection_method=self.config.selection_method,
                        seed=self.config.seed,
                        uncertainty_weight=self.config.uncertainty_weight,
                        candidate_id=row.request.candidate_id,
                        mode_mass=calibrated_mass,
                        predicted_uncertainty=row.request.predicted_uncertainty,
                        expected_covered=covered,
                    )

                chosen = max(eligible, key=priority)
                batch.append(chosen)
                selected.add(chosen.request.candidate_id)
                per_scene[chosen.request.scene_id] += 1
                round_mass = _round_aware_selector_mode_mass(
                    chosen,
                    self.projected_attack_transform,
                    observed_distinct_modes,
                    selector_switch_active,
                )
                chosen_mass = _online_target_mode_mass(
                    chosen,
                    target_confusion,
                    self.config,
                    expected_covered=expected_covered,
                    base_mode_mass=round_mass,
                )
                expected_covered = 1.0 - (1.0 - expected_covered) * (
                    1.0 - chosen_mass
                )
            if not batch:
                break
            try:
                outcomes = tuple(
                    self.simulator.execute_attacks(
                        planner, tuple(row.request for row in batch)
                    )
                )
            except AttackPreexecutionUnavailable as error:
                # The adapter guarantees no attack in this batch was run.
                # Roll back reservations, retain any controls materialized for
                # other rows, and remove only the unreplayable scene.
                for row in batch:
                    selected.discard(row.request.candidate_id)
                    per_scene[row.request.scene_id] -= 1
                if error.scene_id in generation_unavailable_ids:
                    raise RuntimeError(
                        "preexecution-unavailable scene was selected twice"
                    ) from error
                generation_unavailable_ids.add(error.scene_id)
                generation_unavailable.append(
                    UnavailableScene(
                        scene_id=error.scene_id,
                        stage="matched_control",
                        error_type=type(error.__cause__).__name__,
                        message=str(error),
                    )
                )
                continue
            if len(outcomes) != len(batch):
                raise ValueError("simulator attack batch size changed")
            parallel_round += 1
            for candidate, outcome in zip(batch, outcomes):
                if (
                    outcome.candidate_id != candidate.request.candidate_id
                    or outcome.scene_id != candidate.request.scene_id
                ):
                    raise ValueError("simulator result identity differs from request")
                outcome = _with_v25_selection_evidence(
                    outcome,
                    candidate,
                    self.projected_attack_transform,
                    parallel_round=parallel_round,
                    selector_switch_active=selector_switch_active,
                )
                ledger.consume(
                    "planner_validation",
                    interaction_id=f"attack:{outcome.candidate_id}",
                    metadata={
                        "scene_id": outcome.scene_id,
                        "parallel_round": parallel_round,
                    },
                )
                verified.append(outcome)
                if (
                    outcome.collision
                    and not outcome.invalid_attack
                    and outcome.semantic_mode is not None
                ):
                    mode = int(outcome.semantic_mode)
                    if not 0 <= mode < self.model.config.collision_mode_count:
                        raise ValueError("semantic mode lies outside the model taxonomy")
                    if candidate.target_mode is not None:
                        target_confusion[candidate.target_mode, mode] += 1.0
                    before = len(mode_counts)
                    mode_counts[mode] += 1
                    after = len(mode_counts)
                    if after > before:
                        rounds_to[after] = parallel_round
                        rollouts_to[after] = len(verified)
            new_distinct_modes = len(mode_counts) - observed_distinct_modes
            if parallel_round == 1:
                first_batch_new_distinct_modes = new_distinct_modes
            selector_switch_active = _next_round_selector_switch_active(
                self.projected_attack_transform,
                current=selector_switch_active,
                new_distinct_modes=new_distinct_modes,
                observed_distinct_modes=len(mode_counts),
            )
            curve.append(
                {
                    "parallel_round": parallel_round,
                    "attack_rollouts": len(verified),
                    "distinct_collision_modes": len(mode_counts),
                    "valid_collisions": sum(mode_counts.values()),
                    "invalid_attacks": sum(row.invalid_attack for row in verified),
                }
            )
            if (
                self.config.stop_after_distinct_collision_modes is not None
                and len(mode_counts)
                >= self.config.stop_after_distinct_collision_modes
            ):
                break

        nominal_rollouts = sum(row.simulator_rollout_executed for row in probes)
        nominal_status: dict[str, tuple[str, ...]] = {}
        native_fields = {
            "collision": "native_control_collision",
            "offroad": "native_control_offroad",
            "stuck": "native_control_stuck",
            "invalid": "native_control_invalid",
        }
        for probe in probes:
            metadata = probe.metadata
            labels = tuple(
                label for label, field_name in native_fields.items() if metadata.get(field_name) is True
            )
            if labels:
                nominal_status[probe.scene_id] = labels
            elif metadata.get("native_event_evidence_complete") is True:
                nominal_status[probe.scene_id] = ("clean",)
            else:
                nominal_status[probe.scene_id] = ("metadata_unreported_or_incomplete",)
        evaluation = PlannerValidationReport(
            planner_identity=self.simulator.planner_identity(planner),
            dataset_identity=domain.dataset_identity,
            model_version=self.model.CHECKPOINT_MODEL_VERSION,
            selection_method=self.config.selection_method,
            budget=ledger.summary(),
            nominal_probe_rollouts=nominal_rollouts,
            attack_rollouts=len(verified),
            parallel_rounds=parallel_round,
            neural_candidates_screened=screened,
            neural_candidates_executable=len(pool),
            neural_candidates_rejected_preexecution=rejected,
            candidate_universe_sha256=universe_sha256,
            distinct_collision_modes=tuple(sorted(mode_counts)),
            collision_mode_counts=dict(sorted(mode_counts.items())),
            discovery_curve=tuple(curve),
            rounds_to_mode_count=dict(sorted(rounds_to.items())),
            rollouts_to_mode_count=dict(sorted(rollouts_to.items())),
            verified_results=tuple(verified),
        )
        attacked_scene_ids = tuple(
            scene_id for scene_id in domain.scene_ids if per_scene[scene_id] > 0
        )
        capable_scene_ids = tuple(
            row.scene_id
            for row in probes
            if row.scene_id not in generation_unavailable_ids
        )
        unavailable = nominal_unavailable + tuple(generation_unavailable)
        nominal_ids = tuple(row.scene_id for row in probes)
        return PlannerTestReport(
            scene_domain=domain,
            test_config=self.config,
            evaluation=evaluation,
            nominal_probe_scene_ids=nominal_ids,
            nominal_status_by_scene=nominal_status,
            attack_capable_scene_ids=capable_scene_ids,
            attacked_scene_ids=attacked_scene_ids,
            unavailable_scenes=unavailable,
        )

    def test_many(
        self,
        planners: Mapping[str, Any],
        *,
        dataset: ValidationDatasetAdapter | None = None,
    ) -> PlannerPortfolioTestReport:
        """Test several planners against the identical fixed scene domain."""

        active_dataset = self.waymo_dataset if dataset is None else dataset
        domain = FixedSceneDomain.from_dataset(active_dataset)
        reports = {
            key: self.test(planner, dataset=active_dataset)
            for key, planner in planners.items()
        }
        return PlannerPortfolioTestReport(domain, reports)


def test_planner(
    planner: Any,
    *,
    model: PlannerConditionedFlowWorldModelV33,
    simulator: ValidationSimulatorAdapter,
    waymo_dataset: ValidationDatasetAdapter,
    dataset: ValidationDatasetAdapter | None = None,
    config: PlannerTestConfig | None = None,
    device: torch.device | str | None = None,
) -> PlannerTestReport:
    """Functional entry point: the only required experiment input is a planner."""

    return PlannerTestEngine(
        model,
        simulator,
        waymo_dataset,
        config=config,
        device=device,
    ).test(planner, dataset=dataset)


def load_planner_test_report(path: str | Path) -> PlannerTestReport:
    """Load one strict, provenance-bound planner-test JSON artifact."""

    resolved = Path(path).expanduser().resolve(strict=True)
    value = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError("planner-test report must contain a JSON object")
    return PlannerTestReport.from_mapping(value)


__all__ = [
    "FixedSceneDomain",
    "NominalProbeCoverageResult",
    "PlannerPortfolioTestReport",
    "PlannerTestConfig",
    "PlannerTestEngine",
    "PlannerTestReport",
    "PlannerTestSession",
    "PreparedWorldFlowPool",
    "UnavailableScene",
    "WorldFlowCandidatePreflight",
    "load_planner_test_report",
    "test_planner",
]
