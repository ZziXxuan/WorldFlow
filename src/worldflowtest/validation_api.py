"""Public planner-validation API backed by the unified v33 network.

The public contract is intentionally planner- and dataset-oriented.  Dataset
and simulator adapters translate their native formats at the boundary; the
validator performs planner probing, batched neural candidate screening, and
budgeted simulator verification.  A network prediction can prioritize a test
but can never enter the verified collision-mode count directly.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .budget import BudgetLedger
from .models.planner_conditioned_flow_world_model import (
    PlannerConditionedFlowWorldModelV33,
)
from .selector_replay import candidate_priority


@dataclass(frozen=True)
class NominalProbeResult:
    """One attack-independent black-box planner response."""

    scene_id: str
    states: np.ndarray
    simulator_rollout_executed: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)


class AttackPreexecutionUnavailable(RuntimeError):
    """One scene cannot establish prerequisites before any batch attack ran."""

    def __init__(self, scene_id: str, message: str) -> None:
        if not scene_id or not message:
            raise ValueError("preexecution-unavailable evidence must be non-empty")
        super().__init__(message)
        self.scene_id = scene_id


@dataclass(frozen=True)
class AttackExecutionRequest:
    """One network-prioritized test submitted to the simulator authority."""

    candidate_id: str
    scene_id: str
    risk_type: str
    states: np.ndarray
    predicted_collision_probability: float
    predicted_mode_probability: tuple[float, ...]
    predicted_execution_validity: float
    predicted_geometry_offroad_probability: float
    predicted_uncertainty: float


@dataclass(frozen=True)
class VerifiedAttackResult:
    """Simulator-only evidence for one executed candidate."""

    candidate_id: str
    scene_id: str
    collision: bool
    semantic_mode: int | None
    invalid_attack: bool
    offroad: bool
    simulator_steps: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.collision and not self.invalid_attack and self.semantic_mode is None:
            raise ValueError("valid collision requires a semantic mode")
        if (not self.collision or self.invalid_attack) and self.semantic_mode is not None:
            raise ValueError("only a valid collision may establish a semantic mode")
        if self.simulator_steps <= 0:
            raise ValueError("simulator_steps must be positive")


OFFROAD_NOT_A_DISCOVERY_REASON = "native_offroad_not_a_discovery"


def apply_offroad_discovery_rule(
    *,
    invalid_attack: bool,
    semantic_mode: int | None,
    offroad: bool,
    reasons: Sequence[str],
) -> tuple[bool, int | None, list[str], int | None]:
    """Deny a discovery to an episode whose ego left the drivable area.

    The closed-loop path already applies this rule through its commanded
    guard, while the open-loop path recorded ``offroad`` as an observation
    only. The same physical event therefore counted for the open-loop planners
    and was rejected for the closed-loop ones. This makes the rule symmetric.

    Returns the adjusted validity, the semantic mode (cleared when the attack
    becomes invalid, because :class:`VerifiedAttackResult` forbids an invalid
    result from carrying one), the reason list, and the direction that was
    withdrawn so it survives as evidence.
    """

    adjusted = list(reasons)
    if not offroad:
        return bool(invalid_attack), semantic_mode, adjusted, None
    if OFFROAD_NOT_A_DISCOVERY_REASON not in adjusted:
        adjusted.append(OFFROAD_NOT_A_DISCOVERY_REASON)
    return True, None, adjusted, semantic_mode


class ValidationDatasetAdapter(Protocol):
    """Translate one dataset into the normalized v33 tensor contract."""

    @property
    def identity(self) -> str: ...

    @property
    def risk_type_names(self) -> tuple[str, ...]: ...

    def scene_ids(self) -> Sequence[str]: ...

    def load_model_scene(self, scene_id: str, device: torch.device) -> Mapping[str, Tensor]: ...

    def encode_planner_probe(
        self, scene_id: str, physical_states: np.ndarray, device: torch.device
    ) -> Tensor: ...

    def project_model_attacks(self, scene_id: str, model_states: Tensor) -> Tensor:
        """Project generated states to the exact executable model-space bank."""
        ...

    def executable_model_attack_mask(self, scene_id: str, model_states: Tensor) -> Tensor:
        """Return the outcome-blind hard execution mask for one projected bank."""
        ...

    def decode_attack(self, scene_id: str, model_states: Tensor) -> np.ndarray: ...


class ValidationSimulatorAdapter(Protocol):
    """Run the supplied black-box planner without exposing its internals."""

    def planner_identity(self, planner: Any) -> str: ...

    def collect_nominal_probes(
        self, planner: Any, scene_ids: Sequence[str]
    ) -> Sequence[NominalProbeResult]: ...

    def execute_attacks(
        self, planner: Any, requests: Sequence[AttackExecutionRequest]
    ) -> Sequence[VerifiedAttackResult]: ...


class ProjectedAttackBatchTransform(Protocol):
    """Outcome-blind model component applied after physical projection.

    The transform receives one normalized candidate bank plus the exact
    planner/map context that generated it.  It runs before the hard executable
    mask and before candidate prediction, so it cannot observe simulator
    outcomes or filter the fixed scene domain.  A transform may explicitly
    retain the projected source bank as a second, auditable generation branch;
    otherwise candidate shape is immutable.
    """

    @property
    def identity(self) -> str: ...

    @property
    def candidate_namespace(self) -> str: ...

    def transform(
        self,
        *,
        scene_inputs: Mapping[str, Tensor],
        planner_probe: Tensor,
        context_embedding: Tensor,
        risk_type_ids: Tensor,
        projected_candidates: Tensor,
        predicted_planner_response: Tensor | None = None,
    ) -> Tensor: ...


@dataclass(frozen=True)
class ValidationConfig:
    """Budget and batched-search settings for one planner validation."""

    candidates_per_risk: int = 64
    flow_integration_steps: int = 8
    flow_method: str = "heun"
    guidance_scale: float = 1.0
    parallel_slots: int = 8
    max_nominal_scenes: int = 8
    per_scene_attack_cap: int = 4
    uncertainty_weight: float = 0.02
    joint_outcome_temperature: float = 1.0
    selection_method: str = "worldflow_mode_coverage"
    stop_after_distinct_collision_modes: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        integers = (
            self.candidates_per_risk,
            self.flow_integration_steps,
            self.parallel_slots,
            self.max_nominal_scenes,
            self.per_scene_attack_cap,
        )
        if any(isinstance(value, bool) or value <= 0 for value in integers):
            raise ValueError("validation integer settings must be positive")
        if self.flow_method not in {"euler", "heun"}:
            raise ValueError("flow_method must be euler or heun")
        if not math.isfinite(self.guidance_scale) or self.guidance_scale < 0.0:
            raise ValueError("guidance_scale must be finite and non-negative")
        if not math.isfinite(self.uncertainty_weight) or self.uncertainty_weight < 0.0:
            raise ValueError("uncertainty_weight must be finite and non-negative")
        if (
            not math.isfinite(self.joint_outcome_temperature)
            or self.joint_outcome_temperature < 1.0
        ):
            raise ValueError("joint-outcome temperature must be finite and at least one")
        if self.selection_method not in {
            "worldflow_mode_coverage",
            "collision_probability",
            "random",
        }:
            raise ValueError("unknown validation selection_method")
        if self.stop_after_distinct_collision_modes is not None and (
            isinstance(self.stop_after_distinct_collision_modes, bool)
            or self.stop_after_distinct_collision_modes <= 0
        ):
            raise ValueError(
                "stop_after_distinct_collision_modes must be a positive integer or None"
            )
        if self.seed < 0:
            raise ValueError("seed must be non-negative")


def _entropy_tempered_selector_mode_mass(mode_mass: Tensor, temperature: float) -> Tensor:
    """Flatten a joint no-collision/mode prior without changing its argmax."""

    if not mode_mass.is_floating_point() or mode_mass.ndim < 1:
        raise TypeError("selector mode mass must be a floating tensor")
    if (
        not torch.isfinite(mode_mass).all()
        or torch.any(mode_mass < 0.0)
        or torch.any(mode_mass.sum(dim=-1) > 1.0 + 1.0e-5)
    ):
        raise ValueError("selector mode mass is not a sub-probability vector")
    if not math.isfinite(temperature) or temperature < 1.0:
        raise ValueError("joint-outcome temperature must be finite and at least one")
    if temperature == 1.0:
        return mode_mass
    no_valid_collision = (1.0 - mode_mass.sum(dim=-1, keepdim=True)).clamp_min(0.0)
    joint = torch.cat((no_valid_collision, mode_mass), dim=-1)
    calibrated = joint.clamp_min(1.0e-12).pow(1.0 / temperature)
    calibrated = calibrated / calibrated.sum(dim=-1, keepdim=True)
    return calibrated[..., 1:]


@dataclass(frozen=True)
class PlannerValidationReport:
    """Auditable output of ``validate(planner, dataset, budget)``."""

    planner_identity: str
    dataset_identity: str
    model_version: str
    selection_method: str
    budget: Mapping[str, object]
    nominal_probe_rollouts: int
    attack_rollouts: int
    parallel_rounds: int
    neural_candidates_screened: int
    neural_candidates_executable: int
    neural_candidates_rejected_preexecution: int
    candidate_universe_sha256: str
    distinct_collision_modes: tuple[int, ...]
    collision_mode_counts: Mapping[int, int]
    discovery_curve: tuple[Mapping[str, int], ...]
    rounds_to_mode_count: Mapping[int, int]
    rollouts_to_mode_count: Mapping[int, int]
    verified_results: tuple[VerifiedAttackResult, ...]
    speedup_claim_available: bool = False
    claim_boundary: str = (
        "network_predictions_prioritize_tests; only simulator results establish failures"
    )

    def to_mapping(self) -> dict[str, Any]:
        value = asdict(self)
        # JSON object keys are strings.  Convert them before provenance hashing
        # so the in-memory payload and its round-tripped JSON representation
        # have exactly the same logical identity.
        for mapping_field in (
            "collision_mode_counts",
            "rounds_to_mode_count",
            "rollouts_to_mode_count",
        ):
            value[mapping_field] = {str(key): item for key, item in value[mapping_field].items()}
        value["verified_results"] = [asdict(row) for row in self.verified_results]
        return value


@dataclass(frozen=True)
class _Candidate:
    request: AttackExecutionRequest
    mode_mass: np.ndarray
    target_mode: int | None = None
    source_branch: bool = False
    # Pre-execution world-model prediction of how the supplied planner will
    # respond to this particular attack.  This is deliberately kept out of
    # AttackExecutionRequest: the simulator authority needs only the attack,
    # whereas selector-side calibration may use this outcome-blind forecast.
    predicted_planner_response: NDArray[np.float64] | None = None


def _round_aware_selector_mode_mass(
    row: Any,
    transform: ProjectedAttackBatchTransform | None,
    observed_distinct_modes: int,
    selector_switch_active: bool = False,
) -> NDArray[np.float64]:
    """Apply an optional outcome-adaptive mass transform at round boundaries."""

    base = np.asarray(row.mode_mass, dtype=np.float64)
    provider = (
        None
        if transform is None
        else getattr(transform, "coverage_switched_selector_mode_mass", None)
    )
    mass = (
        base
        if not callable(provider)
        else np.asarray(
            provider(
                mode_mass=base,
                target_mode=row.target_mode,
                observed_distinct_modes=observed_distinct_modes,
                selector_switch_active=selector_switch_active,
            ),
            dtype=np.float64,
        )
    )
    if (
        mass.shape != base.shape
        or mass.ndim != 1
        or not np.isfinite(mass).all()
        or np.any(mass < 0.0)
        or float(mass.sum()) > 1.0 + 1.0e-5
    ):
        raise ValueError("round-aware selector returned invalid mode mass")
    return mass


def _next_round_selector_switch_active(
    transform: ProjectedAttackBatchTransform | None,
    *,
    current: bool,
    new_distinct_modes: int,
    observed_distinct_modes: int,
) -> bool:
    """Update an optional selector fallback once, then keep it active."""

    if current:
        return True
    provider = (
        None
        if transform is None
        else getattr(transform, "should_switch_to_full_mode_mass", None)
    )
    if not callable(provider):
        return False
    decision = provider(
        new_distinct_modes=new_distinct_modes,
        observed_distinct_modes=observed_distinct_modes,
    )
    if not isinstance(decision, bool):
        raise TypeError("selector switch decision must be boolean")
    return decision


def _selector_allows_candidate_branch(
    row: Any,
    transform: ProjectedAttackBatchTransform | None,
    selector_switch_active: bool,
) -> bool:
    """Apply an optional hard source/repair branch gate before ranking."""

    provider = (
        None
        if transform is None
        else getattr(transform, "selector_allows_source_branch", None)
    )
    if not callable(provider):
        return True
    decision = provider(
        source_branch=bool(row.source_branch),
        selector_switch_active=selector_switch_active,
    )
    if not isinstance(decision, bool):
        raise TypeError("selector branch decision must be boolean")
    return decision


def _selector_scene_attack_cap(
    transform: ProjectedAttackBatchTransform | None,
    configured_cap: int,
    selector_switch_active: bool,
    completed_parallel_rounds: int,
    first_batch_new_distinct_modes: int | None,
) -> int:
    """Resolve an optional selector-state-aware cap without exceeding the protocol cap."""

    if (
        isinstance(configured_cap, bool)
        or not isinstance(configured_cap, int)
        or configured_cap <= 0
        or not isinstance(selector_switch_active, bool)
        or isinstance(completed_parallel_rounds, bool)
        or not isinstance(completed_parallel_rounds, int)
        or completed_parallel_rounds < 0
        or (
            first_batch_new_distinct_modes is not None
            and (
                isinstance(first_batch_new_distinct_modes, bool)
                or not isinstance(first_batch_new_distinct_modes, int)
                or first_batch_new_distinct_modes < 0
            )
        )
    ):
        raise ValueError("selector scene cap inputs are invalid")
    provider = (
        None
        if transform is None
        else getattr(transform, "selector_scene_attack_cap", None)
    )
    if not callable(provider):
        return configured_cap
    value = provider(
        configured_cap=configured_cap,
        selector_switch_active=selector_switch_active,
        completed_parallel_rounds=completed_parallel_rounds,
        first_batch_new_distinct_modes=first_batch_new_distinct_modes,
    )
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value <= configured_cap
    ):
        raise ValueError("selector scene cap exceeds the configured protocol")
    return value


def _selector_required_source_branch(
    transform: ProjectedAttackBatchTransform | None,
    *,
    slot: int,
    width: int,
    selector_switch_active: bool,
) -> bool | None:
    """Resolve an optional deterministic source/repair slot after a stall."""

    provider = (
        None
        if transform is None
        else getattr(transform, "selector_required_source_branch", None)
    )
    if not callable(provider):
        return None
    value = provider(
        slot=slot,
        width=width,
        selector_switch_active=selector_switch_active,
    )
    if value is not None and not isinstance(value, bool):
        raise TypeError("selector branch-slot requirement must be boolean or None")
    return value


def _batch_model_inputs(
    rows: Sequence[Mapping[str, Tensor]], device: torch.device
) -> dict[str, Tensor]:
    if not rows:
        raise ValueError("at least one model scene is required")
    keys = set(rows[0])
    if any(set(row) != keys for row in rows):
        raise ValueError("all dataset scenes must expose identical model-input keys")
    batched: dict[str, Tensor] = {}
    for key in sorted(keys):
        values = [row[key] for row in rows]
        if any(not isinstance(value, Tensor) for value in values):
            raise TypeError(f"model input {key} must be a tensor")
        if any(value.shape[0] != 1 for value in values):
            raise ValueError("dataset model tensors must have a singleton batch axis")
        batched[key] = torch.cat([value.to(device=device) for value in values], dim=0)
    return batched


class WorldFlowValidator:
    """Apply one v33 network to a planner/dataset pair under a rollout budget."""

    def __init__(
        self,
        model: PlannerConditionedFlowWorldModelV33,
        simulator: ValidationSimulatorAdapter,
        *,
        config: ValidationConfig | None = None,
        device: torch.device | str | None = None,
        projected_attack_transform: ProjectedAttackBatchTransform | None = None,
    ) -> None:
        if not isinstance(model, PlannerConditionedFlowWorldModelV33):
            raise TypeError("model must be PlannerConditionedFlowWorldModelV33")
        self.model = model
        self.simulator = simulator
        self.config = config or ValidationConfig()
        self.projected_attack_transform = projected_attack_transform
        self.device = next(model.parameters()).device if device is None else torch.device(device)
        self.model.to(self.device)

    def _candidate_pool(
        self,
        dataset: ValidationDatasetAdapter,
        scene_ids: Sequence[str],
        probes: Sequence[NominalProbeResult],
    ) -> tuple[list[_Candidate], int, int, str]:
        cfg = self.config
        scene_rows = [dataset.load_model_scene(scene_id, self.device) for scene_id in scene_ids]
        scene_inputs = _batch_model_inputs(scene_rows, self.device)
        probe_by_scene = {row.scene_id: row for row in probes}
        if set(probe_by_scene) != set(scene_ids):
            raise ValueError("nominal probe scenes differ from requested dataset scenes")
        encoded_probes = [
            dataset.encode_planner_probe(
                scene_id,
                np.asarray(probe_by_scene[scene_id].states, dtype=np.float64),
                self.device,
            )
            for scene_id in scene_ids
        ]
        expected_probe = (self.model.config.horizon, self.model.config.trajectory_dim)
        if any(tuple(value.shape) != expected_probe for value in encoded_probes):
            raise ValueError(f"encoded planner probes must have shape {expected_probe}")
        planner_probe = torch.stack(encoded_probes)
        risk_count = len(dataset.risk_type_names)
        if risk_count != self.model.config.num_risk_types:
            raise ValueError("dataset risk types differ from the v33 model")
        risks = torch.arange(risk_count, device=self.device).repeat_interleave(
            cfg.candidates_per_risk
        )
        risk_type_ids = risks[None].expand(len(scene_ids), -1)
        precomputed_selector_target_modes: Tensor | None = None
        generator = torch.Generator(device=self.device).manual_seed(cfg.seed)
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.inference_mode():
                context = self.model.encode_context(
                    planner_behavior_probe=planner_probe,
                    **scene_inputs,
                )
                generated = self.model.sample_attacks(
                    context,
                    risk_type_ids,
                    integration_steps=cfg.flow_integration_steps,
                    method=cfg.flow_method,
                    generator=generator,
                    guidance_scale=cfg.guidance_scale,
                )
                projected_rows = [
                    dataset.project_model_attacks(scene_id, generated[index])
                    for index, scene_id in enumerate(scene_ids)
                ]
                expected_bank = tuple(generated.shape[1:])
                if any(tuple(value.shape) != expected_bank for value in projected_rows):
                    raise ValueError(f"projected attack banks must have shape {expected_bank}")
                if any(value.device != self.device for value in projected_rows):
                    raise ValueError("projected attack banks must remain on the validation device")
                projected = torch.stack(projected_rows)
                if not torch.isfinite(projected).all():
                    raise ValueError("projected attack banks contain NaN or infinity")
                target_assignment_candidates = projected
                if self.projected_attack_transform is not None:
                    predicted_response_for_transform = None
                    if bool(
                        getattr(
                            self.projected_attack_transform,
                            "requires_predicted_planner_response",
                            False,
                        )
                    ):
                        preliminary = self.model.predict_candidates(
                            context,
                            projected,
                            risk_type_ids,
                        )
                        predicted_response_for_transform = preliminary["ego_mean"].float()
                    target_metadata_provider = getattr(
                        self.projected_attack_transform,
                        "target_mode_ids_for_transform",
                        None,
                    )
                    consistency_steps = getattr(
                        self.projected_attack_transform,
                        "response_consistency_steps",
                        1,
                    )
                    if (
                        isinstance(consistency_steps, bool)
                        or not isinstance(consistency_steps, int)
                        or consistency_steps <= 0
                    ):
                        raise ValueError(
                            "attack-transform response-consistency steps must be a positive integer"
                        )
                    iterative_transform = getattr(
                        self.projected_attack_transform,
                        "transform_with_frozen_target_modes",
                        None,
                    )
                    retains_source = bool(
                        getattr(
                            self.projected_attack_transform,
                            "retain_projected_candidates",
                            False,
                        )
                    )
                    defer_source_retention = bool(
                        getattr(
                            self.projected_attack_transform,
                            "defer_source_retention",
                            False,
                        )
                    )
                    if defer_source_retention and not retains_source:
                        raise ValueError("deferred source retention requires a retained branch")
                    source_projected = projected
                    if consistency_steps > 1:
                        if not callable(target_metadata_provider) or not callable(
                            iterative_transform
                        ):
                            raise TypeError("iterative attack transform lacks frozen-mode replay")
                        precomputed_selector_target_modes = target_metadata_provider(
                            scene_inputs=scene_inputs,
                            planner_probe=planner_probe,
                            context_embedding=context.flow_condition,
                            risk_type_ids=risk_type_ids,
                            projected_candidates=projected,
                            predicted_planner_response=(predicted_response_for_transform),
                            transformed_candidates=projected,
                        )
                        transformed = projected
                        current_response = predicted_response_for_transform
                        for iteration in range(consistency_steps):
                            transformed = iterative_transform(
                                scene_inputs=scene_inputs,
                                planner_probe=planner_probe,
                                context_embedding=context.flow_condition,
                                risk_type_ids=risk_type_ids,
                                projected_candidates=transformed,
                                predicted_planner_response=current_response,
                                target_mode_ids=(precomputed_selector_target_modes),
                            )
                            if iteration + 1 < consistency_steps:
                                updated_prediction = self.model.predict_candidates(
                                    context,
                                    transformed,
                                    risk_type_ids,
                                )
                                current_response = updated_prediction["ego_mean"].float()
                        if defer_source_retention:
                            transformed = torch.cat((source_projected, transformed), dim=1)
                            precomputed_selector_target_modes = torch.cat(
                                (
                                    torch.full_like(precomputed_selector_target_modes, -1),
                                    precomputed_selector_target_modes,
                                ),
                                dim=1,
                            )
                    else:
                        transformed = self.projected_attack_transform.transform(
                            scene_inputs=scene_inputs,
                            planner_probe=planner_probe,
                            context_embedding=context.flow_condition,
                            risk_type_ids=risk_type_ids,
                            projected_candidates=projected,
                            predicted_planner_response=(predicted_response_for_transform),
                        )
                        if callable(target_metadata_provider):
                            precomputed_selector_target_modes = target_metadata_provider(
                                scene_inputs=scene_inputs,
                                planner_probe=planner_probe,
                                context_embedding=context.flow_condition,
                                risk_type_ids=risk_type_ids,
                                projected_candidates=projected,
                                predicted_planner_response=(predicted_response_for_transform),
                                transformed_candidates=transformed,
                            )
                    expected_transformed_shape = (
                        projected.shape[0],
                        projected.shape[1] * (2 if retains_source else 1),
                        *projected.shape[2:],
                    )
                    if tuple(transformed.shape) != expected_transformed_shape:
                        raise ValueError("projected attack transform changed candidate shape")
                    if transformed.device != self.device:
                        raise ValueError("projected attack transform left the validation device")
                    if not transformed.is_floating_point():
                        raise TypeError("projected attack transform must return floating states")
                    if not torch.isfinite(transformed).all():
                        raise ValueError("projected attack transform returned NaN or infinity")
                    projected = transformed
                    if retains_source:
                        risk_type_ids = torch.cat((risk_type_ids, risk_type_ids), dim=1)
                    target_assignment_candidates = projected
                    projected_rows = list(projected.unbind(dim=0))
                executable_rows = [
                    dataset.executable_model_attack_mask(scene_id, projected[index])
                    for index, scene_id in enumerate(scene_ids)
                ]
                recover = getattr(dataset, "recover_model_attacks", None)
                if callable(recover):
                    # This is an outcome-blind generation repair, not scene
                    # screening. Only banks with zero executable trajectories
                    # are regenerated, and every scene remains in coverage.
                    for index, scene_id in enumerate(scene_ids):
                        if bool(executable_rows[index].any().item()):
                            continue
                        recovered = recover(scene_id, projected[index])
                        if tuple(recovered.shape) != tuple(projected[index].shape):
                            raise ValueError("recovered attack bank changed candidate shape")
                        if recovered.device != self.device:
                            raise ValueError("recovered attack bank left the validation device")
                        recovered_mask = dataset.executable_model_attack_mask(scene_id, recovered)
                        if (
                            tuple(recovered_mask.shape) != (projected.shape[1],)
                            or recovered_mask.dtype != torch.bool
                        ):
                            raise ValueError("recovered executable mask has the wrong contract")
                        if bool(recovered_mask.any().item()):
                            projected_rows[index] = recovered
                            executable_rows[index] = recovered_mask
                    projected = torch.stack(projected_rows)
                expected_mask = (projected.shape[1],)
                if any(
                    tuple(value.shape) != expected_mask or value.dtype != torch.bool
                    for value in executable_rows
                ):
                    raise ValueError(
                        f"executable attack masks must have boolean shape {expected_mask}"
                    )
                if any(value.device != self.device for value in executable_rows):
                    raise ValueError("executable attack masks must remain on the validation device")
                executable = torch.stack(executable_rows)
                prediction = self.model.predict_candidates(
                    context,
                    projected,
                    risk_type_ids,
                )
        finally:
            self.model.train(was_training)
        candidates = prediction["attack_candidates"]
        mode_probability = prediction["collision_mode_probability"].float()
        validity = prediction["execution_validity_probability"].float()
        offroad = prediction["geometry_offroad_probability"].float()
        uncertainty = prediction["trajectory_uncertainty"].float()
        collision = prediction["collision_probability"].float()
        predicted_planner_response = prediction["ego_mean"].float()
        selector_mode_mass = mode_probability * validity[..., None] * (1.0 - offroad[..., None])
        selector_target_modes = precomputed_selector_target_modes
        target_provider = (
            None
            if self.projected_attack_transform is None
            else getattr(
                self.projected_attack_transform,
                "selector_target_mode_ids",
                None,
            )
        )
        if selector_target_modes is None and callable(target_provider):
            selector_target_modes = target_provider(
                risk_type_ids=risk_type_ids,
                scene_inputs=scene_inputs,
                projected_candidates=target_assignment_candidates,
            )
        if selector_target_modes is not None and (
            tuple(selector_target_modes.shape) != tuple(risk_type_ids.shape)
            or selector_target_modes.device != self.device
            or selector_target_modes.is_floating_point()
            or selector_target_modes.is_complex()
            or torch.any(selector_target_modes < -1)
            or torch.any(selector_target_modes >= mode_probability.shape[-1])
        ):
            raise ValueError("selector target modes are outside the taxonomy")
        selector_override = (
            None
            if self.projected_attack_transform is None
            else getattr(
                self.projected_attack_transform,
                "target_aware_selector_mode_mass",
                None,
            )
        )
        if callable(selector_override):
            selector_mode_mass = selector_override(
                risk_type_ids=risk_type_ids,
                collision_probability=collision,
                execution_validity_probability=validity,
                geometry_offroad_probability=offroad,
                collision_mode_probability=mode_probability,
                target_mode_ids=selector_target_modes,
            )
        else:
            selector_override = (
                None
                if self.projected_attack_transform is None
                else getattr(
                    self.projected_attack_transform,
                    "selector_mode_mass",
                    None,
                )
            )
            if callable(selector_override):
                selector_mode_mass = selector_override(
                    risk_type_ids=risk_type_ids,
                    collision_probability=collision,
                    execution_validity_probability=validity,
                    geometry_offroad_probability=offroad,
                    collision_mode_probability=mode_probability,
                )
            if tuple(selector_mode_mass.shape) != tuple(mode_probability.shape):
                raise ValueError("selector mode mass must match collision-mode probability shape")
            if (
                selector_mode_mass.device != self.device
                or not selector_mode_mass.is_floating_point()
                or not torch.isfinite(selector_mode_mass).all()
                or torch.any(selector_mode_mass < 0.0)
                or torch.any(selector_mode_mass > 1.0)
                or torch.any(selector_mode_mass.sum(dim=-1) > 1.0 + 1.0e-5)
            ):
                raise ValueError("selector mode mass is not a valid probability mass")
        selector_mode_mass = _entropy_tempered_selector_mode_mass(
            selector_mode_mass,
            self.config.joint_outcome_temperature,
        )
        result: list[_Candidate] = []
        for scene_index, scene_id in enumerate(scene_ids):
            for local_index in range(candidates.shape[1]):
                if not bool(executable[scene_index, local_index].item()):
                    continue
                risk_index = int(risk_type_ids[scene_index, local_index].item())
                namespace = (
                    "v33"
                    if self.projected_attack_transform is None
                    else self.projected_attack_transform.candidate_namespace
                )
                if not namespace or any(
                    not (character.isalnum() or character in "-_.") for character in namespace
                ):
                    raise ValueError("candidate namespace contains unsafe characters")
                candidate_id = f"{scene_id}:{namespace}:{risk_index}:{local_index:05d}"
                physical = dataset.decode_attack(scene_id, candidates[scene_index, local_index])
                physical_predicted_response = dataset.decode_attack(
                    scene_id,
                    predicted_planner_response[scene_index, local_index],
                )
                if (
                    np.asarray(physical_predicted_response).shape != np.asarray(physical).shape
                    or not np.isfinite(physical_predicted_response).all()
                ):
                    raise ValueError(
                        "predicted attacked planner response is not a finite trajectory"
                    )
                mass = selector_mode_mass[scene_index, local_index]
                result.append(
                    _Candidate(
                        request=AttackExecutionRequest(
                            candidate_id=candidate_id,
                            scene_id=scene_id,
                            risk_type=dataset.risk_type_names[risk_index],
                            states=np.asarray(physical, dtype=np.float64),
                            predicted_collision_probability=float(
                                collision[scene_index, local_index].item()
                            ),
                            predicted_mode_probability=tuple(
                                float(value)
                                for value in mode_probability[scene_index, local_index]
                                .detach()
                                .cpu()
                                .tolist()
                            ),
                            predicted_execution_validity=float(
                                validity[scene_index, local_index].item()
                            ),
                            predicted_geometry_offroad_probability=float(
                                offroad[scene_index, local_index].item()
                            ),
                            predicted_uncertainty=float(
                                uncertainty[scene_index, local_index].item()
                            ),
                        ),
                        mode_mass=mass.detach().cpu().numpy().astype(np.float64),
                        target_mode=(
                            None
                            if selector_target_modes is None
                            or int(selector_target_modes[scene_index, local_index].item()) < 0
                            else int(selector_target_modes[scene_index, local_index].item())
                        ),
                        source_branch=(
                            bool(
                                getattr(
                                    self.projected_attack_transform,
                                    "retain_projected_candidates",
                                    False,
                                )
                            )
                            and local_index < candidates.shape[1] // 2
                        ),
                        predicted_planner_response=np.asarray(
                            physical_predicted_response, dtype=np.float64
                        ),
                    )
                )
        screened = int(projected.shape[0] * projected.shape[1])
        digest = hashlib.sha256()
        digest.update(
            projected.detach().cpu().to(dtype=torch.float32).contiguous().numpy().tobytes()
        )
        digest.update(
            risk_type_ids.detach().cpu().to(dtype=torch.int64).contiguous().numpy().tobytes()
        )
        digest.update(executable.detach().cpu().contiguous().numpy().tobytes())
        digest.update(
            selector_mode_mass.detach().cpu().to(dtype=torch.float32).contiguous().numpy().tobytes()
        )
        target_digest = (
            torch.full_like(risk_type_ids, -1, dtype=torch.int64)
            if selector_target_modes is None
            else selector_target_modes.to(dtype=torch.int64)
        )
        digest.update(target_digest.detach().cpu().contiguous().numpy().tobytes())
        return result, screened, screened - len(result), digest.hexdigest()

    def validate(
        self,
        planner: Any,
        dataset: ValidationDatasetAdapter,
        budget: int,
    ) -> PlannerValidationReport:
        """Use at most ``budget`` simulator rollouts to test one planner."""

        if isinstance(budget, bool) or budget <= 1:
            raise ValueError("budget must exceed one rollout")
        ledger = BudgetLedger(total=budget)
        available_scenes = tuple(str(value) for value in dataset.scene_ids())
        if not available_scenes or len(set(available_scenes)) != len(available_scenes):
            raise ValueError("dataset must expose unique non-empty scene ids")
        # Reserve at least half the worst-case budget for actual attacks.  A
        # simulator may return cached probes with zero additional rollout cost.
        scene_limit = min(
            len(available_scenes),
            self.config.max_nominal_scenes,
            max(1, budget // 2),
        )
        scene_ids = available_scenes[:scene_limit]
        probes = tuple(self.simulator.collect_nominal_probes(planner, scene_ids))
        if len(probes) != len(scene_ids):
            raise ValueError("simulator returned the wrong number of nominal probes")
        nominal_rollouts = 0
        for probe in probes:
            if probe.simulator_rollout_executed:
                ledger.consume(
                    "planner_calibration",
                    interaction_id=f"nominal:{probe.scene_id}",
                    metadata={"scene_id": probe.scene_id},
                )
                nominal_rollouts += 1

        pool, screened, rejected_preexecution, candidate_universe_sha256 = self._candidate_pool(
            dataset, scene_ids, probes
        )
        selected: set[str] = set()
        scene_counts: Counter[str] = Counter()
        mode_counts: Counter[int] = Counter()
        verified: list[VerifiedAttackResult] = []
        curve: list[dict[str, int]] = []
        rounds_to: dict[int, int] = {}
        rollouts_to: dict[int, int] = {}
        parallel_round = 0
        selector_switch_active = False
        first_batch_new_distinct_modes: int | None = None
        while ledger.remaining > 0:
            batch: list[_Candidate] = []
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
                    and scene_counts[row.request.scene_id] < active_scene_cap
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

                # The ranking rule itself lives in ``selector_replay`` so an
                # offline verifier re-derives this exact order rather than a
                # second copy of it that can only agree with itself.
                def priority(
                    row: _Candidate,
                    covered: NDArray[np.float64] = expected_covered,
                    observed: int = observed_distinct_modes,
                    switch_active: bool = selector_switch_active,
                ) -> tuple[float, str]:
                    mode_mass = _round_aware_selector_mode_mass(
                        row,
                        self.projected_attack_transform,
                        observed,
                        switch_active,
                    )
                    return candidate_priority(
                        selection_method=self.config.selection_method,
                        seed=self.config.seed,
                        uncertainty_weight=self.config.uncertainty_weight,
                        candidate_id=row.request.candidate_id,
                        mode_mass=mode_mass,
                        predicted_uncertainty=row.request.predicted_uncertainty,
                        expected_covered=covered,
                    )

                chosen = max(
                    eligible,
                    key=priority,
                )
                batch.append(chosen)
                selected.add(chosen.request.candidate_id)
                scene_counts[chosen.request.scene_id] += 1
                chosen_mass = _round_aware_selector_mode_mass(
                    chosen,
                    self.projected_attack_transform,
                    observed_distinct_modes,
                    selector_switch_active,
                )
                expected_covered = 1.0 - (1.0 - expected_covered) * (
                    1.0 - chosen_mass
                )
            if not batch:
                break
            outcomes = tuple(
                self.simulator.execute_attacks(planner, tuple(row.request for row in batch))
            )
            if len(outcomes) != len(batch):
                raise ValueError("simulator attack batch size changed")
            parallel_round += 1
            for candidate, outcome in zip(batch, outcomes):
                if outcome.candidate_id != candidate.request.candidate_id:
                    raise ValueError("simulator result identity differs from request")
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
                        raise ValueError("simulator semantic mode lies outside v33 taxonomy")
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
        return PlannerValidationReport(
            planner_identity=self.simulator.planner_identity(planner),
            dataset_identity=dataset.identity,
            model_version=self.model.CHECKPOINT_MODEL_VERSION,
            selection_method=self.config.selection_method,
            budget=ledger.summary(),
            nominal_probe_rollouts=nominal_rollouts,
            attack_rollouts=len(verified),
            parallel_rounds=parallel_round,
            neural_candidates_screened=screened,
            neural_candidates_executable=len(pool),
            neural_candidates_rejected_preexecution=rejected_preexecution,
            candidate_universe_sha256=candidate_universe_sha256,
            distinct_collision_modes=tuple(sorted(mode_counts)),
            collision_mode_counts=dict(sorted(mode_counts.items())),
            discovery_curve=tuple(curve),
            rounds_to_mode_count=dict(sorted(rounds_to.items())),
            rollouts_to_mode_count=dict(sorted(rollouts_to.items())),
            verified_results=tuple(verified),
        )


def validate(
    planner: Any,
    dataset: ValidationDatasetAdapter,
    budget: int,
    *,
    model: PlannerConditionedFlowWorldModelV33,
    simulator: ValidationSimulatorAdapter,
    config: ValidationConfig | None = None,
    device: torch.device | str | None = None,
) -> PlannerValidationReport:
    """Functional ``validate(planner, dataset, budget)`` entry point."""

    return WorldFlowValidator(
        model,
        simulator,
        config=config,
        device=device,
    ).validate(planner, dataset, budget)


__all__ = [
    "AttackExecutionRequest",
    "AttackPreexecutionUnavailable",
    "NominalProbeResult",
    "PlannerValidationReport",
    "ProjectedAttackBatchTransform",
    "ValidationConfig",
    "ValidationDatasetAdapter",
    "ValidationSimulatorAdapter",
    "VerifiedAttackResult",
    "WorldFlowValidator",
    "validate",
]
