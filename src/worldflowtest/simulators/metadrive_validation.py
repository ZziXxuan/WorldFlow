"""Real MetaDrive boundary for unified planner-conditioned validation.

The adapter implements both sides of :mod:`worldflowtest.validation_api` for a
single black-box planner.  Flow candidates are projected before neural
rescoring, every charged outcome is obtained from a fresh native MetaDrive
rollout, and predicted labels never enter the verified collision-mode count.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..adversarial_refinement import AdversarialRefinementConfig
from ..collision_outcomes import CONTACT_SECTORS, TIME_BINS
from ..data.offline_waymo_validation import OfflinePlannerProfileScene
from ..data.planner_world import StructuredNormalization
from ..drivable_sdf import query_sdf_footprints
from ..end_to_end_acceleration import DirectRandomCandidateBatch
from ..geometry import world_to_local, wrap_angle
from ..gpu_feasibility import evaluate_anchored_gpu_feasibility
from ..interaction_validity import constant_velocity_third_party_min_distance
from ..models.runtime import KinematicProjectionConfig, project_kinematic_candidates
from ..phase2_map_context import attach_live_mapv2_sdf
from ..phase2_native_labels import (
    PHASE2_FAILURE_TYPES,
    NativeFailureEvidence,
    extract_native_failure_evidence,
)
from ..phase2_screening import structured_scene_from_live_observation
from ..provenance import canonical_sha256
from ..road_feasible_candidate_recovery import (
    RoadFeasibleRecoveryConfig,
    recover_road_feasible_candidates,
)
from ..types import CandidateTrajectory, EpisodeTrace, SceneObservation, VehicleTrajectory
from ..validation_api import (
    AttackExecutionRequest,
    NominalProbeResult,
    VerifiedAttackResult,
    apply_offroad_discovery_rule,
)
from .amendment6_events import ego_third_party_contacts
from .metadrive import MetaDriveClosedLoop
from .phase2_native import install_phase2_native_bridge


@dataclass(frozen=True)
class MetaDriveBlackBoxPlanner:
    """Planner callable and immutable identity supplied to the real adapter."""

    planner_id: int
    name: str
    identity_sha256: str
    identity_kind: str
    action: Callable[..., Any]
    reset: Callable[[], Any]

    def __post_init__(self) -> None:
        if self.planner_id <= 0 or not self.name or not self.identity_kind:
            raise ValueError("planner id, name, and identity kind must be non-empty")
        if (
            len(self.identity_sha256) != 64
            or any(value not in "0123456789abcdef" for value in self.identity_sha256)
            or self.identity_sha256 == "0" * 64
        ):
            raise ValueError("planner identity must be a non-zero lowercase SHA-256")
        if not callable(self.action) or not callable(self.reset):
            raise TypeError("planner action and reset must be callable")


@dataclass(frozen=True)
class _AnchorRecord:
    scene_index: int
    observation: SceneObservation
    ego_size_m: tuple[float, float]
    attacker_size_m: tuple[float, float]
    control_trace: EpisodeTrace | None


class MetaDrivePlannerValidationAdapter:
    """Dataset and native-simulator adapter for one planner/runtime view."""

    risk_type_names = ("cut-in", "hard-brake")

    def __init__(
        self,
        environment: Any,
        planner: MetaDriveBlackBoxPlanner,
        *,
        scene_index_by_id: Mapping[str, int],
        dataset_identity: str,
        normalization: StructuredNormalization,
        device: torch.device | str,
        horizon: int = 30,
        trajectory_injector: Callable[..., Any] | None = None,
        projection_config: KinematicProjectionConfig | None = None,
        road_recovery_config: RoadFeasibleRecoveryConfig | None = None,
        minimum_third_party_center_distance_m: float = 2.5,
        replay_tolerance: float = 1e-4,
    ) -> None:
        if not scene_index_by_id or len(set(scene_index_by_id.values())) != len(
            scene_index_by_id
        ):
            raise ValueError("scene mapping must be non-empty and one-to-one")
        if any(not key or value < 0 for key, value in scene_index_by_id.items()):
            raise ValueError("scene ids and indices must be valid")
        if not dataset_identity:
            raise ValueError("dataset_identity must be non-empty")
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if not np.isfinite(replay_tolerance) or replay_tolerance < 0.0:
            raise ValueError("replay_tolerance must be finite and non-negative")
        if (
            not np.isfinite(minimum_third_party_center_distance_m)
            or minimum_third_party_center_distance_m <= 0.0
        ):
            raise ValueError(
                "minimum_third_party_center_distance_m must be finite and positive"
            )
        self.environment = environment
        self.planner = planner
        self._scene_index_by_id = dict(scene_index_by_id)
        self._scene_ids = tuple(scene_index_by_id)
        self._identity = dataset_identity
        self.normalization = normalization
        self.device = torch.device(device)
        self.horizon = int(horizon)
        self.projection_config = projection_config or KinematicProjectionConfig()
        self.road_recovery_config = road_recovery_config
        self.minimum_third_party_center_distance_m = float(
            minimum_third_party_center_distance_m
        )
        self.replay_tolerance = float(replay_tolerance)
        self.simulator = MetaDriveClosedLoop(
            environment,
            planner.action,
            trajectory_injector=trajectory_injector,
            max_steps=self.horizon,
        )
        install_phase2_native_bridge(
            self.simulator,
            planner_id=planner.planner_id,
            planner_identity_sha256=planner.identity_sha256,
            planner_identity_kind=planner.identity_kind,
        )
        self._anchors: dict[str, _AnchorRecord] = {}

    @property
    def identity(self) -> str:
        return self._identity

    def scene_ids(self) -> Sequence[str]:
        return self._scene_ids

    def planner_identity(self, planner: Any) -> str:
        self._require_planner(planner)
        return f"{self.planner.name}:{self.planner.identity_sha256}"

    def _require_planner(self, planner: Any) -> None:
        if planner is not self.planner:
            raise ValueError("adapter is bound to a different black-box planner")

    def _reset(self, scene_id: str, *, risk_type: str, nonce: str) -> SceneObservation:
        self.planner.reset()
        observation = self.simulator.reset(
            seed=self._scene_index_by_id[scene_id],
            risk_type=risk_type,
            episode_nonce=nonce,
        )
        if observation.scene_id != scene_id:
            raise ValueError("MetaDrive reset returned a different scene id")
        return attach_live_mapv2_sdf(
            observation,
            self.environment.engine.data_manager.current_scenario,
        )

    def collect_nominal_probes(
        self, planner: Any, scene_ids: Sequence[str]
    ) -> Sequence[NominalProbeResult]:
        self._require_planner(planner)
        if len(set(scene_ids)) != len(scene_ids) or any(
            value not in self._scene_index_by_id for value in scene_ids
        ):
            raise ValueError("nominal request contains unknown or duplicate scenes")
        self._anchors.clear()
        results: list[NominalProbeResult] = []
        for ordinal, scene_id in enumerate(scene_ids):
            observation = self._reset(
                scene_id,
                risk_type="no_attack",
                nonce=f"v33_nominal_{ordinal}",
            )
            ego_size, attacker_size = self.simulator.evaluation_actor_sizes_m
            _, done = self.simulator.execute_control(steps=self.horizon)
            if not done:
                raise RuntimeError("nominal MetaDrive probe did not reach its horizon")
            trace = self.simulator.trace()
            if trace.ego.horizon < self.horizon + 1:
                raise RuntimeError("nominal trace does not cover the v33 horizon")
            control_evidence = extract_native_failure_evidence(
                trace,
                trace_start_index=0,
                response_horizon=self.horizon,
                role="matched_control",
            )
            physical_probe = world_to_local(
                trace.ego.states[1 : self.horizon + 1],
                np.asarray(observation.frame_origin, dtype=np.float64),
                float(observation.frame_yaw),
            )
            self._anchors[scene_id] = _AnchorRecord(
                scene_index=self._scene_index_by_id[scene_id],
                observation=observation,
                ego_size_m=(float(ego_size[0]), float(ego_size[1])),
                attacker_size_m=(
                    float(attacker_size[0]),
                    float(attacker_size[1]),
                ),
                control_trace=trace,
            )
            results.append(
                NominalProbeResult(
                    scene_id=scene_id,
                    states=physical_probe,
                    simulator_rollout_executed=True,
                    metadata={
                        "native_control": True,
                        "horizon": self.horizon,
                        "native_event_evidence_complete": bool(
                            control_evidence.evidence_complete
                            and control_evidence.label_mask[:2].all()
                        ),
                        "native_failure_gap_reasons": list(
                            control_evidence.gap_reasons
                        ),
                        "native_control_collision": bool(
                            control_evidence.label_mask[0]
                            and control_evidence.labels[0] > 0.5
                        ),
                        "native_control_offroad": bool(
                            control_evidence.label_mask[1]
                            and control_evidence.labels[1] > 0.5
                        ),
                        "native_control_stuck": bool(trace.stuck),
                        "native_control_invalid": bool(trace.invalid_attack),
                    },
                )
            )
        return tuple(results)

    def collect_attack_anchor_contexts(
        self, planner: Any, scene_ids: Sequence[str]
    ) -> Sequence[str]:
        """Run only the preregistered warmup and cache exact live contexts.

        No post-anchor nominal transition is executed.  Consequently these
        rows are valid model/profile inputs but are not matched-control
        evidence and must never be counted as full nominal probes.
        """

        self._require_planner(planner)
        if len(set(scene_ids)) != len(scene_ids) or any(
            value not in self._scene_index_by_id for value in scene_ids
        ):
            raise ValueError("anchor-context request contains unknown/duplicate scenes")
        self._anchors.clear()
        for ordinal, scene_id in enumerate(scene_ids):
            observation = self._reset(
                scene_id,
                risk_type="no_attack",
                nonce=f"v33_anchor_context_{ordinal}",
            )
            ego_size, attacker_size = self.simulator.evaluation_actor_sizes_m
            self._anchors[scene_id] = _AnchorRecord(
                scene_index=self._scene_index_by_id[scene_id],
                observation=observation,
                ego_size_m=(float(ego_size[0]), float(ego_size[1])),
                attacker_size_m=(
                    float(attacker_size[0]),
                    float(attacker_size[1]),
                ),
                control_trace=None,
            )
        return tuple(scene_ids)

    def materialize_matched_control(
        self, planner: Any, scene_id: str
    ) -> NominalProbeResult:
        """Complete one anchor-only scene only when an attack needs a control."""

        self._require_planner(planner)
        expected = self._anchor(scene_id)
        if expected.control_trace is not None:
            raise ValueError("scene already has matched nominal-control evidence")
        attempts = int(getattr(self, "maximum_anchor_reset_attempts", 1))
        errors: list[str] = []
        incomplete_calls = 0
        for attempt in range(1, attempts + 1):
            try:
                observed = self._reset(
                    scene_id,
                    risk_type="no_attack",
                    nonce=f"v33_lazy_control_{scene_id}_{attempt}",
                )
                replay_drift = self._assert_same_anchor(
                    expected.observation, observed
                )
                _, done = self.simulator.execute_control(steps=self.horizon)
                if not done:
                    incomplete_calls += 1
                    raise RuntimeError("lazy matched control did not reach its horizon")
                trace = self.simulator.trace()
                if trace.ego.horizon < self.horizon + 1:
                    incomplete_calls += 1
                    raise RuntimeError("lazy matched control has an incomplete horizon")
                physical_probe = world_to_local(
                    trace.ego.states[1 : self.horizon + 1],
                    np.asarray(expected.observation.frame_origin, dtype=np.float64),
                    float(expected.observation.frame_yaw),
                )
            except (RuntimeError, TypeError, ValueError) as error:
                errors.append(f"attempt={attempt}:{type(error).__name__}:{error}")
                try:
                    self.simulator.discard_unexecuted_evaluation_trace()
                except RuntimeError:
                    pass
                continue
            self._anchors[scene_id] = _AnchorRecord(
                scene_index=expected.scene_index,
                observation=expected.observation,
                ego_size_m=expected.ego_size_m,
                attacker_size_m=expected.attacker_size_m,
                control_trace=trace,
            )
            return NominalProbeResult(
                scene_id=scene_id,
                states=physical_probe,
                simulator_rollout_executed=True,
                metadata={
                    "native_control": True,
                    "lazy_matched_control": True,
                    "known_incomplete_attempts": incomplete_calls,
                    "horizon": self.horizon,
                    "attempt": attempt,
                    "anchor_replay_max_abs_drift": replay_drift,
                    "attack_selection_outcomes_used": False,
                },
            )
        if incomplete_calls == attempts:
            from .attempt_status import IncompleteNominalControl
            raise IncompleteNominalControl(scene_id, incomplete_calls,
                "lazy matched-control materialization failed: " + " | ".join(errors))
        raise RuntimeError(
            "lazy matched-control materialization failed: " + " | ".join(errors)
        )

    def _anchor(self, scene_id: str) -> _AnchorRecord:
        try:
            return self._anchors[scene_id]
        except KeyError as error:
            raise ValueError("scene has no cached planner-specific nominal anchor") from error

    @staticmethod
    def _matched_control(anchor: _AnchorRecord) -> EpisodeTrace:
        if anchor.control_trace is None:
            raise RuntimeError(
                "scene has an anchor-only context but no matched nominal control"
            )
        return anchor.control_trace

    def _matched_control_failure_evidence(
        self, anchor: _AnchorRecord
    ) -> NativeFailureEvidence:
        """Extract the actor-specific native control used for attribution.

        Subclasses may change which already-observed actor is queried from a
        complete matched-control ledger.  The default remains byte-for-byte
        equivalent in meaning to the historical designated-tester path.
        """

        return extract_native_failure_evidence(
            self._matched_control(anchor),
            trace_start_index=0,
            response_horizon=self.horizon,
            role="matched_control",
        )

    @staticmethod
    def _masked_normalize(
        values: Tensor, mask: Tensor, mean: Tensor, std: Tensor
    ) -> Tensor:
        normalized = (values.float() - mean) / std
        return torch.nan_to_num(normalized.masked_fill(~mask[..., None], 0.0))

    def load_model_scene(
        self, scene_id: str, device: torch.device
    ) -> Mapping[str, Tensor]:
        if device != self.device:
            raise ValueError("adapter and model scene device differ")
        anchor = self._anchor(scene_id)
        scene = structured_scene_from_live_observation(
            anchor.observation,
            device=device,
            ego_size_m=anchor.ego_size_m,
            attacker_size_m=anchor.attacker_size_m,
        )
        state_mean = torch.as_tensor(
            self.normalization.state_mean, device=device, dtype=torch.float32
        )
        state_std = torch.as_tensor(
            self.normalization.state_std, device=device, dtype=torch.float32
        )
        map_mean = torch.as_tensor(
            self.normalization.map_mean, device=device, dtype=torch.float32
        )
        map_std = torch.as_tensor(
            self.normalization.map_std, device=device, dtype=torch.float32
        )
        ego_mask = scene.ego_history_mask
        attacker_mask = scene.attacker_history_mask
        neighbor_mask = scene.neighbor_history_mask
        map_mask = scene.map_mask
        geometry = scene.drivable_sdf
        if any(value is None for value in (ego_mask, attacker_mask, neighbor_mask, map_mask)):
            raise ValueError("live scene lacks explicit history/map masks")
        if geometry is None:
            raise ValueError("live scene lacks a drivable SDF")
        assert ego_mask is not None and attacker_mask is not None
        assert neighbor_mask is not None and map_mask is not None
        assert scene.ego_size_m is not None and scene.attacker_size_m is not None
        assert scene.ego_size_valid is not None and scene.attacker_size_valid is not None
        return {
            "ego_history": self._masked_normalize(
                scene.ego_history, ego_mask, state_mean, state_std
            ),
            "attacker_history": self._masked_normalize(
                scene.attacker_history, attacker_mask, state_mean, state_std
            ),
            "neighbor_history": self._masked_normalize(
                scene.neighbor_history, neighbor_mask, state_mean, state_std
            ),
            "map_context": self._masked_normalize(
                scene.map_context, map_mask, map_mean, map_std
            ),
            "ego_history_mask": ego_mask,
            "attacker_history_mask": attacker_mask,
            "neighbor_history_mask": neighbor_mask,
            "map_mask": map_mask,
            "drivable_sdf_grid": geometry.grid[:, 0].float(),
            "drivable_geometry_valid": geometry.geometry_valid,
            "drivable_grid_origin_xy": geometry.origin_xy.float(),
            "drivable_grid_resolution_m": geometry.resolution_m.float(),
            "drivable_metric_metadata_valid": torch.ones(
                1, dtype=torch.bool, device=device
            ),
            "ego_size_m": scene.ego_size_m.float(),
            "ego_size_valid": scene.ego_size_valid,
            "attacker_size_m": scene.attacker_size_m.float(),
            "attacker_size_valid": scene.attacker_size_valid,
        }

    def load_planner_profile_scene(
        self, scene_id: str
    ) -> OfflinePlannerProfileScene:
        """Expose exact physical anchor context without any future response."""

        anchor = self._anchor(scene_id)
        scene = structured_scene_from_live_observation(
            anchor.observation,
            device="cpu",
            ego_size_m=anchor.ego_size_m,
            attacker_size_m=anchor.attacker_size_m,
        )
        assert scene.ego_history_mask is not None
        assert scene.attacker_history_mask is not None
        assert scene.map_mask is not None
        return OfflinePlannerProfileScene(
            ego_history=scene.ego_history[0].numpy().astype(np.float32),
            attacker_history=scene.attacker_history[0].numpy().astype(np.float32),
            map_context=scene.map_context[0].numpy().astype(np.float32),
            ego_history_mask=scene.ego_history_mask[0].numpy().astype(bool),
            attacker_history_mask=(
                scene.attacker_history_mask[0].numpy().astype(bool)
            ),
            map_mask=scene.map_mask[0].numpy().astype(bool),
        )

    def encode_planner_probe(
        self, scene_id: str, physical_states: np.ndarray, device: torch.device
    ) -> Tensor:
        self._anchor(scene_id)
        values = np.asarray(physical_states, dtype=np.float32)
        if values.shape != (self.horizon, 4) or not np.isfinite(values).all():
            raise ValueError("physical planner probe must have finite shape [T,4]")
        mean = torch.as_tensor(self.normalization.state_mean, device=device)
        std = torch.as_tensor(self.normalization.state_std, device=device)
        return (torch.as_tensor(values, device=device) - mean) / std

    def _previous_controls(self, observation: SceneObservation) -> tuple[float, float]:
        history = np.asarray(observation.adversary_history, dtype=np.float64)
        mask = np.asarray(observation.metadata["adversary_history_mask"], dtype=bool)
        valid = np.flatnonzero(mask)
        if len(valid) < 2:
            return 0.0, 0.0
        previous, current = history[valid[-2]], history[valid[-1]]
        acceleration = float((current[2] - previous[2]) / observation.dt)
        yaw_rate = float(wrap_angle(current[3] - previous[3]) / observation.dt)
        lateral_acceleration = 0.5 * float(current[2] + previous[2]) * yaw_rate
        return acceleration, lateral_acceleration

    def project_model_attacks(self, scene_id: str, model_states: Tensor) -> Tensor:
        anchor = self._anchor(scene_id)
        if model_states.ndim != 3 or tuple(model_states.shape[1:]) != (self.horizon, 4):
            raise ValueError("model attack bank must have shape [K,T,4]")
        mean = torch.as_tensor(
            self.normalization.state_mean,
            device=model_states.device,
            dtype=torch.float32,
        )
        std = torch.as_tensor(
            self.normalization.state_std,
            device=model_states.device,
            dtype=torch.float32,
        )
        physical = model_states.float() * std + mean
        current = torch.as_tensor(
            anchor.observation.adversary_history[-1],
            device=model_states.device,
            dtype=torch.float32,
        )
        previous_acceleration, previous_lateral = self._previous_controls(
            anchor.observation
        )
        projected = project_kinematic_candidates(
            physical,
            current,
            dt=anchor.observation.dt,
            previous_acceleration=previous_acceleration,
            previous_lateral_acceleration=previous_lateral,
            config=self.projection_config,
        )
        return (projected - mean) / std

    def decode_attack(self, scene_id: str, model_states: Tensor) -> np.ndarray:
        self._anchor(scene_id)
        if tuple(model_states.shape) != (self.horizon, 4):
            raise ValueError("one model attack must have shape [T,4]")
        mean = torch.as_tensor(self.normalization.state_mean, device=model_states.device)
        std = torch.as_tensor(self.normalization.state_std, device=model_states.device)
        return (
            (model_states.float() * std + mean)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    def recover_model_attacks(self, scene_id: str, model_states: Tensor) -> Tensor:
        """Regenerate a zero-capacity Flow bank toward the drivable surface.

        Recovery uses only the frozen map, anchor state, physical limits and
        Flow samples. It never observes attack outcomes or planner failures.
        When recovery is disabled, returning the original bank preserves the
        historical candidate universe exactly.
        """

        config = self.road_recovery_config
        if config is None:
            return model_states
        anchor = self._anchor(scene_id)
        with torch.inference_mode(False), torch.enable_grad():
            mean = torch.as_tensor(
                self.normalization.state_mean,
                device=model_states.device,
                dtype=torch.float32,
            )
            std = torch.as_tensor(
                self.normalization.state_std,
                device=model_states.device,
                dtype=torch.float32,
            )
            physical = model_states.detach().clone().float() * std + mean
            current = torch.as_tensor(
                anchor.observation.adversary_history[-1],
                device=model_states.device,
                dtype=torch.float32,
            )
            previous_acceleration, _ = self._previous_controls(
                anchor.observation
            )
            scene = structured_scene_from_live_observation(
                anchor.observation,
                device=model_states.device,
                ego_size_m=anchor.ego_size_m,
                attacker_size_m=anchor.attacker_size_m,
            )
            if scene.drivable_sdf is None:
                raise ValueError("live scene lacks SDF for road recovery")
            limits = self.projection_config
            physical_config = AdversarialRefinementConfig(
                max_speed_mps=limits.max_speed_mps,
                max_acceleration_mps2=limits.max_acceleration_mps2,
                max_deceleration_mps2=limits.max_deceleration_mps2,
                max_jerk_mps3=limits.max_jerk_mps3,
                max_yaw_rate_rps=limits.max_yaw_rate_rps,
                max_lateral_acceleration_mps2=(
                    limits.max_lateral_acceleration_mps2
                ),
                max_lateral_jerk_mps3=limits.max_lateral_jerk_mps3,
                control_limit_safety_factor=limits.control_limit_safety_factor,
                # The hard executable mask below still requires non-negative
                # footprint clearance. Keep the optimizer target strictly
                # positive as required by AdversarialRefinementConfig.
                minimum_attacker_road_clearance_m=1.0e-4,
            )
            recovered = recover_road_feasible_candidates(
                physical,
                anchor_state=current,
                previous_acceleration_mps2=previous_acceleration,
                dt=float(anchor.observation.dt),
                drivable_sdf=scene.drivable_sdf,
                attacker_size_m=torch.as_tensor(
                    anchor.attacker_size_m,
                    device=model_states.device,
                    dtype=torch.float32,
                ),
                physical_config=physical_config,
                recovery_config=config,
            ).candidates
        return ((recovered - mean) / std).detach()

    def executable_model_attack_mask(
        self, scene_id: str, model_states: Tensor
    ) -> Tensor:
        """Reject impossible, off-road, or third-party-conflicting attacks."""

        anchor = self._anchor(scene_id)
        if model_states.ndim != 3 or tuple(model_states.shape[1:]) != (self.horizon, 4):
            raise ValueError("projected model attack bank must have shape [K,T,4]")
        mean = torch.as_tensor(
            self.normalization.state_mean,
            device=model_states.device,
            dtype=torch.float32,
        )
        std = torch.as_tensor(
            self.normalization.state_std,
            device=model_states.device,
            dtype=torch.float32,
        )
        physical = model_states.float() * std + mean
        current = torch.as_tensor(
            anchor.observation.adversary_history[-1],
            device=model_states.device,
            dtype=torch.float32,
        )
        previous_acceleration, previous_lateral = self._previous_controls(
            anchor.observation
        )
        kinematic = evaluate_anchored_gpu_feasibility(
            physical[None],
            anchor.observation.dt,
            anchor_states=current,
            previous_acceleration_mps2=previous_acceleration,
            previous_lateral_acceleration_mps2=previous_lateral,
        ).valid[0]
        scene = structured_scene_from_live_observation(
            anchor.observation,
            device=model_states.device,
            ego_size_m=anchor.ego_size_m,
            attacker_size_m=anchor.attacker_size_m,
        )
        if scene.drivable_sdf is None or scene.neighbor_history_mask is None:
            raise ValueError("live scene lacks SDF or neighbor validity evidence")
        road = query_sdf_footprints(
            scene.drivable_sdf,
            physical[None],
            length_m=anchor.attacker_size_m[0],
            width_m=anchor.attacker_size_m[1],
        )
        onroad = (road.valid & ~road.offroad).all(dim=-1)[0]
        candidate_mask = torch.ones(
            (1, physical.shape[0], self.horizon),
            dtype=torch.bool,
            device=model_states.device,
        )
        third_party_distance = constant_velocity_third_party_min_distance(
            physical[None],
            candidate_mask,
            scene.neighbor_history,
            scene.neighbor_history_mask,
            dt_seconds=anchor.observation.dt,
        )[0]
        # This is an outcome-blind admissibility guard, not a collision label.
        # The designated ego is excluded from neighbor_history, so intended
        # ego/tester contacts remain eligible.
        third_party_clear = (
            third_party_distance >= self.minimum_third_party_center_distance_m
        )
        return kinematic & onroad & third_party_clear

    def sample_direct_random_attacks(
        self,
        scene_id: str,
        *,
        risk_type: str,
        count: int,
        seed: int,
        max_proposals: int,
    ) -> DirectRandomCandidateBatch:
        """Create executable random-kinematic attacks without either network.

        The baseline observes the same planner-specific nominal anchor as
        WorldFlow, then samples bounded acceleration/yaw-rate controls.  It may
        use the shared outcome-blind physical/map/third-party admissibility
        guard, but it never calls Flow Matching, the PCWM, or any predicted
        collision score.  Rejected proposals are returned explicitly so the
        baseline cannot hide search effort behind the adapter boundary.
        """

        if scene_id not in self._scene_index_by_id:
            raise ValueError("direct random attack references an unknown scene")
        if risk_type not in self.risk_type_names:
            raise ValueError("direct random attack references an unknown risk type")
        if isinstance(count, bool) or count <= 0:
            raise ValueError("direct random attack count must be positive")
        if isinstance(seed, bool) or seed < 0:
            raise ValueError("direct random attack seed must be non-negative")
        if isinstance(max_proposals, bool) or max_proposals < count:
            raise ValueError("max_proposals must cover the requested count")
        anchor = self._anchor(scene_id)
        rng = np.random.default_rng(seed)
        control_trace = self._matched_control(anchor)
        observed_attacker = control_trace.observed_adversary
        end = self.horizon + 1
        if observed_attacker.horizon < end or not observed_attacker.valid[1:end].all():
            raise RuntimeError(
                "direct random search requires a complete nominal attacker future"
            )
        nominal_attacker = world_to_local(
            observed_attacker.states[1:end],
            np.asarray(anchor.observation.frame_origin, dtype=np.float64),
            float(anchor.observation.frame_yaw),
        )
        if nominal_attacker.shape != (self.horizon, 4):
            raise RuntimeError("nominal attacker future has the wrong horizon")
        nominal_ego = world_to_local(
            control_trace.ego.states[1:end],
            np.asarray(anchor.observation.frame_origin, dtype=np.float64),
            float(anchor.observation.frame_yaw),
        )
        mean = torch.as_tensor(
            self.normalization.state_mean,
            device=self.device,
            dtype=torch.float32,
        )
        std = torch.as_tensor(
            self.normalization.state_std,
            device=self.device,
            dtype=torch.float32,
        )
        accepted: list[np.ndarray] = []
        proposed = 0
        while len(accepted) < count and proposed < max_proposals:
            remaining = count - len(accepted)
            proposal_count = min(max(remaining * 4, 8), max_proposals - proposed)
            physical = np.repeat(
                nominal_attacker[None], proposal_count, axis=0
            ).astype(np.float64, copy=True)
            unit_time = np.linspace(0.0, 1.0, self.horizon, dtype=np.float64)
            for index in range(proposal_count):
                onset = float(rng.uniform(0.05, 0.35))
                duration = float(rng.uniform(0.35, 0.75))
                phase = np.clip((unit_time - onset) / duration, 0.0, 1.0)
                smooth = phase * phase * (3.0 - 2.0 * phase)
                if risk_type == "hard-brake":
                    retained_speed = float(rng.uniform(0.15, 0.75))
                    physical[index, :, 2] *= 1.0 - (
                        (1.0 - retained_speed) * smooth
                    )
                    physical[index, :, 3] += float(rng.normal(0.0, 0.015)) * (
                        np.sin(np.pi * phase)
                    )
                else:
                    midpoint = min(self.horizon - 1, self.horizon // 2)
                    lateral_gap = nominal_ego[midpoint, 1] - nominal_attacker[
                        midpoint, 1
                    ]
                    direction = float(np.sign(lateral_gap))
                    if direction == 0.0:
                        direction = -1.0 if rng.random() < 0.5 else 1.0
                    yaw_excursion = float(rng.uniform(0.02, 0.16))
                    physical[index, :, 3] += (
                        direction * yaw_excursion * np.sin(np.pi * phase)
                    )
                    speed_scale = float(rng.uniform(0.75, 1.05))
                    physical[index, :, 2] *= 1.0 + (
                        (speed_scale - 1.0) * smooth
                    )
            proposed += proposal_count
            model_states = (
                torch.as_tensor(physical, device=self.device, dtype=torch.float32)
                - mean
            ) / std
            projected = self.project_model_attacks(scene_id, model_states)
            executable = self.executable_model_attack_mask(scene_id, projected)
            for candidate in projected[executable]:
                accepted.append(self.decode_attack(scene_id, candidate))
                if len(accepted) == count:
                    break
        return DirectRandomCandidateBatch(
            states=tuple(accepted),
            proposed_count=proposed,
            rejected_preexecution=proposed - len(accepted),
        )

    def _assert_same_anchor(
        self, expected: SceneObservation, observed: SceneObservation
    ) -> float:
        differences = [
            np.max(np.abs(expected.ego_history - observed.ego_history)),
            np.max(np.abs(expected.adversary_history - observed.adversary_history)),
            np.max(np.abs(expected.frame_origin - observed.frame_origin)),
            abs(float(wrap_angle(expected.frame_yaw - observed.frame_yaw))),
        ]
        maximum = float(max(differences))
        if maximum > self.replay_tolerance:
            raise RuntimeError(
                "planner-specific MetaDrive attack reset drifted from its nominal anchor: "
                f"{maximum} > {self.replay_tolerance}"
            )
        return maximum

    def _semantic_mode(
        self,
        request: AttackExecutionRequest,
        trace: EpisodeTrace,
        collision_time: int,
    ) -> int:
        trace_index = collision_time + 1
        ego = trace.ego.states[trace_index]
        attacker = trace.observed_adversary.states[trace_index]
        relative = attacker[:2] - ego[:2]
        longitudinal = relative[0] * np.cos(ego[3]) + relative[1] * np.sin(ego[3])
        lateral = -relative[0] * np.sin(ego[3]) + relative[1] * np.cos(ego[3])
        half_length = 0.5 * (trace.ego.length + trace.observed_adversary.length)
        half_width = 0.5 * (trace.ego.width + trace.observed_adversary.width)
        sector = int(
            np.argmax(
                (
                    longitudinal / half_length,
                    -longitudinal / half_length,
                    lateral / half_width,
                    -lateral / half_width,
                )
            )
        )
        time_bin = min(
            collision_time * len(TIME_BINS) // self.horizon,
            len(TIME_BINS) - 1,
        )
        risk = self.risk_type_names.index(request.risk_type)
        return risk * len(CONTACT_SECTORS) * len(TIME_BINS) + sector * len(
            TIME_BINS
        ) + time_bin

    def execute_attacks(
        self, planner: Any, requests: Sequence[AttackExecutionRequest]
    ) -> Sequence[VerifiedAttackResult]:
        self._require_planner(planner)
        results: list[VerifiedAttackResult] = []
        for ordinal, request in enumerate(requests):
            if request.scene_id not in self._scene_index_by_id:
                raise ValueError("attack request references an unknown scene")
            if request.risk_type not in self.risk_type_names:
                raise ValueError("attack request references an unknown risk type")
            anchor = self._anchor(request.scene_id)
            observation = self._reset(
                request.scene_id,
                risk_type=request.risk_type,
                nonce=f"v33_attack_{ordinal}_{request.candidate_id}",
            )
            replay_drift = self._assert_same_anchor(anchor.observation, observation)
            states = np.asarray(request.states, dtype=np.float64)
            candidate = CandidateTrajectory(
                trajectory=VehicleTrajectory(states, dt=observation.dt),
                risk_type=request.risk_type,
                index=ordinal,
            )
            _, done = self.simulator.execute(candidate, steps=self.horizon)
            if not done:
                raise RuntimeError("attacked MetaDrive rollout did not reach its horizon")
            trace = self.simulator.trace()
            evidence = extract_native_failure_evidence(
                trace,
                trace_start_index=0,
                response_horizon=self.horizon,
                role="attacked",
            )
            control = self._matched_control_failure_evidence(anchor)
            complete = bool(
                evidence.evidence_complete
                and control.evidence_complete
                and evidence.label_mask[0]
                and control.label_mask[0]
            )
            invalid = bool(trace.invalid_attack or not complete)
            collision = bool(
                complete
                and evidence.labels[0] > 0.5
                and not (control.labels[0] > 0.5)
                and not invalid
            )
            collision_time = int(evidence.label_time_indices[0])
            semantic_mode = (
                self._semantic_mode(request, trace, collision_time)
                if collision
                else None
            )
            offroad = bool(
                evidence.label_mask[1]
                and evidence.labels[1] > 0.5
                and not invalid
            )
            native_reasons = (
                []
                if not isinstance(trace.event_evidence, Mapping)
                else list(trace.event_evidence.get("invalid_attack_reasons", []))
            )
            invalid, semantic_mode, native_reasons, withdrawn_mode = (
                apply_offroad_discovery_rule(
                    invalid_attack=invalid,
                    semantic_mode=semantic_mode,
                    offroad=offroad,
                    reasons=native_reasons,
                )
            )
            results.append(
                VerifiedAttackResult(
                    candidate_id=request.candidate_id,
                    scene_id=request.scene_id,
                    collision=collision,
                    semantic_mode=semantic_mode,
                    invalid_attack=invalid,
                    offroad=offroad,
                    simulator_steps=max(1, trace.ego.horizon - 1),
                    metadata={
                        # Keep observability label-scoped.  ``evidence_complete``
                        # establishes that the native event ledger itself is
                        # usable; an individual label may still be unknown (for
                        # example, an off-road event that predates the response
                        # anchor).  The comparison layer must therefore never
                        # turn an unknown off-road label into ``offroad=False``
                        # or discard otherwise sound collision evidence.
                        "native_failure_label_order": list(PHASE2_FAILURE_TYPES),
                        "native_event_evidence_complete": evidence.evidence_complete,
                        "native_event_evidence_sha256": (
                            evidence.event_evidence_sha256
                        ),
                        "native_failure_label_mask": evidence.label_mask.tolist(),
                        "native_failure_label_sources": list(
                            evidence.label_sources
                        ),
                        "native_failure_gap_reasons": list(evidence.gap_reasons),
                        "matched_control_event_evidence_complete": (
                            control.evidence_complete
                        ),
                        "matched_control_event_evidence_sha256": (
                            control.event_evidence_sha256
                        ),
                        "matched_control_failure_label_mask": (
                            control.label_mask.tolist()
                        ),
                        "matched_control_failure_label_sources": list(
                            control.label_sources
                        ),
                        "matched_control_failure_gap_reasons": list(
                            control.gap_reasons
                        ),
                        "native_invalid_attack_reasons": list(native_reasons),
                        "native_semantic_mode_before_invalidation": withdrawn_mode,
                        # A planner forced into a bystander is a failure to
                        # report, never a reason to reject the attack.
                        "native_ego_third_party_contacts": [
                            dict(item)
                            for item in ego_third_party_contacts(trace.event_evidence)
                        ],
                        # The same read on the un-attacked episode. A forced
                        # failure is a bystander contact the attack introduced,
                        # so a contact already present here is scenario
                        # behaviour and must not be credited to the attack.
                        "matched_control_ego_third_party_contacts": [
                            dict(item)
                            for item in ego_third_party_contacts(
                                self._matched_control(anchor).event_evidence
                            )
                        ],
                        "matched_control_collision": bool(control.labels[0] > 0.5),
                        "replay_anchor_max_abs_drift": replay_drift,
                        "predictions_used_as_labels": False,
                    },
                )
            )
        return tuple(results)

    def close(self) -> None:
        closer = getattr(self.environment, "close", None)
        if callable(closer):
            closer()


def runtime_view_identity(
    *, view_manifest_sha256: str, scene_index_by_id: Mapping[str, int]
) -> str:
    """Return the selected runtime-view identity without opening scene content."""

    return canonical_sha256(
        {
            "schema": "worldflowtest.v33_metadrive_validation_view_v1",
            "view_manifest_sha256": view_manifest_sha256,
            "scene_index_by_id": dict(scene_index_by_id),
        }
    )


__all__ = [
    "MetaDriveBlackBoxPlanner",
    "MetaDrivePlannerValidationAdapter",
    "runtime_view_identity",
]
