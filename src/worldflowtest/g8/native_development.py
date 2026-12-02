"""Development-only bridge from WorldFlow-G8 to native MetaDrive.

The bridge keeps the G8 network in physical ego-local coordinates. It does
not reuse the legacy v33 normalization or semantic-mode taxonomy: native
MetaDrive supplies the collision event, and the first native contact is then
mapped to exactly one of the eight G8 directions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..drivable_sdf import query_sdf_footprints
from ..geometry import world_to_local
from ..gpu_feasibility import GPUFeasibilityConfig, evaluate_anchored_gpu_feasibility
from ..interaction_validity import constant_velocity_third_party_min_distance
from ..phase2_screening import structured_scene_from_live_observation
from ..simulators.fixed_domain_validation import (
    FixedDomainMetaDrivePlannerValidationAdapter,
)
from ..types import EpisodeTrace, SceneObservation
from ..validation_api import (
    AttackExecutionRequest,
    NominalProbeResult,
    VerifiedAttackResult,
)
from .collision_geometry import g8_direction_from_local_relative
from .model import G8WorldContext, PlannerConditionedWorldFlowG8

# A wheeled attacker may not pivot: heading change is bounded by distance
# travelled. Separate yaw-rate and lateral-acceleration bounds admit a
# near-stationary pivot, so the G8 attack guard also bounds curvature.
G8_ATTACK_MINIMUM_TURNING_RADIUS_M = 5.0


@dataclass(frozen=True)
class G8NativeScene:
    """One live physical scene encoded for G8 candidate generation."""

    context: G8WorldContext
    ego_size_m: Tensor
    attacker_size_m: Tensor


@dataclass(frozen=True)
class G8NativeAnchorBundle:
    """One main-process anchor and its immutable matched-control evidence."""

    scene_id: str
    observation: SceneObservation
    control_trace: EpisodeTrace


@dataclass(frozen=True)
class G8NativeAdmissibility:
    """Outcome-blind native pre-execution diagnostics for physical candidates."""

    valid: Tensor
    kinematic: Tensor
    onroad: Tensor
    third_party_clear: Tensor
    minimum_road_clearance_m: Tensor
    minimum_third_party_center_distance_m: Tensor


class G8FixedDomainMetaDriveDevelopmentAdapter(
    FixedDomainMetaDrivePlannerValidationAdapter
):
    """Fixed-Waymo IDM adapter with physical G8 inputs and eight directions."""

    _g8_executed_attack_traces: dict[str, EpisodeTrace]
    _g8_minimum_nominal_horizon_steps: int | None = None

    def enable_g8_variable_nominal_horizon(self, minimum_steps: int) -> None:
        """Accept an early terminal nominal trace only above a fixed minimum."""

        if (
            isinstance(minimum_steps, bool)
            or minimum_steps <= 0
            or minimum_steps > self.horizon
        ):
            raise ValueError("G8 minimum nominal horizon must lie in [1,horizon]")
        self._g8_minimum_nominal_horizon_steps = minimum_steps

    def materialize_matched_control(
        self, planner: Any, scene_id: str
    ) -> NominalProbeResult:
        """Materialize a variable-length development control when enabled.

        The inherited adapter remains unchanged for every historical caller.
        G21 explicitly opts into this method and still rejects probes shorter
        than its configured minimum horizon.
        """

        minimum = self._g8_minimum_nominal_horizon_steps
        if minimum is None:
            return super().materialize_matched_control(planner, scene_id)
        self._require_planner(planner)
        expected = self._anchor(scene_id)
        if expected.control_trace is not None:
            raise ValueError("scene already has matched nominal-control evidence")
        attempts = int(getattr(self, "maximum_anchor_reset_attempts", 1))
        errors: list[str] = []
        for attempt in range(1, attempts + 1):
            try:
                observed = self._reset(
                    scene_id,
                    risk_type="no_attack",
                    nonce=f"g21_variable_control_{scene_id}_{attempt}",
                )
                replay_drift = self._assert_same_anchor(
                    expected.observation, observed
                )
                _, done = self.simulator.execute_control(steps=self.horizon)
                if not done:
                    raise RuntimeError("G21 nominal control did not terminate")
                trace = self.simulator.trace()
                observed_horizon = min(self.horizon, trace.ego.horizon - 1)
                if observed_horizon < minimum:
                    raise RuntimeError(
                        "G21 nominal control is shorter than the minimum horizon"
                    )
                physical_probe = world_to_local(
                    trace.ego.states[1 : observed_horizon + 1],
                    np.asarray(
                        expected.observation.frame_origin, dtype=np.float64
                    ),
                    float(expected.observation.frame_yaw),
                )
            except (RuntimeError, TypeError, ValueError) as error:
                errors.append(f"attempt={attempt}:{type(error).__name__}:{error}")
                try:
                    self.simulator.discard_unexecuted_evaluation_trace()
                except RuntimeError:
                    pass
                continue
            self._anchors[scene_id] = replace(expected, control_trace=trace)
            return NominalProbeResult(
                scene_id=scene_id,
                states=physical_probe,
                simulator_rollout_executed=True,
                metadata={
                    "native_control": True,
                    "lazy_matched_control": True,
                    "variable_nominal_horizon": True,
                    "requested_horizon": self.horizon,
                    "observed_horizon": observed_horizon,
                    "minimum_horizon": minimum,
                    "attempt": attempt,
                    "anchor_replay_max_abs_drift": replay_drift,
                    "attack_selection_outcomes_used": False,
                },
            )
        raise RuntimeError(
            "G21 variable matched-control materialization failed: "
            + " | ".join(errors)
        )

    def enable_g8_attack_trace_capture(self) -> None:
        """Enable bounded, explicit capture of subsequently executed traces."""

        self._g8_executed_attack_traces: dict[str, EpisodeTrace] = {}

    def _record_executed_attack_trace(
        self,
        request: AttackExecutionRequest,
        observation: SceneObservation,
        trace: EpisodeTrace,
    ) -> None:
        del observation
        if not hasattr(self, "_g8_executed_attack_traces"):
            return
        storage = self._g8_executed_attack_traces
        if request.candidate_id in storage:
            raise RuntimeError("duplicate captured G8 candidate id")
        storage[request.candidate_id] = trace

    def execute_attacks(
        self, planner: Any, requests: Sequence[AttackExecutionRequest]
    ) -> Sequence[VerifiedAttackResult]:
        """Capture traces only in this development subclass when enabled.

        The shared validation adapter remains byte-identical to its frozen
        protocols. Capture mode executes one request at a time so the native
        simulator's current trace belongs unambiguously to that request.
        """

        if not hasattr(self, "_g8_executed_attack_traces"):
            return super().execute_attacks(planner, requests)
        results: list[VerifiedAttackResult] = []
        for request in requests:
            current = tuple(super().execute_attacks(planner, (request,)))
            if len(current) != 1 or current[0].candidate_id != request.candidate_id:
                raise RuntimeError("G8 native trace capture received a mismatched result")
            self._record_executed_attack_trace(
                request,
                self._anchor(request.scene_id).observation,
                self.simulator.trace(),
            )
            results.append(current[0])
        return tuple(results)

    def take_g8_executed_attack_trace(self, candidate_id: str) -> EpisodeTrace:
        """Consume exactly one captured native trace without retaining history."""

        if not hasattr(self, "_g8_executed_attack_traces"):
            raise RuntimeError("G8 attack trace capture is not enabled")
        storage = self._g8_executed_attack_traces
        try:
            return storage.pop(candidate_id)
        except KeyError as error:
            raise RuntimeError("requested G8 attack trace was not captured") from error

    def g8_anchor_observation(self, scene_id: str) -> SceneObservation:
        """Expose the immutable physical anchor for process-worker binding."""

        return self._anchor(scene_id).observation

    def g8_anchor_bundle(self, scene_id: str) -> G8NativeAnchorBundle:
        """Freeze the exact main-process anchor and matched control for workers."""

        anchor = self._anchor(scene_id)
        if anchor.control_trace is None:
            raise RuntimeError("G8 anchor bundle requires matched-control evidence")
        return G8NativeAnchorBundle(
            scene_id=scene_id,
            observation=anchor.observation,
            control_trace=anchor.control_trace,
        )

    def install_g8_anchor_bundle(self, bundle: G8NativeAnchorBundle) -> float:
        """Attach shared control evidence after verifying a worker-local anchor."""

        if bundle.scene_id not in set(self.scene_ids()):
            raise ValueError("G8 anchor bundle references an unknown scene")
        anchor = self._anchor(bundle.scene_id)
        drift = self._assert_same_anchor(bundle.observation, anchor.observation)
        if bundle.control_trace.scene_id != bundle.scene_id:
            raise ValueError("G8 anchor bundle control trace has a different scene")
        self._anchors[bundle.scene_id] = replace(
            anchor, control_trace=bundle.control_trace
        )
        return drift

    def assert_g8_anchor_matches(
        self, scene_id: str, expected: SceneObservation
    ) -> float:
        """Bind a worker-local reset to the exact candidate-generation anchor."""

        return self._assert_same_anchor(expected, self._anchor(scene_id).observation)

    def encode_g8_scene(
        self,
        model: PlannerConditionedWorldFlowG8,
        scene_id: str,
        planner_probe: NominalProbeResult,
    ) -> G8NativeScene:
        """Encode one cached live anchor plus its native nominal response."""

        if planner_probe.scene_id != scene_id:
            raise ValueError("G8 planner probe and live scene differ")
        raw_probe = np.asarray(planner_probe.states, dtype=np.float32)
        minimum = self._g8_minimum_nominal_horizon_steps or self.horizon
        if (
            raw_probe.ndim != 2
            or raw_probe.shape[1] != 4
            or not minimum <= len(raw_probe) <= self.horizon
            or not np.isfinite(raw_probe).all()
        ):
            raise ValueError("G8 planner probe must be finite physical [L,4]")
        observed_horizon = len(raw_probe)
        probe = np.empty((self.horizon, 4), dtype=np.float32)
        probe[:observed_horizon] = raw_probe
        probe[observed_horizon:] = raw_probe[-1]
        probe_mask = torch.arange(self.horizon, device=self.device)[None] < observed_horizon
        anchor = self._anchor(scene_id)
        scene = structured_scene_from_live_observation(
            anchor.observation,
            device=self.device,
            ego_size_m=anchor.ego_size_m,
            attacker_size_m=anchor.attacker_size_m,
        )
        required = (
            scene.ego_history_mask,
            scene.attacker_history_mask,
            scene.neighbor_history_mask,
            scene.map_mask,
            scene.drivable_sdf,
            scene.ego_size_m,
            scene.attacker_size_m,
        )
        if any(value is None for value in required):
            raise ValueError("live G8 scene lacks masks, sizes, or drivable SDF")
        assert scene.ego_history_mask is not None
        assert scene.attacker_history_mask is not None
        assert scene.neighbor_history_mask is not None
        assert scene.map_mask is not None
        assert scene.drivable_sdf is not None
        assert scene.ego_size_m is not None
        assert scene.attacker_size_m is not None
        context = model.encode_context(
            ego_history=scene.ego_history.float(),
            attacker_history=scene.attacker_history.float(),
            neighbor_history=scene.neighbor_history.float(),
            map_context=scene.map_context.float(),
            planner_probe=torch.as_tensor(
                probe, device=self.device, dtype=torch.float32
            )[None],
            ego_history_mask=scene.ego_history_mask,
            attacker_history_mask=scene.attacker_history_mask,
            neighbor_history_mask=scene.neighbor_history_mask,
            map_mask=scene.map_mask,
            planner_probe_mask=probe_mask,
            drivable_sdf_grid=scene.drivable_sdf.grid[:, 0].float(),
            drivable_grid_origin_xy=scene.drivable_sdf.origin_xy.float(),
            drivable_grid_resolution_m=scene.drivable_sdf.resolution_m.float(),
            drivable_geometry_valid=scene.drivable_sdf.geometry_valid,
        )
        return G8NativeScene(
            context=context,
            ego_size_m=scene.ego_size_m.float(),
            attacker_size_m=scene.attacker_size_m.float(),
        )

    def physical_attack_executable_mask(
        self, scene_id: str, physical_states: Tensor
    ) -> Tensor:
        """Apply the existing outcome-blind hard guard without reprojection."""

        return self.physical_attack_admissibility(scene_id, physical_states).valid

    def physical_attack_admissibility(
        self, scene_id: str, physical_states: Tensor
    ) -> G8NativeAdmissibility:
        """Return every component of the existing native hard guard."""

        if (
            physical_states.ndim != 3
            or physical_states.shape[-1] != 4
            or not 0 < physical_states.shape[1] <= self.horizon
        ):
            raise ValueError(
                "physical G8 attack bank must have shape [K,T,4] with T <= adapter horizon"
            )
        if not torch.isfinite(physical_states).all():
            raise ValueError("physical G8 attack bank contains non-finite values")
        anchor = self._anchor(scene_id)
        current = torch.as_tensor(
            anchor.observation.adversary_history[-1],
            device=physical_states.device,
            dtype=torch.float32,
        )
        previous_acceleration, previous_lateral = self._previous_controls(
            anchor.observation
        )
        kinematic_result = evaluate_anchored_gpu_feasibility(
            physical_states.float()[None],
            anchor.observation.dt,
            anchor_states=current,
            previous_acceleration_mps2=previous_acceleration,
            previous_lateral_acceleration_mps2=previous_lateral,
            config=GPUFeasibilityConfig(
                minimum_turning_radius_m=G8_ATTACK_MINIMUM_TURNING_RADIUS_M
            ),
        )
        kinematic = kinematic_result.valid[0]
        dump_path = __import__("os").environ.get("WF_ADMISSIBILITY_DUMP")
        if dump_path:
            # Observation-only kinematic rule dump (default off); does not affect admission.
            import json as _json
            rules = {
                name: getattr(kinematic_result, f"{name}_valid")[0].detach().cpu().tolist()
                for name in ("speed", "acceleration", "jerk", "yaw_rate",
                             "lateral_acceleration", "lateral_jerk", "curvature")
            }
            with open(dump_path, "a", encoding="utf-8") as handle:
                handle.write(_json.dumps({
                    "scene_id": scene_id, "dt": float(anchor.observation.dt),
                    "anchor_state": current.detach().cpu().tolist(),
                    "adversary_history_tail": [list(map(float, row)) for row in anchor.observation.adversary_history[-6:]],
                    "previous_acceleration_mps2": float(previous_acceleration),
                    "previous_lateral_acceleration_mps2": float(previous_lateral),
                    "rules": rules,
                    "states": physical_states.detach().float().cpu().tolist(),
                }) + "\n")
        scene = structured_scene_from_live_observation(
            anchor.observation,
            device=physical_states.device,
            ego_size_m=anchor.ego_size_m,
            attacker_size_m=anchor.attacker_size_m,
        )
        if scene.drivable_sdf is None or scene.neighbor_history_mask is None:
            raise ValueError("live G8 scene lacks SDF or neighbor validity evidence")
        road = query_sdf_footprints(
            scene.drivable_sdf,
            physical_states.float()[None],
            length_m=torch.tensor(
                anchor.attacker_size_m[0], device=physical_states.device
            ),
            width_m=torch.tensor(
                anchor.attacker_size_m[1], device=physical_states.device
            ),
        )
        onroad = (road.valid & ~road.offroad).all(dim=-1)[0]
        minimum_road = road.minimum_signed_distance_m.amin(dim=-1)[0]
        candidate_mask = torch.ones(
            (1, physical_states.shape[0], physical_states.shape[1]),
            dtype=torch.bool,
            device=physical_states.device,
        )
        third_party_distance = constant_velocity_third_party_min_distance(
            physical_states.float()[None],
            candidate_mask,
            scene.neighbor_history,
            scene.neighbor_history_mask,
            dt_seconds=anchor.observation.dt,
        )[0]
        third_party_clear = (
            third_party_distance >= self.minimum_third_party_center_distance_m
        )
        return G8NativeAdmissibility(
            valid=kinematic & onroad & third_party_clear,
            kinematic=kinematic,
            onroad=onroad,
            third_party_clear=third_party_clear,
            minimum_road_clearance_m=minimum_road,
            minimum_third_party_center_distance_m=third_party_distance,
        )

    def _semantic_mode(
        self,
        request: AttackExecutionRequest,
        trace: EpisodeTrace,
        collision_time: int,
    ) -> int:
        """Return the G8 direction at the first native collision timestep."""

        del request
        trace_index = collision_time + 1
        ego = np.asarray(trace.ego.states[trace_index], dtype=np.float64)
        attacker = np.asarray(
            trace.observed_adversary.states[trace_index], dtype=np.float64
        )
        relative = attacker[:2] - ego[:2]
        cosine = float(np.cos(ego[3]))
        sine = float(np.sin(ego[3]))
        longitudinal = (relative[0] * cosine + relative[1] * sine) / (
            0.5 * (trace.ego.length + trace.observed_adversary.length)
        )
        lateral = (-relative[0] * sine + relative[1] * cosine) / (
            0.5 * (trace.ego.width + trace.observed_adversary.width)
        )
        direction, _margin, _reliable = g8_direction_from_local_relative(
            torch.tensor(longitudinal, dtype=torch.float64),
            torch.tensor(lateral, dtype=torch.float64),
        )
        return int(direction.item())


__all__ = [
    "G8FixedDomainMetaDriveDevelopmentAdapter",
    "G8NativeAdmissibility",
    "G8NativeAnchorBundle",
    "G8NativeScene",
]
