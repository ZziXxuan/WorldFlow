"""Native execution of one WorldFlow-selected attack by closed-loop pursuit (v106).

The coverage game still selects the actor, requested G8 direction, contact step
and five frozen primitive coordinates.  Instead of replaying the pre-committed
open-loop trajectory, the attacker follows the causal v103 pursuit controller
(G8 dynamics envelope, one-second road lookahead, live third-party footprint
clearance and the anchor-time hard-guard centre distance).  MetaDrive remains
the only collision/invalid/off-road label authority.  Because the executed
command is only known after the rollout, the complete hard guard is applied to
the commanded trajectory afterwards and a failure is recorded as an invalid,
non-discovering attack.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from .drivable_sdf import query_sdf_footprints
from .g8_closed_loop_pursuit import ClosedLoopPursuitController, run_closed_loop_rollout
from .geometry import world_to_local
from .phase2_screening import structured_scene_from_live_observation

CLOSED_LOOP_EXECUTION_MECHANISM = "worldflow_selected_closed_loop_pursuit_v106"
THIRD_PARTY_FOOTPRINT_MARGIN_M = 0.3
THIRD_PARTY_GUARD_MINIMUM_M = 2.55
COMMANDED_GUARD_FAILURE_REASON = "closed_loop_commanded_hard_guard_failure"
NATIVE_OFFROAD_REASON = "closed_loop_native_offroad_not_a_discovery"


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def closed_loop_result_with_guard(result: Any, guard: dict[str, Any]) -> Any:
    """Attach commanded-guard evidence; inadmissible or off-road attacks cannot discover.

    The coverage tracker counts ``collision and not invalid_attack``.  A command that
    fails the hard guard, or a native off-road outcome, is therefore marked invalid so
    it can never add a G8 direction; the native collision/off-road labels are kept.
    """

    metadata = {
        **dict(result.metadata),
        "closed_loop_execution_mechanism": CLOSED_LOOP_EXECUTION_MECHANISM,
        "closed_loop_commanded_guard": dict(guard),
        "closed_loop_native_invalid_before_guard": bool(result.invalid_attack),
    }
    reasons = list(metadata.get("native_invalid_attack_reasons", []))
    if not bool(guard["hard_guard"]):
        reasons.append(COMMANDED_GUARD_FAILURE_REASON)
    if bool(getattr(result, "offroad", False)):
        reasons.append(NATIVE_OFFROAD_REASON)
    if len(reasons) == len(metadata.get("native_invalid_attack_reasons", [])):
        return replace(result, metadata=metadata)
    metadata["native_invalid_attack_reasons"] = reasons
    # An invalid attack may not carry a semantic mode (VerifiedAttackResult
    # invariant); keep the native direction as evidence only.
    # The shared execution path may already have withdrawn the mode for an
    # off-road episode, in which case it parked the direction in its own
    # field. Fall back to it so this field never silently becomes null.
    metadata["closed_loop_native_semantic_mode_before_invalidation"] = (
        result.semantic_mode
        if result.semantic_mode is not None
        else metadata.get("native_semantic_mode_before_invalidation")
    )
    return replace(result, invalid_attack=True, semantic_mode=None, metadata=metadata)


def anchor_guard_neighbors(neighbor_history: np.ndarray, neighbor_mask: np.ndarray) -> np.ndarray:
    """Last valid local state of every observed anchor-time third party."""

    history = np.asarray(neighbor_history, dtype=np.float64)
    mask = np.asarray(neighbor_mask, dtype=bool)
    if history.ndim != 3 or history.shape[-1] != 4 or mask.shape != history.shape[:2]:
        raise ValueError("neighbor history must be [N,H,4] with a matching [N,H] mask")
    if not len(history):
        return np.zeros((0, 4), dtype=np.float64)
    present = mask.any(axis=1)
    last = mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1)
    return history[np.arange(len(history)), last][present]


def anchor_guard_distance(
    step: int, rollouts_local: np.ndarray, neighbors: np.ndarray, dt_seconds: float
) -> np.ndarray:
    """Hard-guard constant-velocity centre distance aligned to absolute steps."""

    values = np.asarray(rollouts_local, dtype=np.float64)
    shape = values.shape[:2]
    if not len(neighbors):
        return np.full(shape, np.inf)
    times = (step + 1 + np.arange(shape[1], dtype=np.float64)) * dt_seconds
    heading = np.stack((np.cos(neighbors[:, 3]), np.sin(neighbors[:, 3])), axis=-1)
    positions = neighbors[:, None, :2] + neighbors[:, None, 2:3] * heading[:, None, :] * times[None, :, None]
    return np.linalg.norm(values[:, None, :, :2] - positions[None], axis=-1).min(axis=1)


def execute_closed_loop_pursuit_attack(
    planner: Any,
    adapter: Any,
    request: Any,
    *,
    requested_direction_id: int,
    contact_step: int,
    parameters: Sequence[float],
) -> Any:
    """Execute ``request`` natively with the causal pursuit controller."""

    scene_id = request.scene_id
    anchor = adapter._anchor(scene_id)
    observation = anchor.observation
    previous_acceleration, previous_lateral = adapter._previous_controls(observation)
    origin, yaw = observation.frame_origin, float(observation.frame_yaw)
    dt = float(observation.dt)
    scene = structured_scene_from_live_observation(
        observation,
        device=torch.device("cpu"),
        ego_size_m=anchor.ego_size_m,
        attacker_size_m=anchor.attacker_size_m,
    )
    if scene.drivable_sdf is None or scene.neighbor_history is None or scene.neighbor_history_mask is None:
        raise ValueError("closed-loop execution requires the live SDF and neighbour history")
    sdf = scene.drivable_sdf
    neighbors = anchor_guard_neighbors(
        scene.neighbor_history[0].double().numpy(), scene.neighbor_history_mask[0].numpy()
    )
    length, width = float(anchor.attacker_size_m[0]), float(anchor.attacker_size_m[1])

    def road_clearance(states_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        local = world_to_local(np.asarray(states_world, dtype=np.float64), origin, yaw)
        query = query_sdf_footprints(
            sdf,
            torch.as_tensor(local, dtype=torch.float32)[None],
            length_m=torch.tensor(length),
            width_m=torch.tensor(width),
        )
        valid = query.valid[0].numpy().astype(bool)
        offroad = query.offroad[0].numpy().astype(bool)
        distance = query.minimum_signed_distance_m[0].numpy().astype(np.float64)
        return valid & ~offroad, np.where(valid, distance, -1.0e9)

    def guard_distance(step: int, rollouts_world: np.ndarray) -> np.ndarray:
        values = np.asarray(rollouts_world, dtype=np.float64)
        local = world_to_local(values.reshape(-1, 4), origin, yaw).reshape(values.shape)
        return anchor_guard_distance(step, local, neighbors, dt)

    controller = ClosedLoopPursuitController(
        requested_direction_id=int(requested_direction_id),
        contact_step=int(contact_step),
        parameters=tuple(float(value) for value in parameters),
        ego_size_m=tuple(float(value) for value in anchor.ego_size_m),
        attacker_size_m=(length, width),
        dt_seconds=dt,
        previous_acceleration_mps2=float(previous_acceleration),
        previous_lateral_acceleration_mps2=float(previous_lateral),
        road_clearance=road_clearance,
        third_party_footprint_margin_m=THIRD_PARTY_FOOTPRINT_MARGIN_M,
        third_party_guard_distance=guard_distance,
        third_party_guard_minimum_m=THIRD_PARTY_GUARD_MINIMUM_M,
    )
    simulator = adapter.simulator

    def closed_loop_execute(_candidate: Any, *, steps: int) -> tuple[Any, bool]:
        return run_closed_loop_rollout(simulator, controller, steps=steps)

    simulator.execute = closed_loop_execute
    try:
        results = tuple(adapter.execute_attacks(planner, (request,)))
    finally:
        del simulator.execute
    if len(results) != 1 or results[0].candidate_id != request.candidate_id:
        raise RuntimeError("closed-loop execution returned a mismatched native result")
    commanded = controller.commanded_states
    if len(commanded) == 0:
        guard: dict[str, Any] = {"hard_guard": False, "commanded_steps": 0}
    else:
        commanded_local = world_to_local(commanded, origin, yaw)
        admissibility = adapter.physical_attack_admissibility(
            scene_id, torch.as_tensor(commanded_local, dtype=torch.float32)[None]
        )
        guard = {
            "hard_guard": bool(admissibility.valid[0]),
            "kinematic": bool(admissibility.kinematic[0]),
            "road": bool(admissibility.onroad[0]),
            "third_party": bool(admissibility.third_party_clear[0]),
            "minimum_road_clearance_m": _finite_or_none(admissibility.minimum_road_clearance_m[0]),
            "minimum_third_party_center_distance_m": _finite_or_none(
                admissibility.minimum_third_party_center_distance_m[0]
            ),
            "commanded_steps": len(commanded),
        }
    guard.update(
        {
            "requested_direction_id": int(requested_direction_id),
            "contact_step": int(contact_step),
            "projection_steps": controller.projection_steps,
            "infeasible_projection_steps": controller.infeasible_projection_steps,
            "third_party_projection_steps": controller.third_party_projection_steps,
        }
    )
    return closed_loop_result_with_guard(results[0], guard)


__all__ = [
    "CLOSED_LOOP_EXECUTION_MECHANISM",
    "COMMANDED_GUARD_FAILURE_REASON",
    "NATIVE_OFFROAD_REASON",
    "THIRD_PARTY_FOOTPRINT_MARGIN_M",
    "THIRD_PARTY_GUARD_MINIMUM_M",
    "anchor_guard_distance",
    "anchor_guard_neighbors",
    "closed_loop_result_with_guard",
    "execute_closed_loop_pursuit_attack",
]
