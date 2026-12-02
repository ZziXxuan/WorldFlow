"""Opt-in MetaDrive 0.4.3 kinematic trajectory replay injector.

This module ports the narrow ``set_adv_info`` behavior found in the archived
``Diff/adv_gen_code`` traffic manager without importing or replacing that old
MetaDrive tree.  The selected tester remains a replay traffic participant; each
subsequent simulator step consumes one owned world-frame state and applies its
position, velocity, and heading through MetaDrive's vehicle API.

This is kinematic replay, not a tire/dynamics tracking controller.  Experiments
using it must describe that execution model and must not claim control-tracking
error or actuator dynamics that were never simulated.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from metadrive.policy.replay_policy import (  # type: ignore[import-untyped]
    ReplayTrafficParticipantPolicy,
)

from .legacy_cat import LegacyCatError, ego_to_world_candidate


class WorldFlowReplayTrajectoryPolicy(ReplayTrafficParticipantPolicy):
    """Replay policy with an explicit, replaceable WorldFlow trajectory queue."""

    def __init__(self, control_object: Any, track: Any, random_seed: int | None = None):
        super().__init__(control_object, track, random_seed=random_seed)
        self._worldflow_trajectory: deque[NDArray[np.float64]] = deque()

    def set_world_trajectory(self, trajectory: ArrayLike) -> None:
        states = np.asarray(trajectory, dtype=np.float64)
        if states.ndim != 2 or states.shape[0] < 1 or states.shape[1] != 4:
            raise ValueError(
                "world trajectory must have shape [T, 4] as [x,y,speed,yaw], "
                f"got {states.shape}"
            )
        if not np.all(np.isfinite(states)):
            raise ValueError("world trajectory contains NaN or infinity")
        if np.any(states[:, 2] < 0):
            raise ValueError("world trajectory speed must be non-negative")
        self._worldflow_trajectory = deque(row.copy() for row in states)

    @property
    def pending_worldflow_steps(self) -> int:
        return len(self._worldflow_trajectory)

    def act(self, *args: Any, **kwargs: Any) -> None:
        if not self._worldflow_trajectory:
            return super().act(*args, **kwargs)

        state = self._worldflow_trajectory.popleft()
        speed, yaw = float(state[2]), float(state[3])
        velocity = np.array(
            [speed * np.cos(yaw), speed * np.sin(yaw)], dtype=np.float64
        )
        # This intentionally matches the historical Diff manager's kinematic
        # replay order: position, world-frame velocity, then heading.
        self.control_object.set_position(state[:2])
        self.control_object.set_velocity(velocity, in_local_frame=False)
        self.control_object.set_heading_theta(yaw)
        return None


def _mapping_value(mapping: Any, identifier: str) -> Any | None:
    if not isinstance(mapping, dict):
        return None
    if identifier in mapping:
        return mapping[identifier]
    for key, value in mapping.items():
        if str(key) == identifier:
            return value
    return None


def inject(
    env: Any,
    adversary_id: str,
    candidate: ArrayLike,
    *,
    frame_origin: ArrayLike,
    frame_yaw: float,
) -> NDArray[np.float64]:
    """Queue an ego-local candidate on official MetaDrive 0.4.3.

    The callable matches ``--trajectory-injector module:function``.  It returns
    the owned world-frame ``[x,y,speed,yaw]`` copy for diagnostics.
    """

    if not isinstance(adversary_id, str) or not adversary_id.strip():
        raise ValueError("adversary_id must be a non-empty string")
    engine = getattr(env, "engine", None)
    manager = getattr(engine, "traffic_manager", None) if engine is not None else None
    if manager is None:
        raise LegacyCatError("MetaDrive traffic_manager is unavailable; reset the environment first")

    object_id = _mapping_value(
        getattr(manager, "_scenario_id_to_obj_id", None), adversary_id
    )
    if object_id is None:
        raise LegacyCatError(f"adversary track {adversary_id!r} is not spawned")
    vehicle = getattr(manager, "spawned_objects", {}).get(object_id)
    track = _mapping_value(getattr(manager, "current_traffic_data", None), adversary_id)
    if vehicle is None or track is None:
        raise LegacyCatError(
            f"cannot resolve vehicle/track for adversary {adversary_id!r}"
        )

    current_policy = manager.get_policy(object_id)
    if isinstance(current_policy, WorldFlowReplayTrajectoryPolicy):
        policy = current_policy
    else:
        if not isinstance(current_policy, ReplayTrafficParticipantPolicy):
            raise LegacyCatError(
                f"adversary {adversary_id!r} uses {type(current_policy).__name__}; "
                "restore it to ReplayTrafficParticipantPolicy before injection"
            )
        policy = manager.add_policy(
            object_id, WorldFlowReplayTrajectoryPolicy, vehicle, track
        )

    world = ego_to_world_candidate(candidate, frame_origin, frame_yaw)
    policy.set_world_trajectory(world)
    return world.copy()


__all__ = ["WorldFlowReplayTrajectoryPolicy", "inject"]
