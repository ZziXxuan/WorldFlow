"""Deterministic joint rollout for ordinary, non-tester background traffic.

The learned world model focuses on the VUT response.  Ordinary neighbors are
kept reactive with an IDM-like rule so they respond to both the predicted ego
and tester instead of following frozen log trajectories.  This module is a
controlled simulator component, not another learned contribution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import SceneObservation, VehicleTrajectory


@dataclass(frozen=True)
class ReactiveTrafficConfig:
    """IDM-style parameters for the lightweight neighbor rollout."""

    desired_speed_mps: float = 15.0
    minimum_gap_m: float = 2.0
    desired_headway_s: float = 1.3
    maximum_acceleration_mps2: float = 2.0
    comfortable_braking_mps2: float = 4.0
    acceleration_exponent: float = 4.0
    lane_interaction_width_m: float = 2.2


def rollout_reactive_neighbors(
    observation: SceneObservation,
    predicted_ego: VehicleTrajectory,
    adversary: VehicleTrajectory,
    *,
    config: ReactiveTrafficConfig | None = None,
) -> tuple[VehicleTrajectory, ...]:
    """Roll out IDM-like neighbors against predicted ego and tester trajectories.

    This is a causal time-step expansion: state ``k+1`` only depends on states at
    ``k``.  It is therefore not an algebraic ego/neighbor circular dependency.
    Inputs and outputs use the same ego-local ``[x, y, speed, yaw]`` convention.
    """

    cfg = config or ReactiveTrafficConfig()
    horizon = min(predicted_ego.horizon, adversary.horizon)
    if horizon < 1:
        return ()
    # Only the latest observed state initializes each neighbor.  All future
    # states below are generated causally and do not leak ground-truth futures.
    current = [history[-1].copy() for history in observation.neighbor_histories if len(history)]
    if not current:
        return ()
    states = np.zeros((len(current), horizon, 4), dtype=np.float64)
    states[:, 0] = np.asarray(current)
    dt = observation.dt
    for step in range(1, horizon):
        previous = states[:, step - 1].copy()
        # Each imagined step exposes neighbors to the predicted ego, candidate
        # tester, and the other reactive neighbors.  Hence neighbors are not
        # incorrectly assumed to react to the tester alone.
        actors = np.concatenate(
            (
                predicted_ego.states[step - 1 : step],
                adversary.states[step - 1 : step],
                previous,
            ),
            axis=0,
        )
        for index, vehicle in enumerate(previous):
            delta = actors[:, :2] - vehicle[:2]
            same_lane = np.abs(delta[:, 1]) < cfg.lane_interaction_width_m
            ahead = (delta[:, 0] > 1e-6) & same_lane
            ahead[index + 2] = False
            # Free-road acceleration is reduced by the nearest same-lane leader
            # according to the standard IDM desired-gap structure.
            acceleration = cfg.maximum_acceleration_mps2 * (
                1.0
                - (vehicle[2] / max(cfg.desired_speed_mps, 1e-6))
                ** cfg.acceleration_exponent
            )
            if np.any(ahead):
                leader_index = int(np.flatnonzero(ahead)[np.argmin(delta[ahead, 0])])
                gap = max(float(delta[leader_index, 0]) - 4.8, 0.1)
                relative_speed = vehicle[2] - actors[leader_index, 2]
                desired_gap = cfg.minimum_gap_m + max(
                    0.0,
                    vehicle[2] * cfg.desired_headway_s
                    + vehicle[2]
                    * relative_speed
                    / (
                        2.0
                        * np.sqrt(
                            cfg.maximum_acceleration_mps2
                            * cfg.comfortable_braking_mps2
                        )
                    ),
                )
                acceleration -= cfg.maximum_acceleration_mps2 * (desired_gap / gap) ** 2
            acceleration = float(
                np.clip(
                    acceleration,
                    -cfg.comfortable_braking_mps2,
                    cfg.maximum_acceleration_mps2,
                )
            )
            speed = max(0.0, float(vehicle[2]) + acceleration * dt)
            yaw = float(vehicle[3])
            states[index, step] = (
                vehicle[0] + speed * np.cos(yaw) * dt,
                vehicle[1] + speed * np.sin(yaw) * dt,
                speed,
                yaw,
            )
    return tuple(VehicleTrajectory(value, dt=dt) for value in states)
