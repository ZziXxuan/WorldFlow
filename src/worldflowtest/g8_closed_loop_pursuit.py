"""Closed-loop state-feedback G8 pursuit attacker (v102, development only).

The v101 audit showed that pre-committed open-loop primitives rarely even touch
the native nominal ego and are mostly evaded when they do.  This mechanism
replaces the pre-committed trajectory with a causal controller: before every
native transition it reads the current simulator ego and attacker states,
predicts the ego pose at the requested contact time with a constant-turn-rate
model, and steers the attacker toward the requested G8 contact sector.  The
five frozen primitive coordinates only parameterize onset, urgency, gains and
contact depth; nothing is learned.

Controls are limited by the same ``G8DynamicsConfig`` envelope used by the Flow
decoder (stricter than the kinematic hard guard).  v103 optionally adds causal
third-party constraints to the same one-second lookahead projection: oriented
footprint clearance to constant-velocity extrapolations of the currently
observed non-ego neighbours, and the anchor-time hard-guard centre distance.  Native execution remains
kinematic replay of the commanded states, and all labels still come from the
unchanged MetaDrive native evidence pipeline.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .g8.dynamics import G8DynamicsConfig

CLOSED_LOOP_PURSUIT_MECHANISM = "closed_loop_state_feedback_pursuit_v102"
PURSUIT_PARAMETER_MEANING = (
    "onset_fraction_of_half_contact_time",
    "time_to_go_scale",
    "heading_gain",
    "speed_gain",
    "contact_depth",
)
G8_SECTOR_WIDTH_RAD = math.pi / 4.0
EGO_YAW_RATE_PREDICTION_LIMIT_RPS = 0.5
ROAD_LOOKAHEAD_STEPS = 10
NEIGHBOR_RELEVANCE_RADIUS_M = 40.0


def wrap_angle(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def sector_contact_offset(
    direction_id: int,
    *,
    ego_size_m: Sequence[float],
    attacker_size_m: Sequence[float],
    depth: float,
) -> tuple[float, float]:
    """Ego-frame attacker centre whose G8 bearing equals ``direction_id``.

    Uses the same shape normalization as the native semantic direction, so the
    normalized bearing of the offset is exactly the sector centre.
    """

    if direction_id not in range(8):
        raise ValueError("requested G8 direction lies outside the taxonomy")
    theta = direction_id * G8_SECTOR_WIDTH_RAD
    longitudinal = math.cos(theta) * depth * 0.5 * (ego_size_m[0] + attacker_size_m[0])
    lateral = math.sin(theta) * depth * 0.5 * (ego_size_m[1] + attacker_size_m[1])
    return longitudinal, lateral


def maximum_viable_positive_acceleration(
    speed: float, speed_cap: float, *, acceleration_max: float, jerk_step: float, dt: float
) -> float:
    """Largest acceleration whose jerk-limited ramp to zero stays below the cap."""

    headroom = max(0.0, speed_cap - speed)
    best = 0.0
    for count in range(1, math.ceil(acceleration_max / jerk_step) + 2):
        lower = (count - 1) * jerk_step
        upper = min(count * jerk_step, acceleration_max)
        candidate = (headroom / dt + jerk_step * count * (count - 1) / 2.0) / count
        candidate = min(max(candidate, 0.0), upper)
        if candidate + 1.0e-7 >= lower:
            best = max(best, candidate)
    return best


def minimum_viable_negative_acceleration(
    speed: float, *, deceleration_max: float, jerk_step: float, dt: float
) -> float:
    """Most negative acceleration that can jerk-ramp to zero before stopping."""

    best = 0.0
    for count in range(1, math.ceil(deceleration_max / jerk_step) + 2):
        lower = (count - 1) * jerk_step
        upper = min(count * jerk_step, deceleration_max)
        candidate = (max(speed, 0.0) / dt + jerk_step * count * (count - 1) / 2.0) / count
        candidate = min(max(candidate, 0.0), upper)
        if candidate + 1.0e-7 >= lower:
            best = max(best, candidate)
    return -best


def oriented_box_gap(
    first_xy: np.ndarray,
    first_yaw: np.ndarray,
    first_size: np.ndarray,
    second_xy: np.ndarray,
    second_yaw: np.ndarray,
    second_size: np.ndarray,
) -> np.ndarray:
    """Separating-axis gap between broadcast oriented boxes.

    Positive values are a separation along the best of the four box axes (a
    lower bound on the Euclidean footprint distance); non-positive values mean
    the footprints overlap.  ``*_size`` ends in ``[length, width]``.
    """

    delta = np.asarray(second_xy, dtype=np.float64) - np.asarray(first_xy, dtype=np.float64)
    first_yaw = np.asarray(first_yaw, dtype=np.float64)
    second_yaw = np.asarray(second_yaw, dtype=np.float64)
    first_size = np.asarray(first_size, dtype=np.float64)
    second_size = np.asarray(second_size, dtype=np.float64)
    gap = np.full(np.broadcast_shapes(delta.shape[:-1], first_yaw.shape, second_yaw.shape), -np.inf)
    for axis_yaw in (first_yaw, first_yaw + 0.5 * math.pi, second_yaw, second_yaw + 0.5 * math.pi):
        axis_x, axis_y = np.cos(axis_yaw), np.sin(axis_yaw)
        centre = np.abs(delta[..., 0] * axis_x + delta[..., 1] * axis_y)
        radii = 0.0
        for yaw, size in ((first_yaw, first_size), (second_yaw, second_size)):
            relative = axis_yaw - yaw
            radii = radii + 0.5 * size[..., 0] * np.abs(np.cos(relative)) + 0.5 * size[..., 1] * np.abs(
                np.sin(relative)
            )
        gap = np.maximum(gap, centre - radii)
    return gap


@dataclass
class ClosedLoopPursuitController:
    """Causal per-transition attacker controller for one requested G8 sector."""

    requested_direction_id: int
    contact_step: int
    parameters: Sequence[float]
    ego_size_m: Sequence[float]
    attacker_size_m: Sequence[float]
    dt_seconds: float
    previous_acceleration_mps2: float
    previous_lateral_acceleration_mps2: float
    dynamics: G8DynamicsConfig = field(default_factory=G8DynamicsConfig)
    speed_cap_mps: float | None = None
    # Optional drivable-area oracle over world states [N,4] -> (on_road [N], clearance [N]).
    # When present every commanded control must keep a one-second held-control
    # lookahead on the drivable area (receding-horizon sampling projection).
    road_clearance: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None
    # v103: when set, every lookahead footprint must keep this separating-axis gap
    # to constant-velocity extrapolations of the neighbours observed at this step.
    third_party_footprint_margin_m: float | None = None
    # v103: (step, world rollouts [N,K,4]) -> anchor-time hard-guard centre distance [N,K].
    third_party_guard_distance: Callable[[int, np.ndarray], np.ndarray] | None = None
    third_party_guard_minimum_m: float = 2.55
    projection_steps: int = field(default=0, init=False)
    infeasible_projection_steps: int = field(default=0, init=False)
    third_party_projection_steps: int = field(default=0, init=False)
    _previous_ego: np.ndarray | None = field(default=None, init=False, repr=False)
    _previous_attacker: np.ndarray | None = field(default=None, init=False, repr=False)
    _commanded: list[np.ndarray] = field(default_factory=list, init=False, repr=False)
    _last_step: int = field(default=-1, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.requested_direction_id not in range(8):
            raise ValueError("requested G8 direction lies outside the taxonomy")
        if isinstance(self.contact_step, bool) or self.contact_step < 1:
            raise ValueError("contact_step is a positive one-based trace index")
        values = np.asarray(self.parameters, dtype=np.float64)
        if values.shape != (5,) or not np.isfinite(values).all():
            raise ValueError("pursuit parameters must be five finite primitive coordinates")
        self._parameters = np.clip(values, 0.0, 1.0)
        for size in (self.ego_size_m, self.attacker_size_m):
            if len(size) != 2 or not all(math.isfinite(v) and v > 0.0 for v in size):
                raise ValueError("vehicle sizes must be finite positive [length,width]")
        if not math.isfinite(self.dt_seconds) or self.dt_seconds <= 0.0:
            raise ValueError("dt must be finite and positive")
        for value in (self.previous_acceleration_mps2, self.previous_lateral_acceleration_mps2):
            if not math.isfinite(value):
                raise ValueError("previous controls must be finite")
        margin = self.third_party_footprint_margin_m
        if margin is not None and (not math.isfinite(margin) or margin < 0.0):
            raise ValueError("third-party footprint margin must be finite and non-negative")

    @property
    def onset_step(self) -> int:
        return math.floor(self._parameters[0] * 0.5 * max(0, self.contact_step - 1))

    @property
    def commanded_states(self) -> np.ndarray:
        if not self._commanded:
            return np.zeros((0, 4), dtype=np.float64)
        return np.stack(self._commanded)

    def _speed_cap(self, speed: float) -> float:
        absolute = self.dynamics.absolute_max_speed_mps
        if self.speed_cap_mps is None:
            return absolute
        return min(max(self.speed_cap_mps, speed), absolute)

    def _acceleration_interval(
        self, speed: float, previous_acceleration: float, speed_cap: float
    ) -> tuple[float, float]:
        cfg = self.dynamics
        safety = cfg.control_limit_safety_factor
        dt = self.dt_seconds
        jerk_step = cfg.max_longitudinal_jerk_mps3 * safety * dt
        minimum = minimum_viable_negative_acceleration(
            speed, deceleration_max=cfg.max_deceleration_mps2 * safety, jerk_step=jerk_step, dt=dt
        )
        maximum = maximum_viable_positive_acceleration(
            speed, speed_cap, acceleration_max=cfg.max_acceleration_mps2 * safety, jerk_step=jerk_step, dt=dt
        )
        low, high = max(minimum, previous_acceleration - jerk_step), min(maximum, previous_acceleration + jerk_step)
        if low > high:
            clipped = min(max(previous_acceleration, minimum), maximum)
            return clipped, clipped
        return low, high

    def _lateral_interval(self, speed: float, new_speed: float, previous_lateral: float) -> tuple[float, float]:
        cfg = self.dynamics
        safety = cfg.control_limit_safety_factor
        midpoint_speed = 0.5 * (speed + new_speed)
        bound = min(
            cfg.max_lateral_acceleration_mps2 * safety,
            midpoint_speed * cfg.low_speed_max_yaw_rate_rps * safety,
        )
        radius = float(__import__("os").environ.get("WF_PURSUIT_MIN_TURNING_RADIUS_M", "0") or 0)
        if radius > 0.0:
            # The hard guard requires |dyaw| * R_min <= distance per step. Here
            # dyaw = a_lat / v_mid * dt, and the step covers v_new * dt (v_mid * dt in
            # the first variant, which overshoots while decelerating), so
            # a_lat <= v_mid * v_step / R_min.
            step_speed = (
                new_speed
                if __import__("os").environ.get("WF_PURSUIT_TURNING_STEP_SPEED", "mid") == "new"
                else midpoint_speed
            )
            bound = min(bound, midpoint_speed * step_speed / radius * safety)
        step = cfg.max_lateral_jerk_mps3 * safety * self.dt_seconds
        low, high = max(-bound, previous_lateral - step), min(bound, previous_lateral + step)
        if low > high:
            clipped = min(max(previous_lateral, -bound), bound)
            return clipped, clipped
        return low, high

    def _propagate(
        self,
        attacker: np.ndarray,
        desired_acceleration: float,
        desired_lateral: float,
        previous_acceleration: float,
        previous_lateral: float,
        speed_cap: float,
    ) -> tuple[np.ndarray, float, float]:
        """One envelope-limited transition; returns (state, acceleration, lateral)."""

        dt = self.dt_seconds
        speed, yaw = float(attacker[2]), float(attacker[3])
        low, high = self._acceleration_interval(speed, previous_acceleration, speed_cap)
        acceleration = min(max(desired_acceleration, low), high)
        new_speed = min(max(0.0, speed + acceleration * dt), speed_cap)
        lateral_low, lateral_high = self._lateral_interval(speed, new_speed, previous_lateral)
        lateral_acceleration = min(max(desired_lateral, lateral_low), lateral_high)
        midpoint_speed = 0.5 * (speed + new_speed)
        yaw_rate = lateral_acceleration / midpoint_speed if midpoint_speed > 1.0e-3 else 0.0
        new_yaw = wrap_angle(yaw + yaw_rate * dt)
        state = np.array(
            [
                attacker[0] + new_speed * math.cos(new_yaw) * dt,
                attacker[1] + new_speed * math.sin(new_yaw) * dt,
                new_speed,
                new_yaw,
            ],
            dtype=np.float64,
        )
        return state, acceleration, lateral_acceleration

    def _held_control_rollouts(
        self,
        attacker: np.ndarray,
        controls: Sequence[tuple[float, float]],
        previous_acceleration: float,
        previous_lateral: float,
        speed_cap: float,
    ) -> np.ndarray:
        rollouts = np.empty((len(controls), ROAD_LOOKAHEAD_STEPS, 4), dtype=np.float64)
        for index, (acceleration, lateral) in enumerate(controls):
            state, prior_acceleration, prior_lateral = attacker, previous_acceleration, previous_lateral
            for step in range(ROAD_LOOKAHEAD_STEPS):
                state, prior_acceleration, prior_lateral = self._propagate(
                    state, acceleration, lateral, prior_acceleration, prior_lateral, speed_cap
                )
                rollouts[index, step] = state
        return rollouts

    def _constraints_active(self) -> bool:
        return (
            self.road_clearance is not None
            or self.third_party_footprint_margin_m is not None
            or self.third_party_guard_distance is not None
        )

    def _third_party_clearance(
        self, step: int, attacker: np.ndarray, rollouts: np.ndarray, neighbors: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Per-lookahead-step third-party feasibility and clearance, or ``None`` if unconstrained."""

        shape = rollouts.shape[:2]
        feasible = np.ones(shape, dtype=bool)
        clearance = np.full(shape, np.inf)
        active = False
        margin = self.third_party_footprint_margin_m
        if margin is not None:
            active = True
            nearby = neighbors[np.hypot(neighbors[:, 0] - attacker[0], neighbors[:, 1] - attacker[1]) <= NEIGHBOR_RELEVANCE_RADIUS_M]
            if len(nearby):
                times = np.arange(1, shape[1] + 1, dtype=np.float64) * self.dt_seconds
                heading = np.stack((np.cos(nearby[:, 3]), np.sin(nearby[:, 3])), axis=-1)
                positions = nearby[:, None, :2] + nearby[:, None, 2:3] * heading[:, None, :] * times[None, :, None]
                gap = oriented_box_gap(
                    rollouts[:, None, :, :2],
                    rollouts[:, None, :, 3],
                    np.asarray(self.attacker_size_m, dtype=np.float64),
                    positions[None],
                    nearby[None, :, None, 3],
                    nearby[None, :, None, 4:6],
                ).min(axis=1)
                feasible &= gap >= margin
                clearance = np.minimum(clearance, gap - margin)
        if self.third_party_guard_distance is not None:
            active = True
            distance = np.asarray(self.third_party_guard_distance(step, rollouts), dtype=np.float64).reshape(shape)
            feasible &= distance >= self.third_party_guard_minimum_m
            clearance = np.minimum(clearance, distance - self.third_party_guard_minimum_m)
        return (feasible, clearance) if active else None

    def _feasible_state(
        self,
        step: int,
        attacker: np.ndarray,
        desired_state: np.ndarray,
        desired_acceleration: float,
        desired_lateral: float,
        previous_acceleration: float,
        previous_lateral: float,
        speed_cap: float,
        neighbors: np.ndarray,
    ) -> np.ndarray:
        speed = float(attacker[2])
        low, high = self._acceleration_interval(speed, previous_acceleration, speed_cap)
        controls: list[tuple[float, float]] = [(desired_acceleration, desired_lateral)]
        for acceleration in np.linspace(low, high, 5):
            new_speed = min(max(0.0, speed + float(acceleration) * self.dt_seconds), speed_cap)
            lateral_low, lateral_high = self._lateral_interval(speed, new_speed, previous_lateral)
            for lateral in np.linspace(lateral_low, lateral_high, 5):
                controls.append((float(acceleration), float(lateral)))
        rollouts = self._held_control_rollouts(
            attacker, controls, previous_acceleration, previous_lateral, speed_cap
        )
        shape = (len(controls), ROAD_LOOKAHEAD_STEPS)
        per_step = np.ones(shape, dtype=bool)
        clearance = np.full(shape, np.inf)
        road_feasible = np.ones(len(controls), dtype=bool)
        if self.road_clearance is not None:
            on_road, road_clearance = self.road_clearance(rollouts.reshape(-1, 4))
            on_road = np.asarray(on_road, dtype=bool).reshape(shape)
            per_step &= on_road
            clearance = np.minimum(clearance, np.asarray(road_clearance, dtype=np.float64).reshape(shape))
            road_feasible = on_road.all(axis=1)
        third_party = self._third_party_clearance(step, attacker, rollouts, neighbors)
        if third_party is not None:
            per_step &= third_party[0]
            clearance = np.minimum(clearance, third_party[1])
        feasible = per_step.all(axis=1)
        if feasible[0]:
            return desired_state
        self.projection_steps += 1
        if road_feasible[0]:
            self.third_party_projection_steps += 1
        if feasible.any():
            distance = np.linalg.norm(rollouts[:, 0, :2] - desired_state[None, :2], axis=-1)
            return rollouts[int(np.argmin(np.where(feasible, distance, np.inf))), 0]
        self.infeasible_projection_steps += 1
        leading = np.argmin(np.concatenate((per_step, np.zeros((len(controls), 1), dtype=bool)), axis=1), axis=1)
        score = leading * 1.0e6 + clearance.min(axis=1)
        return rollouts[int(np.argmax(score)), 0]

    def next_state(
        self,
        step: int,
        ego_state: Sequence[float] | np.ndarray,
        attacker_state: Sequence[float] | np.ndarray,
        neighbor_states: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the attacker world state for transition ``step`` from current states only.

        ``neighbor_states`` holds the currently observed non-ego, non-attacker
        vehicles as ``[x, y, speed, yaw, length, width]`` world rows.
        """

        if step != self._last_step + 1:
            raise ValueError("closed-loop steps must be consecutive from zero")
        ego = np.asarray(ego_state, dtype=np.float64)
        attacker = np.asarray(attacker_state, dtype=np.float64)
        if ego.shape != (4,) or attacker.shape != (4,):
            raise ValueError("ego and attacker states must be [x,y,speed,yaw]")
        if not np.isfinite(ego).all() or not np.isfinite(attacker).all():
            raise ValueError("closed-loop states must be finite")
        neighbors = (
            np.zeros((0, 6), dtype=np.float64)
            if neighbor_states is None
            else np.asarray(neighbor_states, dtype=np.float64).reshape(-1, 6)
        )
        if not np.isfinite(neighbors).all():
            raise ValueError("neighbor states must be finite")
        dt = self.dt_seconds
        parameters = self._parameters
        if self._previous_attacker is None:
            previous_acceleration = self.previous_acceleration_mps2
            previous_lateral = self.previous_lateral_acceleration_mps2
        else:
            previous_acceleration = (attacker[2] - self._previous_attacker[2]) / dt
            measured_yaw_rate = wrap_angle(attacker[3] - self._previous_attacker[3]) / dt
            previous_lateral = 0.5 * (attacker[2] + self._previous_attacker[2]) * measured_yaw_rate
        ego_yaw_rate = 0.0
        if self._previous_ego is not None:
            ego_yaw_rate = wrap_angle(ego[3] - self._previous_ego[3]) / dt
            ego_yaw_rate = min(
                max(ego_yaw_rate, -EGO_YAW_RATE_PREDICTION_LIMIT_RPS),
                EGO_YAW_RATE_PREDICTION_LIMIT_RPS,
            )
        speed, yaw = float(attacker[2]), float(attacker[3])
        speed_cap = self._speed_cap(speed)
        if step < self.onset_step:
            desired_acceleration = 0.0
            desired_lateral = 0.0
        else:
            remaining = max(1, self.contact_step - (step + 1))
            time_to_go = max(dt, remaining * dt * (0.6 + 0.8 * parameters[1]))
            predicted_yaw = ego[3] + ego_yaw_rate * time_to_go
            if abs(ego_yaw_rate) < 1.0e-4:
                predicted_x = ego[0] + ego[2] * time_to_go * math.cos(ego[3])
                predicted_y = ego[1] + ego[2] * time_to_go * math.sin(ego[3])
            else:
                radius = ego[2] / ego_yaw_rate
                predicted_x = ego[0] + radius * (math.sin(predicted_yaw) - math.sin(ego[3]))
                predicted_y = ego[1] - radius * (math.cos(predicted_yaw) - math.cos(ego[3]))
            longitudinal, lateral = sector_contact_offset(
                self.requested_direction_id,
                ego_size_m=self.ego_size_m,
                attacker_size_m=self.attacker_size_m,
                depth=0.70 + 0.25 * parameters[4],
            )
            target_x = predicted_x + longitudinal * math.cos(predicted_yaw) - lateral * math.sin(predicted_yaw)
            target_y = predicted_y + longitudinal * math.sin(predicted_yaw) + lateral * math.cos(predicted_yaw)
            dx, dy = target_x - attacker[0], target_y - attacker[1]
            distance = math.hypot(dx, dy)
            desired_speed = min(distance / time_to_go, speed_cap)
            desired_heading = math.atan2(dy, dx) if distance > 0.5 else predicted_yaw
            speed_horizon = dt * (1.0 + 4.0 * (1.0 - parameters[3]))
            heading_horizon = dt * (2.0 + 8.0 * (1.0 - parameters[2]))
            desired_acceleration = (desired_speed - speed) / speed_horizon
            desired_yaw_rate = wrap_angle(desired_heading - yaw) / heading_horizon
            desired_lateral = max(speed, 0.0) * desired_yaw_rate
        state, _acceleration, _lateral = self._propagate(
            attacker, desired_acceleration, desired_lateral, previous_acceleration, previous_lateral, speed_cap
        )
        if self._constraints_active():
            state = self._feasible_state(
                step,
                attacker,
                state,
                desired_acceleration,
                desired_lateral,
                previous_acceleration,
                previous_lateral,
                speed_cap,
                neighbors,
            )
        self._previous_ego = ego.copy()
        self._previous_attacker = attacker.copy()
        self._last_step = step
        self._commanded.append(state)
        return state


def run_closed_loop_rollout(simulator: Any, controller: ClosedLoopPursuitController, *, steps: int) -> tuple[Any, bool]:
    """Replacement for ``simulator.execute`` that injects one causal state per step.

    Mirrors the native ``execute`` loop exactly (injection, attack-application
    record, ego action, staged transition, physics step, commit), except that
    the attacker's next kinematic replay state is decided from the current
    simulator states immediately before each transition.
    """

    from .geometry import world_to_local
    from .simulators.legacy_metadrive import _vehicle_geometry, _vehicle_state
    from .simulators.metadrive_replay import WorldFlowReplayTrajectoryPolicy, _mapping_value

    if not getattr(simulator, "_injection_ready", False):
        raise RuntimeError("call reset() before closed-loop execution")
    observation = simulator._observation()
    if simulator._done:
        return observation, True
    manager = simulator._traffic_manager_getter(simulator.env)
    policy: Any = None
    for step in range(max(1, steps)):
        ego, adversary, neighbors = simulator._objects(manager, require_adversary=True)
        neighbor_states = np.array(
            [[*_vehicle_state(vehicle), *_vehicle_geometry(vehicle)] for vehicle in neighbors.values()],
            dtype=np.float64,
        ).reshape(-1, 6)
        state = controller.next_state(step, _vehicle_state(ego), _vehicle_state(adversary), neighbor_states)
        if policy is None:
            local = world_to_local(state[None], observation.frame_origin, observation.frame_yaw)
            simulator._trajectory_injector(
                simulator.env,
                simulator._adversary_id,
                local,
                frame_origin=observation.frame_origin,
                frame_yaw=observation.frame_yaw,
            )
            object_id = _mapping_value(
                getattr(manager, "_scenario_id_to_obj_id", None), simulator._adversary_id
            )
            policy = manager.get_policy(object_id)
            if not isinstance(policy, WorldFlowReplayTrajectoryPolicy):
                raise RuntimeError("closed-loop attacker lacks the WorldFlow replay policy")
            bridge = simulator._event_bridge()
            record = None if bridge is None else getattr(bridge, "record_attack_application", None)
            if callable(record):
                record()
        else:
            policy.set_world_trajectory(state[None])
        action = simulator._timed_ego_action()
        simulator._begin_evaluation_transition(manager)
        result = simulator._timed_simulator_step(action)
        done = simulator._consume_step_result(result)
        simulator._advance_evaluation_transition(manager, environment_done=done)
        if simulator._done:
            break
    return simulator._observation(), simulator._done


def realized_motion_statistics(
    states: np.ndarray, dt: float, previous_acceleration_mps2: float
) -> dict[str, float]:
    """Finite-difference motion extrema of ``[anchor, realized...]`` states."""

    values = np.asarray(states, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4 or len(values) < 2:
        raise ValueError("motion statistics require at least an anchor and one state")
    speed = values[:, 2]
    acceleration = np.diff(speed) / dt
    yaw_rate = np.array([wrap_angle(value) for value in np.diff(values[:, 3])]) / dt
    lateral = 0.5 * (speed[:-1] + speed[1:]) * yaw_rate
    extended = np.concatenate(([previous_acceleration_mps2], acceleration))
    jerk = np.diff(extended) / dt
    lateral_jerk = np.diff(lateral) / dt if len(lateral) > 1 else np.zeros(1)
    return {
        "max_speed_mps": float(speed.max()),
        "max_acceleration_mps2": float(acceleration.max()),
        "max_deceleration_mps2": float(-acceleration.min()),
        "max_abs_jerk_mps3": float(np.abs(jerk).max()),
        "max_abs_yaw_rate_rps": float(np.abs(yaw_rate).max()),
        "max_abs_lateral_acceleration_mps2": float(np.abs(lateral).max()),
        "max_abs_lateral_jerk_mps3": float(np.abs(lateral_jerk).max()),
    }


__all__ = [
    "CLOSED_LOOP_PURSUIT_MECHANISM",
    "NEIGHBOR_RELEVANCE_RADIUS_M",
    "PURSUIT_PARAMETER_MEANING",
    "ROAD_LOOKAHEAD_STEPS",
    "ClosedLoopPursuitController",
    "maximum_viable_positive_acceleration",
    "minimum_viable_negative_acceleration",
    "oriented_box_gap",
    "realized_motion_statistics",
    "run_closed_loop_rollout",
    "sector_contact_offset",
    "wrap_angle",
]
