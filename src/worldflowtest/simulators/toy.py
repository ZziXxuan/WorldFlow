"""A deterministic black-box VUT used only to verify the complete Linux pipeline."""

from __future__ import annotations

from collections import deque

import numpy as np

from ..geometry import local_to_world, trajectory_obb_overlap, world_to_local
from ..types import CandidateTrajectory, EpisodeTrace, SceneObservation, VehicleTrajectory


class ToyClosedLoopSimulator:
    """Simple kinematic simulator used only for end-to-end software checks.

    It deliberately contains a late-braking black-box ego so smoke tests can
    exercise candidate generation, replanning, collision detection, budgets,
    trace serialization, and matched controls without MetaDrive.  Results from
    this class are engineering evidence only and must never enter paper tables.
    """

    def __init__(self, *, dt: float = 0.1, history_steps: int = 8, max_steps: int = 80) -> None:
        self.dt = dt
        self.history_steps = history_steps
        self.max_steps = max_steps
        self._rng = np.random.default_rng(0)
        self._risk_type = "cut_in"
        self._scenario_risk_type = "cut_in"
        self._step = 0
        self._ego = np.zeros(4)
        self._adv = np.zeros(4)
        self._neighbor = np.zeros(4)
        self._ego_history: deque[np.ndarray] = deque(maxlen=history_steps)
        self._adv_history: deque[np.ndarray] = deque(maxlen=history_steps)
        self._neighbor_history: deque[np.ndarray] = deque(maxlen=history_steps)
        self._ego_trace: list[np.ndarray] = []
        self._adv_trace: list[np.ndarray] = []
        self._neighbor_trace: list[np.ndarray] = []
        self._collision = False
        self._seed = 0

    def reset(self, *, seed: int, risk_type: str) -> SceneObservation:
        """Create a deterministic straight-road scene for one risk family."""

        self._rng = np.random.default_rng(seed)
        self._seed = seed
        self._risk_type = risk_type
        self._scenario_risk_type = risk_type
        self._step = 0
        self._ego = np.array([0.0, 0.0, 13.0, 0.0], dtype=np.float64)
        lateral = 3.5 if risk_type in {"cut_in", "merge_conflict"} else 0.0
        self._adv = np.array([17.0, lateral, 10.5, 0.0], dtype=np.float64)
        self._neighbor = np.array([-8.0, -3.5, 12.0, 0.0], dtype=np.float64)
        self._ego_history.clear()
        self._adv_history.clear()
        self._neighbor_history.clear()
        for offset in reversed(range(self.history_steps)):
            self._ego_history.append(
                self._ego - np.array([offset * self.dt * self._ego[2], 0.0, 0.0, 0.0])
            )
            self._adv_history.append(
                self._adv - np.array([offset * self.dt * self._adv[2], 0.0, 0.0, 0.0])
            )
            self._neighbor_history.append(
                self._neighbor
                - np.array([offset * self.dt * self._neighbor[2], 0.0, 0.0, 0.0])
            )
        self._ego_trace = [self._ego.copy()]
        self._adv_trace = [self._adv.copy()]
        self._neighbor_trace = [self._neighbor.copy()]
        self._collision = False
        return self._observation()

    def _observation(self) -> SceneObservation:
        """Expose histories in the current ego-local frame, as real adapters do."""

        origin, yaw = self._ego[:2].copy(), float(self._ego[3])
        ego_local = world_to_local(np.asarray(self._ego_history), origin, yaw)
        adv_local = world_to_local(np.asarray(self._adv_history), origin, yaw)
        neighbor_local = world_to_local(np.asarray(self._neighbor_history), origin, yaw)
        condition = np.concatenate(
            (ego_local.reshape(-1), adv_local.reshape(-1), neighbor_local[-1])
        )
        return SceneObservation(
            condition=condition,
            ego_history=ego_local,
            adversary_history=adv_local,
            neighbor_histories=neighbor_local[None, :, :],
            scene_id=f"toy-{self._scenario_risk_type}",
            map_cluster="toy-straight-road",
            step=self._step,
            dt=self.dt,
            frame_origin=origin,
            frame_yaw=yaw,
            metadata={"road_half_width_m": 5.5},
        )

    def execute(
        self, candidate: CandidateTrajectory, *, steps: int
    ) -> tuple[SceneObservation, bool]:
        """Execute only a short candidate prefix and advance the toy VUT.

        Prefix execution is what makes the loop interactive: after these steps
        the pipeline observes the changed ego state and generates a new tester
        trajectory instead of committing to one open-loop future.
        """

        local = candidate.trajectory.states
        world = local_to_world(local, self._ego[:2], float(self._ego[3]))
        limit = min(max(steps, 1), len(world))
        for index in range(1, limit):
            self._adv = world[index].copy()
            gap = self._adv[0] - self._ego[0]
            lane_conflict = abs(self._adv[1] - self._ego[1]) < 1.4
            # This deliberately imperfect black-box VUT reacts late.  It is a
            # deterministic test fixture, not a model of a production planner.
            braking = 5.2 if lane_conflict and 0.0 < gap < 12.0 else 0.0
            target_speed = 13.0
            if braking:
                ego_speed = max(0.0, self._ego[2] - braking * self.dt)
            else:
                ego_speed = min(target_speed, self._ego[2] + 0.8 * self.dt)
            self._ego[2] = ego_speed
            self._ego[0] += ego_speed * self.dt
            self._neighbor[0] += self._neighbor[2] * self.dt
            self._step += 1
            self._ego_history.append(self._ego.copy())
            self._adv_history.append(self._adv.copy())
            self._neighbor_history.append(self._neighbor.copy())
            self._ego_trace.append(self._ego.copy())
            self._adv_trace.append(self._adv.copy())
            self._neighbor_trace.append(self._neighbor.copy())
            overlap = trajectory_obb_overlap(
                np.asarray([self._ego]), 4.8, 2.0, np.asarray([self._adv]), 4.8, 2.0
            )
            self._collision = self._collision or bool(overlap[0])
            if self._collision or self._step >= self.max_steps:
                return self._observation(), True
        return self._observation(), self._step >= self.max_steps

    def trace(self) -> EpisodeTrace:
        """Return simulator-observed trajectories for downstream verification."""

        ego = VehicleTrajectory(np.asarray(self._ego_trace), dt=self.dt)
        adv = VehicleTrajectory(np.asarray(self._adv_trace), dt=self.dt)
        neighbor = VehicleTrajectory(np.asarray(self._neighbor_trace), dt=self.dt)
        return EpisodeTrace(
            ego=ego,
            adversary=adv,
            neighbors=(neighbor,),
            scene_id=f"toy-{self._scenario_risk_type}",
            map_cluster="toy-straight-road",
            risk_type=self._risk_type,
            attributable=True,
            metadata={
                "ego_response_class": "late_braking",
                "scenario_seed": self._seed,
                "is_no_attack": self._risk_type == "no_attack",
            },
        )

    def run_control_episode(self, *, seed: int, matched_risk_type: str) -> EpisodeTrace:
        """Run the same initial state without tester trajectory replacement.

        This matched no-attack trace lets the protocol reject failures already
        present in the initial scenario rather than attributing them to the
        tester agent.
        """

        self.reset(seed=seed, risk_type=matched_risk_type)
        self._risk_type = "no_attack"
        while self._step < self.max_steps:
            # Natural tester motion: constant heading and speed.
            self._adv[0] += self._adv[2] * self.dt * np.cos(self._adv[3])
            self._adv[1] += self._adv[2] * self.dt * np.sin(self._adv[3])
            self._ego[0] += self._ego[2] * self.dt
            self._neighbor[0] += self._neighbor[2] * self.dt
            self._step += 1
            self._ego_history.append(self._ego.copy())
            self._adv_history.append(self._adv.copy())
            self._neighbor_history.append(self._neighbor.copy())
            self._ego_trace.append(self._ego.copy())
            self._adv_trace.append(self._adv.copy())
            self._neighbor_trace.append(self._neighbor.copy())
        return self.trace()

    def close(self) -> None:
        return None
