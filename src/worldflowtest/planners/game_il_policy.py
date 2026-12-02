"""Frozen online adapter for the hierarchical interactive game planner."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..provenance import file_sha256
from ..types import SceneObservation, VehicleTrajectory
from .game_il_checkpoint import load_game_planner_checkpoint
from .interactive_game_transformer import (
    InteractiveGamePlannerConfig,
    InteractiveGameTransformer,
)


class FrozenInteractiveGamePolicy:
    """Joint prediction followed by route-constrained, interaction-aware tracking."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str | torch.device = "cpu",
        expected_sha256: str | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        self.checkpoint_sha256 = file_sha256(self.checkpoint)
        if expected_sha256 and self.checkpoint_sha256 != expected_sha256.lower():
            raise ValueError("game IL checkpoint SHA-256 mismatch")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("game IL inference requested CUDA but CUDA is unavailable")
        payload = load_game_planner_checkpoint(self.checkpoint, device=self.device)
        self.config = InteractiveGamePlannerConfig.from_mapping(payload["model_config"])
        self.model = InteractiveGameTransformer(self.config).to(self.device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        self.tracker = dict(payload["tracker_config"])
        self._latest_key: tuple[str, int] | None = None
        self._latest_joint: tuple[VehicleTrajectory, VehicleTrajectory] | None = None

    @staticmethod
    def _route_projected_states(
        raw_states: np.ndarray,
        route_points: np.ndarray,
        *,
        dt: float,
    ) -> np.ndarray:
        route = np.asarray(route_points, dtype=np.float64).reshape(-1, 2)
        if len(route) < 2 or not np.all(np.isfinite(route)):
            raise ValueError("route-projected game planner requires route points")
        if float(np.linalg.norm(route[0])) > 1e-6:
            route = np.concatenate((np.zeros((1, 2), dtype=np.float64), route), axis=0)
        segments = np.diff(route, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        keep = np.concatenate(([True], lengths > 1e-5))
        route = route[keep]
        if len(route) < 2:
            raise ValueError("route-projected game planner route is degenerate")
        lengths = np.linalg.norm(np.diff(route, axis=0), axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
        speed = np.clip(raw_states[:, 2], 0.0, None)
        previous_speed = np.concatenate(([speed[0]], speed[:-1]))
        progress = np.cumsum(0.5 * (previous_speed + speed) * dt)
        progress = np.clip(progress, 0.0, cumulative[-1])
        x = np.interp(progress, cumulative, route[:, 0])
        y = np.interp(progress, cumulative, route[:, 1])
        segment_index = np.searchsorted(cumulative, progress, side="right") - 1
        segment_index = np.clip(segment_index, 0, len(route) - 2)
        tangent = route[segment_index + 1] - route[segment_index]
        yaw = np.arctan2(tangent[:, 1], tangent[:, 0])
        return np.column_stack((x, y, speed, yaw))

    def _inputs(self, observation: SceneObservation) -> dict[str, torch.Tensor]:
        cfg = self.config
        if observation.ego_history.shape != (cfg.history_steps, 4):
            raise ValueError("online game IL ego history shape mismatch")
        if observation.adversary_history.shape != (cfg.history_steps, 4):
            raise ValueError("online game IL adversary history shape mismatch")
        if observation.neighbor_histories.shape != (
            cfg.neighbor_count,
            cfg.history_steps,
            4,
        ):
            raise ValueError("online game IL neighbor history shape mismatch")
        metadata = observation.metadata
        masks = {
            "ego_history_mask": np.asarray(metadata.get("ego_history_mask"), dtype=bool),
            "adversary_history_mask": np.asarray(
                metadata.get("adversary_history_mask"), dtype=bool
            ),
            "neighbor_history_mask": np.asarray(
                metadata.get("neighbor_history_mask"), dtype=bool
            ),
        }
        expected_masks = {
            "ego_history_mask": (cfg.history_steps,),
            "adversary_history_mask": (cfg.history_steps,),
            "neighbor_history_mask": (cfg.neighbor_count, cfg.history_steps),
        }
        for key, expected in expected_masks.items():
            if masks[key].shape != expected:
                raise ValueError(f"online game IL {key} shape mismatch")
        raw_map = np.asarray(metadata.get("map_points_local", ()), dtype=np.float32).reshape(-1, 2)
        map_context = np.zeros((cfg.map_points, 2), dtype=np.float32)
        map_mask = np.zeros(cfg.map_points, dtype=bool)
        count = min(len(raw_map), cfg.map_points)
        if count:
            map_context[:count] = raw_map[:count]
            map_mask[:count] = True
        numpy_inputs: Mapping[str, np.ndarray] = {
            "ego_history": np.asarray(observation.ego_history, dtype=np.float32),
            "adversary_history": np.asarray(observation.adversary_history, dtype=np.float32),
            "neighbor_history": np.asarray(observation.neighbor_histories, dtype=np.float32),
            "map_context": map_context,
            **masks,
            "map_mask": map_mask,
        }
        return {
            key: torch.as_tensor(value, device=self.device).unsqueeze(0)
            for key, value in numpy_inputs.items()
        }

    def joint_plan(
        self, observation: SceneObservation
    ) -> tuple[VehicleTrajectory, VehicleTrajectory]:
        key = (observation.scene_id, observation.step)
        if self._latest_key == key and self._latest_joint is not None:
            return self._latest_joint
        with torch.inference_mode():
            levels = self.model(**self._inputs(observation))[0]
        final = levels[-1].float().cpu().numpy().astype(np.float64)
        ego_states = final[0]
        if bool(self.tracker.get("route_projection_required", False)):
            ego_states = self._route_projected_states(
                ego_states,
                np.asarray(
                    observation.metadata.get("route_points_local", ()), dtype=np.float64
                ),
                dt=observation.dt,
            )
        joint = (
            VehicleTrajectory(ego_states, dt=observation.dt),
            VehicleTrajectory(final[1], dt=observation.dt),
        )
        self._latest_key = key
        self._latest_joint = joint
        return joint

    def plan(self, observation: SceneObservation) -> VehicleTrajectory:
        return self.joint_plan(observation)[0]

    def act(self, observation: SceneObservation) -> np.ndarray:
        if bool(self.tracker.get("route_projection_required", False)):
            route = np.asarray(
                observation.metadata.get("route_points_local", ()),
                dtype=np.float64,
            ).reshape(-1, 2)
            if len(route) < 2 or not np.all(np.isfinite(route)):
                # MetaDrive can exhaust its public navigation polyline one
                # transition before emitting the terminal flag.  A missing
                # route is not authority to follow the unconstrained learned
                # lateral path.  Decelerate deterministically while keeping
                # the wheel centred until the environment terminates.
                current_speed = max(float(observation.ego_history[-1, 2]), 0.0)
                normalized_brake = -min(
                    1.0,
                    float(self.tracker["speed_feedback_gain"])
                    * current_speed
                    / float(self.tracker["maximum_deceleration_mps2"]),
                )
                return np.asarray((0.0, normalized_brake), dtype=np.float32)
        ego_trajectory, adversary_trajectory = self.joint_plan(observation)
        states = ego_trajectory.states
        adversary = adversary_trajectory.states
        current_speed = float(observation.ego_history[-1, 2])
        minimum_lookahead = max(
            float(self.tracker["minimum_lookahead_m"]),
            current_speed * float(self.tracker.get("lookahead_time_s", 0.0)),
        )
        distance = np.linalg.norm(states[:, :2], axis=1)
        eligible = np.flatnonzero(distance >= minimum_lookahead)
        target_index = int(eligible[0]) if len(eligible) else len(states) - 1
        target = states[target_index]
        lookahead = max(float(np.linalg.norm(target[:2])), minimum_lookahead)
        curvature = 2.0 * float(target[1]) / (lookahead * lookahead)
        steering_angle = np.arctan(float(self.tracker["wheelbase_m"]) * curvature)
        steering = (
            float(self.tracker.get("steering_sign", 1.0))
            * steering_angle
            / float(self.tracker["maximum_steering_angle_rad"])
        )

        target_speed = float(target[2])
        brake_steps = min(
            len(states),
            max(
                1,
                round(
                    float(self.tracker["interaction_brake_horizon_s"])
                    / observation.dt
                ),
            ),
        )
        predicted_separation = np.linalg.norm(
            states[:brake_steps, :2] - adversary[:brake_steps, :2], axis=1
        )
        danger = np.flatnonzero(
            predicted_separation < float(self.tracker["interaction_safety_distance_m"])
        )
        if len(danger):
            time_to_conflict = float(danger[0] + 1) * observation.dt
            braking_window = max(
                0.0,
                float(self.tracker["interaction_brake_horizon_s"]) - time_to_conflict,
            )
            interaction_cap = max(
                float(self.tracker["interaction_speed_floor_mps"]),
                current_speed
                - float(self.tracker["maximum_deceleration_mps2"]) * braking_window,
            )
            target_speed = min(target_speed, interaction_cap)
        acceleration = float(self.tracker["speed_feedback_gain"]) * (
            target_speed - current_speed
        )
        divisor = (
            float(self.tracker["maximum_acceleration_mps2"])
            if acceleration >= 0.0
            else float(self.tracker["maximum_deceleration_mps2"])
        )
        action = np.asarray((steering, acceleration / divisor), dtype=np.float32)
        if action.shape != (2,) or not np.all(np.isfinite(action)):
            raise RuntimeError("game IL tracker produced an invalid action")
        return np.clip(action, -1.0, 1.0)


_CACHED_POLICY: FrozenInteractiveGamePolicy | None = None
_CACHED_KEY: tuple[str, str, str | None] | None = None


def _configured_policy() -> FrozenInteractiveGamePolicy:
    global _CACHED_KEY, _CACHED_POLICY
    checkpoint = os.environ.get("WORLDFLOWTEST_GAME_IL_CHECKPOINT", "").strip()
    if not checkpoint:
        raise RuntimeError("set WORLDFLOWTEST_GAME_IL_CHECKPOINT")
    device = os.environ.get("WORLDFLOWTEST_GAME_IL_DEVICE", "cuda").strip().lower()
    expected = os.environ.get("WORLDFLOWTEST_GAME_IL_CHECKPOINT_SHA256")
    expected = expected.strip().lower() if expected else None
    key = (str(Path(checkpoint).expanduser().resolve()), device, expected)
    if _CACHED_POLICY is None or _CACHED_KEY != key:
        _CACHED_POLICY = FrozenInteractiveGamePolicy(
            checkpoint, device=device, expected_sha256=expected
        )
        _CACHED_KEY = key
    return _CACHED_POLICY


def act(observation: SceneObservation, env: Any) -> np.ndarray:
    del env
    if not isinstance(observation, SceneObservation):
        raise TypeError("game IL adapter requires SceneObservation")
    return _configured_policy().act(observation)


def explicit_plan(observation: SceneObservation) -> VehicleTrajectory:
    return _configured_policy().plan(observation)


def reset_cached_policy() -> None:
    global _CACHED_KEY, _CACHED_POLICY
    _CACHED_KEY = None
    _CACHED_POLICY = None


act.worldflow_requires_scene_observation = True  # type: ignore[attr-defined]


__all__ = [
    "FrozenInteractiveGamePolicy",
    "act",
    "explicit_plan",
    "reset_cached_policy",
]
