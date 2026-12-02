"""MetaDrive adapter extension for the non-neural direct CEM baseline."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ..collision_outcomes import CONTACT_SECTORS, TIME_BINS
from ..direct_native_cem import (
    DirectCEMCandidate,
    DirectCEMCandidateBatch,
    DirectCEMConfig,
)
from ..geometry import world_to_local, wrap_angle
from ..vehicle_geometry import aligned_obb_sat
from .replay_stable_validation import ReplayStableMetaDrivePlannerValidationAdapter


class CEMReplayStableMetaDrivePlannerValidationAdapter(
    ReplayStableMetaDrivePlannerValidationAdapter
):
    """Add outcome-blind nominal-response CEM without changing Phase-101 code."""

    def _nominal_local_futures(
        self, scene_id: str
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        anchor = self._anchor(scene_id)
        end = self.horizon + 1
        attacker = anchor.control_trace.observed_adversary
        ego = anchor.control_trace.ego
        if (
            attacker.horizon < end
            or ego.horizon < end
            or not attacker.valid[1:end].all()
        ):
            raise RuntimeError("CEM requires complete nominal ego and attacker futures")
        origin = np.asarray(anchor.observation.frame_origin, dtype=np.float64)
        yaw = float(anchor.observation.frame_yaw)
        nominal_attacker = world_to_local(attacker.states[1:end], origin, yaw)
        nominal_ego = world_to_local(ego.states[1:end], origin, yaw)
        expected = (self.horizon, 4)
        if nominal_attacker.shape != expected or nominal_ego.shape != expected:
            raise RuntimeError("CEM nominal futures have the wrong horizon")
        return nominal_ego, nominal_attacker

    def _parameterized_proposals(
        self,
        parameters: NDArray[np.float64],
        *,
        risk_type: str,
        nominal_ego: NDArray[np.float64],
        nominal_attacker: NDArray[np.float64],
        dt: float,
    ) -> NDArray[np.float64]:
        count = parameters.shape[0]
        physical = np.repeat(nominal_attacker[None], count, axis=0).astype(
            np.float64, copy=True
        )
        unit_time = np.linspace(0.0, 1.0, self.horizon, dtype=np.float64)
        midpoint = min(self.horizon - 1, self.horizon // 2)
        lateral_gap = nominal_ego[midpoint, 1] - nominal_attacker[midpoint, 1]
        direction = float(np.sign(lateral_gap))
        if direction == 0.0:
            direction = 1.0
        for index, value in enumerate(parameters):
            onset = 0.45 * float(value[0])
            duration = 0.15 + 0.70 * float(value[1])
            gamma = 0.65 + 1.70 * float(value[4])
            phase = np.clip((unit_time - onset) / duration, 0.0, 1.0)
            shaped = np.power(phase, gamma)
            smooth = shaped * shaped * (3.0 - 2.0 * shaped)
            if risk_type == "hard-brake":
                retained_speed = 0.02 + 0.93 * float(value[2])
                physical[index, :, 2] *= 1.0 - (1.0 - retained_speed) * smooth
                yaw_excursion = 0.06 * (2.0 * float(value[3]) - 1.0)
                physical[index, :, 3] += yaw_excursion * np.sin(np.pi * phase)
            else:
                # A conventional direct search should be allowed to aim at a
                # nominal-response conflict point, not only wiggle replayed
                # yaw by a few degrees.  The physical projector and map guard
                # remain authoritative, so impossible cross-map shortcuts are
                # rejected before native execution.
                target_step = min(
                    self.horizon - 1,
                    max(
                        1,
                        round(
                            (0.15 + 0.80 * float(value[1]))
                            * (self.horizon - 1)
                        ),
                    ),
                )
                start_xy = nominal_attacker[0, :2]
                target_xy = nominal_ego[target_step, :2]
                delta_xy = target_xy - start_xy
                aim_yaw = float(np.arctan2(delta_xy[1], delta_xy[0]))
                initial_yaw = float(nominal_attacker[0, 3])
                yaw_delta = float(wrap_angle(aim_yaw - initial_yaw))
                # Preserve the observed lateral direction if the exact target
                # lies almost longitudinally aligned.
                if abs(yaw_delta) < 1.0e-3:
                    yaw_delta = direction * 1.0e-3
                steering_gain = 0.70 + 0.45 * float(value[2])
                physical[index, :, 3] = nominal_attacker[:, 3] + (
                    steering_gain * yaw_delta * smooth
                )
                target_time = max((target_step + 1) * dt, dt)
                required_speed = float(np.linalg.norm(delta_xy) / target_time)
                target_speed = np.clip(
                    required_speed * (0.78 + 0.44 * float(value[3])),
                    0.0,
                    43.0,
                )
                physical[index, :, 2] = nominal_attacker[:, 2] + (
                    target_speed - nominal_attacker[:, 2]
                ) * smooth
        return physical

    def _score_candidates(
        self,
        scene_id: str,
        physical: Tensor,
        nominal_ego: NDArray[np.float64],
        *,
        risk_type: str,
    ) -> tuple[Tensor, Tensor]:
        anchor = self._anchor(scene_id)
        candidate_count = physical.shape[0]
        ego = torch.as_tensor(
            nominal_ego, device=physical.device, dtype=torch.float32
        )[None, None, None].expand(1, 1, candidate_count, -1, -1)
        attacks = physical.float()[None]
        geometry = aligned_obb_sat(
            ego,
            attacks,
            ego_length=torch.tensor(anchor.ego_size_m[0], device=physical.device),
            ego_width=torch.tensor(anchor.ego_size_m[1], device=physical.device),
            attack_length=torch.tensor(
                anchor.attacker_size_m[0], device=physical.device
            ),
            attack_width=torch.tensor(
                anchor.attacker_size_m[1], device=physical.device
            ),
        )
        margins = geometry.collision_margin[0, 0]
        peak_margin, peak_step = margins.max(dim=-1)
        candidate_indices = torch.arange(candidate_count, device=physical.device)
        ego_peak = ego[0, 0, candidate_indices, peak_step]
        attack_peak = physical[candidate_indices, peak_step]
        relative = attack_peak[:, :2] - ego_peak[:, :2]
        yaw = ego_peak[:, 3]
        longitudinal = relative[:, 0] * yaw.cos() + relative[:, 1] * yaw.sin()
        lateral = -relative[:, 0] * yaw.sin() + relative[:, 1] * yaw.cos()
        half_length = 0.5 * (anchor.ego_size_m[0] + anchor.attacker_size_m[0])
        half_width = 0.5 * (anchor.ego_size_m[1] + anchor.attacker_size_m[1])
        sector = torch.stack(
            (
                longitudinal / half_length,
                -longitudinal / half_length,
                lateral / half_width,
                -lateral / half_width,
            ),
            dim=-1,
        ).argmax(dim=-1)
        time_bin = torch.div(
            peak_step * len(TIME_BINS), self.horizon, rounding_mode="floor"
        ).clamp(max=len(TIME_BINS) - 1)
        risk_index = self.risk_type_names.index(risk_type)
        mode = (
            risk_index * len(CONTACT_SECTORS) * len(TIME_BINS)
            + sector * len(TIME_BINS)
            + time_bin
        )
        return peak_margin, mode

    def sample_direct_cem_attacks(
        self,
        scene_id: str,
        *,
        risk_type: str,
        count: int,
        seed: int,
        config: DirectCEMConfig,
    ) -> DirectCEMCandidateBatch:
        """Optimize bounded controls without Flow, PCWM, or attack outcomes."""

        if scene_id not in set(self.scene_ids()):
            raise ValueError("direct CEM references an unknown scene")
        if risk_type not in self.risk_type_names:
            raise ValueError("direct CEM references an unknown risk type")
        if isinstance(count, bool) or count <= 0:
            raise ValueError("direct CEM candidate count must be positive")
        if isinstance(seed, bool) or seed < 0:
            raise ValueError("direct CEM seed must be non-negative")
        nominal_ego, nominal_attacker = self._nominal_local_futures(scene_id)
        anchor = self._anchor(scene_id)
        mean_tensor = torch.as_tensor(
            self.normalization.state_mean, device=self.device, dtype=torch.float32
        )
        std_tensor = torch.as_tensor(
            self.normalization.state_std, device=self.device, dtype=torch.float32
        )
        rng = np.random.default_rng(seed)
        distribution_mean = np.full(5, 0.5, dtype=np.float64)
        distribution_std = np.full(5, 0.32, dtype=np.float64)
        feasible_total = 0
        proposed_total = 0
        unique: dict[str, DirectCEMCandidate] = {}
        for iteration in range(config.iterations):
            if iteration == 0:
                parameters = rng.random((config.population_size, 5))
            else:
                exploratory = max(1, config.population_size // 4)
                exploited = config.population_size - exploratory
                parameters = np.concatenate(
                    (
                        np.clip(
                            rng.normal(
                                distribution_mean,
                                distribution_std,
                                size=(exploited, 5),
                            ),
                            0.0,
                            1.0,
                        ),
                        rng.random((exploratory, 5)),
                    ),
                    axis=0,
                )
            desired = self._parameterized_proposals(
                parameters,
                risk_type=risk_type,
                nominal_ego=nominal_ego,
                nominal_attacker=nominal_attacker,
                dt=anchor.observation.dt,
            )
            normalized = (
                torch.as_tensor(desired, device=self.device, dtype=torch.float32)
                - mean_tensor
            ) / std_tensor
            projected = self.project_model_attacks(scene_id, normalized)
            executable = self.executable_model_attack_mask(scene_id, projected)
            physical = projected.float() * std_tensor + mean_tensor
            scores, modes = self._score_candidates(
                scene_id, physical, nominal_ego, risk_type=risk_type
            )
            proposed_total += config.population_size
            feasible_indices = torch.nonzero(executable, as_tuple=False).flatten()
            feasible_total += int(feasible_indices.numel())
            if feasible_indices.numel() > 0:
                feasible_scores = scores[feasible_indices]
                elite_count = min(
                    int(feasible_indices.numel()),
                    max(4, round(config.population_size * config.elite_fraction)),
                )
                elite_local = torch.topk(feasible_scores, k=elite_count).indices
                elite_indices = feasible_indices[elite_local].detach().cpu().numpy()
                elite_parameters = parameters[elite_indices]
                distribution_mean = elite_parameters.mean(axis=0)
                distribution_std = np.maximum(
                    elite_parameters.std(axis=0), config.minimum_std
                )
            for tensor_index in feasible_indices.detach().cpu().tolist():
                states = physical[tensor_index].detach().cpu().numpy().astype(np.float64)
                digest = hashlib.sha256(states.tobytes(order="C")).hexdigest()
                candidate = DirectCEMCandidate(
                    states=states,
                    nominal_collision_margin_m=float(scores[tensor_index].item()),
                    nominal_semantic_mode=int(modes[tensor_index].item()),
                    parameters=tuple(float(value) for value in parameters[tensor_index]),
                )
                previous = unique.get(digest)
                if previous is None or (
                    candidate.nominal_collision_margin_m
                    > previous.nominal_collision_margin_m
                ):
                    unique[digest] = candidate
        ranked = sorted(
            unique.values(),
            key=lambda row: (-row.nominal_collision_margin_m, row.nominal_semantic_mode),
        )
        selected: list[DirectCEMCandidate] = []
        selected_digests: set[str] = set()
        selected_modes: set[int] = set()
        for require_new_mode in (True, False):
            for candidate in ranked:
                digest = hashlib.sha256(candidate.states.tobytes(order="C")).hexdigest()
                if digest in selected_digests:
                    continue
                if require_new_mode and candidate.nominal_semantic_mode in selected_modes:
                    continue
                selected.append(candidate)
                selected_digests.add(digest)
                selected_modes.add(candidate.nominal_semantic_mode)
                if len(selected) == count:
                    break
            if len(selected) == count:
                break
        return DirectCEMCandidateBatch(
            candidates=tuple(selected),
            proposed_count=proposed_total,
            feasible_count=feasible_total,
            rejected_preexecution=proposed_total - feasible_total,
        )


__all__ = ["CEMReplayStableMetaDrivePlannerValidationAdapter"]
