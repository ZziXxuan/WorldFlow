"""Outcome-blind eight-direction CEM for the actor-bound G10 boundary.

The search uses only a planner's matched nominal trajectory, source-world
geometry, and the same pre-execution physical guard as WorldFlow. Native
execution remains the sole source of collision and first-contact labels.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ..direct_native_cem import (
    DirectCEMCandidate,
    DirectCEMCandidateBatch,
    DirectCEMConfig,
)
from ..g8.collision_geometry import (
    G8_CONTACT_DIRECTIONS,
    g8_collision_geometry,
)


class EightDirectionCEMAdapter(Protocol):
    """Minimal actor-bound native surface required by the direct baseline."""

    horizon: int
    device: torch.device
    normalization: Any

    def scene_ids(self) -> Sequence[str]: ...

    def _anchor(self, scene_id: str) -> Any: ...

    def _nominal_local_futures(
        self, scene_id: str
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

    def _parameterized_proposals(
        self,
        parameters: NDArray[np.float64],
        *,
        risk_type: str,
        nominal_ego: NDArray[np.float64],
        nominal_attacker: NDArray[np.float64],
        dt: float,
    ) -> NDArray[np.float64]: ...

    def project_model_attacks(self, scene_id: str, attacks: Tensor) -> Tensor: ...

    def executable_model_attack_mask(
        self, scene_id: str, attacks: Tensor
    ) -> Tensor: ...


def score_eight_direction_cem_candidates(
    ego_states: Tensor,
    attacker_states: Tensor,
    *,
    ego_size_m: tuple[float, float],
    attacker_size_m: tuple[float, float],
    target_direction_id: int,
    target_contact_step: int,
    dt_seconds: float = 0.1,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Score target first contact without observing attacked-planner outcomes.

    The continuous term lets CEM approach the requested side before contact.
    A finite bonus prioritizes an exact nominal first contact in that direction;
    it is deliberately not treated as a native discovery.
    """

    if ego_states.shape != attacker_states.shape or ego_states.ndim != 3:
        raise ValueError("CEM ego and attacker states must share shape [N,T,4]")
    if ego_states.shape[-1] != 4 or ego_states.shape[1] <= 0:
        raise ValueError("CEM trajectories must contain non-empty four-state futures")
    if ego_states.device != attacker_states.device:
        raise ValueError("CEM trajectories must share one device")
    if not ego_states.is_floating_point() or not attacker_states.is_floating_point():
        raise TypeError("CEM trajectories must be floating point")
    if not torch.isfinite(ego_states).all() or not torch.isfinite(attacker_states).all():
        raise ValueError("CEM trajectories must be finite")
    if (
        isinstance(target_direction_id, bool)
        or not 0 <= target_direction_id < len(G8_CONTACT_DIRECTIONS)
    ):
        raise ValueError("target direction must lie in the eight-direction taxonomy")
    horizon = int(ego_states.shape[1])
    if (
        isinstance(target_contact_step, bool)
        or not 0 <= target_contact_step < horizon
    ):
        raise ValueError("target contact step lies outside the candidate horizon")

    geometry = g8_collision_geometry(
        ego_states,
        attacker_states,
        ego_size_m=ego_size_m,
        attacker_size_m=attacker_size_m,
        dt_seconds=dt_seconds,
    )
    relative = attacker_states[..., :2] - ego_states[..., :2]
    cosine = ego_states[..., 3].cos()
    sine = ego_states[..., 3].sin()
    half_length = 0.5 * (ego_size_m[0] + attacker_size_m[0])
    half_width = 0.5 * (ego_size_m[1] + attacker_size_m[1])
    longitudinal = (relative[..., 0] * cosine + relative[..., 1] * sine) / half_length
    lateral = (-relative[..., 0] * sine + relative[..., 1] * cosine) / half_width
    radius = torch.hypot(longitudinal, lateral).clamp_min(1.0e-6)
    angle = target_direction_id * (math.pi / 4.0)
    target_alignment = (
        longitudinal * math.cos(angle) + lateral * math.sin(angle)
    ) / radius
    steps = torch.arange(horizon, device=ego_states.device, dtype=ego_states.dtype)
    time_distance = (steps - float(target_contact_step)).abs() / max(horizon - 1, 1)
    continuous = (
        geometry.collision_margin_by_step_m
        + 1.5 * target_alignment
        - 0.5 * time_distance[None]
    ).max(dim=-1).values
    exact_target = geometry.collision & (
        geometry.first_contact_direction == target_direction_id
    )
    wrong_first_contact = geometry.collision & ~exact_target
    acquisition = (
        continuous
        + 6.0 * exact_target.to(dtype=continuous.dtype)
        - 2.0 * wrong_first_contact.to(dtype=continuous.dtype)
    )
    nominal_direction = torch.where(
        geometry.collision,
        geometry.first_contact_direction,
        geometry.closest_approach_direction,
    )
    return (
        acquisition,
        nominal_direction,
        geometry.maximum_collision_margin_m,
        exact_target,
    )


def sample_eight_direction_direct_cem_attacks(
    adapter: EightDirectionCEMAdapter,
    scene_id: str,
    *,
    risk_type: str,
    target_direction_id: int,
    target_contact_step: int,
    count: int,
    seed: int,
    config: DirectCEMConfig | None = None,
    nominal_futures: tuple[
        NDArray[np.float64], NDArray[np.float64]
    ]
    | None = None,
) -> DirectCEMCandidateBatch:
    """Optimize conventional controls for one physical first-contact direction."""

    if scene_id not in set(map(str, adapter.scene_ids())):
        raise ValueError("eight-direction CEM references an unknown scene")
    if risk_type not in {"cut-in", "hard-brake"}:
        raise ValueError("eight-direction CEM risk type is unsupported")
    if isinstance(count, bool) or count <= 0:
        raise ValueError("eight-direction CEM candidate count must be positive")
    if isinstance(seed, bool) or seed < 0:
        raise ValueError("eight-direction CEM seed must be non-negative")
    if (
        isinstance(target_direction_id, bool)
        or not 0 <= target_direction_id < len(G8_CONTACT_DIRECTIONS)
    ):
        raise ValueError("target direction must lie in the eight-direction taxonomy")
    if (
        isinstance(target_contact_step, bool)
        or not 0 <= target_contact_step < adapter.horizon
    ):
        raise ValueError("target contact step lies outside the adapter horizon")

    settings = config or DirectCEMConfig()
    if nominal_futures is None:
        nominal_ego, nominal_attacker = adapter._nominal_local_futures(scene_id)
    else:
        nominal_ego = np.asarray(nominal_futures[0], dtype=np.float64)
        nominal_attacker = np.asarray(nominal_futures[1], dtype=np.float64)
        expected = (adapter.horizon, 4)
        if (
            nominal_ego.shape != expected
            or nominal_attacker.shape != expected
            or not np.isfinite(nominal_ego).all()
            or not np.isfinite(nominal_attacker).all()
        ):
            raise ValueError(
                "explicit CEM nominal futures must be finite physical [T,4] arrays"
            )
    anchor = adapter._anchor(scene_id)
    ego_size = tuple(float(value) for value in anchor.ego_size_m)
    attacker_size = tuple(float(value) for value in anchor.attacker_size_m)
    mean = torch.as_tensor(
        adapter.normalization.state_mean,
        device=adapter.device,
        dtype=torch.float32,
    )
    std = torch.as_tensor(
        adapter.normalization.state_std,
        device=adapter.device,
        dtype=torch.float32,
    )
    rng = np.random.default_rng(seed)
    distribution_mean = np.full(5, 0.5, dtype=np.float64)
    distribution_std = np.full(5, 0.32, dtype=np.float64)
    proposed = feasible = 0
    unique: dict[str, tuple[DirectCEMCandidate, float, bool]] = {}
    for iteration in range(settings.iterations):
        if iteration == 0:
            parameters = rng.random((settings.population_size, 5))
        else:
            exploratory = max(1, settings.population_size // 4)
            exploited = settings.population_size - exploratory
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
                )
            )
        desired = adapter._parameterized_proposals(
            parameters,
            risk_type=risk_type,
            nominal_ego=nominal_ego,
            nominal_attacker=nominal_attacker,
            dt=float(anchor.observation.dt),
        )
        normalized = (
            torch.as_tensor(desired, device=adapter.device, dtype=torch.float32) - mean
        ) / std
        projected = adapter.project_model_attacks(scene_id, normalized)
        executable = adapter.executable_model_attack_mask(scene_id, projected)
        physical = projected.float() * std + mean
        ego = torch.as_tensor(
            nominal_ego, device=adapter.device, dtype=torch.float32
        )[None].expand(physical.shape[0], -1, -1)
        scores, directions, margins, exact = score_eight_direction_cem_candidates(
            ego,
            physical,
            ego_size_m=ego_size,
            attacker_size_m=attacker_size,
            target_direction_id=target_direction_id,
            target_contact_step=target_contact_step,
            dt_seconds=float(anchor.observation.dt),
        )
        proposed += settings.population_size
        feasible_indices = torch.nonzero(executable, as_tuple=False).flatten()
        feasible += int(feasible_indices.numel())
        if feasible_indices.numel() > 0:
            feasible_scores = scores[feasible_indices]
            elite_count = min(
                int(feasible_indices.numel()),
                max(4, round(settings.population_size * settings.elite_fraction)),
            )
            elite_local = torch.topk(feasible_scores, k=elite_count).indices
            elite_indices = feasible_indices[elite_local].detach().cpu().numpy()
            elite_parameters = parameters[elite_indices]
            distribution_mean = elite_parameters.mean(axis=0)
            distribution_std = np.maximum(
                elite_parameters.std(axis=0), settings.minimum_std
            )
        for tensor_index in feasible_indices.detach().cpu().tolist():
            states = physical[tensor_index].detach().cpu().numpy().astype(np.float64)
            digest = hashlib.sha256(states.tobytes(order="C")).hexdigest()
            candidate = DirectCEMCandidate(
                states=states,
                nominal_collision_margin_m=float(margins[tensor_index].item()),
                nominal_semantic_mode=int(directions[tensor_index].item()),
                parameters=tuple(float(value) for value in parameters[tensor_index]),
            )
            ranked = (
                candidate,
                float(scores[tensor_index].item()),
                bool(exact[tensor_index].item()),
            )
            previous = unique.get(digest)
            if previous is None or ranked[1] > previous[1]:
                unique[digest] = ranked
    ordered = sorted(
        unique.values(),
        key=lambda row: (
            not row[2],
            row[0].nominal_semantic_mode != target_direction_id,
            -row[1],
            -row[0].nominal_collision_margin_m,
        ),
    )
    return DirectCEMCandidateBatch(
        candidates=tuple(row[0] for row in ordered[:count]),
        proposed_count=proposed,
        feasible_count=feasible,
        rejected_preexecution=proposed - feasible,
    )


__all__ = [
    "EightDirectionCEMAdapter",
    "sample_eight_direction_direct_cem_attacks",
    "score_eight_direction_cem_candidates",
]
