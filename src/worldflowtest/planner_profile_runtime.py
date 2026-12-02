"""Use a small real support set to synthesize target-free planner probes."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from .data.offline_waymo_validation import OfflinePlannerProfileScene
from .evaluation_planner_profile import predict_planner_profile_responses
from .models.planner_profile_response import PlannerProfileResponseModel
from .planner_profile_data import (
    PlannerProfileArrays,
    PlannerProfileNormalization,
)
from .validation_api import NominalProbeResult


@dataclass(frozen=True)
class PlannerProfileProbeSynthesis:
    """Ordered probe bank with explicit real/predicted rollout accounting."""

    probes: tuple[NominalProbeResult, ...]
    support_scene_ids: tuple[str, ...]
    predicted_scene_ids: tuple[str, ...]
    physical_nominal_rollouts: int
    predicted_nominal_responses: int
    attacked_outcomes_used: bool = False


class PlannerProfileSceneSource(Protocol):
    """Attack-independent scene fields required at profile inference time."""

    def scene_ids(self) -> Sequence[str]: ...

    def load_planner_profile_scene(
        self, scene_id: str
    ) -> OfflinePlannerProfileScene: ...


def synthesize_planner_probes(
    model: PlannerProfileResponseModel,
    normalization: PlannerProfileNormalization,
    dataset: PlannerProfileSceneSource,
    support_probes: Sequence[NominalProbeResult],
    *,
    planner_identity: str,
    planner_id: int,
    device: torch.device,
    scene_ids: Sequence[str] | None = None,
    query_batch_size: int = 128,
    timestep_seconds: float = 0.1,
) -> PlannerProfileProbeSynthesis:
    """Predict every non-support response without a query planner rollout."""

    domain_scene_ids = tuple(map(str, dataset.scene_ids()))
    active_scene_ids = (
        domain_scene_ids if scene_ids is None else tuple(map(str, scene_ids))
    )
    if (
        not active_scene_ids
        or len(set(active_scene_ids)) != len(active_scene_ids)
        or not set(active_scene_ids).issubset(domain_scene_ids)
    ):
        raise ValueError("planner-profile active scene set is invalid")
    support = tuple(support_probes)
    support_by_scene = {row.scene_id: row for row in support}
    if (
        len(support) < 4
        or len(support_by_scene) != len(support)
        or not set(support_by_scene).issubset(active_scene_ids)
    ):
        raise ValueError("planner-profile support probes are invalid")
    if any(
        not row.simulator_rollout_executed
        or np.asarray(row.states).shape != (model.config.horizon, model.config.state_dim)
        or not np.isfinite(np.asarray(row.states)).all()
        for row in support
    ):
        raise ValueError("every support probe must be one real finite nominal rollout")
    if not planner_identity or planner_id <= 0:
        raise ValueError("planner identity/id must be non-empty")

    fields: dict[str, list[NDArray[Any]]] = {
        name: []
        for name in (
            "ego_history",
            "attacker_history",
            "map_context",
            "ego_history_mask",
            "attacker_history_mask",
            "map_mask",
        )
    }
    content: list[str] = []
    responses = np.zeros(
        (len(active_scene_ids), model.config.horizon, model.config.state_dim),
        dtype=np.float32,
    )
    for index, scene_id in enumerate(active_scene_ids):
        scene = dataset.load_planner_profile_scene(scene_id)
        values = (
            scene.ego_history,
            scene.attacker_history,
            scene.map_context,
            scene.ego_history_mask,
            scene.attacker_history_mask,
            scene.map_mask,
        )
        for name, value in zip(fields, values, strict=True):
            fields[name].append(value)
        digest = hashlib.sha256()
        for value in values:
            digest.update(np.ascontiguousarray(value).tobytes())
        content.append(digest.hexdigest())
        if scene_id in support_by_scene:
            responses[index] = np.asarray(
                support_by_scene[scene_id].states, dtype=np.float32
            )
    arrays = PlannerProfileArrays(
        ego_history=np.asarray(fields["ego_history"], dtype=np.float32),
        attacker_history=np.asarray(fields["attacker_history"], dtype=np.float32),
        map_context=np.asarray(fields["map_context"], dtype=np.float32),
        planner_response=responses,
        ego_history_mask=np.asarray(fields["ego_history_mask"], dtype=bool),
        attacker_history_mask=np.asarray(
            fields["attacker_history_mask"], dtype=bool
        ),
        map_mask=np.asarray(fields["map_mask"], dtype=bool),
        planner_response_mask=np.ones(
            (len(active_scene_ids), model.config.horizon), dtype=bool
        ),
        planner_identity=np.asarray(
            [planner_identity] * len(active_scene_ids), dtype=np.str_
        ),
        planner_id=np.full(len(active_scene_ids), planner_id, dtype=np.int64),
        scene_id=np.asarray(active_scene_ids, dtype=np.str_),
        content_sha256=np.asarray(content, dtype=np.str_),
    )
    support_index = np.asarray(
        [
            index
            for index, scene_id in enumerate(active_scene_ids)
            if scene_id in support_by_scene
        ],
        dtype=np.int64,
    )
    query_index = np.asarray(
        [
            index
            for index, scene_id in enumerate(active_scene_ids)
            if scene_id not in support_by_scene
        ],
        dtype=np.int64,
    )
    if not len(query_index):
        raise ValueError("planner-profile synthesis has no query scenes")
    mean, standard_deviation = predict_planner_profile_responses(
        model,
        normalization,
        arrays,
        support_index,
        query_index,
        device=device,
        query_batch_size=query_batch_size,
        timestep_seconds=timestep_seconds,
    )
    predicted_by_scene = {
        active_scene_ids[int(index)]: (mean[offset], standard_deviation[offset])
        for offset, index in enumerate(query_index)
    }
    ordered: list[NominalProbeResult] = []
    predicted_ids: list[str] = []
    for scene_id in active_scene_ids:
        real = support_by_scene.get(scene_id)
        if real is not None:
            ordered.append(real)
            continue
        prediction, uncertainty = predicted_by_scene[scene_id]
        predicted_ids.append(scene_id)
        ordered.append(
            NominalProbeResult(
                scene_id=scene_id,
                states=prediction.astype(np.float64),
                simulator_rollout_executed=False,
                metadata={
                    "source": "planner_profile_v5_16_probe_prediction",
                    "attacked_outcomes_used": False,
                    "query_planner_rollout_executed": False,
                    "mean_xy_predictive_sigma_m": float(
                        uncertainty[..., :2].mean()
                    ),
                },
            )
        )
    return PlannerProfileProbeSynthesis(
        probes=tuple(ordered),
        support_scene_ids=tuple(
            scene_id
            for scene_id in active_scene_ids
            if scene_id in support_by_scene
        ),
        predicted_scene_ids=tuple(predicted_ids),
        physical_nominal_rollouts=len(support),
        predicted_nominal_responses=len(predicted_ids),
    )


__all__ = [
    "PlannerProfileProbeSynthesis",
    "PlannerProfileSceneSource",
    "synthesize_planner_probes",
]
