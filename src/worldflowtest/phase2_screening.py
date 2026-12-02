"""Build accelerator-resident Phase-2 screening inputs from live observations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from .drivable_sdf import build_cached_drivable_sdf
from .testing_engine import StructuredSceneTensors
from .types import SceneObservation


def _size(value: Sequence[float], name: str) -> np.ndarray:
    size = np.asarray(value, dtype=np.float32)
    if size.shape != (2,) or not np.isfinite(size).all() or not np.all(size > 0.0):
        raise ValueError(f"{name} must contain finite positive (length, width)")
    return size


def structured_scene_from_live_observation(
    observation: SceneObservation,
    *,
    device: str | torch.device,
    ego_size_m: Sequence[float],
    attacker_size_m: Sequence[float],
) -> StructuredSceneTensors:
    """Convert one online observation into the exact PCWM screening schema."""

    if not isinstance(observation, SceneObservation):
        raise TypeError("observation must be a SceneObservation")
    metadata = observation.metadata
    if metadata.get("drivable_geometry_frame_source") != (
        "live_metadrive_ego_at_attack_anchor"
    ):
        raise ValueError("Phase-2 screening requires a live-frame map-v2 SDF")
    if metadata.get("drivable_geometry_valid") is not True:
        raise ValueError("Phase-2 screening requires valid drivable geometry")

    target = torch.device(device)
    ego = np.asarray(observation.ego_history, dtype=np.float32)
    attacker = np.asarray(observation.adversary_history, dtype=np.float32)
    neighbors = np.asarray(observation.neighbor_histories, dtype=np.float32)
    history_steps = ego.shape[0]
    if ego.ndim != 2 or ego.shape[1] != 4 or attacker.shape != ego.shape:
        raise ValueError("live ego/tester histories must have matching [H,4] shape")
    if neighbors.ndim != 3 or neighbors.shape[1:] != ego.shape:
        raise ValueError("live neighbor history must have shape [N,H,4]")

    ego_mask = np.asarray(metadata.get("ego_history_mask"), dtype=bool)
    attacker_mask = np.asarray(metadata.get("adversary_history_mask"), dtype=bool)
    neighbor_mask = np.asarray(metadata.get("neighbor_history_mask"), dtype=bool)
    map_mask = np.asarray(metadata.get("map_mask"), dtype=bool).reshape(-1)
    map_points = np.asarray(metadata.get("map_points_local"), dtype=np.float32).reshape(-1, 2)
    if ego_mask.shape != (history_steps,) or attacker_mask.shape != (history_steps,):
        raise ValueError("live ego/tester masks must match the history timeline")
    if neighbor_mask.shape != neighbors.shape[:2]:
        raise ValueError("live neighbor mask must match [N,H]")
    if len(map_points) != int(map_mask.sum()):
        raise ValueError("live map points do not match map_mask")
    map_context = np.zeros((len(map_mask), 2), dtype=np.float32)
    map_context[map_mask] = map_points

    grid = np.asarray(metadata["drivable_sdf_grid"], dtype=np.float32)
    origin = np.asarray(metadata["drivable_grid_origin_xy"], dtype=np.float32)
    resolution = float(np.asarray(metadata["drivable_grid_resolution_m"]).item())
    source = str(metadata["drivable_geometry_source"])
    sdf = build_cached_drivable_sdf(
        torch.as_tensor(grid[None], device=target),
        torch.as_tensor(origin[None], device=target),
        torch.as_tensor([resolution], device=target),
        geometry_valid=torch.ones(1, dtype=torch.bool, device=target),
        source=source,
    )

    def tensor(value: Any, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        return torch.as_tensor(value, device=target, dtype=dtype)

    return StructuredSceneTensors(
        ego_history=tensor(ego[None]),
        attacker_history=tensor(attacker[None]),
        neighbor_history=tensor(neighbors[None]),
        map_context=tensor(map_context[None]),
        ego_history_mask=tensor(ego_mask[None], dtype=torch.bool),
        attacker_history_mask=tensor(attacker_mask[None], dtype=torch.bool),
        neighbor_history_mask=tensor(neighbor_mask[None], dtype=torch.bool),
        map_mask=tensor(map_mask[None], dtype=torch.bool),
        drivable_sdf=sdf,
        ego_size_m=tensor(_size(ego_size_m, "ego_size_m")[None]),
        attacker_size_m=tensor(_size(attacker_size_m, "attacker_size_m")[None]),
        ego_size_valid=torch.ones(1, dtype=torch.bool, device=target),
        attacker_size_valid=torch.ones(1, dtype=torch.bool, device=target),
    )


__all__ = ["structured_scene_from_live_observation"]
