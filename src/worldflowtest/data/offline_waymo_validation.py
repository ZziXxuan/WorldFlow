"""Outcome-independent Waymo context adapter for planner validation.

The adapter reconstructs the v33 scene tensors directly from the frozen
ScenarioNet/Waymo source files.  It never launches MetaDrive and never reads a
planner response.  Planner responses are supplied separately, either by a
small real support set or by the planner-profile model.

This split is important for the end-to-end acceleration claim: loading a
logged scene is dataset I/O, whereas advancing a black-box planner through a
closed-loop nominal episode is a charged simulator rollout.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ..data.planner_world import StructuredNormalization
from ..data.scenarionet import ConversionConfig, extract_sample
from ..drivable_sdf import build_cached_drivable_sdf, query_sdf_footprints
from ..geometry import wrap_angle
from ..gpu_feasibility import evaluate_anchored_gpu_feasibility
from ..interaction_validity import constant_velocity_third_party_min_distance
from ..models.runtime import KinematicProjectionConfig, project_kinematic_candidates
from ..provenance import canonical_sha256, file_sha256


@dataclass(frozen=True)
class OfflinePlannerProfileScene:
    """Physical, attack-independent inputs consumed by the profile model."""

    ego_history: NDArray[np.float32]
    attacker_history: NDArray[np.float32]
    map_context: NDArray[np.float32]
    ego_history_mask: NDArray[np.bool_]
    attacker_history_mask: NDArray[np.bool_]
    map_mask: NDArray[np.bool_]


class OfflineWaymoValidationAdapter:
    """Expose a fixed Waymo runtime view without running the supplied planner."""

    risk_type_names = ("cut-in", "hard-brake")

    def __init__(
        self,
        view_manifest_path: str | Path,
        *,
        normalization: StructuredNormalization,
        device: torch.device | str,
        horizon: int = 30,
        projection_config: KinematicProjectionConfig | None = None,
        minimum_third_party_center_distance_m: float = 2.5,
        cache_size: int = 32,
    ) -> None:
        view_path = Path(view_manifest_path).expanduser().resolve(strict=True)
        view = json.loads(view_path.read_text(encoding="utf-8"))
        entries = view.get("entries")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Waymo view manifest has no entries")
        catalog_path = view_path.parent.parent / "runtime_catalog.json"
        catalog = json.loads(catalog_path.resolve(strict=True).read_text(encoding="utf-8"))
        if view.get("catalog_sha256") != catalog.get("catalog_sha256"):
            raise ValueError("Waymo view and runtime catalog identities differ")
        raw_root_value = catalog.get("raw_root")
        if not isinstance(raw_root_value, str) or not raw_root_value:
            raise ValueError("runtime catalog has no raw_root")
        raw_root = (catalog_path.parent / raw_root_value).resolve(strict=True)
        if not raw_root.is_dir():
            raise NotADirectoryError(raw_root)
        by_scene: dict[str, Mapping[str, Any]] = {}
        for raw in entries:
            if not isinstance(raw, Mapping):
                raise TypeError("Waymo view entry must be a mapping")
            scene_id = str(raw.get("scene_id", ""))
            if not scene_id or scene_id in by_scene:
                raise ValueError("Waymo view scene ids must be unique and non-empty")
            anchor = raw.get("anchor_index")
            if isinstance(anchor, bool) or not isinstance(anchor, int) or anchor < 0:
                raise ValueError("Waymo view anchor_index is invalid")
            by_scene[scene_id] = raw
        if horizon <= 0:
            raise ValueError("offline Waymo horizon must be positive")
        if (
            isinstance(cache_size, bool)
            or cache_size <= 0
            or not math.isfinite(minimum_third_party_center_distance_m)
            or minimum_third_party_center_distance_m <= 0.0
        ):
            raise ValueError("offline Waymo cache/clearance settings are invalid")
        self.view_manifest_path = view_path
        self.raw_root = raw_root
        self.normalization = normalization
        self.device = torch.device(device)
        self.horizon = int(horizon)
        self.projection_config = projection_config or KinematicProjectionConfig()
        self.minimum_third_party_center_distance_m = float(
            minimum_third_party_center_distance_m
        )
        self.cache_size = int(cache_size)
        self._entries = by_scene
        self._scene_ids = tuple(by_scene)
        self._cache: OrderedDict[str, dict[str, NDArray[Any]]] = OrderedDict()
        self._identity = canonical_sha256(
            {
                "schema": "worldflowtest.offline_waymo_validation_adapter_v1",
                "view_manifest_sha256": file_sha256(view_path),
                "catalog_sha256": catalog["catalog_sha256"],
                "scene_ids_in_fixed_order": list(self._scene_ids),
                "context_source": "raw_scenarionet_without_planner_rollout",
            }
        )

    @property
    def identity(self) -> str:
        return self._identity

    def scene_ids(self) -> Sequence[str]:
        return self._scene_ids

    def _sample(self, scene_id: str) -> dict[str, NDArray[Any]]:
        cached = self._cache.get(scene_id)
        if cached is not None:
            self._cache.move_to_end(scene_id)
            return cached
        try:
            entry = self._entries[scene_id]
        except KeyError as error:
            raise ValueError("offline Waymo adapter received an unknown scene") from error
        relative = entry.get("raw_relpath")
        expected_sha = entry.get("raw_sha256")
        if not isinstance(relative, str) or not isinstance(expected_sha, str):
            raise TypeError("Waymo view entry lacks raw provenance")
        path = (self.raw_root / relative).resolve(strict=True)
        if not path.is_relative_to(self.raw_root):
            raise ValueError("Waymo raw path escapes the frozen raw root")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected_sha:
            raise ValueError("Waymo raw scenario SHA-256 differs from the view")
        scenario = pickle.loads(payload)
        if not isinstance(scenario, Mapping):
            raise TypeError("Waymo raw scenario must be a mapping")
        sample = extract_sample(
            scenario,
            ConversionConfig(
                history=11,
                future=self.horizon,
                anchor_index=int(entry["anchor_index"]),
                include_road_sdf=True,
            ),
            source_name=path.stem,
        )
        if str(np.asarray(sample["scene_id"]).item()) != scene_id:
            raise ValueError("offline extraction returned a different scene id")
        if not bool(np.asarray(sample["drivable_geometry_valid"]).item()):
            raise ValueError("offline Waymo scene lacks valid drivable geometry")
        result = {name: np.asarray(value) for name, value in sample.items()}
        self._cache[scene_id] = result
        self._cache.move_to_end(scene_id)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return result

    @staticmethod
    def _masked_normalize(
        values: Tensor, mask: Tensor, mean: Tensor, std: Tensor
    ) -> Tensor:
        normalized = (values.float() - mean) / std
        return torch.nan_to_num(normalized.masked_fill(~mask[..., None], 0.0))

    def load_planner_profile_scene(self, scene_id: str) -> OfflinePlannerProfileScene:
        """Return physical logged context; no future or attack label is exposed."""

        sample = self._sample(scene_id)
        return OfflinePlannerProfileScene(
            ego_history=np.asarray(sample["ego_history"], dtype=np.float32),
            attacker_history=np.asarray(sample["adv_history"], dtype=np.float32),
            map_context=np.asarray(sample["map_context"], dtype=np.float32),
            ego_history_mask=np.asarray(sample["ego_history_mask"], dtype=bool),
            attacker_history_mask=np.asarray(sample["adv_history_mask"], dtype=bool),
            map_mask=np.asarray(sample["map_mask"], dtype=bool),
        )

    def load_model_scene(
        self, scene_id: str, device: torch.device
    ) -> Mapping[str, Tensor]:
        if device != self.device:
            raise ValueError("offline adapter and model scene device differ")
        sample = self._sample(scene_id)

        def tensor(name: str, *, dtype: torch.dtype | None = None) -> Tensor:
            return torch.as_tensor(sample[name], device=device, dtype=dtype)

        ego_mask = tensor("ego_history_mask", dtype=torch.bool)[None]
        attacker_mask = tensor("adv_history_mask", dtype=torch.bool)[None]
        neighbor_mask = tensor("neighbor_history_mask", dtype=torch.bool)[None]
        map_mask = tensor("map_mask", dtype=torch.bool)[None]
        state_mean = torch.as_tensor(
            self.normalization.state_mean, device=device, dtype=torch.float32
        )
        state_std = torch.as_tensor(
            self.normalization.state_std, device=device, dtype=torch.float32
        )
        map_mean = torch.as_tensor(
            self.normalization.map_mean, device=device, dtype=torch.float32
        )
        map_std = torch.as_tensor(
            self.normalization.map_std, device=device, dtype=torch.float32
        )
        return {
            "ego_history": self._masked_normalize(
                tensor("ego_history")[None], ego_mask, state_mean, state_std
            ),
            "attacker_history": self._masked_normalize(
                tensor("adv_history")[None], attacker_mask, state_mean, state_std
            ),
            "neighbor_history": self._masked_normalize(
                tensor("neighbor_history")[None], neighbor_mask, state_mean, state_std
            ),
            "map_context": self._masked_normalize(
                tensor("map_context")[None], map_mask, map_mean, map_std
            ),
            "ego_history_mask": ego_mask,
            "attacker_history_mask": attacker_mask,
            "neighbor_history_mask": neighbor_mask,
            "map_mask": map_mask,
            "drivable_sdf_grid": tensor("drivable_sdf_grid")[None].float(),
            "drivable_geometry_valid": tensor(
                "drivable_geometry_valid", dtype=torch.bool
            ).reshape(1),
            "drivable_grid_origin_xy": tensor("drivable_grid_origin_xy")[None].float(),
            "drivable_grid_resolution_m": tensor(
                "drivable_grid_resolution_m"
            ).reshape(1).float(),
            "drivable_metric_metadata_valid": torch.ones(
                1, dtype=torch.bool, device=device
            ),
            "ego_size_m": tensor("ego_size_m")[None].float(),
            "ego_size_valid": tensor("ego_size_valid", dtype=torch.bool).reshape(1),
            "attacker_size_m": tensor("attacker_size_m")[None].float(),
            "attacker_size_valid": tensor(
                "attacker_size_valid", dtype=torch.bool
            ).reshape(1),
        }

    def encode_planner_probe(
        self,
        scene_id: str,
        physical_states: NDArray[np.float64],
        device: torch.device,
    ) -> Tensor:
        self._sample(scene_id)
        values = np.asarray(physical_states, dtype=np.float32)
        if values.shape != (self.horizon, 4) or not np.isfinite(values).all():
            raise ValueError("physical planner probe must have finite shape [T,4]")
        mean = torch.as_tensor(self.normalization.state_mean, device=device)
        std = torch.as_tensor(self.normalization.state_std, device=device)
        return (torch.as_tensor(values, device=device) - mean) / std

    def _previous_controls(
        self, sample: Mapping[str, NDArray[Any]]
    ) -> tuple[float, float]:
        history = np.asarray(sample["adv_history"], dtype=np.float64)
        valid = np.flatnonzero(np.asarray(sample["adv_history_mask"], dtype=bool))
        if len(valid) < 2:
            return 0.0, 0.0
        previous, current = history[valid[-2]], history[valid[-1]]
        dt = float(np.asarray(sample["dt"]).item())
        acceleration = float((current[2] - previous[2]) / dt)
        yaw_rate = float(wrap_angle(current[3] - previous[3]) / dt)
        lateral_acceleration = 0.5 * float(current[2] + previous[2]) * yaw_rate
        return acceleration, lateral_acceleration

    def project_model_attacks(self, scene_id: str, model_states: Tensor) -> Tensor:
        sample = self._sample(scene_id)
        if model_states.ndim != 3 or tuple(model_states.shape[1:]) != (self.horizon, 4):
            raise ValueError("model attack bank must have shape [K,T,4]")
        mean = torch.as_tensor(
            self.normalization.state_mean,
            device=model_states.device,
            dtype=torch.float32,
        )
        std = torch.as_tensor(
            self.normalization.state_std,
            device=model_states.device,
            dtype=torch.float32,
        )
        physical = model_states.float() * std + mean
        current = torch.as_tensor(
            np.asarray(sample["adv_history"], dtype=np.float32)[-1],
            device=model_states.device,
        )
        previous_acceleration, previous_lateral = self._previous_controls(sample)
        projected: Tensor = project_kinematic_candidates(
            physical,
            current,
            dt=float(np.asarray(sample["dt"]).item()),
            previous_acceleration=previous_acceleration,
            previous_lateral_acceleration=previous_lateral,
            config=self.projection_config,
        )
        return (projected - mean) / std

    def decode_attack(
        self, scene_id: str, model_states: Tensor
    ) -> NDArray[np.float64]:
        self._sample(scene_id)
        if tuple(model_states.shape) != (self.horizon, 4):
            raise ValueError("one model attack must have shape [T,4]")
        mean = torch.as_tensor(self.normalization.state_mean, device=model_states.device)
        std = torch.as_tensor(self.normalization.state_std, device=model_states.device)
        return (
            (model_states.float() * std + mean)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    def executable_model_attack_mask(
        self, scene_id: str, model_states: Tensor
    ) -> Tensor:
        sample = self._sample(scene_id)
        if model_states.ndim != 3 or tuple(model_states.shape[1:]) != (self.horizon, 4):
            raise ValueError("projected model attack bank must have shape [K,T,4]")
        device = model_states.device
        mean = torch.as_tensor(
            self.normalization.state_mean, device=device, dtype=torch.float32
        )
        std = torch.as_tensor(
            self.normalization.state_std, device=device, dtype=torch.float32
        )
        physical = model_states.float() * std + mean
        current = torch.as_tensor(
            np.asarray(sample["adv_history"], dtype=np.float32)[-1], device=device
        )
        previous_acceleration, previous_lateral = self._previous_controls(sample)
        dt = float(np.asarray(sample["dt"]).item())
        kinematic = evaluate_anchored_gpu_feasibility(
            physical[None],
            dt,
            anchor_states=current,
            previous_acceleration_mps2=previous_acceleration,
            previous_lateral_acceleration_mps2=previous_lateral,
        ).valid[0]
        sdf = build_cached_drivable_sdf(
            torch.as_tensor(
                np.asarray(sample["drivable_sdf_grid"], dtype=np.float32)[None],
                device=device,
            ),
            torch.as_tensor(
                np.asarray(sample["drivable_grid_origin_xy"], dtype=np.float32)[None],
                device=device,
            ),
            torch.as_tensor(
                [float(np.asarray(sample["drivable_grid_resolution_m"]).item())],
                device=device,
            ),
            geometry_valid=torch.ones(1, dtype=torch.bool, device=device),
            source="offline_frozen_waymo_scenarionet_sdf",
        )
        attacker_size = torch.as_tensor(
            np.asarray(sample["attacker_size_m"], dtype=np.float32),
            device=device,
        )
        road = query_sdf_footprints(
            sdf,
            physical[None],
            length_m=attacker_size[0],
            width_m=attacker_size[1],
        )
        onroad = (road.valid & ~road.offroad).all(dim=-1)[0]
        neighbor_history = torch.as_tensor(
            np.asarray(sample["neighbor_history"], dtype=np.float32)[None],
            device=device,
        )
        neighbor_mask = torch.as_tensor(
            np.asarray(sample["neighbor_history_mask"], dtype=bool)[None],
            device=device,
        )
        candidate_mask = torch.ones(
            (1, physical.shape[0], self.horizon), dtype=torch.bool, device=device
        )
        third_party_distance = constant_velocity_third_party_min_distance(
            physical[None],
            candidate_mask,
            neighbor_history,
            neighbor_mask,
            dt_seconds=dt,
        )[0]
        return (
            kinematic
            & onroad
            & (
                third_party_distance
                >= self.minimum_third_party_center_distance_m
            )
        )


__all__ = ["OfflinePlannerProfileScene", "OfflineWaymoValidationAdapter"]
