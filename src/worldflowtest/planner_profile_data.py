"""Planner-profile arrays and normalization read at evaluation time."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray
from .provenance import canonical_sha256, file_sha256

MANIFEST_SCHEMA = "worldflowtest.planner_flow_world_training_manifest_v1"


@dataclass(frozen=True)
class PlannerProfileNormalization:
    """Fit-only state/map statistics."""

    state_mean: NDArray[np.float32]
    state_std: NDArray[np.float32]
    map_mean: NDArray[np.float32]
    map_std: NDArray[np.float32]

    def to_mapping(self) -> dict[str, list[float]]:
        return {
            "state_mean": self.state_mean.tolist(),
            "state_std": self.state_std.tolist(),
            "map_mean": self.map_mean.tolist(),
            "map_std": self.map_std.tolist(),
        }


@dataclass(frozen=True)
class PlannerProfileArrays:
    """Unique attack-independent planner response contexts."""

    ego_history: NDArray[np.float32]
    attacker_history: NDArray[np.float32]
    map_context: NDArray[np.float32]
    planner_response: NDArray[np.float32]
    ego_history_mask: NDArray[np.bool_]
    attacker_history_mask: NDArray[np.bool_]
    map_mask: NDArray[np.bool_]
    planner_response_mask: NDArray[np.bool_]
    planner_identity: NDArray[np.str_]
    planner_id: NDArray[np.int64]
    scene_id: NDArray[np.str_]
    content_sha256: NDArray[np.str_]

    @property
    def count(self) -> int:
        return int(self.ego_history.shape[0])


def _signed_manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("planner-profile source is not a v33 training manifest")
    unsigned = dict(value)
    declared = unsigned.pop("logical_sha256", None)
    if not isinstance(declared, str) or canonical_sha256(unsigned) != declared:
        raise ValueError("planner-profile source manifest identity changed")
    if (
        value.get("source_split") != "train"
        or value.get("development_only") is not True
        or value.get("scientific_claims_allowed") is not False
        or value.get("validation_split_accessed") is not False
        or value.get("sealed_test_accessed") is not False
    ):
        raise PermissionError("planner-profile training requires train-only data")
    return value


def _row_digest(arrays: dict[str, NDArray[Any]], index: int) -> str:
    digest = hashlib.sha256()
    for name in (
        "ego_history",
        "adv_history",
        "map_context",
        "planner_behavior_probe",
        "ego_history_mask",
        "adv_history_mask",
        "map_mask",
        "planner_behavior_probe_mask",
    ):
        digest.update(name.encode())
        digest.update(np.ascontiguousarray(arrays[name][index]).tobytes())
    return digest.hexdigest()


def load_planner_profile_arrays(
    manifest_path: str | Path,
) -> tuple[PlannerProfileArrays, dict[str, Any]]:
    """Load and deduplicate attack-independent responses without SDF tensors."""

    path = Path(manifest_path).expanduser().resolve(strict=True)
    manifest = _signed_manifest(path)
    fields = (
        "ego_history",
        "adv_history",
        "map_context",
        "planner_behavior_probe",
        "ego_history_mask",
        "adv_history_mask",
        "map_mask",
        "planner_behavior_probe_mask",
        "planner_identity_sha256",
        "planner_id",
        "scene_id",
        "native_attack_invalid",
        "planner_behavior_probe_attack_independent",
    )
    rows: dict[str, list[Any]] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()
    for record in manifest["parts"]:
        part = Path(str(record["path"])).resolve(strict=True)
        if file_sha256(part) != record["sha256"]:
            raise ValueError(f"planner-profile source part changed: {part}")
        with np.load(part, allow_pickle=False) as archive:
            missing = set(fields).difference(archive.files)
            if missing:
                raise KeyError(f"planner-profile source part lacks {sorted(missing)}")
            arrays = {name: np.asarray(archive[name]) for name in fields}
        count = len(arrays["scene_id"])
        invalid = np.asarray(arrays["native_attack_invalid"], dtype=bool)
        selector = str(record["selector"])
        if selector == "all":
            selection = np.ones(count, dtype=bool)
        elif selector == "native_attack_invalid_true":
            selection = invalid
        else:
            raise ValueError(f"planner-profile source selector is unknown: {selector}")
        for index in np.flatnonzero(selection):
            if not bool(arrays["planner_behavior_probe_attack_independent"][index]):
                raise PermissionError("planner-profile support response used attack data")
            identity = str(arrays["planner_identity_sha256"][index])
            scene_id = str(arrays["scene_id"][index])
            content = _row_digest(arrays, int(index))
            key = (identity, scene_id, content)
            if key in seen:
                continue
            seen.add(key)
            rows["ego_history"].append(arrays["ego_history"][index])
            rows["attacker_history"].append(arrays["adv_history"][index])
            rows["map_context"].append(arrays["map_context"][index])
            rows["planner_response"].append(
                arrays["planner_behavior_probe"][index]
            )
            rows["ego_history_mask"].append(arrays["ego_history_mask"][index])
            rows["attacker_history_mask"].append(
                arrays["adv_history_mask"][index]
            )
            rows["map_mask"].append(arrays["map_mask"][index])
            rows["planner_response_mask"].append(
                arrays["planner_behavior_probe_mask"][index]
            )
            rows["planner_identity"].append(identity)
            rows["planner_id"].append(int(arrays["planner_id"][index]))
            rows["scene_id"].append(scene_id)
            rows["content_sha256"].append(content)
    if not seen:
        raise ValueError("planner-profile source contains no unique responses")
    result = PlannerProfileArrays(
        ego_history=np.asarray(rows["ego_history"], dtype=np.float32),
        attacker_history=np.asarray(rows["attacker_history"], dtype=np.float32),
        map_context=np.asarray(rows["map_context"], dtype=np.float32),
        planner_response=np.asarray(rows["planner_response"], dtype=np.float32),
        ego_history_mask=np.asarray(rows["ego_history_mask"], dtype=bool),
        attacker_history_mask=np.asarray(rows["attacker_history_mask"], dtype=bool),
        map_mask=np.asarray(rows["map_mask"], dtype=bool),
        planner_response_mask=np.asarray(
            rows["planner_response_mask"], dtype=bool
        ),
        planner_identity=np.asarray(rows["planner_identity"], dtype=np.str_),
        planner_id=np.asarray(rows["planner_id"], dtype=np.int64),
        scene_id=np.asarray(rows["scene_id"], dtype=np.str_),
        content_sha256=np.asarray(rows["content_sha256"], dtype=np.str_),
    )
    shapes = {
        result.ego_history.shape[0],
        result.attacker_history.shape[0],
        result.map_context.shape[0],
        result.planner_response.shape[0],
        len(result.planner_identity),
    }
    if shapes != {result.count}:
        raise ValueError("planner-profile array row counts differ")
    return result, manifest


def _normalized(
    arrays: PlannerProfileArrays, normalization: PlannerProfileNormalization
) -> PlannerProfileArrays:
    def state(value: NDArray[np.float32], mask: NDArray[np.bool_]) -> NDArray[np.float32]:
        result = (
            (value - normalization.state_mean) / normalization.state_std
        ).astype(np.float32)
        result[~mask] = 0.0
        return result

    normalized_map = (
        (arrays.map_context - normalization.map_mean) / normalization.map_std
    ).astype(np.float32)
    normalized_map[~arrays.map_mask] = 0.0
    return PlannerProfileArrays(
        ego_history=state(arrays.ego_history, arrays.ego_history_mask),
        attacker_history=state(
            arrays.attacker_history, arrays.attacker_history_mask
        ),
        map_context=normalized_map,
        planner_response=state(
            arrays.planner_response, arrays.planner_response_mask
        ),
        ego_history_mask=arrays.ego_history_mask,
        attacker_history_mask=arrays.attacker_history_mask,
        map_mask=arrays.map_mask,
        planner_response_mask=arrays.planner_response_mask,
        planner_identity=arrays.planner_identity,
        planner_id=arrays.planner_id,
        scene_id=arrays.scene_id,
        content_sha256=arrays.content_sha256,
    )


__all__ = ['PlannerProfileArrays', 'PlannerProfileNormalization', '_normalized', 'load_planner_profile_arrays']
