"""Train-only data loader for the clean WorldFlow-G8 model family."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from ..data.planner_world import (
    PlannerWorldArrays,
    concatenate_planner_world_arrays,
    planner_world_arrays_from_mapping,
)
from ..provenance import canonical_sha256, file_sha256
from .targets import (
    G8TrainingTargets,
    concatenate_g8_targets,
    derive_g8_training_targets,
)

MANIFEST_SCHEMA = "worldflowtest.planner_flow_world_training_manifest_v1"


@dataclass(frozen=True)
class LoadedG8TrainingData:
    physical: PlannerWorldArrays
    targets: G8TrainingTargets
    training_indices: NDArray[np.int64]
    development_holdout_indices: NDArray[np.int64]
    manifest: Mapping[str, Any]


def verify_g8_training_manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("unsupported G8 training manifest")
    observed = value.get("logical_sha256")
    unsigned = dict(value)
    unsigned.pop("logical_sha256", None)
    if not isinstance(observed, str) or canonical_sha256(unsigned) != observed:
        raise ValueError("G8 training manifest logical SHA-256 is invalid")
    requirements = {
        "source_split": "train",
        "development_only": True,
        "scientific_claims_allowed": False,
        "validation_split_accessed": False,
        "sealed_test_accessed": False,
    }
    for name, expected in requirements.items():
        if value.get(name) != expected:
            raise ValueError(f"G8 requires train-only manifest {name}={expected!r}")
    excluded = value.get("excluded_planner_ids", [])
    if excluded not in (None, []):
        raise ValueError("G8 main training requires the complete planner portfolio")
    return value


def _slice_mapping(
    arrays: Mapping[str, NDArray[Any]], selection: NDArray[np.bool_]
) -> dict[str, NDArray[Any]]:
    count = len(selection)
    return {
        name: value[selection]
        if value.ndim > 0 and value.shape[0] == count
        else value
        for name, value in arrays.items()
    }


def _slice_targets(
    targets: G8TrainingTargets, selection: NDArray[np.bool_]
) -> G8TrainingTargets:
    return G8TrainingTargets(
        **{
            field.name: np.asarray(getattr(targets, field.name))[selection]
            for field in fields(G8TrainingTargets)
        }
    )


def _slice_physical(
    arrays: PlannerWorldArrays, selection: NDArray[np.bool_]
) -> PlannerWorldArrays:
    values = {
        field.name: (
            None
            if getattr(arrays, field.name) is None
            else np.asarray(getattr(arrays, field.name))[selection]
        )
        for field in fields(PlannerWorldArrays)
    }
    return PlannerWorldArrays(**cast(Any, values))


def _pad_future_mapping(
    arrays: Mapping[str, NDArray[Any]], target_horizon: int
) -> dict[str, NDArray[Any]]:
    """Pad native futures without creating long-horizon supervision.

    State tails repeat the final observed state only to keep tensor shapes
    rectangular.  Every appended timestep is false in its evidence mask, so
    losses and masked temporal encoders cannot treat padding as observation.
    """

    if isinstance(target_horizon, bool) or target_horizon <= 0:
        raise ValueError("G8 target horizon must be a positive integer")
    result = {name: np.asarray(value) for name, value in arrays.items()}
    pairs = (
        ("adv_future", "adv_future_mask"),
        ("ego_future", "ego_future_mask"),
        ("planner_behavior_probe", "planner_behavior_probe_mask"),
    )
    for state_name, mask_name in pairs:
        if state_name not in result:
            continue
        states = np.asarray(result[state_name])
        if states.ndim != 3 or states.shape[-1] != 4:
            raise ValueError(f"{state_name} must have shape [N,T,4]")
        source_horizon = int(states.shape[1])
        if source_horizon > target_horizon:
            raise ValueError(f"{state_name} exceeds the manifest target horizon")
        if mask_name in result:
            mask = np.asarray(result[mask_name])
            if mask.dtype != np.bool_ or mask.shape != states.shape[:2]:
                raise ValueError(f"{mask_name} must be boolean [N,T]")
        else:
            mask = np.ones(states.shape[:2], dtype=bool)
        if np.any(~mask[:, :-1] & mask[:, 1:]):
            raise ValueError(f"{mask_name} must contain contiguous prefixes")
        if source_horizon == target_horizon:
            result[mask_name] = mask
            continue
        padded = np.zeros(
            (states.shape[0], target_horizon, states.shape[2]), dtype=states.dtype
        )
        padded[:, :source_horizon] = states
        valid_rows = mask.any(axis=1)
        if np.any(valid_rows):
            row_indices = np.flatnonzero(valid_rows)
            last_indices = mask[valid_rows].sum(axis=1) - 1
            padded[row_indices, source_horizon:] = states[
                row_indices, last_indices
            ][:, None]
        padded_mask = np.zeros((states.shape[0], target_horizon), dtype=bool)
        padded_mask[:, :source_horizon] = mask
        result[state_name] = padded
        result[mask_name] = padded_mask
    return result


def load_g8_training_data(path: str | Path) -> LoadedG8TrainingData:
    source = Path(path).expanduser().resolve(strict=True)
    manifest = verify_g8_training_manifest(source)
    raw_target_horizon = manifest.get("target_horizon_steps")
    target_horizon: int | None
    if raw_target_horizon is None:
        target_horizon = None
    elif (
        isinstance(raw_target_horizon, bool)
        or not isinstance(raw_target_horizon, int)
        or raw_target_horizon <= 0
    ):
        raise ValueError("G8 manifest target horizon must be a positive integer")
    else:
        target_horizon = raw_target_horizon
    physical_parts: list[PlannerWorldArrays] = []
    target_parts: list[G8TrainingTargets] = []
    selected_rows = 0
    for record in manifest["parts"]:
        part_path = Path(str(record["path"])).resolve(strict=True)
        if file_sha256(part_path) != record["sha256"]:
            raise ValueError(f"G8 source part digest changed: {part_path}")
        with np.load(part_path, allow_pickle=False) as archive:
            mapping = {name: np.asarray(archive[name]) for name in archive.files}
        invalid = np.asarray(mapping["native_attack_invalid"], dtype=bool)
        selector = str(record["selector"])
        if selector == "all":
            selection = np.ones(len(invalid), dtype=bool)
        elif selector == "native_attack_invalid_true":
            selection = invalid
        else:
            raise ValueError(f"unsupported G8 source selector: {selector}")
        risk_type = str(record["risk_type"])
        if risk_type not in {"cut-in", "hard-brake"}:
            raise ValueError(f"unsupported G8 attack mechanism: {risk_type}")
        targets = derive_g8_training_targets(
            mapping, attack_mechanism_id=0 if risk_type == "cut-in" else 1
        )
        selected_mapping = _slice_mapping(mapping, selection)
        if target_horizon is not None:
            selected_mapping = _pad_future_mapping(
                selected_mapping, target_horizon
            )
        physical_parts.append(
            planner_world_arrays_from_mapping(
                selected_mapping,
                use_drivable_sdf=True,
                require_valid_drivable_sdf=True,
            )
        )
        target_parts.append(_slice_targets(targets, selection))
        selected_rows += int(selection.sum())
    physical = concatenate_planner_world_arrays(physical_parts)
    targets = concatenate_g8_targets(target_parts)
    if (
        selected_rows != int(manifest["rows"])
        or physical.sample_count != selected_rows
        or targets.sample_count != selected_rows
    ):
        raise ValueError("G8 loaded row count differs from content-bound manifest")
    if physical.scene_id is None:
        raise ValueError("G8 scene-disjoint development split requires scene ids")
    group = manifest["group_split"]
    training_scenes = set(map(str, group["training_scene_ids"]))
    holdout_scenes = set(map(str, group["development_holdout_scene_ids"]))
    if not training_scenes or not holdout_scenes or training_scenes & holdout_scenes:
        raise ValueError("G8 training/development scene split is empty or overlaps")
    scenes = physical.scene_id.astype(str)
    training = np.flatnonzero(np.isin(scenes, list(training_scenes))).astype(np.int64)
    holdout = np.flatnonzero(np.isin(scenes, list(holdout_scenes))).astype(np.int64)
    if len(training) + len(holdout) != selected_rows:
        raise ValueError("G8 scene split does not cover every selected row")
    if not len(training) or not len(holdout):
        raise ValueError("G8 training/development split cannot be empty")
    return LoadedG8TrainingData(
        physical=physical,
        targets=targets,
        training_indices=training,
        development_holdout_indices=holdout,
        manifest=manifest,
    )


def subset_g8_data(
    loaded: LoadedG8TrainingData, selection: NDArray[np.bool_]
) -> LoadedG8TrainingData:
    """Small deterministic view used only by tests and GPU smoke checks."""

    if selection.dtype != np.bool_ or selection.shape != (loaded.physical.sample_count,):
        raise ValueError("G8 subset selection must be boolean with one value per row")
    old_to_new = np.full(len(selection), -1, dtype=np.int64)
    old_to_new[selection] = np.arange(int(selection.sum()), dtype=np.int64)
    training = old_to_new[loaded.training_indices]
    holdout = old_to_new[loaded.development_holdout_indices]
    return LoadedG8TrainingData(
        physical=_slice_physical(loaded.physical, selection),
        targets=_slice_targets(loaded.targets, selection),
        training_indices=training[training >= 0],
        development_holdout_indices=holdout[holdout >= 0],
        manifest=loaded.manifest,
    )


__all__ = [
    "LoadedG8TrainingData",
    "load_g8_training_data",
    "subset_g8_data",
    "verify_g8_training_manifest",
]
