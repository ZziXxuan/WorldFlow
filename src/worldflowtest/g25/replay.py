"""Scene-grouped native replay view for the G25 actor-set game."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..g8.data import LoadedG8TrainingData
from ..g9.onpolicy import verify_g9_onpolicy_replay


@dataclass(frozen=True)
class G25ReplayMetadata:
    scene_ids: NDArray[np.str_]
    actor_ids: NDArray[np.str_]
    requested_direction_ids: NDArray[np.int64]


@dataclass(frozen=True)
class G25SceneActorGroup:
    """All observed actor-direction evidence for one fixed scene."""

    scene_id: str
    actor_ids: tuple[str, ...]
    representative_row_indices: NDArray[np.int64]
    row_indices: NDArray[np.int64]
    row_actor_indices: NDArray[np.int64]
    observed_edge_mask: NDArray[np.bool_]
    success_edge_mask: NDArray[np.bool_]
    edge_attempt_count: NDArray[np.int64]
    edge_success_count: NDArray[np.int64]


def load_g25_replay_metadata(replay_manifest: str | Path) -> G25ReplayMetadata:
    """Load identities without changing or screening any replay outcome."""

    manifest_path = Path(replay_manifest).expanduser().resolve(strict=True)
    receipt = verify_g9_onpolicy_replay(manifest_path.parent)
    if Path(str(receipt["manifest"])).resolve() != manifest_path:
        raise ValueError("G25 replay verification resolved a different manifest")
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenes: list[NDArray[np.str_]] = []
    actors: list[NDArray[np.str_]] = []
    directions: list[NDArray[np.int64]] = []
    for part in manifest["parts"]:
        path = Path(str(part["path"])).resolve(strict=True)
        with np.load(path, allow_pickle=False) as archive:
            required = {
                "scene_id",
                "g10_assigned_actor_id",
                "g10_actor_identity_verified",
                "g9_requested_direction_id",
                "source_split",
            }
            missing = required - set(archive.files)
            if missing:
                raise ValueError(f"G25 replay part lacks identity fields: {sorted(missing)}")
            count = int(part["rows"])
            scene = np.asarray(archive["scene_id"]).astype(str)
            actor = np.asarray(archive["g10_assigned_actor_id"]).astype(str)
            requested = np.asarray(
                archive["g9_requested_direction_id"], dtype=np.int64
            )
            verified = np.asarray(
                archive["g10_actor_identity_verified"], dtype=np.bool_
            )
            split = np.asarray(archive["source_split"]).astype(str)
            if any(value.shape != (count,) for value in (scene, actor, requested, verified, split)):
                raise ValueError("G25 replay identity arrays do not align with part rows")
            if np.any(scene == "") or np.any(actor == ""):
                raise ValueError("G25 replay contains an empty scene or actor identity")
            if not bool(verified.all()):
                raise ValueError("G25 replay contains an unverified assigned actor")
            if np.any(split != "train"):
                raise ValueError("G25 actor-set learning accepts train replay only")
            if np.any((requested < 0) | (requested >= 8)):
                raise ValueError("G25 requested direction lies outside [0,7]")
            scenes.append(scene)
            actors.append(actor)
            directions.append(requested)
    if not scenes:
        raise ValueError("G25 replay manifest has no parts")
    result = G25ReplayMetadata(
        scene_ids=np.concatenate(scenes),
        actor_ids=np.concatenate(actors),
        requested_direction_ids=np.concatenate(directions),
    )
    if len(result.scene_ids) != int(manifest["rows"]):
        raise ValueError("G25 replay metadata row count changed")
    return result


def build_g25_scene_actor_groups(
    metadata: G25ReplayMetadata,
    loaded: LoadedG8TrainingData,
    indices: Sequence[int] | NDArray[np.int64],
) -> tuple[G25SceneActorGroup, ...]:
    """Regroup trace rows by scene and actor without outcome-based row removal."""

    count = loaded.physical.sample_count
    if any(len(value) != count for value in (
        metadata.scene_ids,
        metadata.actor_ids,
        metadata.requested_direction_ids,
    )):
        raise ValueError("G25 replay metadata and physical tensors do not align")
    if loaded.physical.scene_id is None:
        raise ValueError("G25 physical replay lacks scene identities")
    physical_scenes = np.asarray(loaded.physical.scene_id).astype(str)
    if not np.array_equal(physical_scenes, metadata.scene_ids):
        raise ValueError("G25 metadata order differs from loaded physical rows")
    selected = np.asarray(indices, dtype=np.int64)
    if selected.ndim != 1 or len(selected) == 0:
        raise ValueError("G25 grouping requires a non-empty one-dimensional index set")
    if np.any((selected < 0) | (selected >= count)) or len(np.unique(selected)) != len(selected):
        raise ValueError("G25 grouping indices are invalid or repeated")

    by_scene: dict[str, list[int]] = defaultdict(list)
    for raw_index in selected.tolist():
        by_scene[str(metadata.scene_ids[raw_index])].append(raw_index)
    targets = loaded.targets
    groups: list[G25SceneActorGroup] = []
    for scene_id in sorted(by_scene):
        row_indices = np.asarray(by_scene[scene_id], dtype=np.int64)
        actor_ids = tuple(sorted({str(metadata.actor_ids[index]) for index in row_indices}))
        actor_lookup = {actor_id: offset for offset, actor_id in enumerate(actor_ids)}
        row_actor = np.asarray(
            [actor_lookup[str(metadata.actor_ids[index])] for index in row_indices],
            dtype=np.int64,
        )
        representative = np.asarray(
            [
                next(
                    index
                    for index in row_indices.tolist()
                    if str(metadata.actor_ids[index]) == actor_id
                )
                for actor_id in actor_ids
            ],
            dtype=np.int64,
        )
        actors = len(actor_ids)
        observed = np.zeros((actors, 8), dtype=np.bool_)
        success = np.zeros((actors, 8), dtype=np.bool_)
        attempts = np.zeros((actors, 8), dtype=np.int64)
        successes = np.zeros((actors, 8), dtype=np.int64)
        for local_row, index in enumerate(row_indices.tolist()):
            actor_index = int(row_actor[local_row])
            requested = int(metadata.requested_direction_ids[index])
            observed[actor_index, requested] = True
            attempts[actor_index, requested] += 1
            valid_collision = bool(
                targets.collision_target[index] > 0.5
                and targets.collision_direction_mask[index]
                and targets.collision_direction_reliable[index]
                and targets.execution_valid_target[index] > 0.5
                and targets.offroad_target[index] <= 0.5
            )
            if valid_collision:
                actual = int(targets.collision_direction_target[index])
                observed[actor_index, actual] = True
                success[actor_index, actual] = True
                successes[actor_index, actual] += 1
        groups.append(
            G25SceneActorGroup(
                scene_id=scene_id,
                actor_ids=actor_ids,
                representative_row_indices=representative,
                row_indices=row_indices,
                row_actor_indices=row_actor,
                observed_edge_mask=observed,
                success_edge_mask=success,
                edge_attempt_count=attempts,
                edge_success_count=successes,
            )
        )
    return tuple(groups)


def verify_g25_representative_contexts(
    groups: Sequence[G25SceneActorGroup], loaded: LoadedG8TrainingData
) -> None:
    """Prove duplicate rows for one scene actor share the same anchor context."""

    physical = loaded.physical
    for group in groups:
        for actor_offset, representative in enumerate(
            group.representative_row_indices.tolist()
        ):
            actor_rows = group.row_indices[
                group.row_actor_indices == actor_offset
            ].tolist()
            for index in actor_rows:
                for name in (
                    "ego_history",
                    "attacker_history",
                    "ego_history_mask",
                    "attacker_history_mask",
                ):
                    values = getattr(physical, name)
                    if not np.array_equal(values[representative], values[index]):
                        raise ValueError(
                            f"G25 actor anchor differs across replay rows: {group.scene_id}/"
                            f"{group.actor_ids[actor_offset]}/{name}"
                        )


__all__ = [
    "G25ReplayMetadata",
    "G25SceneActorGroup",
    "build_g25_scene_actor_groups",
    "load_g25_replay_metadata",
    "verify_g25_representative_contexts",
]
