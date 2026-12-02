"""Build runtime features with the same schema as offline ScenarioNet samples.

The learned models see one fixed-length ``condition`` vector in both phases:
offline pretraining reads it from converted real-data NPZ files, whereas online
testing rebuilds it from the *current simulator observation*. Real-world logs
are therefore a training source, never a runtime input or an open-loop replay.

Every state uses ``[x, y, speed, yaw]``. This module transforms ego, tester,
neighbors, and map points into a single ego-centric frame whose origin and
heading are the ego's current world pose. Keeping one rigid frame preserves the
relative geometry on which collision and risk calculations depend.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .geometry import world_to_local
from .types import SceneObservation


@dataclass(frozen=True)
class ConditionSpec:
    """Dimensions of the fixed observation representation.

    ``history_steps`` includes the current state. At most ``neighbor_count``
    nearest valid agents and ``map_points`` nearest in-radius polyline points
    are retained; missing slots are zero padded and accompanied by masks.
    """

    history_steps: int = 11
    neighbor_count: int = 8
    map_points: int = 64
    map_radius_m: float = 80.0


def _left_pad(
    states: np.ndarray,
    length: int,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a recent-history array ``[length, 4]`` and validity mask ``[length]``."""

    states = np.asarray(states, dtype=np.float64).reshape(-1, 4)
    output = np.zeros((length, 4), dtype=np.float64)
    mask = np.zeros(length, dtype=bool)
    count = min(len(states), length)
    if count:
        output[-count:] = states[-count:]
        if valid is None:
            mask[-count:] = True
        else:
            validity = np.asarray(valid, dtype=bool).reshape(-1)
            if validity.shape[0] != states.shape[0]:
                raise ValueError(
                    "history validity mask length must match the state history"
                )
            mask[-count:] = validity[-count:]
        output[~mask] = 0.0
    return output, mask


def build_online_observation(
    *,
    ego_history_world: np.ndarray,
    adversary_history_world: np.ndarray,
    ego_history_mask: np.ndarray | None = None,
    adversary_history_mask: np.ndarray | None = None,
    neighbor_histories_world: Sequence[np.ndarray] = (),
    neighbor_history_masks: Sequence[np.ndarray] | None = None,
    neighbor_identifiers: Sequence[str] | None = None,
    neighbor_sizes_m: Sequence[Sequence[float]] | None = None,
    map_points_world: np.ndarray | None = None,
    scene_id: str,
    map_cluster: str,
    step: int,
    dt: float,
    spec: ConditionSpec | None = None,
    metadata: dict[str, object] | None = None,
) -> SceneObservation:
    """Encode one black-box simulator observation in the training-time schema.

    Args:
        ego_history_world: Ego history ``[H_e, 4]`` in world coordinates.
        adversary_history_world: Tester-agent history ``[H_a, 4]`` in world
            coordinates. Both histories must contain a valid current row.
        ego_history_mask: Optional explicit per-frame validity. Invalid slots
            remain in the timeline and are zeroed rather than compressed.
        adversary_history_mask: Optional explicit tester validity timeline.
        neighbor_histories_world: Variable-length sequence of ``[H_i, 4]``
            world-frame histories.
        neighbor_history_masks: Optional mask sequence aligned one-to-one with
            ``neighbor_histories_world``.
        map_points_world: Optional world-frame polyline points ``[P, 2]``.

    Returns:
        A :class:`SceneObservation` whose histories are ego-centric and whose
        flattened ``condition`` exactly mirrors the offline converter layout.
        Padding locations remain zero and their masks are stored in metadata.

    Notes:
        This function consumes only live simulator state. It does not query the
        real-data corpus, a VUT internal plan, or the attack-side DenseTNT asset.
    """

    cfg = spec or ConditionSpec()
    ego_world, ego_mask = _left_pad(
        ego_history_world, cfg.history_steps, ego_history_mask
    )
    adv_world, adv_mask = _left_pad(
        adversary_history_world, cfg.history_steps, adversary_history_mask
    )
    if not ego_mask[-1] or not adv_mask[-1]:
        raise ValueError("ego and adversary must have a current state")
    origin = ego_world[-1, :2].copy()
    frame_yaw = float(ego_world[-1, 3])
    ego_local = world_to_local(ego_world, origin, frame_yaw)
    adv_local = world_to_local(adv_world, origin, frame_yaw)
    ego_local[~ego_mask] = 0.0
    adv_local[~adv_mask] = 0.0

    if neighbor_identifiers is not None and len(neighbor_identifiers) != len(
        neighbor_histories_world
    ):
        raise ValueError("neighbor identifier/history sequence lengths must match")
    if neighbor_sizes_m is not None and len(neighbor_sizes_m) != len(
        neighbor_histories_world
    ):
        raise ValueError("neighbor size/history sequence lengths must match")
    identifiers = (
        tuple(map(str, neighbor_identifiers))
        if neighbor_identifiers is not None
        else (None,) * len(neighbor_histories_world)
    )
    if neighbor_identifiers is not None and (
        any(not value for value in identifiers) or len(set(identifiers)) != len(identifiers)
    ):
        raise ValueError("neighbor identifiers must be unique and non-empty")
    sizes = (
        tuple(np.asarray(value, dtype=np.float64) for value in neighbor_sizes_m)
        if neighbor_sizes_m is not None
        else (None,) * len(neighbor_histories_world)
    )
    if any(
        value is not None
        and (
            value.shape != (2,)
            or not np.isfinite(value).all()
            or np.any(value <= 0.0)
        )
        for value in sizes
    ):
        raise ValueError("neighbor sizes must be finite positive (length,width)")

    neighbors: list[
        tuple[float, np.ndarray, np.ndarray, str | None, np.ndarray | None]
    ] = []
    if neighbor_history_masks is not None and len(neighbor_history_masks) != len(
        neighbor_histories_world
    ):
        raise ValueError("neighbor history/mask sequence lengths must match")
    masks = (
        tuple(neighbor_history_masks)
        if neighbor_history_masks is not None
        else (None,) * len(neighbor_histories_world)
    )
    for history, history_mask, identifier, size in zip(
        neighbor_histories_world, masks, identifiers, sizes
    ):
        padded, mask = _left_pad(history, cfg.history_steps, history_mask)
        if not mask[-1]:
            continue
        local = world_to_local(padded, origin, frame_yaw)
        local[~mask] = 0.0
        neighbors.append(
            (float(np.linalg.norm(local[-1, :2])), local, mask, identifier, size)
        )
    neighbors.sort(key=lambda item: item[0])
    neighbor_local = np.zeros(
        (cfg.neighbor_count, cfg.history_steps, 4), dtype=np.float64
    )
    neighbor_mask = np.zeros((cfg.neighbor_count, cfg.history_steps), dtype=bool)
    selected_neighbor_ids: list[str] = []
    selected_neighbor_sizes: list[np.ndarray] = []
    for index, (_, states, mask, identifier, size) in enumerate(
        neighbors[: cfg.neighbor_count]
    ):
        neighbor_local[index] = states
        neighbor_mask[index] = mask
        if identifier is not None:
            selected_neighbor_ids.append(identifier)
        if size is not None:
            selected_neighbor_sizes.append(size)
    identified_neighbor_metadata: dict[str, object] = {}
    if neighbor_identifiers is not None:
        identified_neighbor_metadata["neighbor_actor_ids"] = tuple(
            selected_neighbor_ids
        )
    if neighbor_sizes_m is not None:
        identified_neighbor_metadata["neighbor_actor_sizes_m"] = np.asarray(
            selected_neighbor_sizes, dtype=np.float64
        )

    map_context = np.zeros((cfg.map_points, 2), dtype=np.float64)
    map_mask = np.zeros(cfg.map_points, dtype=bool)
    if map_points_world is not None and cfg.map_points:
        points = np.asarray(map_points_world, dtype=np.float64).reshape(-1, 2)
        pseudo_states = np.column_stack((points, np.zeros((len(points), 2))))
        local_points = world_to_local(pseudo_states, origin, frame_yaw)[:, :2]
        distance = np.linalg.norm(local_points, axis=1)
        selected = np.where(np.isfinite(distance) & (distance <= cfg.map_radius_m))[0]
        selected = selected[np.argsort(distance[selected])[: cfg.map_points]]
        map_context[: len(selected)] = local_points[selected]
        map_mask[: len(selected)] = True

    # Per timestep: ego[4], tester[4], N neighbors[N*4], then validity bits.
    # Flattened map rows are [local_x, local_y, valid].
    per_step = np.concatenate(
        (
            ego_local,
            adv_local,
            neighbor_local.transpose(1, 0, 2).reshape(cfg.history_steps, -1),
            ego_mask[:, None].astype(np.float64),
            adv_mask[:, None].astype(np.float64),
            neighbor_mask.T.astype(np.float64),
        ),
        axis=1,
    )
    map_features = np.concatenate(
        (map_context, map_mask[:, None].astype(np.float64)), axis=1
    )
    condition = np.concatenate((per_step.reshape(-1), map_features.reshape(-1)))
    return SceneObservation(
        condition=condition,
        ego_history=ego_local,
        adversary_history=adv_local,
        neighbor_histories=neighbor_local,
        scene_id=scene_id,
        map_cluster=map_cluster,
        step=step,
        dt=dt,
        frame_origin=origin,
        frame_yaw=frame_yaw,
        metadata={
            **(metadata or {}),
            "ego_history_mask": ego_mask,
            "adversary_history_mask": adv_mask,
            "neighbor_history_mask": neighbor_mask,
            "map_mask": map_mask,
            "map_points_local": map_context[map_mask].copy(),
            **identified_neighbor_metadata,
        },
    )
