"""Native-evidence supervision for the clean eight-direction taxonomy."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .collision_geometry import G8_CONTACT_DIRECTIONS


@dataclass(frozen=True)
class G8TrainingTargets:
    attack_mechanism_id: NDArray[np.int64]
    generation_direction_target: NDArray[np.int64]
    collision_target: NDArray[np.float32]
    collision_mask: NDArray[np.bool_]
    collision_direction_target: NDArray[np.int64]
    collision_direction_mask: NDArray[np.bool_]
    collision_direction_reliable: NDArray[np.bool_]
    collision_direction_boundary_margin_rad: NDArray[np.float32]
    ttc_target_s: NDArray[np.float32]
    ttc_mask: NDArray[np.bool_]
    execution_valid_target: NDArray[np.float32]
    execution_valid_mask: NDArray[np.bool_]
    offroad_target: NDArray[np.float32]
    offroad_mask: NDArray[np.bool_]

    @property
    def sample_count(self) -> int:
        return int(self.attack_mechanism_id.shape[0])


def _required(arrays: Mapping[str, NDArray[Any]], name: str) -> NDArray[Any]:
    try:
        return np.asarray(arrays[name])
    except KeyError as error:
        raise ValueError(f"G8 training source is missing {name}") from error


def _g8_direction(
    ego: NDArray[np.float32],
    attacker: NDArray[np.float32],
    ego_size: NDArray[np.float32],
    attacker_size: NDArray[np.float32],
) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.bool_]]:
    relative = attacker[:, :2] - ego[:, :2]
    cosine = np.cos(ego[:, 3])
    sine = np.sin(ego[:, 3])
    longitudinal = relative[:, 0] * cosine + relative[:, 1] * sine
    lateral = -relative[:, 0] * sine + relative[:, 1] * cosine
    longitudinal /= 0.5 * (ego_size[:, 0] + attacker_size[:, 0])
    lateral /= 0.5 * (ego_size[:, 1] + attacker_size[:, 1])
    angle = np.arctan2(lateral, longitudinal)
    width = math.pi / 4.0
    direction = np.mod(np.floor((angle + 0.5 * width) / width), 8).astype(np.int64)
    center = direction.astype(np.float64) * width
    residual = np.abs(np.arctan2(np.sin(angle - center), np.cos(angle - center)))
    margin = np.maximum(0.0, 0.5 * width - residual).astype(np.float32)
    reliable = (np.hypot(longitudinal, lateral) > 1.0e-4) & (
        margin > math.radians(2.0)
    )
    return direction, margin, reliable


def derive_g8_training_targets(
    arrays: Mapping[str, NDArray[Any]],
    *,
    attack_mechanism_id: int,
    dt_seconds: float = 0.1,
) -> G8TrainingTargets:
    """Derive labels only from executed traces and native event evidence."""

    if attack_mechanism_id not in {0, 1}:
        raise ValueError("G8 attack mechanism must be cut-in=0 or hard-brake=1")
    if not math.isfinite(dt_seconds) or dt_seconds <= 0.0:
        raise ValueError("dt_seconds must be finite and positive")
    ego = _required(arrays, "ego_future").astype(np.float32, copy=False)
    attacker = _required(arrays, "adv_future").astype(np.float32, copy=False)
    ego_mask = _required(arrays, "ego_future_mask").astype(bool, copy=False)
    attacker_mask = _required(arrays, "adv_future_mask").astype(bool, copy=False)
    if ego.ndim != 3 or ego.shape[-1] != 4 or attacker.shape != ego.shape:
        raise ValueError("G8 executed futures must align as [N,T,4]")
    count, horizon, _ = ego.shape
    pair_mask = ego_mask & attacker_mask
    if pair_mask.shape != (count, horizon) or np.any(~pair_mask.any(axis=1)):
        raise ValueError("every G8 row requires paired future evidence")
    invalid = _required(arrays, "native_attack_invalid").astype(bool, copy=False)
    evidence = _required(arrays, "native_event_evidence_complete").astype(
        bool, copy=False
    )
    labels = _required(arrays, "failure_labels").astype(np.float32, copy=False)
    label_mask = _required(arrays, "failure_label_mask").astype(bool, copy=False)
    event_step = _required(arrays, "native_failure_label_time_indices").astype(
        np.int64, copy=False
    )
    event_mask = _required(arrays, "native_failure_label_time_mask").astype(
        bool, copy=False
    )
    names = _required(arrays, "failure_type_names").astype(str).tolist()
    if names != [
        "ego_attacker_collision",
        "ego_offroad",
        "near_miss",
        "hard_brake",
        "route_failure",
    ]:
        raise ValueError("G8 native failure label order changed")
    expected_labels = (count, len(names))
    if (
        invalid.shape != (count,)
        or evidence.shape != (count,)
        or labels.shape != expected_labels
        or label_mask.shape != expected_labels
        or event_step.shape != expected_labels
        or event_mask.shape != expected_labels
    ):
        raise ValueError("G8 native evidence arrays have incompatible shapes")
    ego_size = _required(arrays, "ego_size_m").astype(np.float32, copy=False)
    attacker_size = _required(arrays, "attacker_size_m").astype(
        np.float32, copy=False
    )
    if ego_size.shape != (count, 2) or attacker_size.shape != (count, 2):
        raise ValueError("G8 vehicle sizes must have shape [N,2]")
    if (
        not np.isfinite(ego_size).all()
        or not np.isfinite(attacker_size).all()
        or np.any(ego_size <= 0.0)
        or np.any(attacker_size <= 0.0)
    ):
        raise ValueError("G8 vehicle sizes must be finite and positive")

    valid = ~invalid
    collision_mask = valid & evidence & label_mask[:, 0]
    collision = (labels[:, 0] > 0.5) & collision_mask
    malformed = collision & (
        ~event_mask[:, 0]
        | (event_step[:, 0] < 0)
        | (event_step[:, 0] >= horizon)
    )
    if np.any(malformed):
        raise ValueError("native G8 collision lacks an in-horizon event step")

    rows = np.arange(count)
    safe_event = np.clip(event_step[:, 0], 0, horizon - 1)
    event_direction, boundary_margin, reliable = _g8_direction(
        ego[rows, safe_event],
        attacker[rows, safe_event],
        ego_size,
        attacker_size,
    )
    relative = attacker[..., :2] - ego[..., :2]
    cosine = np.cos(ego[..., 3])
    sine = np.sin(ego[..., 3])
    longitudinal = relative[..., 0] * cosine + relative[..., 1] * sine
    lateral = -relative[..., 0] * sine + relative[..., 1] * cosine
    longitudinal /= 0.5 * (ego_size[:, None, 0] + attacker_size[:, None, 0])
    lateral /= 0.5 * (ego_size[:, None, 1] + attacker_size[:, None, 1])
    normalized_distance = np.hypot(longitudinal, lateral)
    closest = np.where(pair_mask, normalized_distance, np.inf).argmin(axis=1)
    closest_direction, _margin, _reliable = _g8_direction(
        ego[rows, closest], attacker[rows, closest], ego_size, attacker_size
    )
    generation_direction = np.where(collision, event_direction, closest_direction)
    ttc = np.full(count, horizon * dt_seconds, dtype=np.float32)
    ttc[collision] = (event_step[collision, 0] + 1) * dt_seconds
    offroad_mask = valid & evidence & label_mask[:, 1]
    result = G8TrainingTargets(
        attack_mechanism_id=np.full(count, attack_mechanism_id, dtype=np.int64),
        generation_direction_target=generation_direction.astype(np.int64, copy=False),
        collision_target=collision.astype(np.float32),
        collision_mask=collision_mask,
        collision_direction_target=np.where(collision, event_direction, 0).astype(
            np.int64, copy=False
        ),
        collision_direction_mask=collision,
        collision_direction_reliable=reliable & collision,
        collision_direction_boundary_margin_rad=np.where(
            collision, boundary_margin, 0.0
        ).astype(np.float32),
        ttc_target_s=ttc,
        ttc_mask=collision_mask,
        execution_valid_target=valid.astype(np.float32),
        execution_valid_mask=np.ones(count, dtype=bool),
        offroad_target=((labels[:, 1] > 0.5) & offroad_mask).astype(np.float32),
        offroad_mask=offroad_mask,
    )
    if np.any(
        (result.generation_direction_target < 0)
        | (result.generation_direction_target >= len(G8_CONTACT_DIRECTIONS))
    ):
        raise RuntimeError("derived G8 generation direction lies outside taxonomy")
    return result


def concatenate_g8_targets(parts: list[G8TrainingTargets]) -> G8TrainingTargets:
    if not parts:
        raise ValueError("G8 target dataset has no parts")
    return G8TrainingTargets(
        **{
            field.name: np.concatenate(
                [np.asarray(getattr(part, field.name)) for part in parts], axis=0
            )
            for field in fields(G8TrainingTargets)
        }
    )


__all__ = [
    "G8TrainingTargets",
    "concatenate_g8_targets",
    "derive_g8_training_targets",
]
