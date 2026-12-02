"""Shared physical event and execution rules; no learned outcomes become labels."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

CONTRACT = "normalized_event_execution_credit_v1"
THIRD_PARTY_DISTANCE_M = 2.5
TAIL_AFTER = 6
TAIL_RADIUS = 1


def contact_offset(
    direction: int, ego_length: float, ego_width: float, actor_length: float, actor_width: float
) -> tuple[float, float]:
    if type(direction) is not int or not 0 <= direction < 8:
        raise ValueError("direction must be an integer in [0,7]")
    sizes = (ego_length, ego_width, actor_length, actor_width)
    if any(not math.isfinite(s) or s <= 0 for s in sizes):
        raise ValueError("positive finite vehicle dimensions required")
    angle = direction * math.pi / 4
    x, y = math.cos(angle), math.sin(angle)
    scale = max(abs(x), abs(y))
    # Same dimension-normalized square boundary as the contact-state head.
    # This is an aligned-body contact target, not proof of rotated-body reachability.
    return x / scale * (ego_length + actor_length) / 2, y / scale * (ego_width + actor_width) / 2


def active_requests(covered: Sequence[bool]) -> tuple[int, ...]:
    if len(covered) != 8 or any(type(v) is not bool for v in covered):
        raise ValueError("coverage must contain eight booleans")
    missing = [i for i, value in enumerate(covered) if not value]
    if sum(covered) < TAIL_AFTER:
        return tuple(missing)
    return tuple(
        sorted({(d + s) % 8 for d in missing for s in range(-TAIL_RADIUS, TAIL_RADIUS + 1)})
    )


def target_events(direction: int, covered: Sequence[bool]) -> tuple[int, ...]:
    active = active_requests(covered)
    if direction not in active:
        return ()
    if not covered[direction]:
        return (direction,)
    return tuple(
        d
        for d in range(8)
        if not covered[d] and min((d - direction) % 8, (direction - d) % 8) <= TAIL_RADIUS
    )


def execution_mask(
    road_clearance: Tensor, road_known: Tensor, third_party_distance: Tensor, nominal_credit: Tensor
) -> Tensor:
    if not (
        road_clearance.shape
        == road_known.shape
        == third_party_distance.shape
        == nominal_credit.shape
    ):
        raise ValueError("execution evidence shapes differ")
    if road_known.dtype != torch.bool or nominal_credit.dtype != torch.bool:
        raise ValueError("known and credit masks must be boolean")
    return (
        road_known
        & torch.isfinite(road_clearance)
        & (road_clearance >= 0)
        & (third_party_distance >= THIRD_PARTY_DISTANCE_M)
        & nominal_credit
    )


def third_party_penalty(distance: Tensor) -> Tensor:
    if torch.isnan(distance).any() or torch.isneginf(distance).any():
        raise ValueError("invalid third-party distance")
    # No observed neighbors -> +inf -> exactly zero penalty and finite gradients.
    finite = torch.isfinite(distance)
    safe = torch.where(finite, distance, torch.full_like(distance, THIRD_PARTY_DISTANCE_M))
    violation = torch.relu((THIRD_PARTY_DISTANCE_M - safe) / 0.25).square()
    return torch.where(finite, violation, 0).mean()


def nominal_credit(
    *, matched: bool, is_no_attack: bool, collision_known: bool, collision: bool
) -> bool:
    values = (matched, is_no_attack, collision_known, collision)
    if any(type(v) is not bool for v in values):
        raise ValueError("nominal evidence must be boolean")
    return matched and is_no_attack and collision_known and not collision


def candidate_order(primary: str | None, ranked: Sequence[str]) -> tuple[str, ...]:
    """One primary plus at most five fallbacks, in the same deterministic order."""
    return tuple(dict.fromkeys(([] if primary is None else [primary]) + list(ranked)))[:6]
