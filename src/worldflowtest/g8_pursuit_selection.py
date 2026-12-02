"""Pursuit-geometric actor proposals and native selection for closed-loop WorldFlow (v107).

v106 showed that open-loop actor reachability and open-loop outcome scores are
the wrong allocation signal for closed-loop pursuit: one actor was retried in
every pass while pursuit success depends mainly on where the attacker starts
relative to the requested G8 sector (v103).  This module ranks every eligible
actor of a world by that anchor geometry, and allocates one native attempt to
every still-missing direction, rotating actors by this run's own attempt counts
and rotating Flow samples/mechanisms by pass.  It never reads attacked outcomes
other than the run's causal attempt history; discoveries still come only from
valid native collisions whose commanded trajectory passes the hard guard.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import torch

from .g8.runtime import G8PortfolioSelection

G8_DIRECTION_COUNT = 8
NOMINAL_EGO_SIZE_M = (4.8, 2.0)
NOMINAL_ATTACKER_SIZE_M = (4.6, 1.9)
PURSUIT_PREFERRED_DISTANCE_M = 15.0
PURSUIT_CLOSING_SPEED_MPS = 5.0
PURSUIT_CONTACT_STEP_BOUNDS = (10, 28)
# v103 hits start in or next to the requested sector; v107 debug attackers sent to
# the opposite side mostly contacted third parties.  Adjacent-sector limit + margin.
PURSUIT_MAXIMUM_SECTOR_GAP_RAD = 1.65
SELECTION_SOURCE = "closed_loop_pursuit_geometric_rotation"


def pursuit_sector_gap_rad(longitudinal_m: float, lateral_m: float, direction_id: int) -> float:
    """Angle between the actor's normalized ego-frame bearing and a G8 sector centre.

    Uses the native semantic-direction normalization with nominal vehicle sizes
    (lateral positive to the ego's left).  Ranking only; never a label.
    """

    if direction_id not in range(G8_DIRECTION_COUNT):
        raise ValueError("requested G8 direction lies outside the taxonomy")
    half_length = 0.5 * (NOMINAL_EGO_SIZE_M[0] + NOMINAL_ATTACKER_SIZE_M[0])
    half_width = 0.5 * (NOMINAL_EGO_SIZE_M[1] + NOMINAL_ATTACKER_SIZE_M[1])
    bearing = math.atan2(lateral_m / half_width, longitudinal_m / half_length)
    delta = bearing - direction_id * math.pi / 4.0
    return abs(math.atan2(math.sin(delta), math.cos(delta)))


def pursuit_rank_score(longitudinal_m: float, lateral_m: float, direction_id: int) -> float:
    """Lower is better: sector gap in sector widths plus a far-distance penalty."""

    distance = math.hypot(longitudinal_m, lateral_m)
    gap = pursuit_sector_gap_rad(longitudinal_m, lateral_m, direction_id) / (math.pi / 4.0)
    return gap + max(0.0, distance - PURSUIT_PREFERRED_DISTANCE_M) / PURSUIT_PREFERRED_DISTANCE_M


def pursuit_contact_step(distance_m: float) -> int:
    """Contact step from the anchor distance at a nominal closing speed."""

    if not math.isfinite(distance_m) or distance_m < 0.0:
        raise ValueError("anchor distance must be finite and non-negative")
    steps = round((distance_m / PURSUIT_CLOSING_SPEED_MPS + 0.8) / 0.1)
    low, high = PURSUIT_CONTACT_STEP_BOUNDS
    return int(min(max(steps, low), high))


def pursuit_edge_grid(
    *,
    assignment: Any,
    actor_index: Mapping[str, int],
    discovered: frozenset[int],
    actor_proposals_per_direction: int,
    anchor_on_road: Mapping[str, bool] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rank every eligible actor for every direction by pursuit anchor geometry.

    The actor pool is the union of actors G10 found physically reachable for
    any direction; their anchor-frame pose is identical across directions.  A
    reachable option's own contact step is kept, otherwise it is estimated from
    the anchor distance.  ``anchor_on_road`` (actor id -> anchor footprint on the
    drivable SDF) removes actors that start off the drivable area: v107 showed
    every such pursuit fails the commanded road guard at every step.
    """

    if isinstance(actor_proposals_per_direction, bool) or actor_proposals_per_direction <= 0:
        raise ValueError("actor proposals per direction must be positive")
    pool: dict[str, tuple[float, float]] = {}
    option_steps: dict[tuple[str, int], int] = {}
    for row in assignment.assignments:
        for option in row.ranked_reachable_actors:
            if option.actor_id not in actor_index:
                continue
            pool.setdefault(option.actor_id, (float(option.initial_longitudinal_m), float(option.initial_lateral_m)))
            option_steps[(option.actor_id, int(row.direction_id))] = int(option.contact_step)
    excluded_offroad = sorted(
        actor_id for actor_id in pool if anchor_on_road is not None and not anchor_on_road.get(actor_id, False)
    )
    for actor_id in excluded_offroad:
        del pool[actor_id]
    edges: list[dict[str, Any]] = []
    assignment_rows: list[dict[str, Any]] = []
    for direction_id in range(G8_DIRECTION_COUNT):
        ranked = sorted(
            (
                item
                for item in pool.items()
                if pursuit_sector_gap_rad(item[1][0], item[1][1], direction_id)
                <= PURSUIT_MAXIMUM_SECTOR_GAP_RAD
            ),
            key=lambda item: (pursuit_rank_score(item[1][0], item[1][1], direction_id), item[0]),
        )[:actor_proposals_per_direction]
        steps = []
        for rank, (actor_id, (longitudinal, lateral)) in enumerate(ranked):
            distance = math.hypot(longitudinal, lateral)
            step = option_steps.get((actor_id, direction_id))
            if step is None or step >= 30:
                step = pursuit_contact_step(distance)
            steps.append(step)
            for mechanism_id in range(2):
                edges.append(
                    {
                        "actor_id": actor_id,
                        "actor_index": actor_index[actor_id],
                        "generated_direction_id": direction_id,
                        "mechanism_id": mechanism_id,
                        "contact_step": step,
                        "pursuit_rank": rank,
                        "pursuit_sector_gap_rad": pursuit_sector_gap_rad(longitudinal, lateral, direction_id),
                        "pursuit_anchor_distance_m": distance,
                    }
                )
        assignment_rows.append(
            {
                "direction_id": direction_id,
                "direction": ("front", "front_left", "left", "rear_left", "rear", "rear_right", "right", "front_right")[direction_id],
                "already_discovered": direction_id in discovered,
                "proposed_actor_ids": [actor_id for actor_id, _pose in ranked],
                "contact_steps": steps,
                "proposal_source": "pursuit_anchor_geometry",
                "anchor_offroad_excluded_actor_ids": excluded_offroad,
            }
        )
    return edges, assignment_rows


def select_closed_loop_pursuit_portfolio(
    edges: list[dict[str, Any]],
    discovered: Iterable[int],
    attempts: Mapping[tuple[str, int], int],
    *,
    pass_index: int,
    samples_per_edge: int,
    parallel_slots: int,
    device: torch.device | str = "cpu",
) -> G8PortfolioSelection:
    """One attempt per missing direction: least-tried actor, best geometry, rotated sample."""

    if isinstance(parallel_slots, bool) or parallel_slots <= 0:
        raise ValueError("parallel slots must be positive")
    if isinstance(samples_per_edge, bool) or samples_per_edge <= 0:
        raise ValueError("samples per edge must be positive")
    if isinstance(pass_index, bool) or pass_index < 0:
        raise ValueError("pass index must be non-negative")
    covered = set(discovered)
    chosen: list[tuple[int, int, float]] = []
    used: set[int] = set()
    for direction_id in range(G8_DIRECTION_COUNT):
        if direction_id in covered or len(chosen) == parallel_slots:
            continue
        options = [
            (
                attempts.get((edge["actor_id"], direction_id), 0),
                int(edge.get("pursuit_rank", 0)),
                (int(edge["mechanism_id"]) + pass_index) % 2,
                (int(edge["sample_index"]) - pass_index) % samples_per_edge,
                index,
            )
            for index, edge in enumerate(edges)
            if int(edge["generated_direction_id"]) == direction_id and index not in used
        ]
        if not options:
            continue
        best = min(options)
        used.add(best[-1])
        chosen.append((best[-1], direction_id, 1.0 / (1.0 + best[0] + best[1])))
    return G8PortfolioSelection(
        candidate_indices=torch.tensor([value[0] for value in chosen], dtype=torch.long, device=device),
        target_directions=torch.tensor([value[1] for value in chosen], dtype=torch.long, device=device),
        scores=torch.tensor([value[2] for value in chosen], dtype=torch.float32, device=device),
        selection_sources=tuple(SELECTION_SOURCE for _ in chosen),
    )


__all__ = [
    "PURSUIT_MAXIMUM_SECTOR_GAP_RAD",
    "SELECTION_SOURCE",
    "pursuit_contact_step",
    "pursuit_edge_grid",
    "pursuit_rank_score",
    "pursuit_sector_gap_rad",
    "select_closed_loop_pursuit_portfolio",
]
