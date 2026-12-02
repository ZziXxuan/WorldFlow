"""Learned scheduler for closed-loop pursuit attacks (v126).

The geometric pursuit scheduler (``g8_pursuit_selection``) gives every missing
direction one attempt and orders actors by anchor geometry.  It never predicts
what a closed-loop attack will do, and in the reference runs only 4-26 percent
of its attempts contact the requested sector.

This module replaces that ordering by a small network trained on native
closed-loop outcomes of training worlds.  For every candidate (actor, requested
direction, mechanism, contact step, generated controller coordinates) it
predicts the distribution over nine outcomes: a valid native contact in each of
the eight directions, or no valid contact.  Candidates are then chosen greedily
by the probability of landing in a direction that is still missing, with the
residual need of each direction discounted as candidates are added.

Only decision-time quantities enter the features: the pursuit grid's anchor
geometry, the candidate's own controller coordinates and the frozen model's
predictions for it.  The planner identity is not a feature, so the scheduler is
applied unchanged to a planner it has never seen.  Labels come only from native
execution.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .g8.runtime import G8PortfolioSelection

G8_DIRECTION_COUNT = 8
NO_CONTACT_CLASS = 8
SELECTION_SOURCE = "closed_loop_learned_scheduler"
SCHEDULER_FEATURE_NAMES: tuple[str, ...] = (
    "pursuit_anchor_distance_m",
    "pursuit_sector_gap_rad",
    "pursuit_rank",
    "contact_step_fraction",
    "mechanism_id",
    *(f"requested_direction_{index}" for index in range(G8_DIRECTION_COUNT)),
    "requested_direction_cos",
    "requested_direction_sin",
    *(f"controller_coordinate_{index}" for index in range(5)),
    "model_collision_probability",
    "model_validity_probability",
    "model_offroad_probability",
    "model_ttc_mean_s",
    *(f"model_direction_probability_{index}" for index in range(G8_DIRECTION_COUNT)),
)
SCHEDULER_SCHEMA = "worldflowtest.g8_learned_scheduler_v1"


def scheduler_features(
    edges: Sequence[Mapping[str, Any]],
    flat_predictions: Mapping[str, torch.Tensor],
    controller_coordinates: torch.Tensor,
) -> np.ndarray:
    """Decision-time feature matrix ``[N, F]`` for the pursuit candidate grid."""

    count = len(edges)
    coordinates = controller_coordinates.detach().float().cpu().numpy()
    if coordinates.shape != (count, 5):
        raise ValueError("controller coordinates must have shape [N, 5]")
    direction_probability = flat_predictions["direction_probability"].detach().float().cpu().numpy()
    if direction_probability.shape != (count, G8_DIRECTION_COUNT):
        raise ValueError("model direction probabilities must have shape [N, 8]")
    scalars = {
        name: flat_predictions[name].detach().float().cpu().numpy().reshape(count)
        for name in ("collision_probability", "validity_probability", "offroad_probability", "ttc_mean_s")
    }
    rows = np.zeros((count, len(SCHEDULER_FEATURE_NAMES)), dtype=np.float32)
    for index, edge in enumerate(edges):
        direction = int(edge["generated_direction_id"])
        one_hot = [0.0] * G8_DIRECTION_COUNT
        one_hot[direction] = 1.0
        angle = direction * math.pi / 4.0
        rows[index] = (
            float(edge["pursuit_anchor_distance_m"]),
            float(edge["pursuit_sector_gap_rad"]),
            float(edge["pursuit_rank"]),
            float(edge["contact_step"]) / 30.0,
            float(edge["mechanism_id"]),
            *one_hot,
            math.cos(angle),
            math.sin(angle),
            *coordinates[index].tolist(),
            float(scalars["collision_probability"][index]),
            float(scalars["validity_probability"][index]),
            float(scalars["offroad_probability"][index]),
            float(scalars["ttc_mean_s"][index]),
            *direction_probability[index].tolist(),
        )
    if not np.isfinite(rows).all():
        raise ValueError("scheduler features contain non-finite values")
    return rows


class SchedulerNetwork(torch.nn.Module):
    """Two hidden layers; nine outcome logits."""

    def __init__(self, features: int, hidden: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Linear(features, hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, G8_DIRECTION_COUNT + 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.body(features)


class LearnedScheduler:
    """Frozen ensemble of scheduler networks with their input normalization."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        if payload.get("schema") != SCHEDULER_SCHEMA:
            raise ValueError("unexpected learned-scheduler checkpoint")
        if tuple(payload["feature_names"]) != SCHEDULER_FEATURE_NAMES:
            raise ValueError("learned-scheduler feature contract differs from this runtime")
        self.mean = np.asarray(payload["feature_mean"], dtype=np.float32)
        self.std = np.asarray(payload["feature_std"], dtype=np.float32)
        self.networks: list[SchedulerNetwork] = []
        for state in payload["members"]:
            network = SchedulerNetwork(len(SCHEDULER_FEATURE_NAMES), int(payload["hidden"]), 0.0)
            network.load_state_dict(state)
            network.eval()
            self.networks.append(network)
        if not self.networks:
            raise ValueError("learned-scheduler checkpoint has no members")
        self.logical_sha256 = str(payload.get("logical_sha256", ""))

    @classmethod
    def load(cls, path: str | Path) -> "LearnedScheduler":
        return cls(torch.load(Path(path), map_location="cpu", weights_only=False))

    def outcome_probability_members(self, features: np.ndarray) -> np.ndarray:
        """Per-member probabilities ``[M, N, 9]``; their spread measures the scheduler's uncertainty."""

        normalized = torch.as_tensor((np.asarray(features, dtype=np.float32) - self.mean) / self.std)
        with torch.inference_mode():
            members = torch.stack([torch.softmax(network(normalized), dim=-1) for network in self.networks])
        return members.numpy().astype(np.float64)

    def outcome_probabilities(self, features: np.ndarray) -> np.ndarray:
        """Mean ensemble probability ``[N, 9]`` (eight directions, then no valid contact)."""

        normalized = torch.as_tensor((np.asarray(features, dtype=np.float32) - self.mean) / self.std)
        with torch.inference_mode():
            probabilities = torch.stack(
                [torch.softmax(network(normalized), dim=-1) for network in self.networks]
            ).mean(dim=0)
        return probabilities.numpy().astype(np.float64)


def select_learned_closed_loop_portfolio(
    edges: Sequence[Mapping[str, Any]],
    discovered: Iterable[int],
    attempts: Mapping[tuple[str, int], int],
    outcome_probabilities: np.ndarray,
    *,
    parallel_slots: int,
    minimum_gain: float,
    relative_gain: float | None = None,
    attempt_decay: float = 0.5,
    uncertainty: np.ndarray | None = None,
    exploration_weight: float = 0.0,
    device: torch.device | str = "cpu",
) -> G8PortfolioSelection:
    """Greedy expected-coverage selection over the pursuit grid.

    With ``uncertainty`` (ensemble standard deviation, ``[N, 9]``) and a positive
    ``exploration_weight`` the value of a candidate is optimistic: mean plus
    weight times spread, per still-missing direction.  The residual need of a
    direction is still discounted by the mean probability only.

    The value of a candidate is the probability that its native contact lands in
    a still-missing direction, summed over those directions with a residual
    weight that shrinks as selected candidates already promise that direction.
    A candidate whose (actor, requested direction) was tried before in this run
    is discounted by ``attempt_decay`` per earlier attempt.  The first candidate
    is always taken (the world's conditioning cost is already paid); further
    ones need a gain of at least ``minimum_gain``.
    """

    if isinstance(parallel_slots, bool) or parallel_slots <= 0:
        raise ValueError("parallel slots must be positive")
    probabilities = np.asarray(outcome_probabilities, dtype=np.float64)
    if probabilities.shape != (len(edges), G8_DIRECTION_COUNT + 1):
        raise ValueError("outcome probabilities must have shape [N, 9]")
    covered = set(int(value) for value in discovered)
    residual = np.asarray(
        [0.0 if direction in covered else 1.0 for direction in range(G8_DIRECTION_COUNT)]
    )
    discount = np.asarray(
        [
            attempt_decay ** attempts.get((str(edge["actor_id"]), int(edge["generated_direction_id"])), 0)
            for edge in edges
        ]
    )
    chosen: list[tuple[int, int, float]] = []
    used: set[int] = set()
    used_pairs: set[tuple[str, int]] = set()
    while len(chosen) < parallel_slots and residual.sum() > 0.0:
        optimistic = probabilities[:, :G8_DIRECTION_COUNT]
        if uncertainty is not None and exploration_weight > 0.0:
            optimistic = np.clip(
                optimistic + exploration_weight * np.asarray(uncertainty, dtype=np.float64)[:, :G8_DIRECTION_COUNT],
                0.0,
                1.0,
            )
        gains = (optimistic * residual[None]).sum(axis=1) * discount
        for index, edge in enumerate(edges):
            if index in used or (str(edge["actor_id"]), int(edge["generated_direction_id"])) in used_pairs:
                gains[index] = -1.0
        if len(gains) == 0:
            break
        best = int(np.argmax(gains))
        if gains[best] < 0.0:
            break
        if chosen:
            # Absolute rule: a fixed minimum gain.  Relative rule: a further attack in
            # this world costs only its execution, while the next world also costs its
            # conditioning, so it is worth taking when its gain is at least the stated
            # fraction of this world's best gain.
            threshold = minimum_gain if relative_gain is None else relative_gain * chosen[0][2]
            if gains[best] < threshold:
                break
        edge = edges[best]
        used.add(best)
        used_pairs.add((str(edge["actor_id"]), int(edge["generated_direction_id"])))
        chosen.append((best, int(edge["generated_direction_id"]), float(gains[best])))
        residual = residual * (1.0 - probabilities[best, :G8_DIRECTION_COUNT])
    return G8PortfolioSelection(
        candidate_indices=torch.tensor([value[0] for value in chosen], dtype=torch.long, device=device),
        target_directions=torch.tensor([value[1] for value in chosen], dtype=torch.long, device=device),
        scores=torch.tensor([value[2] for value in chosen], dtype=torch.float32, device=device),
        selection_sources=tuple(SELECTION_SOURCE for _ in chosen),
    )


__all__ = [
    "LearnedScheduler",
    "NO_CONTACT_CLASS",
    "SCHEDULER_FEATURE_NAMES",
    "SCHEDULER_SCHEMA",
    "SELECTION_SOURCE",
    "SchedulerNetwork",
    "scheduler_features",
    "select_learned_closed_loop_portfolio",
]


def select_learned_per_direction_portfolio(
    edges: Sequence[Mapping[str, Any]],
    discovered: Iterable[int],
    attempts: Mapping[tuple[str, int], int],
    outcome_probabilities: np.ndarray,
    *,
    parallel_slots: int,
    attempt_decay: float = 0.5,
    device: torch.device | str = "cpu",
) -> G8PortfolioSelection:
    """Keep the pursuit structure, learn the choice inside it.

    Like the geometric scheduler, every still-missing direction receives one
    attempt per world visit (if the grid offers an edge for it), so a rare
    direction keeps being tried.  Which actor, mechanism and sample is tried is
    no longer the geometric order but the highest predicted probability of a
    valid native contact in that direction, discounted by earlier attempts on
    the same (actor, direction) in this run.
    """

    if isinstance(parallel_slots, bool) or parallel_slots <= 0:
        raise ValueError("parallel slots must be positive")
    probabilities = np.asarray(outcome_probabilities, dtype=np.float64)
    if probabilities.shape != (len(edges), G8_DIRECTION_COUNT + 1):
        raise ValueError("outcome probabilities must have shape [N, 9]")
    covered = set(int(value) for value in discovered)
    chosen: list[tuple[int, int, float]] = []
    for direction_id in range(G8_DIRECTION_COUNT):
        if direction_id in covered or len(chosen) == parallel_slots:
            continue
        best_index, best_value = -1, -1.0
        for index, edge in enumerate(edges):
            if int(edge["generated_direction_id"]) != direction_id:
                continue
            value = probabilities[index, direction_id] * attempt_decay ** attempts.get(
                (str(edge["actor_id"]), direction_id), 0
            )
            if value > best_value:
                best_index, best_value = index, value
        if best_index >= 0:
            chosen.append((best_index, direction_id, float(best_value)))
    return G8PortfolioSelection(
        candidate_indices=torch.tensor([value[0] for value in chosen], dtype=torch.long, device=device),
        target_directions=torch.tensor([value[1] for value in chosen], dtype=torch.long, device=device),
        scores=torch.tensor([value[2] for value in chosen], dtype=torch.float32, device=device),
        selection_sources=tuple(SELECTION_SOURCE + "_per_direction" for _ in chosen),
    )
