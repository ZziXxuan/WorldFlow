"""Causal planner-specific posterior over generated and realized G8 directions."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor

from .g8.collision_geometry import G8_CONTACT_DIRECTIONS


@dataclass
class PlannerDirectionPosterior:
    """Blend model direction probabilities with completed native collisions.

    The model prediction is a candidate-specific Dirichlet prior.  Counts are
    indexed by the direction used to generate the attack and the physical
    first-contact direction returned by the simulator.  With no completed
    evidence, calibration is exactly the identity.
    """

    prior_strength: float = 8.0
    _counts: Tensor = field(
        default_factory=lambda: torch.zeros(
            len(G8_CONTACT_DIRECTIONS),
            len(G8_CONTACT_DIRECTIONS),
            dtype=torch.float64,
        ),
        init=False,
        repr=False,
    )
    completed_attacks_observed: int = field(default=0, init=False)
    valid_collision_updates: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.prior_strength) or self.prior_strength <= 0.0:
            raise ValueError("direction-posterior prior strength must be positive")

    def calibrate(
        self,
        direction_probability: Tensor,
        generated_direction_ids: Tensor,
    ) -> Tensor:
        directions = len(G8_CONTACT_DIRECTIONS)
        if direction_probability.ndim != 2 or direction_probability.shape[1] != directions:
            raise ValueError("direction probability must have shape [K,8]")
        if generated_direction_ids.shape != direction_probability.shape[:1]:
            raise ValueError("generated direction ids must have shape [K]")
        if generated_direction_ids.is_floating_point() or generated_direction_ids.is_complex():
            raise TypeError("generated direction ids must be integer")
        if torch.any((generated_direction_ids < 0) | (generated_direction_ids >= directions)):
            raise ValueError("generated direction id lies outside G8")
        if not direction_probability.is_floating_point() or not bool(
            torch.isfinite(direction_probability).all()
        ):
            raise ValueError("direction probabilities must be finite floating point")
        if torch.any(direction_probability < 0.0):
            raise ValueError("direction probabilities cannot be negative")
        normalized = direction_probability / direction_probability.sum(
            -1, keepdim=True
        ).clamp_min(torch.finfo(direction_probability.dtype).eps)
        counts = self._counts.to(
            device=direction_probability.device,
            dtype=direction_probability.dtype,
        )[generated_direction_ids.long()]
        total = counts.sum(-1, keepdim=True)
        posterior = (
            self.prior_strength * normalized + counts
        ) / (self.prior_strength + total)
        return posterior / posterior.sum(-1, keepdim=True).clamp_min(
            torch.finfo(posterior.dtype).eps
        )

    def observe(
        self,
        *,
        generated_direction_id: int,
        collision: bool,
        invalid_attack: bool,
        offroad: bool,
        realized_direction_id: int | None,
    ) -> None:
        directions = len(G8_CONTACT_DIRECTIONS)
        if isinstance(generated_direction_id, bool) or not 0 <= generated_direction_id < directions:
            raise ValueError("generated direction id lies outside G8")
        if realized_direction_id is not None and (
            isinstance(realized_direction_id, bool)
            or not 0 <= realized_direction_id < directions
        ):
            raise ValueError("realized direction id lies outside G8")
        self.completed_attacks_observed += 1
        if collision and not invalid_attack and not offroad:
            if realized_direction_id is None:
                raise ValueError("valid collision lacks a realized G8 direction")
            self._counts[generated_direction_id, realized_direction_id] += 1.0
            self.valid_collision_updates += 1

    def audit(self) -> dict[str, object]:
        return {
            "prior_strength": self.prior_strength,
            "completed_attacks_observed": self.completed_attacks_observed,
            "valid_collision_updates": self.valid_collision_updates,
            "generated_direction_collision_counts": self._counts.tolist(),
        }
