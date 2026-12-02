"""Joint time-conditioned contact/repair priors, preserving the U4 Flow game."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ..g8.dynamics import G8DynamicsConfig
from ..g8.model import G8WorldContext
from ..g9.model import G9PortfolioConditions, WorldFlowG9Config
from ..u4.model import TRAINING_CONTRACT, WorldFlowU4, load_u4

U5_SCHEMA = "worldflowtest.time_coupled_contact_prior_u5_v1"
MODEL_FAMILY = "u5_time_coupled"


class WorldFlowU5(WorldFlowU4):
    def __init__(self, config: WorldFlowG9Config, dynamics: G8DynamicsConfig) -> None:
        super().__init__(config, dynamics)
        if config.variable_horizon_flow or not config.contact_state_conditioning:
            raise ValueError("U5 currently requires fixed horizon and contact-state priors")
        self.u5_contact_time = nn.Linear(3, config.model_dim, bias=False)
        nn.init.zeros_(self.u5_contact_time.weight)

    def bound_conditions(
        self,
        context: G8WorldContext,
        directions: Tensor,
        covered: Tensor,
        budget: int,
        ttc: Tensor | None = None,
    ) -> G9PortfolioConditions:
        # Choose/validate time once. It can be learned, factual, or assigned.
        original = super().bound_conditions(context, directions, covered, budget, ttc)
        seconds = original.desired_ttc_seconds[:, 0]
        phase = seconds / (self.config.horizon * self.dynamics.dt_seconds)
        features = torch.stack((phase, (math.pi * phase).sin(), (math.pi * phase).cos()), -1)
        residual = self.state_embedding(covered, budget)[None] + self.u5_contact_time(
            features.to(self.u5_contact_time.weight.dtype)
        )
        # All contact/mechanism/prior/gate heads now receive that SAME time.
        coupled = self.direction_conditions(
            context, directions[:, None], slot_condition_residual=residual[:, None]
        )
        # Do not let the second head evaluation silently predict a different TTC.
        return replace(coupled, desired_ttc_seconds=seconds[:, None])


def migrate(donor: WorldFlowU4) -> WorldFlowU5:
    model = WorldFlowU5(donor.config, donor.dynamics).to(next(donor.parameters()).device)
    weights = model.state_dict()
    weights.update(donor.state_dict())
    model.load_state_dict(weights, strict=True)
    return model.eval()


def initialize(path: Path, device: torch.device) -> WorldFlowU5:
    return migrate(load_u4(path, device)[0])


def load_u5(path: Path, device: torch.device) -> tuple[WorldFlowU5, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    binding = payload.get("trial_binding", {})
    if (
        payload.get("schema") != U5_SCHEMA
        or binding.get("training_contract") != TRAINING_CONTRACT
        or binding.get("config", {}).get("model_family") != MODEL_FAMILY
    ):
        raise ValueError("not an explicit time-coupled U5 checkpoint")
    if any(
        payload.get(k) is not False
        for k in ("validation_split_accessed", "sealed_test_accessed", "scientific_claims_allowed")
    ):
        raise ValueError("U5 accepts only train-development checkpoints")
    model = WorldFlowU5(
        WorldFlowG9Config(**payload["model_config"]), G8DynamicsConfig(**payload["dynamics_config"])
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.eval(), payload
