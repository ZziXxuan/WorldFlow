"""Separately versioned U5 Flow/world-response model with geometry event timing."""

from pathlib import Path

import torch

from ..g8.dynamics import G8DynamicsConfig
from ..g9.model import WorldFlowG9Config
from ..u3.model import FirstContactOutcomeHead
from ..u4.model import TRAINING_CONTRACT
from ..u5.model import WorldFlowU5, load_u5
from .delayed_geometry_events import GeometryFirstContactDistribution

SCHEMA = "worldflowtest.u6_geometry_delay_model_v1"
MODEL_FAMILY = "u6_geometry_delay"


class GeometryOutcomeHead(FirstContactOutcomeHead):
    def __init__(self, config, minimum_response_s):
        super().__init__(config, minimum_response_s)
        self.geometry_distribution = GeometryFirstContactDistribution()

    def event_distribution(self, hazard, logits, mask, margin, dt_seconds):
        # No free learned collision-risk residual enters this distribution.
        # Existing direction/validity/offroad supervision is retained.
        return self.geometry_distribution(
            margin,
            logits,
            mask,
            dt_seconds=dt_seconds,
            minimum_response_s=self.minimum_response_s,
        )


class WorldFlowGeometryU6(WorldFlowU5):
    def __init__(self, config, dynamics):
        super().__init__(config, dynamics)
        self.outcome_head = GeometryOutcomeHead(
            self.outcome_head.config, config.minimum_response_time_s
        )


def migrate(donor: WorldFlowU5):
    model = WorldFlowGeometryU6(donor.config, donor.dynamics).to(next(donor.parameters()).device)
    missing, unexpected = model.load_state_dict(donor.state_dict(), strict=False)
    if (
        set(missing)
        != {
            "outcome_head.geometry_distribution.log_clearance_scale",
            "outcome_head.geometry_distribution.log_delay_scale",
        }
        or unexpected
    ):
        raise ValueError("unexpected U5 migration state")
    return model.eval()


def initialize(path: Path, device: torch.device):
    return migrate(load_u5(path, device)[0])


def load_geometry_u6(path: Path, device: torch.device):
    payload = torch.load(path, map_location=device, weights_only=False)
    binding = payload.get("trial_binding", {})
    if (
        payload.get("schema") != SCHEMA
        or binding.get("training_contract") != TRAINING_CONTRACT
        or binding.get("config", {}).get("model_family") != MODEL_FAMILY
    ):
        raise ValueError("not a geometry-delay U6 checkpoint")
    if any(
        payload.get(k) is not False
        for k in ("validation_split_accessed", "sealed_test_accessed", "scientific_claims_allowed")
    ):
        raise ValueError("U6 accepts only explicit development checkpoints")
    model = WorldFlowGeometryU6(
        WorldFlowG9Config(**payload["model_config"]), G8DynamicsConfig(**payload["dynamics_config"])
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.eval(), payload
