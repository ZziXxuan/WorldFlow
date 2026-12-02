"""U4 routes shared scene interactions into eight learned control decoders.

Both original experts remain. Only the final decoder is specialized; actor
binding, Heun integration, measured-history dynamics and native routing stay
unchanged. Every head starts as an exact copy of the U3 shared decoder.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..g8.dynamics import G8DynamicsConfig
from ..g9.model import G9PortfolioConditions, WorldFlowG9Config
from ..u2.model import BoundField
from ..u3.model import WorldFlowU3, load_u3

U4_SCHEMA = "worldflowtest.direction_specialized_first_contact_set_flow_u4_v1"
TRAINING_CONTRACT = "native_direction_decoders_requested_event_and_discovery_cost_v1"


class DirectionDecoder(nn.Module):
    """Packed MLPs, one per requested direction; no CPU loop or hard outcome gate."""

    def __init__(self, donor: nn.Sequential) -> None:
        super().__init__()
        self.norm = donor[0]
        hidden, final = donor[1], donor[3]
        if not isinstance(hidden, nn.Linear) or not isinstance(final, nn.Linear):
            raise TypeError("expected LayerNorm/Linear/GELU/Linear donor")
        self.hidden_weight = nn.Parameter(hidden.weight.detach().repeat(8, 1, 1))
        self.hidden_bias = nn.Parameter(hidden.bias.detach().repeat(8, 1))
        self.final_weight = nn.Parameter(final.weight.detach().repeat(8, 1, 1))
        self.final_bias = nn.Parameter(final.bias.detach().repeat(8, 1))

    def forward(self, features: Tensor, directions: Tensor) -> Tensor:
        if features.ndim != 3 or directions.shape != (len(features),):
            raise ValueError("direction decoder expects [N,T,D] and directions [N]")
        if directions.dtype != torch.long or directions.device != features.device:
            raise ValueError("directions must be int64 on the feature device")
        if bool(((directions < 0) | (directions > 7)).any()):
            raise ValueError("requested direction outside eight classes")
        hidden = (
            torch.bmm(self.norm(features), self.hidden_weight[directions].transpose(1, 2))
            + self.hidden_bias[directions, None]
        )
        return (
            torch.bmm(F.gelu(hidden), self.final_weight[directions].transpose(1, 2))
            + self.final_bias[directions, None]
        )


class DirectionField(BoundField):
    def __init__(self, config: WorldFlowG9Config) -> None:
        super().__init__(config)
        # Replace the registered Sequential decoder, not the shared backbone.
        self.add_module("output", DirectionDecoder(self.output))

    def bound(
        self,
        controls: Tensor,
        time: Tensor,
        context: Tensor,
        conditions: G9PortfolioConditions,
        state: Tensor,
    ) -> Tensor:
        # Same actor-bound, permutation-equivariant shared Transformer as U2/U3.
        n, t, _ = controls.shape
        direction = conditions.direction_targets[:, 0]
        ttc = conditions.desired_ttc_seconds[:, 0] / (t * 0.1)
        phase = torch.stack((ttc, (math.pi * ttc).sin(), (math.pi * ttc).cos()), -1)
        time = time.expand(n)
        tf = torch.stack(
            (
                time,
                (math.pi * time).sin(),
                (math.pi * time).cos(),
                (2 * math.pi * time).sin(),
                (2 * math.pi * time).cos(),
            ),
            -1,
        )
        token = (
            self.condition_projection(context)
            + self.direction_embedding(direction)
            + conditions.mechanism_probability[:, 0].to(self.mechanism_embedding.weight.dtype)
            @ self.mechanism_embedding.weight
            + self.ttc_projection(phase)
            + self.time_projection(tf)
            + state
        )
        if self.contact_projection is not None:
            token = token + self.contact_projection(conditions.contact_state[:, 0])
        x = (
            self.control_projection(controls)
            + token[:, None]
            + self.temporal_position[0]
            + self.slot_position[0, direction]
        )
        x = self.temporal_encoder(x)
        shared = self.set_encoder(x.mean(1)[None])[0]
        return cast(Tensor, cast(DirectionDecoder, self.output)(x + shared[:, None], direction))


class WorldFlowU4(WorldFlowU3):
    def __init__(self, config: WorldFlowG9Config, dynamics: G8DynamicsConfig) -> None:
        super().__init__(config, dynamics)
        self.set_flow = DirectionField(self.set_flow.config)
        if self.repair_set_flow is None:
            raise ValueError("U4 requires both Flow experts")
        self.repair_set_flow = DirectionField(self.repair_set_flow.config)


def migrate(donor: WorldFlowU3) -> WorldFlowU4:
    """Exact function-preserving initialization, not distillation or new labels."""
    model = WorldFlowU4(donor.config, donor.dynamics).to(next(donor.parameters()).device)
    weights = dict(donor.state_dict())
    for prefix in ("set_flow.output.", "repair_set_flow.output."):
        original = {k[len(prefix) :]: weights.pop(k) for k in list(weights) if k.startswith(prefix)}
        for old, new in (
            ("0.weight", "norm.weight"),
            ("0.bias", "norm.bias"),
            ("1.weight", "hidden_weight"),
            ("1.bias", "hidden_bias"),
            ("3.weight", "final_weight"),
            ("3.bias", "final_bias"),
        ):
            value = original[old]
            weights[prefix + new] = (
                value
                if old.startswith("0.")
                else value.unsqueeze(0).repeat((8,) + (1,) * value.ndim)
            )
    model.load_state_dict(weights, strict=True)
    return model.eval()


def initialize(path: Path, device: torch.device) -> WorldFlowU4:
    return migrate(load_u3(path, device)[0])


def load_u4(path: Path, device: torch.device) -> tuple[WorldFlowU4, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if (
        payload.get("schema") != U4_SCHEMA
        or payload.get("trial_binding", {}).get("training_contract") != TRAINING_CONTRACT
    ):
        raise ValueError("not a direction-specialized U4 checkpoint")
    if any(
        payload.get(k) is not False
        for k in ("validation_split_accessed", "sealed_test_accessed", "scientific_claims_allowed")
    ):
        raise ValueError("U4 accepts only train-development checkpoints")
    model = WorldFlowU4(
        WorldFlowG9Config(**payload["model_config"]), G8DynamicsConfig(**payload["dynamics_config"])
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.eval(), payload
