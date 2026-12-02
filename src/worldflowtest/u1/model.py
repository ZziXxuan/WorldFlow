"""U1: scene-token, coverage/budget-conditioned joint control Flow.

The native execution boundary is unchanged. Candidate slots are separate
experiments, not vehicles that must coexist in a single attacked world.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ..g8.dynamics import G8DynamicsConfig
from ..g8.model import G8WorldContext
from ..g9.model import (
    G9PortfolioConditions,
    G9SetFlowVectorField,
    PlannerConditionedSetFlowWorldModelG9,
    WorldFlowG9Config,
)
from ..g9.runtime import load_worldflow_g9_checkpoint

U1_SCHEMA = "worldflowtest.coverage_conditioned_worldflow_u1_v1"


@dataclass(frozen=True)
class U1Context(G8WorldContext):
    scene_memory: Tensor | None = None
    scene_memory_mask: Tensor | None = None
    covered: Tensor | None = None
    attack_budget: Tensor | None = None


def _states(value: Tensor) -> Tensor:
    return torch.cat(
        (
            value[..., :2] / 50,
            value[..., 2:3] / 20,
            value[..., 3:4].sin(),
            value[..., 3:4].cos(),
        ),
        dim=-1,
    )


class U1AxialFlow(G9SetFlowVectorField):
    """Interleave temporal attention and cross-candidate attention at each step.

    All inherited field tensors can be initialized from G18. Unlike its pooled
    slot exchange, this field exchanges trajectory information at each timestep.
    """

    def forward(
        self,
        controls: Tensor,
        flow_time: Tensor,
        condition: Tensor,
        direction_targets: Tensor,
        mechanism_probability: Tensor,
        desired_ttc_seconds: Tensor,
        contact_state: Tensor,
        temporal_mask: Tensor | None = None,
        slot_condition_residual: Tensor | None = None,
    ) -> Tensor:
        b, k, t, channels = controls.shape
        if channels != 2 or t != self.config.horizon or k > 8:
            raise ValueError("U1 controls must be [B,K<=8,horizon,2]")
        # U1 trial keeps G18's fixed 30-step prediction/execution contract.
        if temporal_mask is not None and not bool(temporal_mask.all()):
            raise ValueError("U1 trial uses complete fixed-horizon generation")
        time = torch.stack(
            (
                flow_time,
                (math.pi * flow_time).sin(),
                (math.pi * flow_time).cos(),
                (2 * math.pi * flow_time).sin(),
                (2 * math.pi * flow_time).cos(),
            ),
            dim=-1,
        )
        ttc = desired_ttc_seconds / (0.1 * t)
        ttc = torch.stack((ttc, (math.pi * ttc).sin(), (math.pi * ttc).cos()), -1)
        slot = (
            self.condition_projection(condition)[:, None]
            + self.direction_embedding(direction_targets)
            + mechanism_probability.to(self.mechanism_embedding.weight.dtype)
            @ self.mechanism_embedding.weight
            + self.time_projection(time)[:, None]
            + self.ttc_projection(ttc)
        )
        if slot_condition_residual is not None:
            slot = slot + slot_condition_residual
        if self.contact_projection is not None:
            slot = slot + self.contact_projection(contact_state)
        x = (
            self.control_projection(controls)
            + slot[:, :, None]
            + self.temporal_position
            + self.slot_position[:, :k]
        )
        for index, temporal in enumerate(self.temporal_encoder.layers):
            x = temporal(x.reshape(b * k, t, -1)).reshape(b, k, t, -1)
            if index < len(self.set_encoder.layers):
                layer = self.set_encoder.layers[index]
                x = layer(x.transpose(1, 2).reshape(b * t, k, -1))
                x = x.reshape(b, t, k, -1).transpose(1, 2)
        return self.output(x)


class WorldFlowU1(PlannerConditionedSetFlowWorldModelG9):
    """One model with a measured-response branch and a trainable set generator."""

    def __init__(self, config: WorldFlowG9Config, dynamics: G8DynamicsConfig) -> None:
        if config.variable_horizon_flow:
            raise ValueError("U1 single trial requires a fixed horizon")
        super().__init__(config, dynamics)
        self.set_flow = U1AxialFlow(self.set_flow.config)
        if self.repair_set_flow is not None:
            self.repair_set_flow = U1AxialFlow(self.repair_set_flow.config)
        d = config.model_dim
        self.u1_history = nn.Linear(10, d)
        self.u1_map = nn.Linear(2, d)
        self.u1_probe = nn.Linear(7, d)
        self.u1_types = nn.Embedding(5, d)
        self.u1_state = nn.Sequential(nn.Linear(9, d), nn.SiLU(), nn.Linear(d, d))
        self.u1_angle = nn.Linear(4, d)
        layer = nn.TransformerEncoderLayer(
            d,
            config.num_heads,
            config.feedforward_dim,
            config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.u1_scene = nn.TransformerEncoder(layer, 2)
        decoder = nn.TransformerDecoderLayer(
            d,
            config.num_heads,
            config.feedforward_dim,
            config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.u1_queries = nn.TransformerDecoder(decoder, 2)
        self.u1_query_norm = nn.LayerNorm(d)

    def encode_context(self, **inputs: Any) -> U1Context:
        base = super().encode_context(**inputs)
        histories = torch.cat(
            (
                inputs["ego_history"][:, None],
                inputs["attacker_history"][:, None],
                inputs["neighbor_history"],
            ),
            dim=1,
        )
        masks = torch.cat(
            (
                inputs["ego_history_mask"][:, None],
                inputs["attacker_history_mask"][:, None],
                inputs["neighbor_history_mask"],
            ),
            dim=1,
        )
        states = _states(histories)
        h = states.shape[-2]
        indices = torch.arange(h, device=states.device)
        last = torch.where(masks, indices, -1).amax(-1).clamp_min(0)
        latest = states.gather(-2, last[..., None, None].expand(-1, -1, 1, 5)).squeeze(
            -2
        )
        mean = (states * masks[..., None]).sum(-2) / masks.sum(
            -1, keepdim=True
        ).clamp_min(1)
        roles = torch.full(
            (histories.shape[1],), 2, device=states.device, dtype=torch.long
        )
        roles[0], roles[1] = 0, 1
        actors = (
            self.u1_history(torch.cat((latest, mean), -1)) + self.u1_types(roles)[None]
        )
        maps = self.u1_map(inputs["map_context"] / 50) + self.u1_types.weight[3]
        probe = _states(inputs["planner_probe"])
        time = torch.linspace(
            0, 1, probe.shape[1], device=probe.device, dtype=probe.dtype
        )
        phase = torch.stack(((math.pi * time).sin(), (math.pi * time).cos()), -1)
        probe = self.u1_probe(
            torch.cat((probe, phase[None].expand(probe.shape[0], -1, -1)), -1)
        )
        probe = probe + self.u1_types.weight[4]
        mask = torch.cat(
            (masks.any(-1), inputs["map_mask"], inputs["planner_probe_mask"]), -1
        )
        memory = self.u1_scene(
            torch.cat((actors, maps, probe), 1), src_key_padding_mask=~mask
        )
        return U1Context(
            **{f.name: getattr(base, f.name) for f in fields(G8WorldContext)},
            scene_memory=memory,
            scene_memory_mask=mask,
        )

    def with_test_state(
        self, context: G8WorldContext, covered: Tensor, attack_budget: Tensor
    ) -> U1Context:
        if not isinstance(context, U1Context):
            raise TypeError("U1 generation requires its scene-token context")
        if covered.shape != (context.batch_size, 8) or covered.dtype != torch.bool:
            raise ValueError("coverage must be boolean [B,8]")
        if (
            attack_budget.shape != (context.batch_size,)
            or not torch.isfinite(attack_budget).all()
        ):
            raise ValueError("attack budget must be finite [B]")
        if bool(((attack_budget < 1) | (attack_budget > 16)).any()):
            raise ValueError("U1 attack microbudget must lie in [1,16]")
        return replace(context, covered=covered, attack_budget=attack_budget)

    def direction_conditions(
        self,
        context: G8WorldContext,
        directions: Tensor,
        *,
        slot_condition_residual: Tensor | None = None,
    ) -> G9PortfolioConditions:
        if not isinstance(context, U1Context) or context.scene_memory is None:
            raise TypeError("U1 context lacks scene memory")
        if context.scene_memory_mask is None:
            raise TypeError("U1 context lacks scene mask")
        covered = (
            torch.zeros(
                context.batch_size, 8, dtype=torch.bool, device=context.condition.device
            )
            if context.covered is None
            else context.covered
        )
        budget = (
            torch.full((context.batch_size,), 16.0, device=context.condition.device)
            if context.attack_budget is None
            else context.attack_budget
        )
        state = self.u1_state(torch.cat((covered.float(), (budget / 16)[:, None]), -1))
        angles = torch.arange(8, device=context.condition.device) * (math.pi / 4)
        circular = torch.stack(
            (angles.sin(), angles.cos(), (2 * angles).sin(), (2 * angles).cos()), -1
        )
        query = (
            context.condition[:, None] + state[:, None] + self.u1_angle(circular)[None]
        )
        tokens = self.u1_query_norm(
            self.u1_queries(
                query,
                context.scene_memory,
                memory_key_padding_mask=~context.scene_memory_mask,
            )
        )
        selected = tokens.gather(
            1, directions[..., None].expand(-1, -1, tokens.shape[-1])
        )
        if slot_condition_residual is not None:
            selected = selected + slot_condition_residual
        return super().direction_conditions(
            context, directions, slot_condition_residual=selected
        )


def initialize_u1(
    path: Path, device: torch.device
) -> tuple[WorldFlowU1, dict[str, Any]]:
    donor, payload = load_worldflow_g9_checkpoint(path, device)
    model = WorldFlowU1(donor.config, donor.dynamics).to(device)
    missing = model.load_state_dict(donor.state_dict(), strict=False)
    if missing.unexpected_keys or any(
        not key.startswith("u1_") for key in missing.missing_keys
    ):
        raise ValueError("U1 donor migration changed unexpected tensors")
    return model, payload


def load_u1(path: Path, device: torch.device) -> tuple[WorldFlowU1, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("schema") != U1_SCHEMA:
        raise ValueError("unsupported U1 checkpoint")
    for key in (
        "validation_split_accessed",
        "sealed_test_accessed",
        "scientific_claims_allowed",
    ):
        if payload.get(key) is not False:
            raise ValueError("U1 trial checkpoint must be train-development only")
    model = WorldFlowU1(
        WorldFlowG9Config(**payload["model_config"]),
        G8DynamicsConfig(**payload["dynamics_config"]),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.eval(), payload
