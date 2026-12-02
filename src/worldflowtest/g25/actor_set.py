"""Learned multi-actor assignment for planner-conditioned Set-Flow generation.

G9--G24 generated all eight requested directions from one attacker context at a
time. Native execution, however, assigns different directions to different
vehicles already present in a Waymo scene. G25 makes that actor set part of the
network: it predicts an actor-by-direction utility matrix, keeps analytical
reachability as a hard support mask, and conditions every actor token on the
whole scene-level actor set.

This module never establishes a collision. It only routes generation; native
simulator execution remains the label and discovery authority.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..g8.collision_geometry import G8_CONTACT_DIRECTIONS
from ..g9.model import PlannerConditionedSetFlowWorldModelG9

G25_CHECKPOINT_SCHEMA = "worldflowtest.planner_conditioned_actor_set_flow_g25_v1"


@dataclass(frozen=True)
class G25ActorSetConfig:
    """Architecture and optimization contract for actor-set assignment."""

    actor_feature_dim: int = 10
    edge_feature_dim: int = 5
    model_dim: int = 192
    num_heads: int = 6
    feedforward_dim: int = 768
    set_layers: int = 2
    dropout: float = 0.1
    assignment_temperature: float = 0.65
    analytic_score_scale: float = 0.75
    physical_actor_set_only: bool = False
    direction_specific_residual: bool = False

    def __post_init__(self) -> None:
        integers = (
            self.actor_feature_dim,
            self.edge_feature_dim,
            self.model_dim,
            self.num_heads,
            self.feedforward_dim,
            self.set_layers,
        )
        if any(isinstance(value, bool) or value <= 0 for value in integers):
            raise ValueError("G25 dimensions must be positive integers")
        if self.actor_feature_dim != 10 or self.edge_feature_dim != 5:
            raise ValueError("G25 requires the audited 10-D actor and 5-D edge features")
        if self.model_dim % self.num_heads:
            raise ValueError("G25 model_dim must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("G25 dropout must lie in [0,1)")
        if not isinstance(self.physical_actor_set_only, bool):
            raise TypeError("G25 physical_actor_set_only must be boolean")
        if not isinstance(self.direction_specific_residual, bool):
            raise TypeError("G25 direction_specific_residual must be boolean")
        if self.direction_specific_residual and not self.physical_actor_set_only:
            raise ValueError(
                "direction-specific actor-set residual requires physical-only inputs"
            )
        positive = (self.assignment_temperature, self.analytic_score_scale)
        if any(not math.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("G25 assignment scales must be finite and positive")


@dataclass(frozen=True)
class G25ActorSetAssignment:
    """Differentiable assignment plus hard deployment decision."""

    utility_logits: Tensor
    assignment_probability: Tensor
    selected_actor_index: Tensor
    reachable_direction_mask: Tensor
    conditioned_actor_tokens: Tensor
    direction_portfolio_tokens: Tensor
    actor_condition_residual: Tensor
    actor_direction_residual: Tensor | None


def _last_valid_state(states: Tensor, mask: Tensor, *, name: str) -> Tensor:
    if states.ndim != 3 or states.shape[-1] != 4:
        raise ValueError(f"G25 {name} states must have shape [N,H,4]")
    if tuple(mask.shape) != tuple(states.shape[:2]) or mask.dtype != torch.bool:
        raise TypeError(f"G25 {name} mask must be boolean [N,H]")
    if mask.device != states.device:
        raise ValueError(f"G25 {name} mask must share the state device")
    if torch.any(mask.sum(dim=-1) == 0):
        raise ValueError(f"G25 {name} history cannot be empty")
    steps = torch.arange(states.shape[1], device=states.device)[None].expand_as(mask)
    last = torch.where(mask, steps, -1).amax(dim=-1)
    rows = torch.arange(states.shape[0], device=states.device)
    return states[rows, last]


def actor_relative_features(
    ego_history: Tensor,
    attacker_history: Tensor,
    ego_history_mask: Tensor,
    attacker_history_mask: Tensor,
) -> Tensor:
    """Return metric, ego-frame features for one or more real attacker rows."""

    ego = _last_valid_state(ego_history, ego_history_mask, name="ego")
    actor = _last_valid_state(attacker_history, attacker_history_mask, name="attacker")
    if ego.shape != actor.shape:
        raise ValueError("G25 ego and attacker batches must align")
    delta = actor[:, :2] - ego[:, :2]
    cosine = ego[:, 3].cos()
    sine = ego[:, 3].sin()
    longitudinal = delta[:, 0] * cosine + delta[:, 1] * sine
    lateral = -delta[:, 0] * sine + delta[:, 1] * cosine
    distance = torch.hypot(longitudinal, lateral)
    bearing = torch.atan2(lateral, longitudinal)
    relative_yaw = torch.atan2(
        torch.sin(actor[:, 3] - ego[:, 3]),
        torch.cos(actor[:, 3] - ego[:, 3]),
    )
    closing_speed = ego[:, 2] - actor[:, 2]
    return torch.stack(
        (
            longitudinal / 80.0,
            lateral / 40.0,
            distance / 80.0,
            closing_speed / 20.0,
            actor[:, 2] / 44.0,
            bearing.sin(),
            bearing.cos(),
            relative_yaw.sin(),
            relative_yaw.cos(),
            torch.tanh(longitudinal / 20.0) * torch.tanh(lateral / 10.0),
        ),
        dim=-1,
    )


def actor_edge_features(actor_features: Tensor) -> Tensor:
    """Build actor-by-direction geometry without reading attacked outcomes."""

    if actor_features.ndim != 3 or actor_features.shape[-1] != 10:
        raise ValueError("G25 actor features must have shape [B,A,10]")
    longitudinal = actor_features[..., 0] * 80.0
    lateral = actor_features[..., 1] * 40.0
    distance = actor_features[..., 2]
    closing_speed = actor_features[..., 3]
    bearing = torch.atan2(lateral, longitudinal)
    directions = torch.arange(
        len(G8_CONTACT_DIRECTIONS),
        device=actor_features.device,
        dtype=actor_features.dtype,
    )
    target = directions * (math.pi / 4.0)
    delta = bearing[..., None] - target
    alignment = delta.cos()
    cross_alignment = delta.sin()
    return torch.stack(
        (
            alignment,
            cross_alignment,
            distance[..., None].expand_as(alignment),
            closing_speed[..., None].expand_as(alignment),
            actor_features[..., 4, None].expand_as(alignment),
        ),
        dim=-1,
    )


class G25ActorSetConditioner(nn.Module):
    """Score reachable actor-direction edges and couple the actor set."""

    def __init__(self, config: G25ActorSetConfig | None = None) -> None:
        super().__init__()
        self.config = config or G25ActorSetConfig()
        self.actor_condition_projection = nn.Sequential(
            nn.LayerNorm(self.config.model_dim),
            nn.Linear(self.config.model_dim, self.config.model_dim),
        )
        self.actor_feature_projection = nn.Sequential(
            nn.Linear(self.config.actor_feature_dim, self.config.model_dim),
            nn.SiLU(),
            nn.Linear(self.config.model_dim, self.config.model_dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.config.model_dim,
            nhead=self.config.num_heads,
            dim_feedforward=self.config.feedforward_dim,
            dropout=self.config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.actor_set_encoder = nn.TransformerEncoder(layer, self.config.set_layers)
        self.direction_embedding = nn.Embedding(
            len(G8_CONTACT_DIRECTIONS), self.config.model_dim
        )
        self.edge_projection = nn.Sequential(
            nn.Linear(self.config.edge_feature_dim, self.config.model_dim),
            nn.SiLU(),
            nn.Linear(self.config.model_dim, self.config.model_dim),
        )
        self.utility_head = nn.Sequential(
            nn.LayerNorm(4 * self.config.model_dim),
            nn.Linear(4 * self.config.model_dim, self.config.feedforward_dim),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.feedforward_dim, 1),
        )
        self.actor_fusion = nn.Sequential(
            nn.LayerNorm(2 * self.config.model_dim),
            nn.Linear(2 * self.config.model_dim, self.config.feedforward_dim),
            nn.GELU(),
            nn.Linear(self.config.feedforward_dim, self.config.model_dim),
        )
        self.actor_direction_fusion = (
            nn.Sequential(
                nn.LayerNorm(4 * self.config.model_dim),
                nn.Linear(4 * self.config.model_dim, self.config.feedforward_dim),
                nn.GELU(),
                nn.Linear(self.config.feedforward_dim, self.config.model_dim),
            )
            if self.config.direction_specific_residual
            else None
        )
        self.output_norm = nn.LayerNorm(self.config.model_dim)

    def forward(
        self,
        actor_conditions: Tensor,
        actor_features: Tensor,
        edge_features: Tensor,
        actor_mask: Tensor,
        analytic_reachability_mask: Tensor,
    ) -> G25ActorSetAssignment:
        if actor_conditions.ndim != 3 or actor_conditions.shape[-1] != self.config.model_dim:
            raise ValueError("G25 actor conditions must have shape [B,A,D]")
        batch, actors, _ = actor_conditions.shape
        expected_actor = (batch, actors, self.config.actor_feature_dim)
        expected_edge = (
            batch,
            actors,
            len(G8_CONTACT_DIRECTIONS),
            self.config.edge_feature_dim,
        )
        if tuple(actor_features.shape) != expected_actor:
            raise ValueError(f"G25 actor features must have shape {expected_actor}")
        if tuple(edge_features.shape) != expected_edge:
            raise ValueError(f"G25 edge features must have shape {expected_edge}")
        if tuple(actor_mask.shape) != (batch, actors) or actor_mask.dtype != torch.bool:
            raise TypeError("G25 actor mask must be boolean [B,A]")
        if (
            tuple(analytic_reachability_mask.shape)
            != (batch, actors, len(G8_CONTACT_DIRECTIONS))
            or analytic_reachability_mask.dtype != torch.bool
        ):
            raise TypeError("G25 reachability mask must be boolean [B,A,8]")
        devices = {
            actor_conditions.device,
            actor_features.device,
            edge_features.device,
            actor_mask.device,
            analytic_reachability_mask.device,
        }
        if len(devices) != 1:
            raise ValueError("all G25 actor-set tensors must share one device")
        if torch.any(actor_mask.sum(dim=-1) == 0):
            raise ValueError("every G25 scene needs at least one actor")

        actor_tokens = self.actor_feature_projection(actor_features)
        if not self.config.physical_actor_set_only:
            actor_tokens = actor_tokens + self.actor_condition_projection(actor_conditions)
        encoded = self.actor_set_encoder(actor_tokens, src_key_padding_mask=~actor_mask)
        directions = self.direction_embedding.weight[None, None].expand(
            batch, actors, -1, -1
        )
        actor_expanded = encoded[:, :, None].expand_as(directions)
        edge_tokens = self.edge_projection(edge_features)
        pair = torch.cat(
            (actor_expanded, directions, actor_expanded * directions, edge_tokens), dim=-1
        )
        utility_logits = self.utility_head(pair).squeeze(-1)
        utility_logits = utility_logits + (
            self.config.analytic_score_scale * edge_features[..., 0]
        )
        support = actor_mask[:, :, None] & analytic_reachability_mask
        reachable_direction = support.any(dim=1)
        masked_logits = utility_logits.masked_fill(~support, -1.0e4)
        probability = torch.softmax(
            masked_logits.float() / self.config.assignment_temperature, dim=1
        ).to(dtype=utility_logits.dtype)
        probability = torch.where(support, probability, torch.zeros_like(probability))
        probability = probability / probability.sum(dim=1, keepdim=True).clamp_min(1.0e-8)
        selected = probability.argmax(dim=1)
        selected = torch.where(reachable_direction, selected, torch.full_like(selected, -1))

        actor_weight = actor_mask.to(dtype=encoded.dtype)[..., None]
        set_summary = (encoded * actor_weight).sum(dim=1) / actor_weight.sum(
            dim=1
        ).clamp_min(1.0)
        residual = self.actor_fusion(
            torch.cat(
                (encoded, set_summary[:, None].expand(-1, actors, -1)), dim=-1
            )
        )
        conditioned = self.output_norm(actor_conditions + residual)
        direction_tokens = torch.einsum("bak,bam->bkm", probability, encoded)
        actor_direction_residual = (
            None
            if self.actor_direction_fusion is None
            else self.actor_direction_fusion(pair)
        )
        return G25ActorSetAssignment(
            utility_logits=utility_logits,
            assignment_probability=probability,
            selected_actor_index=selected,
            reachable_direction_mask=reachable_direction,
            conditioned_actor_tokens=conditioned,
            direction_portfolio_tokens=direction_tokens,
            actor_condition_residual=residual,
            actor_direction_residual=actor_direction_residual,
        )

    def apply_actor_residual(
        self, actor_conditions: Tensor, actor_condition_residual: Tensor
    ) -> Tensor:
        """Apply a physical-set residual after one actor context is materialized."""

        if actor_conditions.shape != actor_condition_residual.shape:
            raise ValueError("G25 actor condition and set residual shapes must match")
        if actor_conditions.ndim != 2 or actor_conditions.shape[-1] != self.config.model_dim:
            raise ValueError("G25 materialized actor conditions must have shape [A,D]")
        return cast(
            Tensor, self.output_norm(actor_conditions + actor_condition_residual)
        )


def g25_actor_set_assignment_loss(
    assignment: G25ActorSetAssignment,
    *,
    success_edge_mask: Tensor,
    observed_edge_mask: Tensor,
    actor_mask: Tensor,
    positive_edge_weight: Tensor | None = None,
) -> dict[str, Tensor]:
    """Supervise native actor-direction utility and set-level assignment."""

    expected = assignment.utility_logits.shape
    if tuple(success_edge_mask.shape) != expected or success_edge_mask.dtype != torch.bool:
        raise TypeError("G25 success edge mask must be boolean [B,A,8]")
    if tuple(observed_edge_mask.shape) != expected or observed_edge_mask.dtype != torch.bool:
        raise TypeError("G25 observed edge mask must be boolean [B,A,8]")
    if tuple(actor_mask.shape) != expected[:2] or actor_mask.dtype != torch.bool:
        raise TypeError("G25 loss actor mask must be boolean [B,A]")
    if torch.any(success_edge_mask & ~observed_edge_mask):
        raise ValueError("G25 successful native edges must also be observed")
    valid_observation = observed_edge_mask & actor_mask[:, :, None]
    if not bool(valid_observation.any()):
        raise ValueError("G25 assignment loss requires observed native edges")
    if positive_edge_weight is not None:
        if positive_edge_weight.numel() != 1 or not bool(
            torch.isfinite(positive_edge_weight).all()
        ) or bool(positive_edge_weight <= 0.0):
            raise ValueError("G25 positive edge weight must be one finite positive value")
        positive_edge_weight = positive_edge_weight.to(
            device=assignment.utility_logits.device, dtype=torch.float32
        )
    bce = F.binary_cross_entropy_with_logits(
        assignment.utility_logits.float(),
        success_edge_mask.float(),
        reduction="none",
        pos_weight=positive_edge_weight,
    )
    edge_supervision = torch.where(
        valid_observation, bce, torch.zeros_like(bce)
    ).sum() / valid_observation.sum().clamp_min(1)

    positive_by_direction = success_edge_mask.any(dim=1)
    positive_mass = (
        assignment.assignment_probability.float() * success_edge_mask.float()
    ).sum(dim=1)
    direction_nll_values = -positive_mass.clamp_min(1.0e-8).log()
    direction_nll = torch.where(
        positive_by_direction,
        direction_nll_values,
        torch.zeros_like(direction_nll_values),
    ).sum() / positive_by_direction.sum().clamp_min(1)

    actor_load = assignment.assignment_probability.float().sum(dim=-1)
    uniqueness = F.relu(actor_load - 1.0).square()
    uniqueness = torch.where(actor_mask, uniqueness, torch.zeros_like(uniqueness)).sum()
    uniqueness = uniqueness / actor_mask.sum().clamp_min(1)
    supported = assignment.reachable_direction_mask
    confidence = assignment.assignment_probability.float().amax(dim=1)
    mean_confidence = torch.where(
        supported, confidence, torch.zeros_like(confidence)
    ).sum() / supported.sum().clamp_min(1)
    return {
        "actor_edge_supervision": edge_supervision,
        "actor_direction_assignment": direction_nll,
        "actor_reuse_penalty": uniqueness,
        "actor_assignment_confidence": mean_confidence,
        "actor_reachable_direction_fraction": supported.float().mean(),
    }


class PlannerConditionedActorSetWorldModelG25(nn.Module):
    """One checkpoint containing the world model and actor-set game."""

    CHECKPOINT_SCHEMA = G25_CHECKPOINT_SCHEMA

    def __init__(
        self,
        base_model: PlannerConditionedSetFlowWorldModelG9,
        actor_set_config: G25ActorSetConfig | None = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        config = actor_set_config or G25ActorSetConfig(model_dim=base_model.config.model_dim)
        if config.model_dim != base_model.config.model_dim:
            raise ValueError("G25 actor-set and base world-model dimensions differ")
        self.actor_set_config = config
        self.actor_set = G25ActorSetConditioner(config)

    def architecture_contract(self) -> dict[str, object]:
        actor_set_config = asdict(self.actor_set_config)
        # Preserve strict load compatibility with the already evaluated G25/G26
        # checkpoints that predate the outcome-blind physical-only variant.
        if not self.actor_set_config.physical_actor_set_only:
            actor_set_config.pop("physical_actor_set_only")
        if not self.actor_set_config.direction_specific_residual:
            actor_set_config.pop("direction_specific_residual")
        contract: dict[str, object] = {
            "schema": self.CHECKPOINT_SCHEMA,
            "base_checkpoint_schema": self.base_model.checkpoint_schema,
            "actor_set_config": actor_set_config,
            "planner_is_input": True,
            "scene_dataset_is_fixed_world_source": True,
            "assignment": "learned_actor_by_direction_utility_with_analytic_support",
            "generation": "actor_set_routes_existing_set_flow_per_reachable_edge",
            "collision_authority": "native_simulator_only",
        }
        if self.actor_set_config.physical_actor_set_only:
            contract["actor_set_inputs"] = "single_nominal_probe_physical_actor_features"
        if self.actor_set_config.direction_specific_residual:
            contract["generation_conditioning"] = (
                "actor_and_requested_direction_specific_set_residual_in_one_flow_solve"
            )
        return contract

    def assign_actor_set(
        self,
        actor_conditions: Tensor,
        actor_features: Tensor,
        edge_features: Tensor,
        actor_mask: Tensor,
        analytic_reachability_mask: Tensor,
    ) -> G25ActorSetAssignment:
        return cast(
            G25ActorSetAssignment,
            self.actor_set(
                actor_conditions,
                actor_features,
                edge_features,
                actor_mask,
                analytic_reachability_mask,
            ),
        )


__all__ = [
    "G25_CHECKPOINT_SCHEMA",
    "G25ActorSetAssignment",
    "G25ActorSetConditioner",
    "G25ActorSetConfig",
    "PlannerConditionedActorSetWorldModelG25",
    "actor_edge_features",
    "actor_relative_features",
    "g25_actor_set_assignment_loss",
]
