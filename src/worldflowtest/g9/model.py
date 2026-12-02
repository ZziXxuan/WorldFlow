"""Planner-conditioned set-Flow world model for native test-round acceleration.

G9 keeps one learned model, but separates the two roles used during training:
the planner-response branch learns the native black-box response, while the
set-Flow branch learns a complete eight-candidate attack round against a frozen
snapshot of that response branch. Native simulator outcomes remain the only
authority for a discovered collision direction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..drivable_sdf import build_cached_drivable_sdf, query_sdf_footprints
from ..g8.collision_geometry import G8_CONTACT_DIRECTIONS
from ..g8.dynamics import (
    G8DynamicsConfig,
    g8_control_targets_from_trajectory,
    integrate_g8_control_logits,
)
from ..g8.model import (
    G8ContextEncoder,
    G8OutcomeHead,
    G8PlannerResponseDecoder,
    G8ResponsePrediction,
    G8WorldContext,
    WorldFlowG8Config,
)

G21_CHECKPOINT_SCHEMA = "worldflowtest.planner_conditioned_set_flow_g21_v1"


def g9_taxonomy_contract(config: WorldFlowG9Config) -> dict[str, object]:
    """Return the exact collision/time taxonomy carried by a checkpoint."""

    contract: dict[str, object] = {
        "collision_directions": list(G8_CONTACT_DIRECTIONS),
        "portfolio_size": len(G8_CONTACT_DIRECTIONS),
        "event_time": "continuous_ttc_seconds",
        "offroad_is_separate_endpoint": True,
    }
    if config.variable_horizon_flow:
        contract["horizon_contract"] = {
            "maximum_steps": config.horizon,
            "minimum_steps": config.minimum_horizon_steps,
            "post_contact_response_steps": config.post_contact_response_steps,
            "mask": "prefix_contiguous_per_direction_slot",
        }
    return contract


def g9_game_contract(config: WorldFlowG9Config) -> dict[str, object]:
    """Return one shared attacker/defender contract for saving and loading."""

    contract: dict[str, object] = {
        "attacker": "joint_set_flow",
        "defender": "frozen_in_attacker_step_planner_response_model",
        "native_simulator_is_collision_authority": True,
        "full_set_partial_observation_flow_supervision": True,
        "continuous_ttc_contact_pose_alignment": True,
    }
    if config.dual_expert_mixture:
        contract.update(
            {
                "actor_relative_contact_state_conditioning": True,
                "flow_variable": "hard_gated_dual_expert_control",
                "exploration_expert": "frozen_absolute_control_set_flow",
                "repair_expert": "contact_residual_control_set_flow",
                "expert_gate": (
                    "predicted_uncovered_native_mode_utility_hard_router"
                    if config.coverage_outcome_expert_routing
                    else (
                        "candidate_sequence_aware_set_level_straight_through_binary"
                        if config.candidate_aware_expert_gate
                        else "set_level_straight_through_binary"
                    )
                ),
            }
        )
    elif config.contact_state_conditioning:
        contract.update(
            {
                "actor_relative_contact_state_conditioning": True,
                "flow_variable": "control_residual_about_learned_contact_prior",
            }
        )
    if config.variable_horizon_flow:
        contract.update(
            {
                "temporal_attention": "prefix_masked_variable_horizon_transformer",
                "planner_response": "masked_long_horizon_closed_loop_distribution",
                "horizon_selection": "continuous_ttc_plus_post_contact_response_tail",
            }
        )
    return contract


@dataclass(frozen=True)
class WorldFlowG9Config:
    """Architecture contract for one eight-candidate native execution round."""

    history_steps: int = 11
    horizon: int = 30
    state_dim: int = 4
    map_dim: int = 2
    portfolio_size: int = 8
    num_attack_mechanisms: int = 2
    model_dim: int = 192
    num_heads: int = 6
    feedforward_dim: int = 768
    context_layers: int = 3
    map_interaction_layers: int = 2
    temporal_flow_layers: int = 4
    set_flow_layers: int = 3
    response_layers: int = 4
    dropout: float = 0.1
    minimum_response_time_s: float = 0.8
    direction_geometry_temperature: float = 0.25
    response_position_scale_m: float = 8.0
    response_speed_scale_mps: float = 6.0
    response_yaw_scale_rad: float = 0.7
    response_min_log_scale: float = -2.3
    response_max_log_scale: float = 1.0
    sdf_encoder_height: int = 40
    sdf_encoder_width: int = 52
    collision_margin_scale_m: float = 1.0
    road_clearance_scale_m: float = 1.0
    geometry_logit_cap: float = 4.0
    contact_state_conditioning: bool = False
    contact_position_residual_scale: float = 0.5
    contact_relative_speed_scale_mps: float = 12.0
    contact_control_prior_logit_scale: float = 2.0
    dual_expert_mixture: bool = False
    expert_gate_temperature: float = 0.75
    candidate_aware_expert_gate: bool = False
    coverage_outcome_expert_routing: bool = False
    variable_horizon_flow: bool = False
    minimum_horizon_steps: int | None = None
    post_contact_response_steps: int = 0

    def __post_init__(self) -> None:
        integers = (
            self.history_steps,
            self.horizon,
            self.state_dim,
            self.map_dim,
            self.portfolio_size,
            self.num_attack_mechanisms,
            self.model_dim,
            self.num_heads,
            self.feedforward_dim,
            self.context_layers,
            self.map_interaction_layers,
            self.temporal_flow_layers,
            self.set_flow_layers,
            self.response_layers,
            self.sdf_encoder_height,
            self.sdf_encoder_width,
        )
        if any(isinstance(value, bool) or value <= 0 for value in integers):
            raise ValueError("G9 architecture dimensions must be positive integers")
        if self.state_dim != 4 or self.map_dim != 2:
            raise ValueError("G9 requires [x,y,speed,yaw] state and [x,y] map tensors")
        if self.portfolio_size != len(G8_CONTACT_DIRECTIONS):
            raise ValueError("G9 executes exactly one joint slot per collision direction")
        if self.num_attack_mechanisms != 2:
            raise ValueError("G9 training data currently contains two attack mechanisms")
        if self.model_dim % self.num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0,1)")
        if not isinstance(self.contact_state_conditioning, bool):
            raise TypeError("contact_state_conditioning must be boolean")
        if not isinstance(self.dual_expert_mixture, bool):
            raise TypeError("dual_expert_mixture must be boolean")
        if not isinstance(self.candidate_aware_expert_gate, bool):
            raise TypeError("candidate_aware_expert_gate must be boolean")
        if not isinstance(self.coverage_outcome_expert_routing, bool):
            raise TypeError("coverage_outcome_expert_routing must be boolean")
        if not isinstance(self.variable_horizon_flow, bool):
            raise TypeError("variable_horizon_flow must be boolean")
        if self.dual_expert_mixture and not self.contact_state_conditioning:
            raise ValueError("dual expert mixture requires contact-state conditioning")
        if self.candidate_aware_expert_gate and not self.dual_expert_mixture:
            raise ValueError("candidate-aware expert gate requires a dual expert mixture")
        if self.coverage_outcome_expert_routing and not self.dual_expert_mixture:
            raise ValueError("coverage-outcome routing requires a dual expert mixture")
        if self.variable_horizon_flow:
            if (
                isinstance(self.minimum_horizon_steps, bool)
                or not isinstance(self.minimum_horizon_steps, int)
                or not 1 <= self.minimum_horizon_steps <= self.horizon
            ):
                raise ValueError(
                    "variable-horizon flow requires minimum_horizon_steps in [1,horizon]"
                )
            if (
                isinstance(self.post_contact_response_steps, bool)
                or not isinstance(self.post_contact_response_steps, int)
                or self.post_contact_response_steps <= 0
            ):
                raise ValueError(
                    "variable-horizon flow requires positive post_contact_response_steps"
                )
        elif self.minimum_horizon_steps is not None or self.post_contact_response_steps != 0:
            raise ValueError(
                "fixed-horizon G9 cannot declare variable-horizon length controls"
            )
        contact_scales = (
            self.contact_position_residual_scale,
            self.contact_relative_speed_scale_mps,
            self.contact_control_prior_logit_scale,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in contact_scales):
            raise ValueError("G9 contact-conditioning scales must be finite and positive")
        if (
            not math.isfinite(self.expert_gate_temperature)
            or self.expert_gate_temperature <= 0.0
        ):
            raise ValueError("expert gate temperature must be finite and positive")
        if (
            not math.isfinite(self.minimum_response_time_s)
            or not 0.0 < self.minimum_response_time_s < self.horizon * 0.1
        ):
            raise ValueError("minimum response time must lie inside the prediction horizon")

    def g8_backbone_config(self) -> WorldFlowG8Config:
        """Return the compatible response/outcome/context subnetwork contract."""

        return WorldFlowG8Config(
            history_steps=self.history_steps,
            horizon=self.horizon,
            state_dim=self.state_dim,
            map_dim=self.map_dim,
            num_attack_mechanisms=self.num_attack_mechanisms,
            model_dim=self.model_dim,
            num_heads=self.num_heads,
            feedforward_dim=self.feedforward_dim,
            context_layers=self.context_layers,
            flow_layers=max(1, self.temporal_flow_layers),
            response_layers=self.response_layers,
            dropout=self.dropout,
            condition_dropout_prob=0.0,
            direction_geometry_temperature=self.direction_geometry_temperature,
            response_position_scale_m=self.response_position_scale_m,
            response_speed_scale_mps=self.response_speed_scale_mps,
            response_yaw_scale_rad=self.response_yaw_scale_rad,
            response_min_log_scale=self.response_min_log_scale,
            response_max_log_scale=self.response_max_log_scale,
            sdf_encoder_height=self.sdf_encoder_height,
            sdf_encoder_width=self.sdf_encoder_width,
            collision_margin_scale_m=self.collision_margin_scale_m,
            road_clearance_scale_m=self.road_clearance_scale_m,
            geometry_logit_cap=self.geometry_logit_cap,
        )


@dataclass(frozen=True)
class G9PortfolioConditions:
    """Learned conditions for the eight jointly generated attack slots."""

    direction_targets: Tensor
    mechanism_logits: Tensor
    mechanism_probability: Tensor
    desired_ttc_seconds: Tensor
    attainability_logit: Tensor
    attainability_probability: Tensor
    contact_state: Tensor
    control_prior_logits: Tensor
    repair_mixture_logit: Tensor
    repair_mixture_probability: Tensor
    active_horizon_steps: Tensor | None = None
    temporal_mask: Tensor | None = None
    slot_condition_residual: Tensor | None = None


@dataclass(frozen=True)
class G9AttackPortfolio:
    """A complete attack round emitted by one set-Flow solve."""

    trajectories: Tensor
    control_logits: Tensor
    conditions: G9PortfolioConditions
    exploration_control_logits: Tensor | None = None
    repair_control_logits: Tensor | None = None
    exploration_trajectories: Tensor | None = None
    repair_trajectories: Tensor | None = None
    exploration_new_mode_utility: Tensor | None = None
    repair_new_mode_utility: Tensor | None = None
    exploration_outcome_predictions: dict[str, Tensor] | None = None
    repair_outcome_predictions: dict[str, Tensor] | None = None


def _active_dtype(reference: Tensor) -> torch.dtype:
    if reference.device.type in {"cpu", "cuda"} and torch.is_autocast_enabled(
        reference.device.type
    ):
        return torch.get_autocast_dtype(reference.device.type)
    return reference.dtype


class G9VectorMapInteractionEncoder(nn.Module):
    """Preserve local lane-point interactions instead of only mean pooling them."""

    def __init__(self, config: WorldFlowG9Config) -> None:
        super().__init__()
        self.model_dim = config.model_dim
        self.point_projection = nn.Sequential(
            nn.Linear(2, config.model_dim),
            nn.GELU(),
            nn.Linear(config.model_dim, config.model_dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.model_dim,
            nhead=config.num_heads,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.map_encoder = nn.TransformerEncoder(layer, config.map_interaction_layers)
        self.query = nn.Linear(config.model_dim, config.model_dim)
        self.fusion = nn.Sequential(
            nn.LayerNorm(2 * config.model_dim),
            nn.Linear(2 * config.model_dim, config.feedforward_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.feedforward_dim, config.model_dim),
            nn.LayerNorm(config.model_dim),
        )

    def forward(self, condition: Tensor, map_context: Tensor, map_mask: Tensor) -> Tensor:
        if map_context.ndim != 3 or map_context.shape[-1] != 2:
            raise ValueError("G9 map context must have shape [B,M,2]")
        if tuple(map_mask.shape) != tuple(map_context.shape[:-1]) or map_mask.dtype != torch.bool:
            raise TypeError("G9 map mask must be boolean [B,M]")
        if torch.any(map_mask.sum(dim=-1) == 0):
            raise ValueError("G9 map context cannot be empty")
        tokens = self.point_projection(map_context / 50.0)
        tokens = self.map_encoder(tokens, src_key_padding_mask=~map_mask)
        logits = (tokens * self.query(condition)[:, None]).sum(dim=-1) / math.sqrt(self.model_dim)
        logits = logits.masked_fill(~map_mask, -torch.inf)
        weights = torch.softmax(logits.float(), dim=-1).to(tokens.dtype)
        summary = (weights[..., None] * tokens).sum(dim=1)
        return cast(Tensor, self.fusion(torch.cat((condition, summary), dim=-1)))


class G9SetFlowVectorField(nn.Module):
    """Factorized temporal/set vector field coupling every candidate in a round."""

    def __init__(self, config: WorldFlowG9Config) -> None:
        super().__init__()
        self.config = config
        self.control_projection = nn.Linear(2, config.model_dim)
        self.condition_projection = nn.Linear(config.model_dim, config.model_dim)
        self.direction_embedding = nn.Embedding(len(G8_CONTACT_DIRECTIONS), config.model_dim)
        self.mechanism_embedding = nn.Embedding(config.num_attack_mechanisms, config.model_dim)
        self.ttc_projection = nn.Sequential(
            nn.Linear(3, config.model_dim),
            nn.SiLU(),
            nn.Linear(config.model_dim, config.model_dim),
        )
        self.time_projection = nn.Sequential(
            nn.Linear(5, config.model_dim),
            nn.SiLU(),
            nn.Linear(config.model_dim, config.model_dim),
        )
        self.contact_projection = (
            nn.Sequential(
                nn.Linear(4, config.model_dim),
                nn.SiLU(),
                nn.Linear(config.model_dim, config.model_dim),
            )
            if config.contact_state_conditioning
            else None
        )
        self.temporal_position = nn.Parameter(
            torch.zeros(1, 1, config.horizon, config.model_dim)
        )
        self.slot_position = nn.Parameter(
            torch.zeros(1, config.portfolio_size, 1, config.model_dim)
        )
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=config.model_dim,
            nhead=config.num_heads,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        set_layer = nn.TransformerEncoderLayer(
            d_model=config.model_dim,
            nhead=config.num_heads,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            temporal_layer, config.temporal_flow_layers
        )
        self.set_encoder = nn.TransformerEncoder(set_layer, config.set_flow_layers)
        self.output = nn.Sequential(
            nn.LayerNorm(config.model_dim),
            nn.Linear(config.model_dim, config.model_dim),
            nn.GELU(),
            nn.Linear(config.model_dim, 2),
        )
        nn.init.normal_(self.temporal_position, std=0.02)
        nn.init.normal_(self.slot_position, std=0.02)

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
        if controls.ndim != 4 or controls.shape[-2:] != (self.config.horizon, 2):
            raise ValueError("G9 controls must have shape [B,K,T,2]")
        batch, slots = controls.shape[:2]
        if not 0 < slots <= self.config.portfolio_size:
            raise ValueError("G9 slot count lies outside the configured portfolio")
        if tuple(flow_time.shape) != (batch,) or tuple(condition.shape) != (
            batch,
            self.config.model_dim,
        ):
            raise ValueError("G9 flow time/context shapes are invalid")
        if tuple(direction_targets.shape) != (batch, slots):
            raise ValueError("G9 direction targets must have shape [B,K]")
        if tuple(mechanism_probability.shape) != (
            batch,
            slots,
            self.config.num_attack_mechanisms,
        ):
            raise ValueError("G9 mechanism probabilities must have shape [B,K,2]")
        if tuple(desired_ttc_seconds.shape) != (batch, slots):
            raise ValueError("G9 desired TTC must have shape [B,K]")
        if tuple(contact_state.shape) != (batch, slots, 4):
            raise ValueError("G9 contact state must have shape [B,K,4]")
        if slot_condition_residual is not None:
            if tuple(slot_condition_residual.shape) != (
                batch,
                slots,
                self.config.model_dim,
            ):
                raise ValueError(
                    "G9 slot condition residual must have shape [B,K,D]"
                )
            if slot_condition_residual.device != controls.device:
                raise ValueError(
                    "G9 slot condition residual must share the control device"
                )
        if temporal_mask is None:
            mask = torch.ones(
                (batch, slots, self.config.horizon),
                device=controls.device,
                dtype=torch.bool,
            )
        else:
            if (
                tuple(temporal_mask.shape)
                != (batch, slots, self.config.horizon)
                or temporal_mask.dtype != torch.bool
            ):
                raise ValueError("G9 temporal mask must be boolean [B,K,T]")
            if temporal_mask.device != controls.device:
                raise ValueError("G9 temporal mask must share the control device")
            if torch.any(temporal_mask.sum(dim=-1) == 0):
                raise ValueError("G9 temporal mask cannot contain an empty slot")
            if torch.any(temporal_mask[..., 1:] & ~temporal_mask[..., :-1]):
                raise ValueError("G9 temporal mask must be prefix-contiguous")
            mask = temporal_mask
        mechanism = mechanism_probability.to(self.mechanism_embedding.weight.dtype).matmul(
            self.mechanism_embedding.weight
        )
        horizon_seconds = self.config.horizon * 0.1
        normalized_ttc = (desired_ttc_seconds / horizon_seconds).clamp(0.0, 1.0)
        ttc_features = torch.stack(
            (
                normalized_ttc,
                torch.sin(math.pi * normalized_ttc),
                torch.cos(math.pi * normalized_ttc),
            ),
            dim=-1,
        )
        time_features = torch.stack(
            (
                flow_time,
                torch.sin(math.pi * flow_time),
                torch.cos(math.pi * flow_time),
                torch.sin(2.0 * math.pi * flow_time),
                torch.cos(2.0 * math.pi * flow_time),
            ),
            dim=-1,
        )
        slot_condition = (
            self.condition_projection(condition)[:, None]
            + self.direction_embedding(direction_targets.long())
            + mechanism
            + self.ttc_projection(ttc_features)
            + self.time_projection(time_features)[:, None]
        )
        if slot_condition_residual is not None:
            slot_condition = slot_condition + slot_condition_residual.to(
                dtype=slot_condition.dtype
            )
        if self.contact_projection is not None:
            slot_condition = slot_condition + self.contact_projection(contact_state)
        tokens = (
            self.control_projection(controls)
            + slot_condition[:, :, None]
            + self.temporal_position
            + self.slot_position[:, :slots]
        )
        flat_mask = mask.reshape(batch * slots, self.config.horizon)
        encoded = self.temporal_encoder(
            tokens.reshape(batch * slots, self.config.horizon, self.config.model_dim),
            src_key_padding_mask=~flat_mask,
        ).reshape(batch, slots, self.config.horizon, self.config.model_dim)
        weight = mask.to(dtype=encoded.dtype)[..., None]
        slot_summary = self.set_encoder(
            (encoded * weight).sum(dim=2) / weight.sum(dim=2).clamp_min(1.0)
        )
        output = self.output(encoded + slot_summary[:, :, None])
        return torch.where(mask[..., None], output, torch.zeros_like(output))


class PlannerConditionedSetFlowWorldModelG9(nn.Module):
    """One network for map/planner encoding, set generation, response and outcomes."""

    CHECKPOINT_SCHEMA = "worldflowtest.planner_conditioned_set_flow_g9_v2"

    @property
    def checkpoint_schema(self) -> str:
        return G21_CHECKPOINT_SCHEMA if self.config.variable_horizon_flow else self.CHECKPOINT_SCHEMA

    def __init__(
        self,
        config: WorldFlowG9Config | None = None,
        dynamics: G8DynamicsConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or WorldFlowG9Config()
        self.dynamics = dynamics or G8DynamicsConfig()
        if not math.isclose(self.dynamics.dt_seconds, 0.1):
            raise ValueError("G9 v1 requires the audited 0.1-second Waymo sampling interval")
        backbone_config = self.config.g8_backbone_config()
        self.context_encoder = G8ContextEncoder(backbone_config)
        # G9 training requires a measured SDF for every row, so the fallback
        # token is inference-only. Keeping it frozen avoids a permanently
        # unused trainable parameter in exact DDP without enabling the slower
        # graph-wide unused-parameter search.
        self.context_encoder.null_sdf.requires_grad_(False)
        self.map_interaction_encoder = G9VectorMapInteractionEncoder(self.config)
        exploration_config = (
            replace(
                self.config,
                contact_state_conditioning=False,
                dual_expert_mixture=False,
                candidate_aware_expert_gate=False,
                coverage_outcome_expert_routing=False,
            )
            if self.config.dual_expert_mixture
            else self.config
        )
        self.set_flow = G9SetFlowVectorField(exploration_config)
        self.repair_set_flow = (
            G9SetFlowVectorField(self.config)
            if self.config.dual_expert_mixture
            else None
        )
        self.response_decoder = G8PlannerResponseDecoder(backbone_config)
        self.outcome_head = G8OutcomeHead(backbone_config)
        self.direction_condition_embedding = nn.Embedding(
            len(G8_CONTACT_DIRECTIONS), self.config.model_dim
        )
        self.condition_norm = nn.LayerNorm(self.config.model_dim)
        self.mechanism_head = nn.Sequential(
            nn.Linear(self.config.model_dim, self.config.model_dim),
            nn.GELU(),
            nn.Linear(self.config.model_dim, self.config.num_attack_mechanisms),
        )
        self.ttc_head = nn.Sequential(
            nn.Linear(self.config.model_dim, self.config.model_dim),
            nn.GELU(),
            nn.Linear(self.config.model_dim, 1),
        )
        self.attainability_head = nn.Sequential(
            nn.Linear(self.config.model_dim, self.config.model_dim),
            nn.GELU(),
            nn.Linear(self.config.model_dim, 1),
        )
        self.contact_state_head = (
            nn.Sequential(
                nn.Linear(self.config.model_dim, self.config.model_dim),
                nn.GELU(),
                nn.Linear(self.config.model_dim, 4),
            )
            if self.config.contact_state_conditioning
            else None
        )
        self.control_prior_head = (
            nn.Sequential(
                nn.Linear(self.config.model_dim + 4, self.config.feedforward_dim),
                nn.GELU(),
                nn.Linear(self.config.feedforward_dim, self.config.horizon * 2),
            )
            if self.config.contact_state_conditioning
            else None
        )
        self.expert_gate_contact_projection: nn.Sequential | None
        self.expert_gate_set_encoder: nn.TransformerEncoder | None
        self.expert_gate_head: nn.Sequential | None
        self.expert_gate_candidate_projection: nn.Sequential | None
        self.expert_gate_temporal_encoder: nn.TransformerEncoder | None
        self.expert_gate_temporal_position: nn.Parameter | None
        self.expert_gate_candidate_set_encoder: nn.TransformerEncoder | None
        self.expert_gate_candidate_head: nn.Sequential | None
        if self.config.dual_expert_mixture:
            gate_layer = nn.TransformerEncoderLayer(
                d_model=self.config.model_dim,
                nhead=self.config.num_heads,
                dim_feedforward=self.config.feedforward_dim,
                dropout=self.config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.expert_gate_contact_projection = nn.Sequential(
                nn.Linear(4, self.config.model_dim),
                nn.SiLU(),
                nn.Linear(self.config.model_dim, self.config.model_dim),
            )
            self.expert_gate_set_encoder = nn.TransformerEncoder(gate_layer, 1)
            self.expert_gate_head = nn.Sequential(
                nn.LayerNorm(self.config.model_dim),
                nn.Linear(self.config.model_dim, self.config.model_dim),
                nn.GELU(),
                nn.Linear(self.config.model_dim, 1),
            )
            if self.config.candidate_aware_expert_gate:
                temporal_gate_layer = nn.TransformerEncoderLayer(
                    d_model=self.config.model_dim,
                    nhead=self.config.num_heads,
                    dim_feedforward=self.config.feedforward_dim,
                    dropout=self.config.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.expert_gate_candidate_projection = nn.Sequential(
                    nn.Linear(6, self.config.model_dim),
                    nn.SiLU(),
                    nn.Linear(self.config.model_dim, self.config.model_dim),
                )
                self.expert_gate_temporal_encoder = nn.TransformerEncoder(
                    temporal_gate_layer, 1
                )
                candidate_set_layer = nn.TransformerEncoderLayer(
                    d_model=self.config.model_dim,
                    nhead=self.config.num_heads,
                    dim_feedforward=self.config.feedforward_dim,
                    dropout=self.config.dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.expert_gate_candidate_set_encoder = nn.TransformerEncoder(
                    candidate_set_layer, 1
                )
                self.expert_gate_candidate_head = nn.Sequential(
                    nn.LayerNorm(self.config.model_dim),
                    nn.Linear(self.config.model_dim, self.config.model_dim),
                    nn.GELU(),
                    nn.Linear(self.config.model_dim, 1),
                )
                self.expert_gate_temporal_position = nn.Parameter(
                    torch.zeros(1, 1, self.config.horizon, self.config.model_dim)
                )
                nn.init.normal_(self.expert_gate_temporal_position, std=0.02)
                candidate_output = self.expert_gate_candidate_head[-1]
                if not isinstance(candidate_output, nn.Linear):
                    raise TypeError("candidate gate output is not linear")
                nn.init.zeros_(candidate_output.weight)
                nn.init.zeros_(candidate_output.bias)
            else:
                self.expert_gate_candidate_projection = None
                self.expert_gate_temporal_encoder = None
                self.expert_gate_temporal_position = None
                self.expert_gate_candidate_set_encoder = None
                self.expert_gate_candidate_head = None
        else:
            self.expert_gate_contact_projection = None
            self.expert_gate_set_encoder = None
            self.expert_gate_head = None
            self.expert_gate_candidate_projection = None
            self.expert_gate_temporal_encoder = None
            self.expert_gate_temporal_position = None
            self.expert_gate_candidate_set_encoder = None
            self.expert_gate_candidate_head = None

    @staticmethod
    def _direction_boundary(directions: Tensor, *, dtype: torch.dtype) -> Tensor:
        angle = directions.to(dtype=dtype) * (math.pi / 4.0)
        longitudinal = angle.cos()
        lateral = angle.sin()
        scale = torch.maximum(longitudinal.abs(), lateral.abs()).clamp_min(1.0e-6)
        return torch.stack((longitudinal / scale, lateral / scale), dim=-1)

    def _temporal_contract(self, desired_ttc_seconds: Tensor) -> tuple[Tensor, Tensor]:
        """Convert continuous TTC into one prefix-contiguous active horizon per slot."""

        if not self.config.variable_horizon_flow:
            steps = torch.full_like(
                desired_ttc_seconds,
                self.config.horizon,
                dtype=torch.long,
            )
        else:
            minimum = self.config.minimum_horizon_steps
            if minimum is None:
                raise RuntimeError("variable-horizon G21 lacks its minimum horizon")
            contact_steps = torch.ceil(
                desired_ttc_seconds.float() / self.dynamics.dt_seconds
            ).long()
            steps = (contact_steps + self.config.post_contact_response_steps).clamp(
                min=minimum,
                max=self.config.horizon,
            )
        indices = torch.arange(
            self.config.horizon,
            device=desired_ttc_seconds.device,
        )
        return steps, indices < steps[..., None]

    def encode_context(
        self,
        *,
        ego_history: Tensor,
        attacker_history: Tensor,
        neighbor_history: Tensor,
        map_context: Tensor,
        planner_probe: Tensor,
        ego_history_mask: Tensor,
        attacker_history_mask: Tensor,
        neighbor_history_mask: Tensor,
        map_mask: Tensor,
        planner_probe_mask: Tensor,
        drivable_sdf_grid: Tensor | None = None,
        drivable_grid_origin_xy: Tensor | None = None,
        drivable_grid_resolution_m: Tensor | None = None,
        drivable_geometry_valid: Tensor | None = None,
        scene_speed_cap_mps: Tensor | None = None,
    ) -> G8WorldContext:
        road_values = (
            drivable_sdf_grid,
            drivable_grid_origin_xy,
            drivable_grid_resolution_m,
            drivable_geometry_valid,
        )
        if any(value is None for value in road_values) and not all(
            value is None for value in road_values
        ):
            raise ValueError("G9 drivable SDF requires grid, origin, resolution and validity")
        condition = self.context_encoder(
            ego_history=ego_history,
            attacker_history=attacker_history,
            neighbor_history=neighbor_history,
            map_context=map_context,
            planner_probe=planner_probe,
            ego_history_mask=ego_history_mask,
            attacker_history_mask=attacker_history_mask,
            neighbor_history_mask=neighbor_history_mask,
            map_mask=map_mask,
            planner_probe_mask=planner_probe_mask,
            drivable_sdf_grid=drivable_sdf_grid,
        )
        condition = self.map_interaction_encoder(condition, map_context, map_mask)
        counts = attacker_history_mask.long().sum(dim=-1)
        if torch.any(counts < 2):
            raise ValueError("G9 attacker history requires at least two valid states")
        rows = torch.arange(attacker_history.shape[0], device=attacker_history.device)
        steps = torch.arange(attacker_history.shape[1], device=attacker_history.device)[
            None
        ].expand_as(attacker_history_mask)
        last = torch.where(attacker_history_mask, steps, -1).amax(dim=-1)
        previous = torch.where(
            attacker_history_mask & (steps < last[:, None]), steps, -1
        ).amax(dim=-1)
        anchor = attacker_history[rows, last]
        prior = attacker_history[rows, previous]
        elapsed = (last - previous).to(dtype=anchor.dtype) * self.dynamics.dt_seconds
        yaw_delta = torch.atan2(
            torch.sin(anchor[:, 3] - prior[:, 3]),
            torch.cos(anchor[:, 3] - prior[:, 3]),
        )
        raw_longitudinal = (anchor[:, 2] - prior[:, 2]) / elapsed
        raw_lateral = 0.5 * (anchor[:, 2] + prior[:, 2]) * yaw_delta / elapsed
        if scene_speed_cap_mps is None:
            scene_speed_cap_mps = torch.full_like(
                anchor[:, 2], self.dynamics.absolute_max_speed_mps
            )
        return G8WorldContext(
            condition=condition,
            planner_probe=planner_probe,
            attacker_anchor=anchor,
            previous_longitudinal_acceleration_mps2=raw_longitudinal,
            previous_lateral_acceleration_mps2=raw_lateral,
            raw_previous_longitudinal_acceleration_mps2=raw_longitudinal,
            raw_previous_lateral_acceleration_mps2=raw_lateral,
            scene_speed_cap_mps=scene_speed_cap_mps,
            drivable_sdf_grid=drivable_sdf_grid,
            drivable_grid_origin_xy=drivable_grid_origin_xy,
            drivable_grid_resolution_m=drivable_grid_resolution_m,
            drivable_geometry_valid=drivable_geometry_valid,
            planner_probe_mask=planner_probe_mask,
        )

    def direction_conditions(
        self,
        context: G8WorldContext,
        directions: Tensor,
        *,
        slot_condition_residual: Tensor | None = None,
    ) -> G9PortfolioConditions:
        if directions.ndim != 2 or directions.shape[0] != context.batch_size:
            raise ValueError("G9 direction conditions must have shape [B,K]")
        if torch.any((directions < 0) | (directions >= len(G8_CONTACT_DIRECTIONS))):
            raise ValueError("G9 requested direction lies outside the eight-way taxonomy")
        if slot_condition_residual is not None:
            expected_residual = (
                context.batch_size,
                directions.shape[1],
                self.config.model_dim,
            )
            if tuple(slot_condition_residual.shape) != expected_residual:
                raise ValueError(
                    f"G9 slot condition residual must have shape {expected_residual}"
                )
            if slot_condition_residual.device != context.condition.device:
                raise ValueError(
                    "G9 slot condition residual must share the context device"
                )
        tokens = self.condition_norm(
            context.condition[:, None] + self.direction_condition_embedding(directions)
            + (
                0.0
                if slot_condition_residual is None
                else slot_condition_residual.to(dtype=context.condition.dtype)
            )
        )
        mechanism_logits = self.mechanism_head(tokens)
        mechanism_probability = torch.softmax(mechanism_logits.float(), dim=-1).to(tokens.dtype)
        horizon_seconds = self.config.horizon * self.dynamics.dt_seconds
        desired_ttc = self.config.minimum_response_time_s + torch.sigmoid(
            self.ttc_head(tokens).squeeze(-1)
        ) * (horizon_seconds - self.config.minimum_response_time_s)
        active_horizon_steps, temporal_mask = self._temporal_contract(desired_ttc)
        attainability_logit = self.attainability_head(tokens).squeeze(-1)
        boundary = self._direction_boundary(directions, dtype=tokens.dtype)
        if self.contact_state_head is None or self.control_prior_head is None:
            contact_state = torch.cat(
                (
                    boundary,
                    torch.zeros(
                        (*directions.shape, 2),
                        device=tokens.device,
                        dtype=tokens.dtype,
                    ),
                ),
                dim=-1,
            )
            control_prior = torch.zeros(
                (*directions.shape, self.config.horizon, 2),
                device=tokens.device,
                dtype=tokens.dtype,
            )
        else:
            raw_contact = self.contact_state_head(tokens)
            contact_state = torch.cat(
                (
                    boundary
                    + self.config.contact_position_residual_scale
                    * torch.tanh(raw_contact[..., :2]),
                    torch.tanh(raw_contact[..., 2:3]),
                    torch.tanh(raw_contact[..., 3:4]) * math.pi,
                ),
                dim=-1,
            )
            control_prior = self.config.contact_control_prior_logit_scale * torch.tanh(
                self.control_prior_head(torch.cat((tokens, contact_state), dim=-1)).reshape(
                    *directions.shape, self.config.horizon, 2
                )
            )
        if self.expert_gate_head is None:
            repair_mixture_logit = torch.full(
                directions.shape,
                20.0 if self.config.contact_state_conditioning else -20.0,
                device=tokens.device,
                dtype=tokens.dtype,
            )
        else:
            if (
                self.expert_gate_contact_projection is None
                or self.expert_gate_set_encoder is None
            ):
                raise RuntimeError("G12 expert gate is incomplete")
            gate_tokens = tokens + self.expert_gate_contact_projection(contact_state)
            repair_mixture_logit = self.expert_gate_head(
                self.expert_gate_set_encoder(gate_tokens)
            ).squeeze(-1)
        repair_mixture_probability = torch.sigmoid(
            repair_mixture_logit / self.config.expert_gate_temperature
        )
        return G9PortfolioConditions(
            direction_targets=directions,
            mechanism_logits=mechanism_logits,
            mechanism_probability=mechanism_probability,
            desired_ttc_seconds=desired_ttc,
            attainability_logit=attainability_logit,
            attainability_probability=torch.sigmoid(attainability_logit),
            contact_state=contact_state,
            control_prior_logits=control_prior,
            repair_mixture_logit=repair_mixture_logit,
            repair_mixture_probability=repair_mixture_probability,
            active_horizon_steps=(
                active_horizon_steps if self.config.variable_horizon_flow else None
            ),
            temporal_mask=(temporal_mask if self.config.variable_horizon_flow else None),
            slot_condition_residual=slot_condition_residual,
        )

    def _candidate_aware_expert_conditions(
        self,
        context: G8WorldContext,
        conditions: G9PortfolioConditions,
        exploration_controls: Tensor,
        repair_controls: Tensor,
    ) -> G9PortfolioConditions:
        """Route using the two sampled expert sequences, not context alone."""

        if not self.config.candidate_aware_expert_gate:
            return conditions
        if (
            self.expert_gate_candidate_projection is None
            or self.expert_gate_temporal_encoder is None
            or self.expert_gate_temporal_position is None
            or self.expert_gate_candidate_set_encoder is None
            or self.expert_gate_candidate_head is None
            or self.expert_gate_contact_projection is None
            or self.expert_gate_set_encoder is None
            or self.expert_gate_head is None
        ):
            raise RuntimeError("candidate-aware expert gate is incomplete")
        if exploration_controls.shape != repair_controls.shape:
            raise ValueError("expert control candidates must have identical shapes")
        expected = (
            context.batch_size,
            self.config.portfolio_size,
            self.config.horizon,
            2,
        )
        if tuple(exploration_controls.shape) != expected:
            raise ValueError(f"expert control candidates must have shape {expected}")
        features = torch.cat(
            (
                torch.tanh(exploration_controls.detach()),
                torch.tanh(repair_controls.detach()),
                torch.tanh((repair_controls - exploration_controls).detach()),
            ),
            dim=-1,
        )
        batch, slots, horizon, _ = features.shape
        candidate_tokens = self.expert_gate_candidate_projection(features)
        candidate_tokens = candidate_tokens + self.expert_gate_temporal_position
        temporal_mask = conditions.temporal_mask
        flat_mask = None if temporal_mask is None else temporal_mask.reshape(
            batch * slots, horizon
        )
        candidate_encoded = self.expert_gate_temporal_encoder(
            candidate_tokens.reshape(batch * slots, horizon, self.config.model_dim),
            src_key_padding_mask=(None if flat_mask is None else ~flat_mask),
        ).reshape(batch, slots, horizon, self.config.model_dim)
        if temporal_mask is None:
            candidate_summary = candidate_encoded.mean(dim=2)
        else:
            weight = temporal_mask.to(dtype=candidate_encoded.dtype)[..., None]
            candidate_summary = (candidate_encoded * weight).sum(dim=2) / weight.sum(
                dim=2
            ).clamp_min(1.0)
        context_token_input = (
            context.condition[:, None]
            + self.direction_condition_embedding(conditions.direction_targets)
        )
        if conditions.slot_condition_residual is not None:
            context_token_input = context_token_input + (
                conditions.slot_condition_residual.to(dtype=context_token_input.dtype)
            )
        context_tokens = self.condition_norm(context_token_input)
        gate_tokens = (
            context_tokens
            + self.expert_gate_contact_projection(conditions.contact_state)
            + candidate_summary
        )
        candidate_residual_logit = self.expert_gate_candidate_head(
            self.expert_gate_candidate_set_encoder(gate_tokens)
        ).squeeze(-1)
        repair_logit = conditions.repair_mixture_logit + candidate_residual_logit
        repair_probability = torch.sigmoid(
            repair_logit / self.config.expert_gate_temperature
        )
        return replace(
            conditions,
            repair_mixture_logit=repair_logit,
            repair_mixture_probability=repair_probability,
        )

    def portfolio_conditions(
        self,
        context: G8WorldContext,
        *,
        desired_ttc_seconds: Tensor | None = None,
        slot_condition_residual: Tensor | None = None,
    ) -> G9PortfolioConditions:
        directions = torch.arange(
            len(G8_CONTACT_DIRECTIONS), device=context.condition.device
        )[None].expand(context.batch_size, -1)
        conditions = self.direction_conditions(
            context,
            directions,
            slot_condition_residual=slot_condition_residual,
        )
        if desired_ttc_seconds is None:
            return conditions
        if tuple(desired_ttc_seconds.shape) != tuple(directions.shape):
            raise ValueError("G9 externally conditioned TTC must have shape [B,8]")
        if desired_ttc_seconds.device != context.condition.device:
            raise ValueError("G9 externally conditioned TTC must share the context device")
        ttc = desired_ttc_seconds.to(dtype=conditions.desired_ttc_seconds.dtype)
        horizon_seconds = self.config.horizon * self.dynamics.dt_seconds
        if not torch.isfinite(ttc).all() or torch.any(
            (ttc < self.config.minimum_response_time_s) | (ttc > horizon_seconds)
        ):
            raise ValueError("G9 externally conditioned TTC lies outside the model horizon")
        active_horizon_steps, temporal_mask = self._temporal_contract(ttc)
        return replace(
            conditions,
            desired_ttc_seconds=ttc,
            active_horizon_steps=(
                active_horizon_steps if self.config.variable_horizon_flow else None
            ),
            temporal_mask=(temporal_mask if self.config.variable_horizon_flow else None),
        )

    def flow_matching_loss(
        self,
        context: G8WorldContext,
        target_attack_trajectory: Tensor,
        attack_mechanism_ids: Tensor,
        direction_ids: Tensor,
        desired_ttc_seconds: Tensor,
        *,
        future_mask: Tensor,
        slot_condition_residual: Tensor | None = None,
        sample_weight: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        batch = context.batch_size
        if tuple(target_attack_trajectory.shape) != (batch, self.config.horizon, 4):
            raise ValueError("G9 target attack trajectory must have shape [B,T,4]")
        for value, name in (
            (attack_mechanism_ids, "mechanism"),
            (direction_ids, "direction"),
            (desired_ttc_seconds, "desired TTC"),
        ):
            if tuple(value.shape) != (batch,):
                raise ValueError(f"G9 {name} target must have shape [B]")
        if tuple(future_mask.shape) != (batch, self.config.horizon):
            raise ValueError("G9 future mask must have shape [B,T]")
        if sample_weight is not None:
            if tuple(sample_weight.shape) != (batch,):
                raise ValueError("G9 Flow sample weight must have shape [B]")
            if sample_weight.device != context.condition.device:
                raise ValueError("G9 Flow sample weight must share the context device")
            if not torch.isfinite(sample_weight).all() or torch.any(
                sample_weight <= 0.0
            ):
                raise ValueError("G9 Flow sample weights must be finite and positive")
        target = g8_control_targets_from_trajectory(
            context.attacker_anchor, target_attack_trajectory, config=self.dynamics
        )
        dtype = _active_dtype(context.condition)
        target = target.to(dtype=dtype)
        slots = self.config.portfolio_size
        noise = torch.randn(
            (batch, slots, self.config.horizon, 2),
            device=target.device,
            dtype=dtype,
            generator=generator,
        )
        time = torch.rand(batch, device=target.device, dtype=dtype, generator=generator)
        directions = torch.arange(slots, device=target.device)[None].expand(batch, -1)
        conditions = self.direction_conditions(
            context,
            directions,
            slot_condition_residual=slot_condition_residual,
        )
        mechanism = conditions.mechanism_probability.to(dtype=dtype).clone()
        observed_mechanism = F.one_hot(
            attack_mechanism_ids.long(), num_classes=self.config.num_attack_mechanisms
        ).to(dtype=dtype)
        ttc = conditions.desired_ttc_seconds.to(dtype=dtype).clone()
        rows = torch.arange(batch, device=target.device)
        observed_slots = direction_ids.long()
        if self.config.contact_state_conditioning:
            target = target - conditions.control_prior_logits[rows, observed_slots].to(
                dtype=dtype
            )
        mechanism[rows, observed_slots] = observed_mechanism
        ttc[rows, observed_slots] = desired_ttc_seconds.to(dtype=dtype)
        temporal_mask = conditions.temporal_mask
        if self.config.variable_horizon_flow:
            _active_steps, temporal_mask = self._temporal_contract(ttc)
        point = noise.clone()
        interpolation = time[:, None, None]
        observed_noise = noise[rows, observed_slots]
        point[rows, observed_slots] = (
            (1.0 - interpolation) * observed_noise + interpolation * target
        )
        flow = self.repair_set_flow if self.repair_set_flow is not None else self.set_flow
        velocity = flow(
            point,
            time,
            context.condition.to(dtype=dtype),
            directions,
            mechanism,
            ttc,
            conditions.contact_state.to(dtype=dtype),
            temporal_mask,
            conditions.slot_condition_residual,
        )
        supervised_velocity = velocity[rows, observed_slots]
        error = (supervised_velocity - (target - observed_noise)).float().square().mean(dim=-1)
        mask = future_mask
        if temporal_mask is not None:
            mask = mask & temporal_mask[rows, observed_slots]
        weight = mask.to(dtype=error.dtype)
        if sample_weight is not None:
            weight = weight * sample_weight.float()[:, None]
        return cast(Tensor, (error * weight).sum() / weight.sum().clamp_min(1.0))

    def _solve_set_flow(
        self,
        context: G8WorldContext,
        conditions: G9PortfolioConditions,
        *,
        integration_steps: int,
        method: str,
        noise: Tensor | None,
        generator: torch.Generator | None,
    ) -> G9AttackPortfolio:
        if integration_steps <= 0:
            raise ValueError("G9 integration steps must be positive")
        if method not in {"euler", "heun"}:
            raise ValueError("G9 set-Flow method must be euler or heun")
        batch = context.batch_size
        expected = (batch, self.config.portfolio_size, self.config.horizon, 2)
        dtype = _active_dtype(context.condition)
        if noise is None:
            controls = torch.randn(
                expected,
                device=context.condition.device,
                dtype=dtype,
                generator=generator,
            )
        else:
            if tuple(noise.shape) != expected:
                raise ValueError(f"G9 set-Flow noise must have shape {expected}")
            controls = noise.to(device=context.condition.device, dtype=dtype)
        condition = context.condition.to(dtype=dtype)
        mechanisms = conditions.mechanism_probability.to(dtype=dtype)
        desired_ttc = conditions.desired_ttc_seconds.to(dtype=dtype)
        temporal_mask = conditions.temporal_mask
        if temporal_mask is not None:
            controls = torch.where(
                temporal_mask[..., None], controls, torch.zeros_like(controls)
            )
        step_size = 1.0 / integration_steps

        def solve(flow: G9SetFlowVectorField, initial: Tensor) -> Tensor:
            controls = initial
            for step in range(integration_steps):
                time = torch.full(
                    (batch,), step * step_size, device=controls.device, dtype=dtype
                )
                velocity = flow(
                    controls,
                    time,
                    condition,
                    conditions.direction_targets,
                    mechanisms,
                    desired_ttc,
                    conditions.contact_state.to(dtype=dtype),
                    temporal_mask,
                    conditions.slot_condition_residual,
                )
                if method == "euler":
                    controls = controls + step_size * velocity
                else:
                    proposal = controls + step_size * velocity
                    next_time = torch.full(
                        (batch,),
                        (step + 1) * step_size,
                        device=controls.device,
                        dtype=dtype,
                    )
                    next_velocity = flow(
                        proposal,
                        next_time,
                        condition,
                        conditions.direction_targets,
                        mechanisms,
                        desired_ttc,
                        conditions.contact_state.to(dtype=dtype),
                        temporal_mask,
                        conditions.slot_condition_residual,
                    )
                    controls = controls + 0.5 * step_size * (
                        velocity + next_velocity
                    )
            return controls

        if self.repair_set_flow is None:
            controls = solve(self.set_flow, controls)
            combined_controls = controls + conditions.control_prior_logits.to(dtype=dtype)
            exploration_controls: Tensor | None = None
            repair_controls: Tensor | None = None
        else:
            exploration_controls = solve(self.set_flow, controls.clone())
            repair_controls = solve(self.repair_set_flow, controls.clone())
            repair_controls = repair_controls + conditions.control_prior_logits.to(
                dtype=dtype
            )
            conditions = self._candidate_aware_expert_conditions(
                context,
                conditions,
                exploration_controls,
                repair_controls,
            )
            soft_gate = conditions.repair_mixture_probability.to(dtype=dtype)
            hard_gate = (soft_gate >= 0.5).to(dtype=dtype)
            gate = hard_gate + soft_gate - soft_gate.detach()
            combined_controls = torch.lerp(
                exploration_controls,
                repair_controls,
                gate[..., None, None],
            )
        if temporal_mask is not None:
            combined_controls = torch.where(
                temporal_mask[..., None],
                combined_controls,
                torch.zeros_like(combined_controls),
            )
            if exploration_controls is not None:
                exploration_controls = torch.where(
                    temporal_mask[..., None],
                    exploration_controls,
                    torch.zeros_like(exploration_controls),
                )
            if repair_controls is not None:
                repair_controls = torch.where(
                    temporal_mask[..., None],
                    repair_controls,
                    torch.zeros_like(repair_controls),
                )
        def integrate(candidate_controls: Tensor) -> Tensor:
            return integrate_g8_control_logits(
                context.attacker_anchor[:, None]
                .expand(-1, self.config.portfolio_size, -1)
                .reshape(-1, 4),
                context.previous_longitudinal_acceleration_mps2[:, None]
                .expand(-1, self.config.portfolio_size)
                .reshape(-1),
                context.previous_lateral_acceleration_mps2[:, None]
                .expand(-1, self.config.portfolio_size)
                .reshape(-1),
                candidate_controls.reshape(-1, self.config.horizon, 2),
                config=self.dynamics,
                scene_speed_cap_mps=context.scene_speed_cap_mps[:, None]
                .expand(-1, self.config.portfolio_size)
                .reshape(-1),
            ).reshape(batch, self.config.portfolio_size, self.config.horizon, 4)

        trajectories = integrate(combined_controls)
        exploration_trajectories = (
            None if exploration_controls is None else integrate(exploration_controls)
        )
        repair_trajectories = (
            None if repair_controls is None else integrate(repair_controls)
        )
        return G9AttackPortfolio(
            trajectories,
            combined_controls,
            conditions,
            exploration_control_logits=exploration_controls,
            repair_control_logits=repair_controls,
            exploration_trajectories=exploration_trajectories,
            repair_trajectories=repair_trajectories,
        )

    @staticmethod
    def _new_mode_utility(
        predictions: dict[str, Tensor], discovered_direction_mask: Tensor
    ) -> Tensor:
        required = (
            "collision_probability",
            "collision_direction_probability",
            "validity_probability",
            "offroad_probability",
        )
        if any(key not in predictions for key in required):
            raise KeyError("expert outcome prediction lacks a routing endpoint")
        direction = predictions["collision_direction_probability"].float()
        expected_mask = (direction.shape[0], direction.shape[-1])
        if (
            tuple(discovered_direction_mask.shape) != expected_mask
            or discovered_direction_mask.dtype != torch.bool
        ):
            raise TypeError("discovered direction mask must be boolean [B,8]")
        uncovered_mass = (
            direction * (~discovered_direction_mask)[:, None].float()
        ).sum(dim=-1)
        return cast(
            Tensor,
            (
                predictions["collision_probability"].float()
                * predictions["validity_probability"].float()
                * (1.0 - predictions["offroad_probability"].float())
                * uncovered_mass
            ).clamp(0.0, 1.0),
        )

    def route_portfolio_by_uncovered_outcome_utility(
        self,
        context: G8WorldContext,
        portfolio: G9AttackPortfolio,
        *,
        ego_size_m: Tensor,
        attacker_size_m: Tensor,
        discovered_direction_mask: Tensor,
    ) -> G9AttackPortfolio:
        """Choose one complete expert strategy by predicted new-mode utility."""

        if not self.config.coverage_outcome_expert_routing:
            return portfolio
        if (
            portfolio.exploration_trajectories is None
            or portfolio.repair_trajectories is None
            or portfolio.exploration_control_logits is None
            or portfolio.repair_control_logits is None
        ):
            raise RuntimeError("coverage router requires two complete expert portfolios")
        exploration_prediction = self.predict_outcomes(
            context,
            portfolio.exploration_trajectories,
            ego_size_m=ego_size_m,
            attacker_size_m=attacker_size_m,
            time_mask=portfolio.conditions.temporal_mask,
        )
        repair_prediction = self.predict_outcomes(
            context,
            portfolio.repair_trajectories,
            ego_size_m=ego_size_m,
            attacker_size_m=attacker_size_m,
            time_mask=portfolio.conditions.temporal_mask,
        )
        exploration_utility = self._new_mode_utility(
            exploration_prediction, discovered_direction_mask
        )
        repair_utility = self._new_mode_utility(
            repair_prediction, discovered_direction_mask
        )
        epsilon = 1.0e-6
        utility_log_ratio = (
            (repair_utility + epsilon).log()
            - (exploration_utility + epsilon).log()
        )
        repair_probability = torch.sigmoid(
            utility_log_ratio / self.config.expert_gate_temperature
        )
        repair_gate = repair_probability >= 0.5
        trajectories = torch.where(
            repair_gate[..., None, None],
            portfolio.repair_trajectories,
            portfolio.exploration_trajectories,
        )
        controls = torch.where(
            repair_gate[..., None, None],
            portfolio.repair_control_logits,
            portfolio.exploration_control_logits,
        )
        return replace(
            portfolio,
            trajectories=trajectories,
            control_logits=controls,
            conditions=replace(
                portfolio.conditions,
                repair_mixture_logit=utility_log_ratio,
                repair_mixture_probability=repair_probability,
            ),
            exploration_new_mode_utility=exploration_utility,
            repair_new_mode_utility=repair_utility,
            exploration_outcome_predictions=exploration_prediction,
            repair_outcome_predictions=repair_prediction,
        )

    def observed_contact_prior_losses(
        self,
        context: G8WorldContext,
        *,
        attack_future: Tensor,
        ego_future: Tensor,
        future_mask: Tensor,
        direction_ids: Tensor,
        ttc_seconds: Tensor,
        ego_size_m: Tensor,
        attacker_size_m: Tensor,
        supervision_mask: Tensor,
    ) -> dict[str, Tensor]:
        """Supervise a native contact plan and its full-horizon control prior."""

        batch = context.batch_size
        expected_future = (batch, self.config.horizon, 4)
        if (
            tuple(attack_future.shape) != expected_future
            or tuple(ego_future.shape) != expected_future
        ):
            raise ValueError("G9 contact supervision futures must have shape [B,T,4]")
        if tuple(future_mask.shape) != (batch, self.config.horizon):
            raise ValueError("G9 contact supervision mask must have shape [B,T]")
        if any(
            tuple(value.shape) != (batch,)
            for value in (direction_ids, ttc_seconds, supervision_mask)
        ):
            raise ValueError("G9 contact supervision row targets must have shape [B]")
        if supervision_mask.dtype != torch.bool or future_mask.dtype != torch.bool:
            raise TypeError("G9 contact supervision masks must be boolean")
        zero = context.condition.new_zeros((), dtype=torch.float32)
        if not self.config.contact_state_conditioning:
            return {"observed_contact_state": zero, "observed_control_prior": zero}

        conditions = self.direction_conditions(context, direction_ids.long()[:, None])
        fractional = ttc_seconds.float() / self.dynamics.dt_seconds - 1.0
        fractional = fractional.clamp(0.0, self.config.horizon - 1.0)
        lower = fractional.floor().long()
        upper = (lower + 1).clamp_max(self.config.horizon - 1)
        alpha = (fractional - lower.float())[:, None]
        rows = torch.arange(batch, device=attack_future.device)
        attack_contact = torch.lerp(
            attack_future[rows, lower].float(),
            attack_future[rows, upper].float(),
            alpha,
        )
        ego_contact = torch.lerp(
            ego_future[rows, lower].float(),
            ego_future[rows, upper].float(),
            alpha,
        )
        relative_xy = attack_contact[:, :2] - ego_contact[:, :2]
        cosine = ego_contact[:, 3].cos()
        sine = ego_contact[:, 3].sin()
        longitudinal = relative_xy[:, 0] * cosine + relative_xy[:, 1] * sine
        lateral = -relative_xy[:, 0] * sine + relative_xy[:, 1] * cosine
        longitudinal_scale = 0.5 * (ego_size_m[:, 0] + attacker_size_m[:, 0])
        lateral_scale = 0.5 * (ego_size_m[:, 1] + attacker_size_m[:, 1])
        relative_speed = (
            attack_contact[:, 2] - ego_contact[:, 2]
        ) / self.config.contact_relative_speed_scale_mps
        relative_yaw = torch.atan2(
            torch.sin(attack_contact[:, 3] - ego_contact[:, 3]),
            torch.cos(attack_contact[:, 3] - ego_contact[:, 3]),
        )
        target_state = torch.stack(
            (
                longitudinal / longitudinal_scale.clamp_min(1.0e-3),
                lateral / lateral_scale.clamp_min(1.0e-3),
                relative_speed,
                relative_yaw,
            ),
            dim=-1,
        )
        contact_mask = (
            supervision_mask & future_mask[rows, lower] & future_mask[rows, upper]
        )
        state_error = F.smooth_l1_loss(
            conditions.contact_state[:, 0].float(),
            target_state,
            beta=0.2,
            reduction="none",
        ).mean(dim=-1)
        contact_state_loss = torch.where(
            contact_mask, state_error, torch.zeros_like(state_error)
        ).sum() / contact_mask.sum().clamp_min(1)

        target_controls = g8_control_targets_from_trajectory(
            context.attacker_anchor, attack_future, config=self.dynamics
        ).float()
        prior_error = F.smooth_l1_loss(
            conditions.control_prior_logits[:, 0].float(),
            target_controls,
            beta=0.5,
            reduction="none",
        ).mean(dim=-1)
        control_mask = future_mask & supervision_mask[:, None]
        control_prior_loss = torch.where(
            control_mask, prior_error, torch.zeros_like(prior_error)
        ).sum() / control_mask.sum().clamp_min(1)
        return {
            "observed_contact_state": contact_state_loss,
            "observed_control_prior": control_prior_loss,
        }

    @torch.no_grad()
    def sample_attack_set(
        self,
        context: G8WorldContext,
        *,
        integration_steps: int = 8,
        method: str = "heun",
        desired_ttc_seconds: Tensor | None = None,
        slot_condition_residual: Tensor | None = None,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> G9AttackPortfolio:
        return self._solve_set_flow(
            context,
            self.portfolio_conditions(
                context,
                desired_ttc_seconds=desired_ttc_seconds,
                slot_condition_residual=slot_condition_residual,
            ),
            integration_steps=integration_steps,
            method=method,
            noise=noise,
            generator=generator,
        )

    def sample_attack_set_differentiable(
        self,
        context: G8WorldContext,
        *,
        integration_steps: int = 2,
        desired_ttc_seconds: Tensor | None = None,
        slot_condition_residual: Tensor | None = None,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> G9AttackPortfolio:
        return self._solve_set_flow(
            context,
            self.portfolio_conditions(
                context,
                desired_ttc_seconds=desired_ttc_seconds,
                slot_condition_residual=slot_condition_residual,
            ),
            integration_steps=integration_steps,
            method="euler",
            noise=noise,
            generator=generator,
        )

    def predict_response(
        self,
        context: G8WorldContext,
        attacks: Tensor,
        *,
        time_mask: Tensor | None = None,
    ) -> G8ResponsePrediction:
        return cast(
            G8ResponsePrediction,
            self.response_decoder(
                context.condition,
                context.planner_probe,
                attacks,
                temporal_mask=time_mask,
            ),
        )

    def trajectory_minimum_road_clearance(
        self,
        context: G8WorldContext,
        trajectories: Tensor,
        *,
        vehicle_size_m: Tensor,
        source: str,
        time_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor] | None:
        if context.drivable_sdf_grid is None:
            return None
        if (
            context.drivable_grid_origin_xy is None
            or context.drivable_grid_resolution_m is None
            or context.drivable_geometry_valid is None
        ):
            raise RuntimeError("G9 context contains an incomplete drivable SDF")
        sdf = build_cached_drivable_sdf(
            context.drivable_sdf_grid,
            context.drivable_grid_origin_xy,
            context.drivable_grid_resolution_m,
            geometry_valid=context.drivable_geometry_valid,
            source=source,
        )
        road = query_sdf_footprints(
            sdf,
            trajectories,
            length_m=vehicle_size_m[:, None, None, 0],
            width_m=vehicle_size_m[:, None, None, 1],
        )
        if time_mask is None:
            return road.minimum_signed_distance_m.amin(dim=-1), road.valid.all(dim=-1)
        if (
            tuple(time_mask.shape) != tuple(trajectories.shape[:-1])
            or time_mask.dtype != torch.bool
            or time_mask.device != trajectories.device
        ):
            raise ValueError("road time mask must be boolean and align with trajectories")
        clearance = road.minimum_signed_distance_m.masked_fill(~time_mask, torch.inf)
        coverage = (road.valid | ~time_mask).all(dim=-1) & time_mask.any(dim=-1)
        return clearance.amin(dim=-1), coverage

    def predicted_ego_minimum_road_clearance(
        self,
        context: G8WorldContext,
        response: G8ResponsePrediction,
        *,
        ego_size_m: Tensor,
        time_mask: Tensor | None = None,
    ) -> Tensor | None:
        queried = self.trajectory_minimum_road_clearance(
            context,
            response.mean,
            vehicle_size_m=ego_size_m,
            source="worldflow_g9_predicted_ego_response",
            time_mask=time_mask,
        )
        if queried is None:
            return None
        minimum, coverage = queried
        return torch.where(coverage, minimum, torch.full_like(minimum, -1.0))

    def predict_outcomes(
        self,
        context: G8WorldContext,
        attacks: Tensor,
        *,
        ego_size_m: Tensor,
        attacker_size_m: Tensor,
        minimum_road_clearance_m: Tensor | None = None,
        time_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        response = self.predict_response(context, attacks, time_mask=time_mask)
        if minimum_road_clearance_m is None:
            minimum_road_clearance_m = self.predicted_ego_minimum_road_clearance(
                context,
                response,
                ego_size_m=ego_size_m,
                time_mask=time_mask,
            )
        output = cast(
            dict[str, Tensor],
            self.outcome_head(
                response,
                attacks,
                ego_size_m=ego_size_m,
                attacker_size_m=attacker_size_m,
                minimum_road_clearance_m=minimum_road_clearance_m,
                dt_seconds=self.dynamics.dt_seconds,
                time_mask=time_mask,
            ),
        )
        output["predicted_ego_response"] = response.mean
        output["predicted_ego_response_log_scale"] = response.log_scale
        return output


__all__ = [
    "G21_CHECKPOINT_SCHEMA",
    "G9AttackPortfolio",
    "G9PortfolioConditions",
    "G9SetFlowVectorField",
    "G9VectorMapInteractionEncoder",
    "PlannerConditionedSetFlowWorldModelG9",
    "WorldFlowG9Config",
    "g9_game_contract",
    "g9_taxonomy_contract",
]
