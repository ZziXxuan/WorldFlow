"""Single-probe, multi-actor amortized contact Flow world model.

The model amortizes conventional trajectory search into a five-dimensional
physical motion primitive.  One nominal planner response conditions every
actor in a scene, while a permutation-equivariant set Flow jointly proposes
the requested eight first-contact directions.  Generated primitives are
decoded through the audited G8 acceleration/jerk-limited dynamics; native
simulation remains the only discovery-label authority.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .drivable_sdf import build_cached_drivable_sdf, query_sdf_footprints
from .g8.collision_geometry import G8_CONTACT_DIRECTIONS
from .g8.dynamics import (
    G8DynamicsConfig,
    g8_control_targets_from_trajectory,
    integrate_g8_control_logits,
)
from .g8.model import (
    G8OutcomeHead,
    G8PlannerResponseDecoder,
    G8ResponsePrediction,
    G8WorldContext,
    WorldFlowG8Config,
)
from .g8.sequential_response import SequentialPlannerResponseDecoder

AMORTIZED_CONTACT_FLOW_SCHEMA = (
    "worldflowtest.directional_contact_manifold_amortized_flow_v2"
)
MOTION_PRIMITIVE_FIELDS = (
    "onset_fraction",
    "duration_or_target_time_fraction",
    "retained_speed_or_steering_gain",
    "yaw_excursion_or_target_speed_gain",
    "shape_exponent",
)
CONTACT_MANIFOLD_COORDINATE_FIELDS = (
    "onset_fraction",
    "duration_fraction",
    "brake_retention_or_steering_gain",
    "steering_gain_or_intercept_speed_gain",
    "shape_exponent",
)


@dataclass(frozen=True)
class AmortizedContactFlowConfig:
    """Architecture contract for low-dimensional actor-set Flow."""

    history_steps: int = 11
    horizon: int = 30
    state_dim: int = 4
    map_dim: int = 2
    primitive_dim: int = 5
    num_attack_mechanisms: int = 2
    model_dim: int = 192
    num_heads: int = 6
    feedforward_dim: int = 768
    temporal_layers: int = 2
    actor_set_layers: int = 3
    map_layers: int = 2
    flow_set_layers: int = 4
    response_layers: int = 4
    physical_response_dynamics: bool = False
    native_response_dynamics: bool = False
    native_response_hypotheses: int = 1
    sequential_response: bool = False
    closed_loop_response: bool = False
    geometry_anchored_direction: bool = False
    learned_event_precision: bool = False
    response_control_logit_residual_cap: float = 2.0
    dropout: float = 0.1
    flow_steps: int = 12
    minimum_contact_step: int = 8
    sdf_encoder_height: int = 40
    sdf_encoder_width: int = 52
    direction_geometry_temperature: float = 0.25
    first_contact_temperature_m: float = 0.20
    contact_manifold_overlap_m: float = 0.15

    def __post_init__(self) -> None:
        integers = (
            self.history_steps,
            self.horizon,
            self.state_dim,
            self.map_dim,
            self.primitive_dim,
            self.num_attack_mechanisms,
            self.model_dim,
            self.num_heads,
            self.feedforward_dim,
            self.temporal_layers,
            self.actor_set_layers,
            self.map_layers,
            self.flow_set_layers,
            self.response_layers,
            self.flow_steps,
            self.sdf_encoder_height,
            self.sdf_encoder_width,
        )
        if any(isinstance(value, bool) or value <= 0 for value in integers):
            raise ValueError("amortized-contact architecture sizes must be positive")
        if self.state_dim != 4 or self.map_dim != 2 or self.primitive_dim != 5:
            raise ValueError("the model requires four-state, two-map and five-primitive dimensions")
        if self.num_attack_mechanisms != 2:
            raise ValueError("the model currently supports cut-in and hard-brake")
        if self.model_dim % self.num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0,1)")
        if not isinstance(self.physical_response_dynamics, bool):
            raise TypeError("physical_response_dynamics must be boolean")
        if not isinstance(self.native_response_dynamics, bool):
            raise TypeError("native_response_dynamics must be boolean")
        if not isinstance(self.sequential_response, bool):
            raise TypeError("sequential_response must be boolean")
        if not isinstance(self.closed_loop_response, bool):
            raise TypeError("closed_loop_response must be boolean")
        if not isinstance(self.geometry_anchored_direction, bool):
            raise TypeError("geometry_anchored_direction must be boolean")
        if self.geometry_anchored_direction and self.native_response_hypotheses < 2:
            raise ValueError("geometry-anchored direction requires a joint trajectory mixture")
        if not isinstance(self.learned_event_precision, bool):
            raise TypeError("learned_event_precision must be boolean")
        if self.learned_event_precision and not self.geometry_anchored_direction:
            raise ValueError("event precision requires geometry-anchored directions")
        if self.closed_loop_response and not self.sequential_response:
            raise ValueError("closed-loop response requires sequential native response")
        if self.sequential_response and (not self.native_response_dynamics or self.native_response_hypotheses < 2):
            raise ValueError("sequential response requires a native trajectory mixture")
        if self.native_response_dynamics and self.physical_response_dynamics:
            raise ValueError("choose native ego dynamics or legacy attacker-bound response")
        if (isinstance(self.native_response_hypotheses, bool)
            or not isinstance(self.native_response_hypotheses, int)
            or not 1 <= self.native_response_hypotheses <= 8
            or (self.native_response_hypotheses > 1 and not self.native_response_dynamics)):
            raise ValueError("native response hypotheses require native dynamics and count 1..8")
        if (
            not math.isfinite(self.response_control_logit_residual_cap)
            or self.response_control_logit_residual_cap <= 0.0
        ):
            raise ValueError("response control-logit residual cap must be finite and positive")
        if (
            not math.isfinite(self.direction_geometry_temperature)
            or self.direction_geometry_temperature <= 0.0
        ):
            raise ValueError("direction geometry temperature must be finite and positive")
        if (
            not math.isfinite(self.first_contact_temperature_m)
            or self.first_contact_temperature_m <= 0.0
        ):
            raise ValueError("first-contact temperature must be finite and positive")
        if (
            not math.isfinite(self.contact_manifold_overlap_m)
            or not 0.0 < self.contact_manifold_overlap_m < 0.5
        ):
            raise ValueError("contact-manifold overlap must lie in (0,0.5) metres")
        if (
            isinstance(self.minimum_contact_step, bool)
            or not 1 <= self.minimum_contact_step < self.horizon
        ):
            raise ValueError("minimum_contact_step must lie inside the horizon")
    def response_config(self) -> WorldFlowG8Config:
        """Build the response/outcome subnetwork with identical latent width."""

        return WorldFlowG8Config(
            history_steps=self.history_steps,
            horizon=self.horizon,
            state_dim=self.state_dim,
            map_dim=self.map_dim,
            num_attack_mechanisms=self.num_attack_mechanisms,
            model_dim=self.model_dim,
            num_heads=self.num_heads,
            feedforward_dim=self.feedforward_dim,
            context_layers=max(1, self.temporal_layers),
            flow_layers=max(1, self.flow_set_layers),
            response_layers=self.response_layers,
            physical_response_dynamics=self.physical_response_dynamics,
            native_response_dynamics=self.native_response_dynamics,
            native_response_hypotheses=self.native_response_hypotheses,
            geometry_anchored_direction=self.geometry_anchored_direction,
            learned_event_precision=self.learned_event_precision,
            response_control_logit_residual_cap=self.response_control_logit_residual_cap,
            dropout=self.dropout,
            condition_dropout_prob=0.0,
            direction_geometry_temperature=self.direction_geometry_temperature,
            first_contact_temperature_m=self.first_contact_temperature_m,
            sdf_encoder_height=self.sdf_encoder_height,
            sdf_encoder_width=self.sdf_encoder_width,
        )


@dataclass(frozen=True)
class AmortizedWorldContext:
    """One planner-conditioned world shared by all candidate actors."""

    world_token: Tensor
    actor_tokens: Tensor
    actor_valid: Tensor
    actor_anchor: Tensor
    actor_nominal_future: Tensor
    actor_nominal_future_mask: Tensor
    previous_longitudinal_acceleration_mps2: Tensor
    previous_lateral_acceleration_mps2: Tensor
    scene_speed_cap_mps: Tensor
    planner_probe: Tensor
    planner_probe_mask: Tensor
    ego_anchor: Tensor
    ego_previous_longitudinal_acceleration_mps2: Tensor
    ego_previous_lateral_acceleration_mps2: Tensor
    ego_scene_speed_cap_mps: Tensor
    drivable_sdf_grid: Tensor | None = None
    drivable_grid_origin_xy: Tensor | None = None
    drivable_grid_resolution_m: Tensor | None = None
    drivable_geometry_valid: Tensor | None = None
    planner_behavior_token: Tensor | None = None
    planner_family_id: Tensor | None = None
    # Learned planners may condition their nominal ego response on which
    # neighboring actor is designated as the adversary.  When available this
    # tensor contains one nominal response per actor, rather than incorrectly
    # broadcasting one actor's response across the whole candidate set.
    actor_planner_probe: Tensor | None = None
    actor_planner_probe_mask: Tensor | None = None

    @property
    def batch_size(self) -> int:
        return int(self.world_token.shape[0])

    @property
    def actor_count(self) -> int:
        return int(self.actor_tokens.shape[1])


@dataclass(frozen=True)
class AmortizedContactPortfolio:
    """Joint low-dimensional Flow sample and its physical realization."""

    parameters: Tensor
    control_logits: Tensor
    trajectories: Tensor
    edge_condition: Tensor


def _selected_actor_planner_probe(
    context: AmortizedWorldContext,
    batch_indices: Tensor,
    actor_indices: Tensor,
) -> tuple[Tensor, Tensor]:
    """Select the nominal planner response that matches each attack actor."""

    if context.actor_planner_probe is None:
        return (
            context.planner_probe[batch_indices],
            context.planner_probe_mask[batch_indices],
        )
    expected = (
        context.batch_size,
        context.actor_count,
        context.planner_probe.shape[1],
        4,
    )
    if context.actor_planner_probe.shape != expected:
        raise ValueError(
            "actor-conditioned planner probes must have shape [B,A,T,4]"
        )
    mask = context.actor_planner_probe_mask
    if mask is None or mask.shape != expected[:-1] or mask.dtype != torch.bool:
        raise ValueError(
            "actor-conditioned planner-probe mask must be boolean [B,A,T]"
        )
    return (
        context.actor_planner_probe[batch_indices, actor_indices],
        mask[batch_indices, actor_indices],
    )


@dataclass(frozen=True)
class AmortizedFlowMatchingResult:
    """Flow loss plus its differentiable estimate of the clean primitive."""

    loss: Tensor
    per_edge_error: Tensor
    denoised_parameters: Tensor


def _masked_mean(values: Tensor, mask: Tensor, dimension: int) -> Tensor:
    weights = mask.to(values.dtype)
    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(-1)
    return (values * weights).sum(dimension) / weights.sum(dimension).clamp_min(1.0)


def _local_states(states: Tensor, reference: Tensor) -> Tensor:
    """Express states in the final observed ego frame with stable scales."""

    delta = states[..., :2] - reference[..., None, :2]
    yaw = reference[..., None, 3]
    cosine = yaw.cos()
    sine = yaw.sin()
    longitudinal = delta[..., 0] * cosine + delta[..., 1] * sine
    lateral = -delta[..., 0] * sine + delta[..., 1] * cosine
    yaw_delta = torch.atan2(
        torch.sin(states[..., 3] - yaw), torch.cos(states[..., 3] - yaw)
    )
    return torch.stack(
        (
            longitudinal / 50.0,
            lateral / 50.0,
            states[..., 2] / 15.0,
            yaw_delta / math.pi,
        ),
        dim=-1,
    )


def _measured_previous_controls(
    history: Tensor,
    mask: Tensor,
    *,
    dt_seconds: float,
) -> tuple[Tensor, Tensor]:
    """Match the native hard guard's exact two-frame boundary measurement."""

    if history.ndim != 4 or history.shape[-1] != 4:
        raise ValueError("actor history must have shape [B,A,H,4]")
    if mask.shape != history.shape[:-1] or mask.dtype != torch.bool:
        raise ValueError("actor history mask must be boolean [B,A,H]")
    steps = torch.arange(history.shape[-2], device=history.device)[None, None]
    last = torch.where(mask, steps, -1).amax(-1)
    previous = torch.where(mask & (steps < last[..., None]), steps, -1).amax(-1)
    valid = previous >= 0
    batch = torch.arange(history.shape[0], device=history.device)[:, None]
    actor = torch.arange(history.shape[1], device=history.device)[None]
    current_state = history[batch, actor, last.clamp_min(0)]
    previous_state = history[batch, actor, previous.clamp_min(0)]
    longitudinal = (current_state[..., 2] - previous_state[..., 2]) / float(
        dt_seconds
    )
    yaw_delta = torch.atan2(
        torch.sin(current_state[..., 3] - previous_state[..., 3]),
        torch.cos(current_state[..., 3] - previous_state[..., 3]),
    )
    lateral = (
        0.5
        * (current_state[..., 2] + previous_state[..., 2])
        * yaw_delta
        / float(dt_seconds)
    )
    zeros = torch.zeros_like(longitudinal)
    return torch.where(valid, longitudinal, zeros), torch.where(valid, lateral, zeros)


class _MaskedTemporalEncoder(nn.Module):
    def __init__(self, config: AmortizedContactFlowConfig, length: int) -> None:
        super().__init__()
        self.length = length
        self.input = nn.Linear(4, config.model_dim)
        self.position = nn.Parameter(torch.zeros(1, length, config.model_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=config.model_dim,
            nhead=config.num_heads,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, config.temporal_layers)
        self.norm = nn.LayerNorm(config.model_dim)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, states: Tensor, mask: Tensor) -> Tensor:
        if states.ndim != 3 or states.shape[1:] != (self.length, 4):
            raise ValueError(f"temporal states must have shape [N,{self.length},4]")
        if tuple(mask.shape) != tuple(states.shape[:2]) or mask.dtype != torch.bool:
            raise ValueError("temporal mask must be boolean [N,T]")
        if mask.device != states.device or torch.any(mask.sum(-1) == 0):
            raise ValueError("temporal mask must be nonempty on the state device")
        tokens = self.input(states) + self.position
        encoded = self.norm(self.encoder(tokens, src_key_padding_mask=~mask))
        return _masked_mean(encoded, mask, 1)


class SingleProbeMultiActorEncoder(nn.Module):
    """Encode the map, one planner probe and every candidate actor once."""

    def __init__(
        self,
        config: AmortizedContactFlowConfig,
        dynamics: G8DynamicsConfig,
    ) -> None:
        super().__init__()
        self.config = config
        self.dynamics = dynamics
        self.ego = _MaskedTemporalEncoder(config, config.history_steps)
        self.actor = _MaskedTemporalEncoder(config, config.history_steps)
        self.actor_future = _MaskedTemporalEncoder(config, config.horizon)
        self.planner = _MaskedTemporalEncoder(config, config.horizon)
        self.map_projection = nn.Sequential(
            nn.Linear(2, config.model_dim),
            nn.GELU(),
            nn.Linear(config.model_dim, config.model_dim),
        )
        map_layer = nn.TransformerEncoderLayer(
            d_model=config.model_dim,
            nhead=config.num_heads,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.map_encoder = nn.TransformerEncoder(map_layer, config.map_layers)
        actor_layer = nn.TransformerEncoderLayer(
            d_model=config.model_dim,
            nhead=config.num_heads,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.actor_set_encoder = nn.TransformerEncoder(
            actor_layer, config.actor_set_layers
        )
        sdf_dim = max(8, config.model_dim // 4)
        self.sdf_convolution = nn.Sequential(
            nn.Conv2d(1, sdf_dim, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv2d(sdf_dim, sdf_dim, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.sdf_projection = nn.Linear(2 * sdf_dim, config.model_dim)
        self.null_sdf = nn.Parameter(torch.zeros(config.model_dim))
        self.world_fusion = nn.Sequential(
            nn.LayerNorm(5 * config.model_dim),
            nn.Linear(5 * config.model_dim, config.feedforward_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.feedforward_dim, config.model_dim),
            nn.LayerNorm(config.model_dim),
        )
        self.actor_fusion = nn.Sequential(
            nn.LayerNorm(2 * config.model_dim),
            nn.Linear(2 * config.model_dim, config.model_dim),
            nn.GELU(),
            nn.LayerNorm(config.model_dim),
        )

    def forward(
        self,
        *,
        ego_history: Tensor,
        actor_history: Tensor,
        actor_nominal_future: Tensor,
        map_context: Tensor,
        planner_probe: Tensor,
        ego_history_mask: Tensor,
        actor_history_mask: Tensor,
        actor_nominal_future_mask: Tensor,
        map_mask: Tensor,
        planner_probe_mask: Tensor,
        scene_speed_cap_mps: Tensor | None = None,
        drivable_sdf_grid: Tensor | None = None,
        drivable_grid_origin_xy: Tensor | None = None,
        drivable_grid_resolution_m: Tensor | None = None,
        drivable_geometry_valid: Tensor | None = None,
    ) -> AmortizedWorldContext:
        cfg = self.config
        if ego_history.ndim != 3 or ego_history.shape[1:] != (cfg.history_steps, 4):
            raise ValueError("ego_history must have shape [B,H,4]")
        batch = ego_history.shape[0]
        if actor_history.ndim != 4 or actor_history.shape[0] != batch:
            raise ValueError("actor_history must have shape [B,A,H,4]")
        if actor_history.shape[2:] != (cfg.history_steps, 4):
            raise ValueError("actor_history uses the configured history and state sizes")
        if tuple(actor_history_mask.shape) != tuple(actor_history.shape[:-1]):
            raise ValueError("actor_history_mask must have shape [B,A,H]")
        if actor_history_mask.dtype != torch.bool:
            raise TypeError("actor_history_mask must be boolean")
        expected_future = (batch, actor_history.shape[1], cfg.horizon, 4)
        if actor_nominal_future.shape != expected_future:
            raise ValueError("actor_nominal_future must have shape [B,A,T,4]")
        if (
            actor_nominal_future_mask.shape != expected_future[:-1]
            or actor_nominal_future_mask.dtype != torch.bool
        ):
            raise ValueError("actor_nominal_future_mask must be boolean [B,A,T]")
        if planner_probe.shape != (batch, cfg.horizon, 4):
            raise ValueError("exactly one planner_probe [B,T,4] is required per world")
        if map_context.ndim != 3 or map_context.shape[0] != batch or map_context.shape[-1] != 2:
            raise ValueError("map_context must have shape [B,M,2]")
        masks = (
            (ego_history_mask, ego_history.shape[:-1], "ego"),
            (map_mask, map_context.shape[:-1], "map"),
            (planner_probe_mask, planner_probe.shape[:-1], "planner"),
        )
        for mask, shape, name in masks:
            if tuple(mask.shape) != tuple(shape) or mask.dtype != torch.bool:
                raise ValueError(f"{name} mask has an invalid shape or dtype")
            if mask.device != ego_history.device or torch.any(mask.sum(-1) == 0):
                raise ValueError(f"{name} mask must be nonempty on the input device")
        if any(
            value.device != ego_history.device
            for value in (
                actor_history,
                actor_nominal_future,
                map_context,
                planner_probe,
                actor_history_mask,
                actor_nominal_future_mask,
            )
        ):
            raise ValueError("world tensors must share one device")
        if any(
            not value.is_floating_point()
            for value in (
                ego_history,
                actor_history,
                actor_nominal_future,
                map_context,
                planner_probe,
            )
        ):
            raise TypeError("world state and map tensors must be floating point")
        if any(
            not torch.isfinite(value).all()
            for value in (
                ego_history,
                actor_history,
                actor_nominal_future,
                map_context,
                planner_probe,
            )
        ):
            raise ValueError("world state and map tensors must be finite")

        actor_valid = actor_history_mask.sum(-1) >= 2
        if not torch.equal(actor_nominal_future_mask.all(-1), actor_valid):
            raise ValueError("every valid actor requires a complete nominal source future")
        if torch.any(actor_valid.sum(-1) == 0):
            raise ValueError("every world requires at least one actor with two observations")
        if torch.any(actor_history_mask.sum(-1) == 1):
            raise ValueError("an actor is either padded or has at least two observations")
        ego_steps = torch.arange(cfg.history_steps, device=ego_history.device)[None]
        ego_last = torch.where(ego_history_mask, ego_steps, -1).amax(-1)
        rows = torch.arange(batch, device=ego_history.device)
        reference = ego_history[rows, ego_last]
        ego_local = _local_states(ego_history, reference)
        planner_local = _local_states(planner_probe, reference)
        actor_reference = reference[:, None].expand(-1, actor_history.shape[1], -1)
        actor_local = _local_states(
            actor_history.reshape(batch * actor_history.shape[1], cfg.history_steps, 4),
            actor_reference.reshape(batch * actor_history.shape[1], 4),
        ).reshape_as(actor_history)
        actor_future_local = _local_states(
            actor_nominal_future.reshape(
                batch * actor_history.shape[1], cfg.horizon, 4
            ),
            actor_reference.reshape(batch * actor_history.shape[1], 4),
        ).reshape_as(actor_nominal_future)
        map_delta = map_context - reference[:, None, :2]
        cosine, sine = reference[:, 3].cos()[:, None], reference[:, 3].sin()[:, None]
        map_local = torch.stack(
            (
                map_delta[..., 0] * cosine + map_delta[..., 1] * sine,
                -map_delta[..., 0] * sine + map_delta[..., 1] * cosine,
            ),
            -1,
        ) / 50.0

        ego_token = self.ego(ego_local, ego_history_mask)
        planner_token = self.planner(planner_local, planner_probe_mask)
        flat_valid = actor_valid.flatten()
        actor_base = ego_token.new_zeros(
            (batch * actor_history.shape[1], cfg.model_dim)
        )
        actor_base[flat_valid] = self.actor(
            actor_local.reshape(-1, cfg.history_steps, 4)[flat_valid],
            actor_history_mask.reshape(-1, cfg.history_steps)[flat_valid],
        ) + self.actor_future(
            actor_future_local.reshape(-1, cfg.horizon, 4)[flat_valid],
            actor_nominal_future_mask.reshape(-1, cfg.horizon)[flat_valid],
        )
        actor_base = actor_base.reshape(batch, actor_history.shape[1], cfg.model_dim)
        actor_encoded = self.actor_set_encoder(
            actor_base, src_key_padding_mask=~actor_valid
        )
        actor_encoded = torch.where(
            actor_valid[..., None], actor_encoded, torch.zeros_like(actor_encoded)
        )
        actor_summary = _masked_mean(actor_encoded, actor_valid, 1)
        map_tokens = self.map_encoder(
            self.map_projection(map_local), src_key_padding_mask=~map_mask
        )
        map_summary = _masked_mean(map_tokens, map_mask, 1)
        geometry_fields = (
            drivable_sdf_grid,
            drivable_grid_origin_xy,
            drivable_grid_resolution_m,
            drivable_geometry_valid,
        )
        if all(value is None for value in geometry_fields):
            sdf = self.null_sdf[None].expand(batch, -1)
        else:
            if any(value is None for value in geometry_fields):
                raise ValueError("drivable SDF grid, origin, resolution and validity are atomic")
            assert drivable_sdf_grid is not None
            assert drivable_grid_origin_xy is not None
            assert drivable_grid_resolution_m is not None
            assert drivable_geometry_valid is not None
            if drivable_sdf_grid.ndim != 3 or drivable_sdf_grid.shape[0] != batch:
                raise ValueError("drivable_sdf_grid must have shape [B,H,W]")
            build_cached_drivable_sdf(
                drivable_sdf_grid,
                drivable_grid_origin_xy,
                drivable_grid_resolution_m,
                geometry_valid=drivable_geometry_valid,
                source="amortized_contact_live_waymo_sdf",
            )
            raster = F.adaptive_avg_pool2d(
                drivable_sdf_grid[:, None].float(),
                (cfg.sdf_encoder_height, cfg.sdf_encoder_width),
            )
            feature = self.sdf_convolution(raster / 10.0)
            sdf = self.sdf_projection(
                torch.cat(
                    (feature.mean((-2, -1)), feature.amax((-2, -1))), dim=-1
                )
            )
        world = self.world_fusion(
            torch.cat((ego_token, planner_token, map_summary, actor_summary, sdf), -1)
        )
        actor_tokens = self.actor_fusion(
            torch.cat((actor_encoded, world[:, None].expand_as(actor_encoded)), -1)
        )
        actor_tokens = torch.where(
            actor_valid[..., None], actor_tokens, torch.zeros_like(actor_tokens)
        )

        steps = torch.arange(cfg.history_steps, device=ego_history.device)[None, None]
        last = torch.where(actor_history_mask, steps, -1).amax(-1)
        safe_last = last.clamp_min(0)
        batch_index = rows[:, None].expand_as(safe_last)
        actor_index = torch.arange(actor_history.shape[1], device=ego_history.device)[None]
        actor_index = actor_index.expand_as(safe_last)
        anchor = actor_history[batch_index, actor_index, safe_last]
        previous_longitudinal, previous_lateral = _measured_previous_controls(
            actor_history,
            actor_history_mask,
            dt_seconds=self.dynamics.dt_seconds,
        )
        anchor = torch.where(actor_valid[..., None], anchor, torch.zeros_like(anchor))
        previous_longitudinal = torch.where(
            actor_valid,
            previous_longitudinal,
            torch.zeros_like(previous_longitudinal),
        )
        previous_lateral = torch.where(
            actor_valid,
            previous_lateral,
            torch.zeros_like(previous_lateral),
        )
        ego_previous_longitudinal, ego_previous_lateral = _measured_previous_controls(
            ego_history[:, None],
            ego_history_mask[:, None],
            dt_seconds=self.dynamics.dt_seconds,
        )
        if scene_speed_cap_mps is None:
            speed_cap = torch.full_like(
                anchor[..., 2], self.dynamics.absolute_max_speed_mps
            )
        else:
            if scene_speed_cap_mps.shape != anchor.shape[:2]:
                raise ValueError("scene_speed_cap_mps must have shape [B,A]")
            if not torch.isfinite(scene_speed_cap_mps).all() or torch.any(
                scene_speed_cap_mps[actor_valid] <= 0.0
            ):
                raise ValueError("actor speed caps must be finite and positive")
            speed_cap = scene_speed_cap_mps
        return AmortizedWorldContext(
            world_token=world,
            actor_tokens=actor_tokens,
            actor_valid=actor_valid,
            actor_anchor=anchor,
            actor_nominal_future=actor_nominal_future,
            actor_nominal_future_mask=actor_nominal_future_mask,
            previous_longitudinal_acceleration_mps2=previous_longitudinal,
            previous_lateral_acceleration_mps2=previous_lateral,
            scene_speed_cap_mps=speed_cap,
            planner_probe=planner_probe,
            planner_probe_mask=planner_probe_mask,
            ego_anchor=reference,
            ego_previous_longitudinal_acceleration_mps2=ego_previous_longitudinal[:, 0],
            ego_previous_lateral_acceleration_mps2=ego_previous_lateral[:, 0],
            ego_scene_speed_cap_mps=torch.full_like(
                reference[:, 2], self.dynamics.absolute_max_speed_mps
            ),
            drivable_sdf_grid=drivable_sdf_grid,
            drivable_grid_origin_xy=drivable_grid_origin_xy,
            drivable_grid_resolution_m=drivable_grid_resolution_m,
            drivable_geometry_valid=drivable_geometry_valid,
        )


def _validate_edges(
    context: AmortizedWorldContext,
    actor_indices: Tensor,
    direction_ids: Tensor,
    mechanism_ids: Tensor,
    contact_steps: Tensor,
    edge_mask: Tensor,
    horizon: int,
    *,
    require_each_world: bool = True,
) -> None:
    shape = actor_indices.shape
    values = (direction_ids, mechanism_ids, contact_steps, edge_mask)
    if actor_indices.ndim != 2 or any(value.shape != shape for value in values):
        raise ValueError("edge tensors must share shape [B,K]")
    if shape[0] != context.batch_size or edge_mask.dtype != torch.bool:
        raise ValueError("edge batch or mask is invalid")
    if any(value.device != context.world_token.device for value in values):
        raise ValueError("edge tensors must share the context device")
    for value in (actor_indices, direction_ids, mechanism_ids, contact_steps):
        if value.is_floating_point() or value.is_complex():
            raise TypeError("edge identifiers and contact steps must be integers")
    active = edge_mask
    if require_each_world and torch.any(active.sum(-1) == 0):
        raise ValueError("each world requires at least one active attack edge")
    if bool(((actor_indices[active] < 0) | (actor_indices[active] >= context.actor_count)).any()):
        raise ValueError("actor index lies outside the encoded actor set")
    batch_index = torch.arange(context.batch_size, device=actor_indices.device)[:, None]
    chosen_valid = context.actor_valid[batch_index, actor_indices.clamp(0, context.actor_count - 1)]
    if not bool(chosen_valid[active].all()):
        raise ValueError("an active edge references a padded actor")
    if bool(((direction_ids[active] < 0) | (direction_ids[active] >= 8)).any()):
        raise ValueError("direction id lies outside the eight-contact taxonomy")
    if bool(((mechanism_ids[active] < 0) | (mechanism_ids[active] >= 2)).any()):
        raise ValueError("mechanism id is unsupported")
    if bool(((contact_steps[active] < 1) | (contact_steps[active] >= horizon)).any()):
        raise ValueError("contact step lies outside the future horizon")


class PrimitiveSetFlowVectorField(nn.Module):
    """Permutation-equivariant rectified-Flow field over five-D primitives."""

    def __init__(self, config: AmortizedContactFlowConfig) -> None:
        super().__init__()
        self.config = config
        dim = config.model_dim
        self.primitive_projection = nn.Linear(config.primitive_dim, dim)
        self.world_projection = nn.Linear(dim, dim)
        self.actor_projection = nn.Linear(dim, dim)
        self.direction_embedding = nn.Embedding(8, dim)
        self.mechanism_embedding = nn.Embedding(2, dim)
        self.contact_time_projection = nn.Sequential(
            nn.Linear(3, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.flow_time_projection = nn.Sequential(
            nn.Linear(5, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=config.num_heads,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(layer, config.flow_set_layers)
        self.output = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, config.feedforward_dim),
            nn.GELU(),
            nn.Linear(config.feedforward_dim, config.primitive_dim),
        )

    def condition_edges(
        self,
        context: AmortizedWorldContext,
        actor_indices: Tensor,
        direction_ids: Tensor,
        mechanism_ids: Tensor,
        contact_steps: Tensor,
    ) -> Tensor:
        safe_actor = actor_indices.clamp(0, context.actor_count - 1)
        safe_direction = direction_ids.clamp(0, 7)
        safe_mechanism = mechanism_ids.clamp(0, 1)
        batch_index = torch.arange(context.batch_size, device=actor_indices.device)[:, None]
        actors = context.actor_tokens[batch_index, safe_actor]
        phase = (contact_steps.clamp(0, self.config.horizon - 1).to(context.world_token.dtype) + 1.0) / self.config.horizon
        contact_features = torch.stack(
            (phase, torch.sin(math.pi * phase), torch.cos(math.pi * phase)), -1
        )
        result: Tensor = (
            self.world_projection(context.world_token)[:, None]
            + self.actor_projection(actors)
            + self.direction_embedding(safe_direction.long())
            + self.mechanism_embedding(safe_mechanism.long())
            + self.contact_time_projection(contact_features)
        )
        return result

    def forward(
        self,
        latent: Tensor,
        flow_time: Tensor,
        edge_condition: Tensor,
        edge_mask: Tensor,
    ) -> Tensor:
        if latent.ndim != 3 or latent.shape[-1] != self.config.primitive_dim:
            raise ValueError("primitive latent must have shape [B,K,5]")
        if edge_condition.shape != (*latent.shape[:2], self.config.model_dim):
            raise ValueError("edge condition must have shape [B,K,D]")
        if flow_time.shape != (latent.shape[0],) or edge_mask.shape != latent.shape[:2]:
            raise ValueError("Flow time or edge-mask shape is invalid")
        time_features = torch.stack(
            (
                flow_time,
                torch.sin(math.pi * flow_time),
                torch.cos(math.pi * flow_time),
                torch.sin(2.0 * math.pi * flow_time),
                torch.cos(2.0 * math.pi * flow_time),
            ),
            -1,
        )
        tokens = (
            self.primitive_projection(latent)
            + edge_condition
            + self.flow_time_projection(time_features)[:, None]
        )
        encoded = self.set_encoder(tokens, src_key_padding_mask=~edge_mask)
        output = self.output(encoded)
        return torch.where(edge_mask[..., None], output, torch.zeros_like(output))


def parameterized_contact_targets(
    nominal_ego: Tensor,
    nominal_attacker: Tensor,
    parameters: Tensor,
    mechanism_ids: Tensor,
    *,
    dt_seconds: float,
) -> Tensor:
    """Rebuild the differentiable five-D search primitive used by Direct CEM.

    The returned positions retain the source trace because the physical
    projector consumes its desired speed/yaw controls.  This exact semantic
    match makes native-verified CEM parameters valid Flow supervision without
    copying a teacher network or using its logits.
    """

    if nominal_ego.shape != nominal_attacker.shape or nominal_ego.ndim != 3:
        raise ValueError("nominal ego and actor futures must share shape [N,T,4]")
    if nominal_ego.shape[-1] != 4 or nominal_ego.shape[1] <= 1:
        raise ValueError("nominal futures must be nonempty four-state trajectories")
    if parameters.shape != (nominal_ego.shape[0], 5):
        raise ValueError("motion primitive parameters must have shape [N,5]")
    if mechanism_ids.shape != (nominal_ego.shape[0],):
        raise ValueError("mechanism ids must have shape [N]")
    if mechanism_ids.is_floating_point() or mechanism_ids.is_complex():
        raise TypeError("mechanism ids must be integers")
    if bool(((mechanism_ids < 0) | (mechanism_ids > 1)).any()):
        raise ValueError("mechanism ids must encode cut-in=0 or hard-brake=1")
    tensors = (nominal_ego, nominal_attacker, parameters)
    if any(value.device != nominal_ego.device for value in tensors):
        raise ValueError("primitive tensors must share one device")
    if any(not value.is_floating_point() for value in tensors):
        raise TypeError("primitive tensors must be floating point")
    if any(not torch.isfinite(value).all() for value in tensors):
        raise ValueError("primitive tensors must be finite")
    if bool(((parameters < 0.0) | (parameters > 1.0)).any()):
        raise ValueError("motion primitive parameters must lie in [0,1]")
    if (
        isinstance(dt_seconds, bool)
        or not isinstance(dt_seconds, Real)
        or not math.isfinite(float(dt_seconds))
        or dt_seconds <= 0.0
    ):
        raise ValueError("dt_seconds must be finite and positive")

    horizon = nominal_ego.shape[1]
    unit_time = torch.linspace(
        0.0,
        1.0,
        horizon,
        device=parameters.device,
        dtype=parameters.dtype,
    )[None]
    onset = 0.45 * parameters[:, 0:1]
    duration = 0.15 + 0.70 * parameters[:, 1:2]
    gamma = 0.65 + 1.70 * parameters[:, 4:5]
    phase = ((unit_time - onset) / duration).clamp(0.0, 1.0)
    # ``0 ** gamma`` has the correct forward value but PyTorch's derivative
    # with respect to a learned ``gamma`` contains log(0) and becomes NaN.
    # Preserve the exact zero branch while evaluating the differentiable
    # positive branch with a finite logarithm.
    positive_phase = phase > 0.0
    shaped = phase.clamp_min(1.0e-6).pow(gamma) * positive_phase
    smooth = shaped.square() * (3.0 - 2.0 * shaped)

    hard_brake_speed = nominal_attacker[..., 2] * (
        1.0
        - (1.0 - (0.02 + 0.93 * parameters[:, 2:3])) * smooth
    )
    hard_brake_yaw = nominal_attacker[..., 3] + (
        0.06
        * (2.0 * parameters[:, 3:4] - 1.0)
        * torch.sin(math.pi * phase)
    )

    target_step = torch.round(
        (0.15 + 0.80 * parameters[:, 1]) * (horizon - 1)
    ).long().clamp(1, horizon - 1)
    rows = torch.arange(len(parameters), device=parameters.device)
    start_xy = nominal_attacker[:, 0, :2]
    target_xy = nominal_ego[rows, target_step, :2]
    delta_xy = target_xy - start_xy
    aim_yaw = torch.atan2(delta_xy[:, 1], delta_xy[:, 0])
    initial_yaw = nominal_attacker[:, 0, 3]
    yaw_delta = torch.atan2(
        torch.sin(aim_yaw - initial_yaw), torch.cos(aim_yaw - initial_yaw)
    )
    midpoint = min(horizon - 1, horizon // 2)
    lateral_gap = nominal_ego[:, midpoint, 1] - nominal_attacker[:, midpoint, 1]
    fallback_sign = torch.where(lateral_gap < 0.0, -1.0, 1.0)
    yaw_delta = torch.where(
        yaw_delta.abs() < 1.0e-3,
        fallback_sign * yaw_delta.new_tensor(1.0e-3),
        yaw_delta,
    )
    steering_gain = 0.70 + 0.45 * parameters[:, 2:3]
    cutin_yaw = nominal_attacker[..., 3] + steering_gain * yaw_delta[:, None] * smooth
    target_time = (target_step.to(parameters.dtype) + 1.0) * float(dt_seconds)
    required_speed = delta_xy.norm(dim=-1) / target_time.clamp_min(float(dt_seconds))
    target_speed = (
        required_speed * (0.78 + 0.44 * parameters[:, 3])
    ).clamp(0.0, 43.0)
    cutin_speed = nominal_attacker[..., 2] + (
        target_speed[:, None] - nominal_attacker[..., 2]
    ) * smooth

    hard_brake = mechanism_ids.bool()[:, None]
    desired_speed = torch.where(hard_brake, hard_brake_speed, cutin_speed)
    desired_yaw = torch.where(hard_brake, hard_brake_yaw, cutin_yaw)
    return torch.cat(
        (
            nominal_attacker[..., :2],
            desired_speed[..., None],
            desired_yaw[..., None],
        ),
        -1,
    )


def direction_conditioned_contact_targets(
    nominal_ego: Tensor,
    nominal_attacker: Tensor,
    parameters: Tensor,
    mechanism_ids: Tensor,
    direction_ids: Tensor,
    contact_steps: Tensor,
    ego_size_m: Tensor,
    attacker_size_m: Tensor,
    *,
    dt_seconds: float,
    overlap_m: float,
) -> Tensor:
    """Build a physical first-contact target for the requested G8 sector.

    The old primitive aimed every cut-in at the ego centre and left the
    requested direction to emerge accidentally from timing.  Here the event
    time and direction define an explicit contact manifold in the ego frame.
    The five Flow coordinates retain onset, duration, longitudinal profile
    and curve-shape variation; they no longer have to encode an unstated
    direction through a centre-seeking trajectory.
    """

    if nominal_ego.shape != nominal_attacker.shape or nominal_ego.ndim != 3:
        raise ValueError("nominal ego and actor futures must share shape [N,T,4]")
    count, horizon, state_dim = nominal_ego.shape
    if state_dim != 4 or horizon <= 1:
        raise ValueError("nominal futures must be nonempty four-state trajectories")
    if parameters.shape != (count, 5):
        raise ValueError("motion primitive parameters must have shape [N,5]")
    for value, name in (
        (mechanism_ids, "mechanism ids"),
        (direction_ids, "direction ids"),
        (contact_steps, "contact steps"),
    ):
        if value.shape != (count,):
            raise ValueError(f"{name} must have shape [N]")
        if value.is_floating_point() or value.is_complex():
            raise TypeError(f"{name} must be integers")
    for value, name in (
        (ego_size_m, "ego_size_m"),
        (attacker_size_m, "attacker_size_m"),
    ):
        if value.shape != (count, 2):
            raise ValueError(f"{name} must have shape [N,2]")
        if not value.is_floating_point():
            raise TypeError(f"{name} must be floating point")
        if not torch.isfinite(value).all() or torch.any(value <= 0.0):
            raise ValueError(f"{name} must contain finite positive dimensions")
    tensors = (
        nominal_ego,
        nominal_attacker,
        parameters,
        mechanism_ids,
        direction_ids,
        contact_steps,
        ego_size_m,
        attacker_size_m,
    )
    if any(value.device != nominal_ego.device for value in tensors):
        raise ValueError("contact-manifold tensors must share one device")
    if any(
        not value.is_floating_point()
        for value in (nominal_ego, nominal_attacker, parameters)
    ):
        raise TypeError("trajectory and primitive tensors must be floating point")
    if any(
        not torch.isfinite(value).all()
        for value in (nominal_ego, nominal_attacker, parameters)
    ):
        raise ValueError("trajectory and primitive tensors must be finite")
    if bool(((parameters < 0.0) | (parameters > 1.0)).any()):
        raise ValueError("motion primitive parameters must lie in [0,1]")
    if bool(((mechanism_ids < 0) | (mechanism_ids > 1)).any()):
        raise ValueError("mechanism ids must encode cut-in=0 or hard-brake=1")
    if bool(((direction_ids < 0) | (direction_ids >= 8)).any()):
        raise ValueError("direction ids must encode the eight G8 sectors")
    if bool(((contact_steps < 1) | (contact_steps > horizon)).any()):
        raise ValueError("contact steps must lie in [1,T]")
    if (
        isinstance(dt_seconds, bool)
        or not isinstance(dt_seconds, Real)
        or not math.isfinite(float(dt_seconds))
        or dt_seconds <= 0.0
    ):
        raise ValueError("dt_seconds must be finite and positive")
    if (
        isinstance(overlap_m, bool)
        or not isinstance(overlap_m, Real)
        or not math.isfinite(float(overlap_m))
        or not 0.0 < float(overlap_m) < 0.5
    ):
        raise ValueError("overlap_m must lie in (0,0.5) metres")

    unit_time = torch.linspace(
        0.0,
        1.0,
        horizon,
        device=parameters.device,
        dtype=parameters.dtype,
    )[None]
    onset = 0.45 * parameters[:, 0:1]
    duration = 0.15 + 0.70 * parameters[:, 1:2]
    gamma = 0.65 + 1.70 * parameters[:, 4:5]
    phase = ((unit_time - onset) / duration).clamp(0.0, 1.0)
    positive_phase = phase > 0.0
    shaped = phase.clamp_min(1.0e-6).pow(gamma) * positive_phase
    smooth = shaped.square() * (3.0 - 2.0 * shaped)

    rows = torch.arange(count, device=parameters.device)
    target_index = contact_steps.long() - 1
    ego_contact = nominal_ego[rows, target_index]
    direction_angle = direction_ids.to(parameters.dtype) * (math.pi / 4.0)
    longitudinal_active = direction_angle.cos().abs() > 0.5
    lateral_active = direction_angle.sin().abs() > 0.5
    half_length_sum = 0.5 * (ego_size_m[:, 0] + attacker_size_m[:, 0])
    half_width_sum = 0.5 * (ego_size_m[:, 1] + attacker_size_m[:, 1])
    local_longitudinal = torch.where(
        longitudinal_active,
        direction_angle.cos().sign()
        * (half_length_sum - float(overlap_m)).clamp_min(0.05),
        torch.zeros_like(half_length_sum),
    )
    local_lateral = torch.where(
        lateral_active,
        direction_angle.sin().sign()
        * (half_width_sum - float(overlap_m)).clamp_min(0.05),
        torch.zeros_like(half_width_sum),
    )
    ego_cosine = ego_contact[:, 3].cos()
    ego_sine = ego_contact[:, 3].sin()
    target_xy = ego_contact[:, :2] + torch.stack(
        (
            local_longitudinal * ego_cosine - local_lateral * ego_sine,
            local_longitudinal * ego_sine + local_lateral * ego_cosine,
        ),
        dim=-1,
    )
    start_xy = nominal_attacker[:, 0, :2]
    delta_xy = target_xy - start_xy
    aim_yaw = torch.atan2(delta_xy[:, 1], delta_xy[:, 0])
    initial_yaw = nominal_attacker[:, 0, 3]
    yaw_delta = torch.atan2(
        torch.sin(aim_yaw - initial_yaw), torch.cos(aim_yaw - initial_yaw)
    )
    steering_gain = torch.where(
        mechanism_ids.bool(),
        0.55 + 0.35 * parameters[:, 3],
        0.70 + 0.45 * parameters[:, 2],
    )
    desired_yaw = nominal_attacker[..., 3] + (
        steering_gain[:, None] * yaw_delta[:, None] * smooth
    )

    target_time = contact_steps.to(parameters.dtype) * float(dt_seconds)
    required_speed = delta_xy.norm(dim=-1) / target_time.clamp_min(float(dt_seconds))
    intercept_speed = (
        required_speed * (0.78 + 0.44 * parameters[:, 3])
    ).clamp(0.0, 43.0)
    cutin_speed = nominal_attacker[..., 2] + (
        intercept_speed[:, None] - nominal_attacker[..., 2]
    ) * smooth
    retained_speed = 0.02 + 0.93 * parameters[:, 2:3]
    hard_brake_speed = nominal_attacker[..., 2] * (
        1.0 - (1.0 - retained_speed) * smooth
    )
    desired_speed = torch.where(
        mechanism_ids.bool()[:, None], hard_brake_speed, cutin_speed
    )
    return torch.cat(
        (
            nominal_attacker[..., :2],
            desired_speed[..., None],
            desired_yaw[..., None],
        ),
        dim=-1,
    )


def decode_contact_motion_primitives(
    context: AmortizedWorldContext,
    parameters: Tensor,
    *,
    actor_indices: Tensor,
    direction_ids: Tensor,
    mechanism_ids: Tensor,
    contact_steps: Tensor,
    edge_mask: Tensor,
    ego_size_m: Tensor,
    actor_size_m: Tensor,
    config: AmortizedContactFlowConfig,
    dynamics: G8DynamicsConfig,
) -> tuple[Tensor, Tensor]:
    """Decode five-D contact curves through exact acceleration/jerk limits."""

    _validate_edges(
        context,
        actor_indices,
        direction_ids,
        mechanism_ids,
        contact_steps,
        edge_mask,
        config.horizon,
        require_each_world=False,
    )
    if parameters.shape != (*actor_indices.shape, config.primitive_dim):
        raise ValueError("primitive parameters must have shape [B,K,5]")
    if not parameters.is_floating_point() or not torch.isfinite(parameters).all():
        raise ValueError("primitive parameters must be finite floating point")
    if bool(((parameters < 0.0) | (parameters > 1.0)).any()):
        raise ValueError("primitive parameters must lie in [0,1]")
    if ego_size_m.shape != (context.batch_size, 2):
        raise ValueError("ego_size_m must have shape [B,2]")
    if actor_size_m.shape != (context.batch_size, context.actor_count, 2):
        raise ValueError("actor_size_m must have shape [B,A,2]")
    if any(value.device != parameters.device for value in (ego_size_m, actor_size_m)):
        raise ValueError("vehicle sizes must share the primitive device")
    if any(
        not torch.isfinite(value).all() or torch.any(value <= 0.0)
        for value in (ego_size_m, actor_size_m)
    ):
        raise ValueError("vehicle sizes must be finite and positive")

    output_controls = parameters.new_zeros(
        (*actor_indices.shape, config.horizon, 2)
    )
    output_trajectories = parameters.new_zeros(
        (*actor_indices.shape, config.horizon, 4)
    )
    active_index = torch.nonzero(edge_mask, as_tuple=False)
    if active_index.numel() == 0:
        return output_trajectories, output_controls
    b, k = active_index[:, 0], active_index[:, 1]
    actor = actor_indices[b, k]
    p = parameters[b, k]
    anchor = context.actor_anchor[b, actor]
    previous_longitudinal = context.previous_longitudinal_acceleration_mps2[b, actor]
    previous_lateral = context.previous_lateral_acceleration_mps2[b, actor]
    speed_cap = context.scene_speed_cap_mps[b, actor]
    selected_planner_probe, _selected_planner_mask = (
        _selected_actor_planner_probe(context, b, actor)
    )
    desired = direction_conditioned_contact_targets(
        selected_planner_probe,
        context.actor_nominal_future[b, actor],
        p,
        mechanism_ids[b, k],
        direction_ids[b, k],
        contact_steps[b, k],
        ego_size_m[b],
        actor_size_m[b, actor],
        dt_seconds=dynamics.dt_seconds,
        overlap_m=config.contact_manifold_overlap_m,
    )
    controls = g8_control_targets_from_trajectory(anchor, desired, config=dynamics)
    trajectories = integrate_g8_control_logits(
        anchor,
        previous_longitudinal,
        previous_lateral,
        controls,
        config=dynamics,
        scene_speed_cap_mps=speed_cap,
    )
    output_controls[b, k] = controls
    output_trajectories[b, k] = trajectories
    return output_trajectories, output_controls


def nominal_blind_enabled() -> bool:
    """No-nominal-response ablation switch (default off): WF_NOMINAL_BLIND=1."""

    import os

    return os.environ.get("WF_NOMINAL_BLIND", "0") == "1"


def _nominal_blind_inputs(
    inputs: dict[str, Tensor | None], *, horizon: int, dt_seconds: float
) -> dict[str, Tensor | None]:
    """Replace the planner response entering the world encoder by a planner-independent one.

    Used for training and evaluating the no-nominal-response ablation: whatever response is
    passed (the executed nominal control or a predicted one), the encoder and everything
    that reads ``context.planner_probe`` (contact placement, response decoder, refiner)
    receive the constant-velocity extrapolation of the observed ego history instead. Shapes
    and masks are kept, so architecture and capacity are unchanged.
    """

    from .support_conditioned_contact_flow import constant_velocity_query_baseline

    ego_history, ego_history_mask = inputs.get("ego_history"), inputs.get("ego_history_mask")
    probe = inputs.get("planner_probe")
    if not isinstance(ego_history, Tensor) or not isinstance(ego_history_mask, Tensor):
        raise TypeError("nominal-blind encoding needs the ego history and its mask")
    if not isinstance(probe, Tensor):
        raise TypeError("nominal-blind encoding needs a planner probe to replace")
    baseline = constant_velocity_query_baseline(
        ego_history.float(), ego_history_mask, horizon=horizon, dt_seconds=dt_seconds
    ).to(dtype=probe.dtype)
    if baseline.shape != probe.shape:
        raise ValueError("constant-velocity baseline does not match the planner probe")
    blind = dict(inputs)
    blind["planner_probe"] = baseline
    blind["planner_probe_mask"] = torch.ones(
        baseline.shape[:-1], dtype=torch.bool, device=baseline.device
    )
    return blind


class AmortizedContactFlowWorldModel(nn.Module):
    """One network for amortized generation, response, outcome and set game."""

    CHECKPOINT_SCHEMA = AMORTIZED_CONTACT_FLOW_SCHEMA

    def __init__(
        self,
        config: AmortizedContactFlowConfig | None = None,
        dynamics: G8DynamicsConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or AmortizedContactFlowConfig()
        self.dynamics = dynamics or G8DynamicsConfig()
        if not math.isclose(self.dynamics.dt_seconds, 0.1):
            raise ValueError("amortized contact Flow requires the 0.1-s data contract")
        self.world_encoder = SingleProbeMultiActorEncoder(self.config, self.dynamics)
        self.primitive_flow = PrimitiveSetFlowVectorField(self.config)
        response_config = self.config.response_config()
        self.response_decoder = (
            SequentialPlannerResponseDecoder(response_config, self.dynamics, closed_loop=self.config.closed_loop_response)
            if self.config.sequential_response
            else G8PlannerResponseDecoder(response_config, self.dynamics)
        )
        self.outcome_head = G8OutcomeHead(response_config)

    def encode_world(self, **inputs: Tensor | None) -> AmortizedWorldContext:
        # Role-aware support models consume this batch annotation before
        # calling the shared encoder. The base model remains actor-set
        # symmetric and deliberately ignores it.
        inputs.pop("designated_actor_indices", None)
        if nominal_blind_enabled():
            inputs = _nominal_blind_inputs(
                inputs,
                horizon=self.config.horizon,
                dt_seconds=self.dynamics.dt_seconds,
            )
        return cast(AmortizedWorldContext, self.world_encoder(**inputs))

    def _primitive_flow_module(
        self,
        context: AmortizedWorldContext,
    ) -> PrimitiveSetFlowVectorField:
        """Select the Flow field before generation.

        The base model owns one field.  Planner-conditioned subclasses may
        override this hook, but the route must depend only on information that
        exists before an attack is generated.
        """

        del context
        return self.primitive_flow

    def condition_edges(
        self,
        context: AmortizedWorldContext,
        actor_indices: Tensor,
        direction_ids: Tensor,
        mechanism_ids: Tensor,
        contact_steps: Tensor,
        edge_mask: Tensor,
    ) -> Tensor:
        _validate_edges(
            context,
            actor_indices,
            direction_ids,
            mechanism_ids,
            contact_steps,
            edge_mask,
            self.config.horizon,
        )
        return self._primitive_flow_module(context).condition_edges(
            context, actor_indices, direction_ids, mechanism_ids, contact_steps
        )

    def response_conditions(
        self, context: AmortizedWorldContext, actor_indices: Tensor,
        generation_condition: Tensor,
    ) -> Tensor:
        """Keep generator goals out of the new response model, at every call site.

        World/actor tokens include fixed nominal information and planner support,
        acquired before attack generation. They are not attacked-future targets.
        """
        if not self.config.sequential_response:
            return generation_condition
        rows = torch.arange(context.batch_size, device=actor_indices.device)[:, None]
        actor = actor_indices.clamp(0, context.actor_count - 1)
        return context.world_token[:, None] + context.actor_tokens[rows, actor]

    def flow_matching_objective(
        self,
        context: AmortizedWorldContext,
        target_parameters: Tensor,
        *,
        actor_indices: Tensor,
        direction_ids: Tensor,
        mechanism_ids: Tensor,
        contact_steps: Tensor,
        edge_mask: Tensor,
        generator: torch.Generator | None = None,
    ) -> AmortizedFlowMatchingResult:
        if target_parameters.shape != (*actor_indices.shape, self.config.primitive_dim):
            raise ValueError("target primitive parameters must have shape [B,K,5]")
        if not torch.isfinite(target_parameters).all() or bool(
            ((target_parameters <= 0.0) | (target_parameters >= 1.0)).any()
        ):
            raise ValueError("training primitive targets must lie strictly inside (0,1)")
        active_worlds = edge_mask.any(-1)
        if not bool(active_worlds.any()):
            zero = (context.world_token.sum() + target_parameters.sum()) * 0.0
            return AmortizedFlowMatchingResult(
                loss=zero,
                per_edge_error=torch.zeros_like(target_parameters[..., 0]),
                denoised_parameters=torch.full_like(target_parameters, 0.5),
            )
        def selected(value: Tensor | None) -> Tensor | None:
            return None if value is None else value[active_worlds]

        selected_context = AmortizedWorldContext(
            world_token=context.world_token[active_worlds],
            actor_tokens=context.actor_tokens[active_worlds],
            actor_valid=context.actor_valid[active_worlds],
            actor_anchor=context.actor_anchor[active_worlds],
            actor_nominal_future=context.actor_nominal_future[active_worlds],
            actor_nominal_future_mask=context.actor_nominal_future_mask[active_worlds],
            previous_longitudinal_acceleration_mps2=(
                context.previous_longitudinal_acceleration_mps2[active_worlds]
            ),
            previous_lateral_acceleration_mps2=(
                context.previous_lateral_acceleration_mps2[active_worlds]
            ),
            scene_speed_cap_mps=context.scene_speed_cap_mps[active_worlds],
            planner_probe=context.planner_probe[active_worlds],
            planner_probe_mask=context.planner_probe_mask[active_worlds],
            ego_anchor=context.ego_anchor[active_worlds],
            ego_previous_longitudinal_acceleration_mps2=(
                context.ego_previous_longitudinal_acceleration_mps2[active_worlds]
            ),
            ego_previous_lateral_acceleration_mps2=(
                context.ego_previous_lateral_acceleration_mps2[active_worlds]
            ),
            ego_scene_speed_cap_mps=context.ego_scene_speed_cap_mps[active_worlds],
            drivable_sdf_grid=selected(context.drivable_sdf_grid),
            drivable_grid_origin_xy=selected(context.drivable_grid_origin_xy),
            drivable_grid_resolution_m=selected(
                context.drivable_grid_resolution_m
            ),
            drivable_geometry_valid=selected(context.drivable_geometry_valid),
            planner_behavior_token=selected(context.planner_behavior_token),
            planner_family_id=selected(context.planner_family_id),
            actor_planner_probe=selected(context.actor_planner_probe),
            actor_planner_probe_mask=selected(context.actor_planner_probe_mask),
        )
        selected_actor_indices = actor_indices[active_worlds]
        selected_direction_ids = direction_ids[active_worlds]
        selected_mechanism_ids = mechanism_ids[active_worlds]
        selected_contact_steps = contact_steps[active_worlds]
        selected_edge_mask = edge_mask[active_worlds]
        condition = self.condition_edges(
            selected_context,
            selected_actor_indices,
            selected_direction_ids,
            selected_mechanism_ids,
            selected_contact_steps,
            selected_edge_mask,
        )
        target = torch.logit(target_parameters[active_worlds])
        noise = torch.randn(
            target.shape,
            dtype=target.dtype,
            device=target.device,
            generator=generator,
        )
        time = torch.rand(
            (target.shape[0],),
            dtype=target.dtype,
            device=target.device,
            generator=generator,
        )
        state = noise + time[:, None, None] * (target - noise)
        prediction = self._primitive_flow_module(selected_context)(
            state, time, condition, selected_edge_mask
        )
        error = (prediction - (target - noise)).square().mean(-1)
        masked_error = error * selected_edge_mask.to(error.dtype)
        loss = (
            masked_error.sum()
            / selected_edge_mask.sum().clamp_min(1)
        )
        # For a straight rectified-Flow path, x_1 = x_t + (1-t)v.  Decoding
        # this estimate lets physical first-contact geometry supervise the
        # generator itself during training instead of only supervising a
        # downstream outcome classifier.
        denoised_selected = torch.sigmoid(
            state + (1.0 - time[:, None, None]) * prediction
        ).float()
        selected_rows = torch.nonzero(active_worlds, as_tuple=False)[:, 0]
        per_edge_error = torch.zeros_like(target_parameters[..., 0]).index_copy(
            0,
            selected_rows,
            masked_error,
        )
        denoised = torch.full_like(target_parameters, 0.5).index_copy(
            0,
            selected_rows,
            denoised_selected,
        )
        return AmortizedFlowMatchingResult(
            loss=loss,
            per_edge_error=per_edge_error,
            denoised_parameters=denoised,
        )


    def generate(
        self,
        context: AmortizedWorldContext,
        *,
        actor_indices: Tensor,
        direction_ids: Tensor,
        mechanism_ids: Tensor,
        contact_steps: Tensor,
        edge_mask: Tensor,
        ego_size_m: Tensor,
        actor_size_m: Tensor,
        steps: int | None = None,
        generator: torch.Generator | None = None,
        initial_noise: Tensor | None = None,
    ) -> AmortizedContactPortfolio:
        solver_steps = self.config.flow_steps if steps is None else steps
        if isinstance(solver_steps, bool) or solver_steps <= 0:
            raise ValueError("Flow solver steps must be positive")
        condition = self.condition_edges(
            context,
            actor_indices,
            direction_ids,
            mechanism_ids,
            contact_steps,
            edge_mask,
        )
        primitive_flow = self._primitive_flow_module(context)
        shape = (*actor_indices.shape, self.config.primitive_dim)
        if initial_noise is None:
            latent = torch.randn(
                shape,
                device=context.world_token.device,
                dtype=context.world_token.dtype,
                generator=generator,
            )
        else:
            if initial_noise.shape != shape or not torch.isfinite(initial_noise).all():
                raise ValueError("initial Flow noise must be finite [B,K,5]")
            latent = initial_noise.clone()
        latent = torch.where(edge_mask[..., None], latent, torch.zeros_like(latent))
        for index in range(solver_steps):
            time = latent.new_full((latent.shape[0],), index / solver_steps)
            velocity = primitive_flow(latent, time, condition, edge_mask)
            proposed = latent + velocity / solver_steps
            end_time = latent.new_full((latent.shape[0],), (index + 1) / solver_steps)
            end_velocity = primitive_flow(proposed, end_time, condition, edge_mask)
            latent = latent + (velocity + end_velocity) / (2.0 * solver_steps)
        # The learned vector field may run in BF16, but finite-difference
        # acceleration/jerk checks operate on decoded positions.  Quantizing
        # those positions before physical integration creates artificial hard-
        # guard failures.  Keep the five-D latent solve mixed-precision and
        # establish an explicit FP32 boundary for the audited dynamics.
        parameters = torch.where(
            edge_mask[..., None],
            torch.sigmoid(latent.float()),
            torch.zeros_like(latent, dtype=torch.float32),
        )
        with torch.autocast(
            device_type=parameters.device.type,
            enabled=False,
        ):
            trajectories, controls = decode_contact_motion_primitives(
                context,
                parameters,
                actor_indices=actor_indices,
                direction_ids=direction_ids,
                mechanism_ids=mechanism_ids,
                contact_steps=contact_steps,
                edge_mask=edge_mask,
                ego_size_m=ego_size_m.float(),
                actor_size_m=actor_size_m.float(),
                config=self.config,
                dynamics=self.dynamics,
            )
        return AmortizedContactPortfolio(
            parameters=parameters,
            control_logits=controls,
            trajectories=trajectories,
            edge_condition=condition,
        )

    def predict_outcomes(
        self,
        context: AmortizedWorldContext,
        portfolio: AmortizedContactPortfolio,
        *,
        actor_indices: Tensor,
        edge_mask: Tensor,
        ego_size_m: Tensor,
        actor_size_m: Tensor,
        minimum_road_clearance_m: Tensor | None = None,
        precomputed_response: dict[str, Tensor] | None = None,
        _response_decoder: nn.Module | None = None,
        _outcome_head: nn.Module | None = None,
    ) -> dict[str, Tensor]:
        batch, edges, horizon, _ = portfolio.trajectories.shape
        if (batch, horizon) != (context.batch_size, self.config.horizon):
            raise ValueError("portfolio and world context do not align")
        active = torch.nonzero(edge_mask, as_tuple=False)
        b, k = active[:, 0], active[:, 1]
        actor = actor_indices[b, k]
        attacks = portfolio.trajectories[b, k][:, None]
        conditions = self.response_conditions(context, actor_indices, portfolio.edge_condition)[b, k]
        planner_probe, planner_probe_mask = _selected_actor_planner_probe(
            context, b, actor
        )
        response_decoder = (
            self.response_decoder if _response_decoder is None else _response_decoder
        )
        outcome_head = self.outcome_head if _outcome_head is None else _outcome_head
        response = response_decoder(
            conditions,
            planner_probe,
            attacks,
            planner_probe_mask[:, None],
            ego_anchor=context.ego_anchor[b],
            previous_longitudinal_acceleration_mps2=(
                context.ego_previous_longitudinal_acceleration_mps2[b]
            ),
            previous_lateral_acceleration_mps2=(
                context.ego_previous_lateral_acceleration_mps2[b]
            ),
            scene_speed_cap_mps=context.ego_scene_speed_cap_mps[b],
        ) if precomputed_response is None else G8ResponsePrediction(**{
            name: precomputed_response[name][b, k, None]
            for name in ("mean", "log_scale", "interaction_features", "component_means",
                         "component_log_scales", "component_logits", "step_interaction_features")
            if name in precomputed_response
        })
        road = None
        if minimum_road_clearance_m is not None:
            if minimum_road_clearance_m.shape != (batch, edges):
                raise ValueError("minimum road clearance must have shape [B,K]")
            road = minimum_road_clearance_m[b, k, None]
        elif all(
            value is not None
            for value in (
                context.drivable_sdf_grid,
                context.drivable_grid_origin_xy,
                context.drivable_grid_resolution_m,
                context.drivable_geometry_valid,
            )
        ):
            assert context.drivable_sdf_grid is not None
            assert context.drivable_grid_origin_xy is not None
            assert context.drivable_grid_resolution_m is not None
            assert context.drivable_geometry_valid is not None
            geometry = build_cached_drivable_sdf(
                context.drivable_sdf_grid,
                context.drivable_grid_origin_xy,
                context.drivable_grid_resolution_m,
                geometry_valid=context.drivable_geometry_valid,
                source="amortized_contact_live_waymo_sdf",
            )
            batch_index = torch.arange(batch, device=actor_indices.device)[:, None]
            selected_sizes = actor_size_m[
                batch_index, actor_indices.clamp(0, context.actor_count - 1)
            ]
            footprint = query_sdf_footprints(
                geometry,
                portfolio.trajectories,
                length_m=selected_sizes[..., 0],
                width_m=selected_sizes[..., 1],
            )
            clearance = footprint.minimum_signed_distance_m.amin(-1)
            coverage = footprint.valid.all(-1)
            clearance = torch.where(
                coverage,
                clearance,
                torch.zeros_like(clearance),
            )
            road = clearance[b, k, None]
        predictions = outcome_head(
            response,
            attacks,
            ego_size_m=ego_size_m[b],
            attacker_size_m=actor_size_m[b, actor],
            minimum_road_clearance_m=road,
            dt_seconds=self.dynamics.dt_seconds,
            time_mask=planner_probe_mask[:, None],
        )
        output: dict[str, Tensor] = {}
        for name, values in predictions.items():
            tail = values.shape[2:]
            filled = values.new_zeros((batch, edges, *tail))
            filled[b, k] = values[:, 0]
            output[name] = filled
        return output

    def predict_responses(
        self,
        context: AmortizedWorldContext,
        portfolio: AmortizedContactPortfolio,
        *,
        actor_indices: Tensor,
        edge_mask: Tensor,
        freeze_decoder_parameters: bool = False,
        _response_decoder: nn.Module | None = None,
    ) -> dict[str, Tensor]:
        """Return dense responses, optionally retaining only input derivatives.

        Functional parameter detachment leaves the attack-to-response Jacobian
        intact without mutating the live decoder's trainability or buffers.
        Native response supervision continues to use the ordinary call.
        """

        batch, edges, horizon, _ = portfolio.trajectories.shape
        if (batch, horizon) != (context.batch_size, self.config.horizon):
            raise ValueError("portfolio and world context do not align")
        if actor_indices.shape != (batch, edges) or edge_mask.shape != (batch, edges):
            raise ValueError("response edge tensors do not align with the portfolio")
        active = torch.nonzero(edge_mask, as_tuple=False)
        b, k = active[:, 0], active[:, 1]
        actor = actor_indices[b, k]
        planner_probe, planner_probe_mask = _selected_actor_planner_probe(
            context, b, actor
        )
        response_args = (
            self.response_conditions(context, actor_indices, portfolio.edge_condition)[b, k],
            planner_probe,
            portfolio.trajectories[b, k][:, None],
            planner_probe_mask[:, None],
        )
        response_kwargs = {
            "ego_anchor": context.ego_anchor[b],
            "previous_longitudinal_acceleration_mps2": (
                context.ego_previous_longitudinal_acceleration_mps2[b]
            ),
            "previous_lateral_acceleration_mps2": (
                context.ego_previous_lateral_acceleration_mps2[b]
            ),
            "scene_speed_cap_mps": context.ego_scene_speed_cap_mps[b],
        }
        response_decoder = (
            self.response_decoder if _response_decoder is None else _response_decoder
        )
        if freeze_decoder_parameters:
            parameters = {n: p.detach() for n, p in response_decoder.named_parameters()}
            buffers = {n: v.detach().clone() for n, v in response_decoder.named_buffers()}
            response = cast(G8ResponsePrediction, torch.func.functional_call(
                response_decoder, (parameters, buffers), response_args, response_kwargs,
                strict=True,
            ))
        else:
            response = response_decoder(*response_args, **response_kwargs)
        mean = portfolio.trajectories.new_zeros((batch, edges, horizon, 4))
        log_scale = mean.clone()
        mean[b, k] = response.mean[:, 0].to(mean.dtype)
        log_scale[b, k] = response.log_scale[:, 0].to(log_scale.dtype)
        result = {"mean": mean, "log_scale": log_scale}
        if response.component_means is not None:
            features = response.interaction_features.new_zeros((batch, edges, self.config.model_dim))
            features[b, k] = response.interaction_features[:, 0]
            result["interaction_features"] = features
        for name, values in (
            ("component_means", response.component_means),
            ("component_log_scales", response.component_log_scales),
            ("component_logits", response.component_logits),
            ("step_interaction_features", response.step_interaction_features),
        ):
            if values is not None:
                filled = values.new_zeros((batch, edges, *values.shape[2:]))
                filled[b, k] = values[:, 0]
                result[name] = filled
        return result

    @staticmethod
    def new_direction_game_utility(
        predictions: dict[str, Tensor],
        discovered_directions: Tensor,
        edge_mask: Tensor,
    ) -> Tensor:
        """Expected uncovered-direction payoff for the attacker-side set game."""

        required = (
            "collision_probability",
            "direction_probability",
            "validity_probability",
            "offroad_probability",
        )
        if any(name not in predictions for name in required):
            raise KeyError("outcome predictions are incomplete")
        collision = predictions["collision_probability"]
        direction = predictions["direction_probability"]
        if direction.shape != (*collision.shape, 8):
            raise ValueError("direction probabilities must have shape [B,K,8]")
        if discovered_directions.shape == (collision.shape[0], 8):
            discovered = discovered_directions[:, None].expand(-1, collision.shape[1], -1)
        elif discovered_directions.shape == (*collision.shape, 8):
            discovered = discovered_directions
        else:
            raise ValueError("discovered directions must have shape [B,8] or [B,K,8]")
        if discovered.dtype != torch.bool or edge_mask.shape != collision.shape:
            raise ValueError("coverage and edge masks are invalid")
        valid_collision = (
            collision
            * predictions["validity_probability"]
            * (1.0 - predictions["offroad_probability"])
        )
        uncovered_mass = (
            direction * (~discovered).to(direction.dtype)
        ).sum(-1)
        utility = valid_collision * uncovered_mass
        return torch.where(edge_mask, utility, torch.zeros_like(utility))

    def as_g8_edge_context(
        self,
        context: AmortizedWorldContext,
        edge_condition: Tensor,
        actor_indices: Tensor,
        edge_mask: Tensor,
    ) -> G8WorldContext:
        """Flatten active actor edges for differentiable G8 response guidance."""

        if actor_indices.ndim != 2 or edge_mask.shape != actor_indices.shape:
            raise ValueError("actor indices and edge mask must have shape [B,K]")
        if edge_mask.dtype != torch.bool or edge_condition.shape != (
            *actor_indices.shape,
            self.config.model_dim,
        ):
            raise ValueError("edge conditions do not align with the active edge set")
        active = torch.nonzero(edge_mask, as_tuple=False)
        if active.numel() == 0:
            raise ValueError("G8 guidance requires at least one active edge")
        rows, slots = active[:, 0], active[:, 1]
        actor = actor_indices[rows, slots]

        def selected(value: Tensor | None) -> Tensor | None:
            return None if value is None else value.index_select(0, rows)

        return G8WorldContext(
            condition=self.response_conditions(context, actor_indices, edge_condition)[rows, slots].float(),
            planner_probe=context.planner_probe.index_select(0, rows).float(),
            attacker_anchor=context.actor_anchor[rows, actor].float(),
            previous_longitudinal_acceleration_mps2=(
                context.previous_longitudinal_acceleration_mps2[rows, actor].float()
            ),
            previous_lateral_acceleration_mps2=(
                context.previous_lateral_acceleration_mps2[rows, actor].float()
            ),
            raw_previous_longitudinal_acceleration_mps2=(
                context.previous_longitudinal_acceleration_mps2[rows, actor].float()
            ),
            raw_previous_lateral_acceleration_mps2=(
                context.previous_lateral_acceleration_mps2[rows, actor].float()
            ),
            scene_speed_cap_mps=context.scene_speed_cap_mps[rows, actor].float(),
            drivable_sdf_grid=(
                None
                if context.drivable_sdf_grid is None
                else selected(context.drivable_sdf_grid).float()  # type: ignore[union-attr]
            ),
            drivable_grid_origin_xy=(
                None
                if context.drivable_grid_origin_xy is None
                else selected(context.drivable_grid_origin_xy).float()  # type: ignore[union-attr]
            ),
            drivable_grid_resolution_m=(
                None
                if context.drivable_grid_resolution_m is None
                else selected(context.drivable_grid_resolution_m).float()  # type: ignore[union-attr]
            ),
            drivable_geometry_valid=selected(context.drivable_geometry_valid),
            planner_probe_mask=context.planner_probe_mask.index_select(0, rows),
            ego_anchor=context.ego_anchor.index_select(0, rows),
            ego_previous_longitudinal_acceleration_mps2=(
                context.ego_previous_longitudinal_acceleration_mps2.index_select(0, rows)
            ),
            ego_previous_lateral_acceleration_mps2=(
                context.ego_previous_lateral_acceleration_mps2.index_select(0, rows)
            ),
            ego_scene_speed_cap_mps=context.ego_scene_speed_cap_mps.index_select(0, rows),
        )

    def predict_response(
        self, context: G8WorldContext, attacks: Tensor
    ) -> G8ResponsePrediction:
        """Expose the shared response model to differentiable attack guidance."""

        temporal_mask = (
            None
            if context.planner_probe_mask is None
            else context.planner_probe_mask[:, None].expand(
                -1, attacks.shape[1], -1
            )
        )
        return cast(
            G8ResponsePrediction,
            self.response_decoder(
                context.condition,
                context.planner_probe,
                attacks,
                temporal_mask,
                ego_anchor=context.ego_anchor,
                previous_longitudinal_acceleration_mps2=(
                    context.ego_previous_longitudinal_acceleration_mps2
                ),
                previous_lateral_acceleration_mps2=(
                    context.ego_previous_lateral_acceleration_mps2
                ),
                scene_speed_cap_mps=context.ego_scene_speed_cap_mps,
            ),
        )

    @staticmethod
    def trajectory_minimum_road_clearance(
        context: G8WorldContext,
        trajectories: Tensor,
        *,
        vehicle_size_m: Tensor,
        source: str,
    ) -> tuple[Tensor, Tensor] | None:
        """Query the same metric SDF used by generation and the native guard."""

        if context.drivable_sdf_grid is None:
            return None
        if any(
            value is None
            for value in (
                context.drivable_grid_origin_xy,
                context.drivable_grid_resolution_m,
                context.drivable_geometry_valid,
            )
        ):
            raise RuntimeError("amortized guidance context has an incomplete SDF")
        assert context.drivable_grid_origin_xy is not None
        assert context.drivable_grid_resolution_m is not None
        assert context.drivable_geometry_valid is not None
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
        return road.minimum_signed_distance_m.amin(-1), road.valid.all(-1)


def initialize_response_outcome_from_u5(
    model: AmortizedContactFlowWorldModel,
    donor: nn.Module,
) -> dict[str, int]:
    """Reuse shape-identical learned world tensors without distillation.

    U5 has an older event-time head whereas the amortized model exposes a
    continuous TTC head. Shared response, collision, direction, validity and
    off-road tensors transfer exactly; genuinely new TTC tensors retain their
    fresh initialization.
    """

    donor_response = getattr(donor, "response_decoder", None)
    donor_outcome = getattr(donor, "outcome_head", None)
    if not isinstance(donor_response, nn.Module) or not isinstance(donor_outcome, nn.Module):
        raise TypeError("U5 donor must expose response_decoder and outcome_head modules")
    def copy_compatible(target: nn.Module, source: nn.Module) -> tuple[int, int, int]:
        target_state = target.state_dict()
        source_state = source.state_dict()
        compatible = {
            name: value
            for name, value in source_state.items()
            if name in target_state and value.shape == target_state[name].shape
        }
        target_state.update(compatible)
        target.load_state_dict(target_state, strict=True)
        return (
            len(compatible),
            len(target_state) - len(compatible),
            len(source_state) - len(compatible),
        )

    response_copied, response_fresh, response_unused = copy_compatible(
        model.response_decoder, donor_response
    )
    outcome_copied, outcome_fresh, outcome_unused = copy_compatible(
        model.outcome_head, donor_outcome
    )
    return {
        "response_tensors_copied": response_copied,
        "response_tensors_initialized_fresh": response_fresh,
        "response_donor_tensors_unused": response_unused,
        "outcome_tensors_copied": outcome_copied,
        "outcome_tensors_initialized_fresh": outcome_fresh,
        "outcome_donor_tensors_unused": outcome_unused,
    }


def amortized_contact_checkpoint_payload(
    model: AmortizedContactFlowWorldModel,
    *,
    training_summary: dict[str, Any],
    initialized_world_heads_from: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a train-development checkpoint with its architecture contract."""

    return {
        "schema": AMORTIZED_CONTACT_FLOW_SCHEMA,
        "model_config": asdict(model.config),
        "dynamics_config": asdict(model.dynamics),
        "model_state_dict": model.state_dict(),
        "representation": {
            "planner_probes_per_world_model_input": 1,
            "actor_representation": "permutation_equivariant_multi_actor_set",
            "flow_variable": "five_dimensional_directional_contact_coordinates",
            "source_motion_primitive_fields": list(MOTION_PRIMITIVE_FIELDS),
            "flow_coordinate_fields": list(CONTACT_MANIFOLD_COORDINATE_FIELDS),
            "physical_decoder": (
                "g8_directional_contact_manifold_plus_acceleration_and_jerk_limited_dynamics"
            ),
        },
        "taxonomy": {
            "collision_directions": list(G8_CONTACT_DIRECTIONS),
            "attack_mechanisms": ["cut-in", "hard-brake"],
            "event_time": "continuous_ttc_with_discrete_native_first_contact",
        },
        "training_summary": dict(training_summary),
        "initialized_world_heads_from": initialized_world_heads_from,
        "native_simulator_is_discovery_authority": True,
        "predictions_used_as_native_labels": False,
        "validation_split_accessed": False,
        "sealed_test_accessed": False,
        "scientific_claims_allowed": False,
    }


def load_amortized_contact_checkpoint(
    path: str | Path,
    device: torch.device | str,
) -> tuple[AmortizedContactFlowWorldModel, dict[str, Any]]:
    """Strictly load one development-only amortized-contact checkpoint."""

    source = Path(path).expanduser().resolve(strict=True)
    payload = torch.load(source, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("schema") != AMORTIZED_CONTACT_FLOW_SCHEMA:
        raise ValueError("not an amortized-contact Flow checkpoint")
    if any(
        payload.get(name) is not False
        for name in (
            "predictions_used_as_native_labels",
            "validation_split_accessed",
            "sealed_test_accessed",
            "scientific_claims_allowed",
        )
    ):
        raise ValueError("amortized-contact checkpoint violates the development boundary")
    representation = payload.get("representation", {})
    if (
        representation.get("planner_probes_per_world_model_input") != 1
        or representation.get("source_motion_primitive_fields")
        != list(MOTION_PRIMITIVE_FIELDS)
        or representation.get("flow_coordinate_fields")
        != list(CONTACT_MANIFOLD_COORDINATE_FIELDS)
    ):
        raise ValueError("amortized-contact checkpoint changed its representation contract")
    model = AmortizedContactFlowWorldModel(
        AmortizedContactFlowConfig(**payload["model_config"]),
        G8DynamicsConfig(**payload["dynamics_config"]),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.eval(), payload


def primitive_dimension_reduction(config: AmortizedContactFlowConfig) -> dict[str, float]:
    """Return the representation reduction relative to U5 control-space Flow."""

    old = float(config.horizon * 2)
    return {
        "u5_control_dimensions_per_edge": old,
        "amortized_contact_dimensions_per_edge": float(config.primitive_dim),
        "dimension_reduction_factor": old / config.primitive_dim,
    }


__all__ = [
    "AMORTIZED_CONTACT_FLOW_SCHEMA",
    "CONTACT_MANIFOLD_COORDINATE_FIELDS",
    "MOTION_PRIMITIVE_FIELDS",
    "AmortizedContactFlowConfig",
    "AmortizedContactFlowWorldModel",
    "AmortizedContactPortfolio",
    "AmortizedFlowMatchingResult",
    "AmortizedWorldContext",
    "PrimitiveSetFlowVectorField",
    "SingleProbeMultiActorEncoder",
    "amortized_contact_checkpoint_payload",
    "decode_contact_motion_primitives",
    "direction_conditioned_contact_targets",
    "initialize_response_outcome_from_u5",
    "load_amortized_contact_checkpoint",
    "parameterized_contact_targets",
    "primitive_dimension_reduction",
]
