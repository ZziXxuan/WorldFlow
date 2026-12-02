"""Unified planner-conditioned control-Flow world model with G8 outcomes."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..drivable_sdf import build_cached_drivable_sdf, query_sdf_footprints
from ..models.flow_matching import ConditionalFlowMatchingTransformer
from .collision_geometry import (
    G8_CONTACT_DIRECTIONS,
    g8_collision_geometry,
    g8_direction_geometry_logits,
    g8_first_contact_weights,
)
from .dynamics import (
    G8DynamicsConfig,
    g8_control_targets_from_trajectory,
    integrate_g8_control_logits,
)
from .native_response import NativeResponseTransitionDecoder
from .response_distribution import MixtureFirstContactHead, mixture_state_summary


@dataclass(frozen=True)
class WorldFlowG8Config:
    """Architecture contract for the clean G8 model family."""

    history_steps: int = 11
    horizon: int = 30
    state_dim: int = 4
    map_dim: int = 2
    num_attack_mechanisms: int = 2
    model_dim: int = 192
    num_heads: int = 6
    feedforward_dim: int = 768
    context_layers: int = 3
    flow_layers: int = 6
    response_layers: int = 4
    physical_response_dynamics: bool = False
    native_response_dynamics: bool = False
    native_response_hypotheses: int = 1
    geometry_anchored_direction: bool = False
    learned_event_precision: bool = False
    response_control_logit_residual_cap: float = 2.0
    dropout: float = 0.1
    condition_dropout_prob: float = 0.1
    direction_geometry_temperature: float = 0.25
    first_contact_temperature_m: float = 0.20
    direction_residual_logit_cap: float = 4.0
    response_position_scale_m: float = 8.0
    response_speed_scale_mps: float = 6.0
    response_yaw_scale_rad: float = 0.7
    response_min_log_scale: float = -2.3
    response_max_log_scale: float = 1.0
    ttc_min_seconds: float = 0.05
    ttc_max_horizon_multiplier: float = 3.0
    ttc_min_log_scale: float = -3.0
    ttc_max_log_scale: float = 1.0
    sdf_encoder_height: int = 40
    sdf_encoder_width: int = 52
    collision_margin_scale_m: float = 1.0
    road_clearance_scale_m: float = 1.0
    geometry_logit_cap: float = 4.0

    def __post_init__(self) -> None:
        integer_values = (
            self.history_steps,
            self.horizon,
            self.state_dim,
            self.map_dim,
            self.num_attack_mechanisms,
            self.model_dim,
            self.num_heads,
            self.feedforward_dim,
            self.context_layers,
            self.flow_layers,
            self.response_layers,
            self.sdf_encoder_height,
            self.sdf_encoder_width,
        )
        if any(isinstance(value, bool) or value <= 0 for value in integer_values):
            raise ValueError("G8 architecture dimensions must be positive integers")
        if self.state_dim != 4 or self.map_dim != 2:
            raise ValueError("G8 requires [x,y,speed,yaw] states and [x,y] map points")
        if self.model_dim % self.num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0,1)")
        if not 0.0 <= self.condition_dropout_prob < 1.0:
            raise ValueError("condition_dropout_prob must lie in [0,1)")
        if not isinstance(self.physical_response_dynamics, bool):
            raise TypeError("physical_response_dynamics must be boolean")
        if not isinstance(self.native_response_dynamics, bool):
            raise TypeError("native_response_dynamics must be boolean")
        if not isinstance(self.geometry_anchored_direction, bool):
            raise TypeError("geometry_anchored_direction must be boolean")
        if self.geometry_anchored_direction and self.native_response_hypotheses < 2:
            raise ValueError("geometry-anchored direction requires a joint trajectory mixture")
        if not isinstance(self.learned_event_precision, bool):
            raise TypeError("learned_event_precision must be boolean")
        if self.learned_event_precision and not self.geometry_anchored_direction:
            raise ValueError("event precision requires geometry-anchored directions")
        if self.physical_response_dynamics and self.native_response_dynamics:
            raise ValueError("choose native ego dynamics or legacy attacker-bound response")
        if (isinstance(self.native_response_hypotheses, bool)
            or not isinstance(self.native_response_hypotheses, int)
            or not 1 <= self.native_response_hypotheses <= 8
            or (self.native_response_hypotheses > 1 and not self.native_response_dynamics)):
            raise ValueError("native response hypotheses require native dynamics and count 1..8")
        positive = (
            self.direction_geometry_temperature,
            self.first_contact_temperature_m,
            self.direction_residual_logit_cap,
            self.response_position_scale_m,
            self.response_speed_scale_mps,
            self.response_yaw_scale_rad,
            self.response_control_logit_residual_cap,
            self.collision_margin_scale_m,
            self.road_clearance_scale_m,
            self.geometry_logit_cap,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("G8 metric scales must be finite and positive")
        finite_bounds = (
            self.response_min_log_scale,
            self.response_max_log_scale,
            self.ttc_min_log_scale,
            self.ttc_max_log_scale,
        )
        if any(not math.isfinite(value) for value in finite_bounds):
            raise ValueError("G8 probabilistic scale bounds must be finite")
        if self.response_min_log_scale >= self.response_max_log_scale:
            raise ValueError("response log-scale bounds are reversed")
        if self.ttc_min_log_scale >= self.ttc_max_log_scale:
            raise ValueError("TTC log-scale bounds are reversed")
        if not math.isfinite(self.ttc_min_seconds) or self.ttc_min_seconds <= 0.0:
            raise ValueError("ttc_min_seconds must be finite and positive")
        if (
            not math.isfinite(self.ttc_max_horizon_multiplier)
            or self.ttc_max_horizon_multiplier <= 1.0
        ):
            raise ValueError("TTC latent horizon multiplier must be greater than one")


@dataclass(frozen=True)
class G8WorldContext:
    """Attack-independent representation of one world and one planner."""

    condition: Tensor
    planner_probe: Tensor
    attacker_anchor: Tensor
    previous_longitudinal_acceleration_mps2: Tensor
    previous_lateral_acceleration_mps2: Tensor
    raw_previous_longitudinal_acceleration_mps2: Tensor
    raw_previous_lateral_acceleration_mps2: Tensor
    scene_speed_cap_mps: Tensor
    drivable_sdf_grid: Tensor | None
    drivable_grid_origin_xy: Tensor | None
    drivable_grid_resolution_m: Tensor | None
    drivable_geometry_valid: Tensor | None
    planner_probe_mask: Tensor | None = None
    ego_anchor: Tensor | None = None
    ego_previous_longitudinal_acceleration_mps2: Tensor | None = None
    ego_previous_lateral_acceleration_mps2: Tensor | None = None
    ego_scene_speed_cap_mps: Tensor | None = None

    @property
    def batch_size(self) -> int:
        return int(self.condition.shape[0])


@dataclass(frozen=True)
class G8ResponsePrediction:
    mean: Tensor
    log_scale: Tensor
    interaction_features: Tensor
    component_means: Tensor | None = None
    component_log_scales: Tensor | None = None
    component_logits: Tensor | None = None
    step_interaction_features: Tensor | None = None


def _masked_mean(value: Tensor, mask: Tensor, dimensions: tuple[int, ...]) -> Tensor:
    weight = mask.to(dtype=value.dtype)
    while weight.ndim < value.ndim:
        weight = weight.unsqueeze(-1)
    numerator = (value * weight).sum(dim=dimensions)
    denominator = weight.sum(dim=dimensions).clamp_min(1.0)
    return numerator / denominator


def _normalized_states(states: Tensor) -> Tensor:
    yaw = torch.atan2(states[..., 3].sin(), states[..., 3].cos())
    return torch.cat(
        (
            states[..., :2] / 50.0,
            states[..., 2:3] / 15.0,
            yaw[..., None] / math.pi,
        ),
        dim=-1,
    )


def _active_autocast_dtype(reference: Tensor) -> torch.dtype:
    device_type = reference.device.type
    if device_type in {"cpu", "cuda"} and torch.is_autocast_enabled(device_type):
        return torch.get_autocast_dtype(device_type)
    return reference.dtype


def g8_lognormal_restricted_mean(
    median: Tensor,
    log_scale: Tensor,
    *,
    horizon_seconds: float | Tensor,
) -> Tensor:
    """Return E[min(T, horizon)] for a log-normal event time T."""

    if median.shape != log_scale.shape:
        raise ValueError("TTC median and log-scale must share shape")
    if not median.is_floating_point() or not log_scale.is_floating_point():
        raise TypeError("TTC parameters must be floating point")
    median_float = median.float().clamp_min(torch.finfo(torch.float32).tiny)
    horizon = torch.as_tensor(
        horizon_seconds,
        device=median.device,
        dtype=torch.float32,
    )
    try:
        horizon = torch.broadcast_to(horizon, median.shape)
    except RuntimeError as error:
        raise ValueError("TTC horizon must broadcast to the parameter shape") from error
    if not torch.isfinite(horizon).all() or torch.any(horizon <= 0.0):
        raise ValueError("TTC horizon must be finite and positive")
    sigma = log_scale.float().exp().clamp_min(1.0e-4)
    mu = median_float.log()
    log_horizon = horizon.log()
    z = (log_horizon - mu) / sigma
    normal_cdf_below = 0.5 * (1.0 + torch.erf((z - sigma) / math.sqrt(2.0)))
    first_moment_below_horizon = torch.exp(mu + 0.5 * sigma.square()) * normal_cdf_below
    survival_at_horizon = 0.5 * (1.0 + torch.erf(-z / math.sqrt(2.0)))
    restricted = first_moment_below_horizon + horizon * survival_at_horizon
    return torch.minimum(restricted.clamp_min(0.0), horizon)


class _TemporalEncoder(nn.Module):
    def __init__(self, config: WorldFlowG8Config, length: int) -> None:
        super().__init__()
        self.length = length
        self.input_projection = nn.Linear(config.state_dim, config.model_dim)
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
        self.encoder = nn.TransformerEncoder(layer, config.context_layers)
        self.norm = nn.LayerNorm(config.model_dim)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, states: Tensor, mask: Tensor) -> Tensor:
        if states.ndim != 3 or states.shape[1:] != (self.length, 4):
            raise ValueError(f"trajectory encoder expects [B,{self.length},4]")
        if tuple(mask.shape) != tuple(states.shape[:2]) or mask.dtype != torch.bool:
            raise ValueError("trajectory mask must be boolean [B,T]")
        if mask.device != states.device:
            raise ValueError("trajectory mask must share the trajectory device")
        if torch.any(mask.sum(dim=-1) == 0):
            raise ValueError("trajectory mask cannot be empty")
        tokens = self.input_projection(_normalized_states(states)) + self.position
        encoded = self.encoder(tokens, src_key_padding_mask=~mask)
        return self.norm.forward(_masked_mean(encoded, mask, (1,)))


class G8ContextEncoder(nn.Module):
    """Encode scene, map, neighbors and nominal planner response once."""

    def __init__(self, config: WorldFlowG8Config) -> None:
        super().__init__()
        self.config = config
        self.ego = _TemporalEncoder(config, config.history_steps)
        self.attacker = _TemporalEncoder(config, config.history_steps)
        self.planner = _TemporalEncoder(config, config.horizon)
        self.neighbor_projection = nn.Sequential(
            nn.Linear(config.state_dim, config.model_dim),
            nn.GELU(),
            nn.Linear(config.model_dim, config.model_dim),
        )
        self.map_projection = nn.Sequential(
            nn.Linear(config.map_dim, config.model_dim),
            nn.GELU(),
            nn.Linear(config.model_dim, config.model_dim),
        )
        sdf_dim = max(16, config.model_dim // 4)
        self.sdf_convolution = nn.Sequential(
            nn.Conv2d(1, sdf_dim, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv2d(sdf_dim, sdf_dim, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.sdf_projection = nn.Linear(2 * sdf_dim, config.model_dim)
        self.null_sdf = nn.Parameter(torch.zeros(config.model_dim))
        self.fusion = nn.Sequential(
            nn.LayerNorm(6 * config.model_dim),
            nn.Linear(6 * config.model_dim, config.feedforward_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.feedforward_dim, config.model_dim),
            nn.LayerNorm(config.model_dim),
        )

    def forward(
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
        drivable_sdf_grid: Tensor | None,
    ) -> Tensor:
        batch = ego_history.shape[0]
        if tuple(attacker_history.shape) != tuple(ego_history.shape):
            raise ValueError("ego and attacker histories must align")
        if neighbor_history.ndim != 4 or neighbor_history.shape[0] != batch:
            raise ValueError("neighbor_history must have shape [B,N,H,4]")
        if neighbor_history.shape[2:] != (self.config.history_steps, 4):
            raise ValueError("neighbor histories use the configured history length")
        if tuple(neighbor_history_mask.shape) != tuple(neighbor_history.shape[:-1]):
            raise ValueError("neighbor_history_mask must have shape [B,N,H]")
        if neighbor_history_mask.dtype != torch.bool:
            raise TypeError("neighbor_history_mask must be boolean")
        if map_context.ndim != 3 or map_context.shape[0] != batch or map_context.shape[-1] != 2:
            raise ValueError("map_context must have shape [B,M,2]")
        if tuple(map_mask.shape) != tuple(map_context.shape[:-1]) or map_mask.dtype != torch.bool:
            raise ValueError("map_mask must be boolean [B,M]")
        neighbor_tokens = self.neighbor_projection(_normalized_states(neighbor_history))
        neighbor = _masked_mean(neighbor_tokens, neighbor_history_mask, (1, 2))
        map_tokens = self.map_projection(map_context / 50.0)
        map_summary = _masked_mean(map_tokens, map_mask, (1,))
        if drivable_sdf_grid is None:
            sdf = self.null_sdf[None].expand(batch, -1)
        else:
            if drivable_sdf_grid.ndim != 3 or drivable_sdf_grid.shape[0] != batch:
                raise ValueError("drivable_sdf_grid must have shape [B,H,W]")
            if not torch.isfinite(drivable_sdf_grid).all():
                raise ValueError("drivable_sdf_grid must be finite")
            # The source raster is 321x421.  Pooling before convolution keeps
            # the road branch informative while avoiding multi-gigabyte
            # feature maps at the large batches used on 96-GB GPUs.
            raster = F.adaptive_avg_pool2d(
                drivable_sdf_grid[:, None].float(),
                (self.config.sdf_encoder_height, self.config.sdf_encoder_width),
            )
            feature = self.sdf_convolution(raster / 10.0)
            pooled = torch.cat((feature.mean(dim=(-2, -1)), feature.amax(dim=(-2, -1))), dim=-1)
            sdf = self.sdf_projection(pooled)
        values = (
            self.ego(ego_history, ego_history_mask),
            self.attacker(attacker_history, attacker_history_mask),
            neighbor,
            map_summary,
            self.planner(planner_probe, planner_probe_mask),
            sdf,
        )
        fused: Tensor = self.fusion(torch.cat(values, dim=-1))
        return fused


class G8PlannerResponseDecoder(nn.Module):
    """Predict the closed-loop ego response under attack.

    The optional physical-response architecture retains the inherited state
    residual as a behavioral prior, converts that prior to desired controls,
    learns a bounded attack-conditioned control correction and integrates the
    result through the same hard dynamics used by attack generation.  Outcome
    geometry therefore never consumes an independently displaced pose
    sequence when this architecture is enabled.
    """

    def __init__(
        self,
        config: WorldFlowG8Config,
        dynamics: G8DynamicsConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.dynamics = dynamics or G8DynamicsConfig()
        self.input_projection = nn.Linear(8, config.model_dim)
        self.context_projection = nn.Linear(config.model_dim, config.model_dim)
        self.position = nn.Parameter(torch.zeros(1, config.horizon, config.model_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=config.model_dim,
            nhead=config.num_heads,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(layer, config.response_layers)
        self.norm = nn.LayerNorm(config.model_dim)
        self.response = nn.Linear(config.model_dim, 8)
        self.control_residual = (
            nn.Linear(config.model_dim, 2)
            if config.physical_response_dynamics
            else None
        )
        self.native_transition = (
            NativeResponseTransitionDecoder(
                config.model_dim, dt_seconds=self.dynamics.dt_seconds,
                hypotheses=config.native_response_hypotheses,
            )
            if config.native_response_dynamics else None
        )
        nn.init.normal_(self.position, std=0.02)
        # Start from the measured nominal planner response.  Learning then
        # estimates attack-induced residuals rather than undoing random poses.
        nn.init.zeros_(self.response.weight)
        nn.init.zeros_(self.response.bias)
        if self.control_residual is not None:
            nn.init.zeros_(self.control_residual.weight)
            nn.init.zeros_(self.control_residual.bias)

    def forward(
        self,
        condition: Tensor,
        planner_probe: Tensor,
        attacks: Tensor,
        temporal_mask: Tensor | None = None,
        *,
        ego_anchor: Tensor | None = None,
        previous_longitudinal_acceleration_mps2: Tensor | None = None,
        previous_lateral_acceleration_mps2: Tensor | None = None,
        scene_speed_cap_mps: Tensor | None = None,
    ) -> G8ResponsePrediction:
        if attacks.ndim != 4 or attacks.shape[-2:] != (self.config.horizon, 4):
            raise ValueError("attacks must have shape [B,K,T,4]")
        batch, candidates = attacks.shape[:2]
        if tuple(condition.shape) != (batch, self.config.model_dim):
            raise ValueError("condition must have shape [B,D]")
        if tuple(planner_probe.shape) != (batch, self.config.horizon, 4):
            raise ValueError("planner_probe must have shape [B,T,4]")
        if temporal_mask is None:
            mask = torch.ones(
                (batch, candidates, self.config.horizon),
                dtype=torch.bool,
                device=attacks.device,
            )
        else:
            if (
                tuple(temporal_mask.shape)
                != (batch, candidates, self.config.horizon)
                or temporal_mask.dtype != torch.bool
            ):
                raise ValueError("response temporal mask must be boolean [B,K,T]")
            if temporal_mask.device != attacks.device:
                raise ValueError("response temporal mask must share the attack device")
            if torch.any(temporal_mask.sum(dim=-1) == 0):
                raise ValueError("response temporal mask cannot contain an empty candidate")
            mask = temporal_mask
        nominal = planner_probe[:, None].expand(-1, candidates, -1, -1)
        raw = torch.cat((_normalized_states(attacks), _normalized_states(nominal)), dim=-1)
        tokens = self.input_projection(raw).reshape(
            batch * candidates, self.config.horizon, self.config.model_dim
        )
        context = self.context_projection(condition)[:, None, None].expand(
            -1, candidates, self.config.horizon, -1
        )
        tokens = tokens + context.reshape_as(tokens) + self.position
        flat_mask = mask.reshape(batch * candidates, self.config.horizon)
        encoded = self.norm(
            self.decoder(tokens, src_key_padding_mask=~flat_mask)
        ).reshape(
            batch, candidates, self.config.horizon, self.config.model_dim
        )
        parameters = self.response(encoded)
        raw_delta, raw_log_scale = parameters.chunk(2, dim=-1)
        scales = attacks.new_tensor(
            (
                self.config.response_position_scale_m,
                self.config.response_position_scale_m,
                self.config.response_speed_scale_mps,
                self.config.response_yaw_scale_rad,
            )
        )
        delta = torch.tanh(raw_delta) * scales
        raw_mean = nominal + delta
        wrapped_yaw = torch.atan2(raw_mean[..., 3].sin(), raw_mean[..., 3].cos())
        legacy_mean = torch.cat(
            (
                raw_mean[..., :2],
                raw_mean[..., 2:3].clamp_min(0.0),
                wrapped_yaw[..., None],
            ),
            dim=-1,
        )
        mean = legacy_mean
        if self.control_residual is not None:
            physical_inputs = (
                ego_anchor,
                previous_longitudinal_acceleration_mps2,
                previous_lateral_acceleration_mps2,
                scene_speed_cap_mps,
            )
            if any(value is None for value in physical_inputs):
                raise ValueError(
                    "physical planner response requires ego anchor, previous "
                    "controls and speed cap"
                )
            assert ego_anchor is not None
            assert previous_longitudinal_acceleration_mps2 is not None
            assert previous_lateral_acceleration_mps2 is not None
            assert scene_speed_cap_mps is not None
            if tuple(ego_anchor.shape) != (batch, 4):
                raise ValueError("ego_anchor must have shape [B,4]")
            for value, name in (
                (
                    previous_longitudinal_acceleration_mps2,
                    "previous longitudinal acceleration",
                ),
                (
                    previous_lateral_acceleration_mps2,
                    "previous lateral acceleration",
                ),
                (scene_speed_cap_mps, "ego scene speed cap"),
            ):
                if tuple(value.shape) != (batch,):
                    raise ValueError(f"{name} must have shape [B]")
            flat_prior = legacy_mean.reshape(
                batch * candidates, self.config.horizon, 4
            ).float()
            flat_anchor = ego_anchor[:, None].expand(-1, candidates, -1).reshape(-1, 4).float()
            with torch.autocast(device_type=attacks.device.type, enabled=False):
                prior_controls = g8_control_targets_from_trajectory(
                    flat_anchor,
                    flat_prior,
                    config=self.dynamics,
                )
                control_delta = self.config.response_control_logit_residual_cap * torch.tanh(
                    self.control_residual(encoded).reshape(
                        batch * candidates, self.config.horizon, 2
                    ).float()
                )
                physical_mean = integrate_g8_control_logits(
                    flat_anchor,
                    previous_longitudinal_acceleration_mps2[:, None]
                    .expand(-1, candidates)
                    .reshape(-1)
                    .float(),
                    previous_lateral_acceleration_mps2[:, None]
                    .expand(-1, candidates)
                    .reshape(-1)
                    .float(),
                    prior_controls + control_delta,
                    config=self.dynamics,
                    scene_speed_cap_mps=scene_speed_cap_mps[:, None]
                    .expand(-1, candidates)
                    .reshape(-1)
                    .float(),
                )
            mean = physical_mean.reshape(
                batch, candidates, self.config.horizon, 4
            ).to(dtype=legacy_mean.dtype)
        component_means = component_scales = component_logits = None
        if self.native_transition is not None and self.config.native_response_hypotheses > 1:
            if ego_anchor is None:
                raise ValueError("native mixture requires an observed ego anchor")
            component_means, scale_delta, component_logits = self.native_transition.distribution(
                ego_anchor[:, None].expand(-1, candidates, -1).reshape(-1, 4),
                legacy_mean.reshape(-1, self.config.horizon, 4),
                encoded.reshape(-1, self.config.horizon, self.config.model_dim), flat_mask,
            )
            modes = self.config.native_response_hypotheses
            shape = (batch, candidates, modes, self.config.horizon, 4)
            component_means = component_means.reshape(shape)
            component_scales = (raw_log_scale[:, :, None] + scale_delta.reshape(shape)).clamp(
                self.config.response_min_log_scale, self.config.response_max_log_scale
            )
            component_logits = component_logits.reshape(batch, candidates, modes)
            mean, raw_log_scale = mixture_state_summary(component_means, component_scales, component_logits)
        elif self.native_transition is not None:
            if ego_anchor is None or ego_anchor.shape != (batch, 4):
                raise ValueError("native response dynamics requires the observed ego anchor [B,4]")
            mean = self.native_transition(
                ego_anchor[:, None].expand(-1, candidates, -1).reshape(-1, 4),
                legacy_mean.reshape(-1, self.config.horizon, 4),
                encoded.reshape(-1, self.config.horizon, self.config.model_dim),
                flat_mask,
            ).reshape(batch, candidates, self.config.horizon, 4)
        return G8ResponsePrediction(
            mean=mean,
            log_scale=raw_log_scale.clamp(
                self.config.response_min_log_scale,
                self.config.response_max_log_scale,
            ),
            interaction_features=_masked_mean(encoded, mask, (-2,)),
            component_means=component_means,
            component_log_scales=component_scales,
            component_logits=component_logits,
        )


class G8OutcomeHead(nn.Module):
    """One eight-direction outcome head, separate from attack mechanism and TTC."""

    def __init__(self, config: WorldFlowG8Config) -> None:
        super().__init__()
        self.config = config
        self.joint_contact = MixtureFirstContactHead(
            config.model_dim, temperature_m=config.first_contact_temperature_m,
            direction_temperature=config.direction_geometry_temperature,
            geometry_anchored_direction=config.geometry_anchored_direction,
            learned_event_precision=config.learned_event_precision,
        ) if config.native_response_hypotheses > 1 else None
        self.backbone = nn.Sequential(
            nn.LayerNorm(config.model_dim),
            nn.Linear(config.model_dim, config.feedforward_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.feedforward_dim, config.model_dim),
            nn.GELU(),
        )
        self.collision_residual = nn.Linear(config.model_dim, 1)
        self.direction_residual = nn.Linear(config.model_dim, len(G8_CONTACT_DIRECTIONS))
        self.direction_residual_gain = nn.Parameter(torch.tensor(1.5))
        self.ttc = nn.Linear(config.model_dim, 2)
        self.validity = nn.Linear(config.model_dim, 1)
        self.offroad_residual = nn.Linear(config.model_dim, 1)
        for layer in (
            self.collision_residual,
            self.direction_residual,
            self.offroad_residual,
        ):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(
        self,
        response: G8ResponsePrediction,
        attacks: Tensor,
        *,
        ego_size_m: Tensor,
        attacker_size_m: Tensor,
        minimum_road_clearance_m: Tensor | None,
        dt_seconds: float,
        time_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        batch, candidates, horizon, _ = attacks.shape
        if tuple(response.mean.shape) != tuple(attacks.shape):
            raise ValueError("response and attacks must align")
        if time_mask is None:
            active_mask = torch.ones(
                (batch, candidates, horizon),
                dtype=torch.bool,
                device=attacks.device,
            )
        else:
            if (
                tuple(time_mask.shape) != (batch, candidates, horizon)
                or time_mask.dtype != torch.bool
            ):
                raise ValueError("outcome time mask must be boolean [B,K,T]")
            if time_mask.device != attacks.device:
                raise ValueError("outcome time mask must share the attack device")
            if torch.any(time_mask.sum(dim=-1) == 0):
                raise ValueError("outcome time mask cannot contain an empty candidate")
            # Variable horizons are prefix lengths, never disjoint time samples.
            if torch.any(time_mask[..., 1:] & ~time_mask[..., :-1]):
                raise ValueError("outcome time mask must be prefix-contiguous")
            active_mask = time_mask
        expected_size = (batch, 2)
        if (
            tuple(ego_size_m.shape) != expected_size
            or tuple(attacker_size_m.shape) != expected_size
        ):
            raise ValueError("vehicle sizes must have shape [B,2]")
        expanded_ego_size = ego_size_m[:, None].expand(-1, candidates, -1)
        expanded_attacker_size = attacker_size_m[:, None].expand(-1, candidates, -1)
        geometry = g8_collision_geometry(
            response.mean,
            attacks,
            ego_size_m=expanded_ego_size,
            attacker_size_m=expanded_attacker_size,
            time_mask=active_mask,
            dt_seconds=dt_seconds,
        )
        relative = attacks[..., :2] - response.mean[..., :2]
        cosine = response.mean[..., 3].cos()
        sine = response.mean[..., 3].sin()
        longitudinal = relative[..., 0] * cosine + relative[..., 1] * sine
        lateral = -relative[..., 0] * sine + relative[..., 1] * cosine
        longitudinal = longitudinal / (
            0.5
            * (ego_size_m[:, None, None, 0] + attacker_size_m[:, None, None, 0])
        )
        lateral = lateral / (
            0.5
            * (ego_size_m[:, None, None, 1] + attacker_size_m[:, None, None, 1])
        )
        direction_logits_by_step = g8_direction_geometry_logits(
            longitudinal,
            lateral,
            temperature=self.config.direction_geometry_temperature,
        )
        first_contact_weight = g8_first_contact_weights(
            geometry.collision_margin_by_step_m,
            temperature_m=self.config.first_contact_temperature_m,
        )
        geometry_direction_probability = (
            first_contact_weight[..., None]
            * torch.softmax(direction_logits_by_step.float(), dim=-1)
        ).sum(-2)
        learned = self.backbone(response.interaction_features)
        collision_logit = self.config.geometry_logit_cap * torch.tanh(
            geometry.maximum_collision_margin_m / self.config.collision_margin_scale_m
        ) + torch.tanh(self.collision_residual(learned).squeeze(-1))
        direction_residual_gain = self.direction_residual_gain.clamp(
            min=0.0, max=self.config.direction_residual_logit_cap
        )
        direction_logits = geometry_direction_probability.clamp_min(1.0e-8).log() + (
            direction_residual_gain * torch.tanh(self.direction_residual(learned))
        )
        ttc_parameters = self.ttc(learned)
        horizon_seconds = active_mask.sum(dim=-1).float() * dt_seconds
        if torch.any(self.config.ttc_min_seconds >= horizon_seconds):
            raise ValueError("ttc_min_seconds must be smaller than the prediction horizon")
        latent_horizon_seconds = horizon_seconds * self.config.ttc_max_horizon_multiplier
        ttc_median = self.config.ttc_min_seconds + torch.sigmoid(ttc_parameters[..., 0]) * (
            latent_horizon_seconds - self.config.ttc_min_seconds
        )
        ttc_log_scale = ttc_parameters[..., 1].clamp(
            self.config.ttc_min_log_scale,
            self.config.ttc_max_log_scale,
        )
        # Report the exact restricted mean E[min(T, horizon)] rather than
        # clamping the unbounded log-normal mean. The former remains sensitive
        # near the finite evaluation boundary and has a clear interpretation.
        ttc_mean = g8_lognormal_restricted_mean(
            ttc_median,
            ttc_log_scale,
            horizon_seconds=horizon_seconds,
        )
        validity_logit = self.validity(learned).squeeze(-1)
        learned_offroad = self.offroad_residual(learned).squeeze(-1)
        if minimum_road_clearance_m is None:
            offroad_logit = learned_offroad
        else:
            if tuple(minimum_road_clearance_m.shape) != (batch, candidates):
                raise ValueError("minimum_road_clearance_m must have shape [B,K]")
            offroad_logit = -self.config.geometry_logit_cap * torch.tanh(
                minimum_road_clearance_m.float() / self.config.road_clearance_scale_m
            ) + torch.tanh(learned_offroad.float())
        collision_probability = torch.sigmoid(collision_logit)
        result = {
            "collision_logit": collision_logit,
            "collision_probability": collision_probability,
            "direction_logits": direction_logits,
            "direction_probability": torch.softmax(direction_logits, dim=-1),
            "collision_direction_probability": (
                collision_probability[..., None] * torch.softmax(direction_logits, dim=-1)
            ),
            "ttc_mean_s": ttc_mean,
            "ttc_median_s": ttc_median,
            "ttc_log_scale": ttc_log_scale,
            "validity_logit": validity_logit,
            "validity_probability": torch.sigmoid(validity_logit),
            "offroad_logit": offroad_logit,
            "offroad_probability": torch.sigmoid(offroad_logit),
            "geometry_collision": geometry.collision,
            "geometry_first_contact_direction": geometry.first_contact_direction,
            "geometry_ttc_s": geometry.time_to_first_contact_s,
            "geometry_direction_reliable": geometry.direction_reliable,
            "geometry_direction_probability": geometry_direction_probability,
            "maximum_collision_margin_m": geometry.maximum_collision_margin_m,
            "response_uncertainty": response.log_scale.exp().mean(dim=(-2, -1)),
        }
        if self.joint_contact is not None:
            if response.component_means is None or response.component_logits is None:
                raise ValueError("joint contact head requires a response mixture")
            result.update(self.joint_contact(
                response.component_means, response.component_logits,
                (response.interaction_features if response.step_interaction_features is None
                 else response.step_interaction_features), attacks, ego_size_m, attacker_size_m,
                active_mask, dt_seconds=dt_seconds,
            ))
        return result


class PlannerConditionedWorldFlowG8(nn.Module):
    """Single network for attack generation, planner response and G8 outcomes."""

    CHECKPOINT_SCHEMA = "worldflowtest.planner_conditioned_worldflow_g8_1_v1"

    def __init__(
        self,
        config: WorldFlowG8Config | None = None,
        dynamics: G8DynamicsConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or WorldFlowG8Config()
        self.dynamics = dynamics or G8DynamicsConfig()
        if self.config.horizon <= 0:
            raise ValueError("G8 horizon must be positive")
        self.context_encoder = G8ContextEncoder(self.config)
        self.direction_embedding = nn.Embedding(len(G8_CONTACT_DIRECTIONS), self.config.model_dim)
        self.flow_intent = nn.Linear(self.config.model_dim, self.config.horizon * 2)
        self.attack_flow = ConditionalFlowMatchingTransformer(
            condition_dim=self.config.model_dim,
            horizon=self.config.horizon,
            trajectory_dim=2,
            num_risk_types=self.config.num_attack_mechanisms,
            model_dim=self.config.model_dim,
            num_heads=self.config.num_heads,
            num_layers=self.config.flow_layers,
            feedforward_dim=self.config.feedforward_dim,
            dropout=self.config.dropout,
            condition_dropout_prob=self.config.condition_dropout_prob,
        )
        self.response_decoder = G8PlannerResponseDecoder(self.config, self.dynamics)
        self.outcome_head = G8OutcomeHead(self.config)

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
            raise ValueError("G8 drivable SDF requires grid, origin, resolution and validity")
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
        counts = attacker_history_mask.long().sum(dim=-1)
        if torch.any(counts < 2):
            raise ValueError("attacker history requires at least two valid states")
        rows = torch.arange(attacker_history.shape[0], device=attacker_history.device)
        steps = torch.arange(attacker_history.shape[1], device=attacker_history.device)[
            None
        ].expand_as(attacker_history_mask)
        last = torch.where(attacker_history_mask, steps, -1).amax(dim=-1)
        previous_steps = torch.where(attacker_history_mask & (steps < last[:, None]), steps, -1)
        previous_index = previous_steps.amax(dim=-1)
        if torch.any(previous_index < 0):
            raise RuntimeError("failed to locate two valid attacker history states")
        anchor = attacker_history[rows, last]
        previous = attacker_history[rows, previous_index]
        elapsed = (last - previous_index).to(dtype=anchor.dtype) * self.dynamics.dt_seconds
        yaw_delta = torch.atan2(
            torch.sin(anchor[:, 3] - previous[:, 3]),
            torch.cos(anchor[:, 3] - previous[:, 3]),
        )
        previous_longitudinal = (anchor[:, 2] - previous[:, 2]) / elapsed
        previous_lateral = 0.5 * (anchor[:, 2] + previous[:, 2]) * yaw_delta / elapsed
        ego_steps = torch.arange(
            ego_history.shape[1], device=ego_history.device
        )[None].expand_as(ego_history_mask)
        ego_last = torch.where(ego_history_mask, ego_steps, -1).amax(dim=-1)
        ego_previous_index = torch.where(
            ego_history_mask & (ego_steps < ego_last[:, None]), ego_steps, -1
        ).amax(dim=-1)
        if self.config.physical_response_dynamics and torch.any(ego_previous_index < 0):
            raise ValueError(
                "physical planner response requires two valid ego history states"
            )
        safe_ego_previous = ego_previous_index.clamp_min(0)
        ego_anchor = ego_history[rows, ego_last]
        ego_previous = ego_history[rows, safe_ego_previous]
        ego_elapsed = (
            (ego_last - safe_ego_previous).clamp_min(1).to(dtype=ego_anchor.dtype)
            * self.dynamics.dt_seconds
        )
        ego_yaw_delta = torch.atan2(
            torch.sin(ego_anchor[:, 3] - ego_previous[:, 3]),
            torch.cos(ego_anchor[:, 3] - ego_previous[:, 3]),
        )
        ego_previous_longitudinal = (
            ego_anchor[:, 2] - ego_previous[:, 2]
        ) / ego_elapsed
        ego_previous_lateral = (
            0.5
            * (ego_anchor[:, 2] + ego_previous[:, 2])
            * ego_yaw_delta
            / ego_elapsed
        )
        if scene_speed_cap_mps is None:
            scene_speed_cap_mps = torch.full_like(
                anchor[:, 2], self.dynamics.absolute_max_speed_mps
            )
        return G8WorldContext(
            condition=condition,
            planner_probe=planner_probe,
            attacker_anchor=anchor,
            previous_longitudinal_acceleration_mps2=previous_longitudinal,
            previous_lateral_acceleration_mps2=previous_lateral,
            raw_previous_longitudinal_acceleration_mps2=previous_longitudinal,
            raw_previous_lateral_acceleration_mps2=previous_lateral,
            scene_speed_cap_mps=scene_speed_cap_mps,
            drivable_sdf_grid=drivable_sdf_grid,
            drivable_grid_origin_xy=drivable_grid_origin_xy,
            drivable_grid_resolution_m=drivable_grid_resolution_m,
            drivable_geometry_valid=drivable_geometry_valid,
            planner_probe_mask=planner_probe_mask,
            ego_anchor=ego_anchor,
            ego_previous_longitudinal_acceleration_mps2=ego_previous_longitudinal,
            ego_previous_lateral_acceleration_mps2=ego_previous_lateral,
            ego_scene_speed_cap_mps=torch.full_like(
                ego_anchor[:, 2], self.dynamics.absolute_max_speed_mps
            ),
        )

    def _flow_conditions(
        self, context: G8WorldContext, direction_ids: Tensor
    ) -> tuple[Tensor, Tensor]:
        if direction_ids.ndim != 1 or direction_ids.shape[0] != context.batch_size:
            raise ValueError("direction_ids must have shape [B]")
        if direction_ids.is_floating_point() or direction_ids.is_complex():
            raise TypeError("direction_ids must be integer")
        if torch.any((direction_ids < 0) | (direction_ids >= len(G8_CONTACT_DIRECTIONS))):
            raise ValueError("direction_ids lie outside the G8 taxonomy")
        condition = context.condition + self.direction_embedding(direction_ids.long())
        intent = self.flow_intent(context.condition).reshape(
            context.batch_size, self.config.horizon, 2
        )
        dtype = _active_autocast_dtype(condition)
        return condition.to(dtype=dtype), intent.to(dtype=dtype)

    def flow_matching_loss(
        self,
        context: G8WorldContext,
        target_attack_trajectory: Tensor,
        attack_mechanism_ids: Tensor,
        direction_ids: Tensor,
        *,
        future_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        if tuple(target_attack_trajectory.shape) != (
            context.batch_size,
            self.config.horizon,
            4,
        ):
            raise ValueError("target attack trajectory must have shape [B,T,4]")
        condition, intent = self._flow_conditions(context, direction_ids)
        controls = g8_control_targets_from_trajectory(
            context.attacker_anchor,
            target_attack_trajectory,
            config=self.dynamics,
        ).to(dtype=condition.dtype)
        return self.attack_flow.training_loss(
            controls,
            condition,
            intent,
            attack_mechanism_ids,
            mask=future_mask,
            generator=generator,
        )

    @torch.no_grad()
    def sample_attacks(
        self,
        context: G8WorldContext,
        attack_mechanism_ids: Tensor,
        direction_ids: Tensor,
        *,
        integration_steps: int = 8,
        method: str = "heun",
        noise: Tensor | None = None,
        guidance_scale: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        if attack_mechanism_ids.ndim != 2 or attack_mechanism_ids.shape[0] != context.batch_size:
            raise ValueError("attack_mechanism_ids must have shape [B,K]")
        if tuple(direction_ids.shape) != tuple(attack_mechanism_ids.shape):
            raise ValueError("direction_ids and attack mechanisms must align")
        batch, candidates = attack_mechanism_ids.shape
        flat_direction = direction_ids.reshape(-1)
        expanded_condition = (
            context.condition[:, None].expand(-1, candidates, -1).reshape(batch * candidates, -1)
        )
        condition = expanded_condition + self.direction_embedding(flat_direction.long())
        intent = (
            self.flow_intent(context.condition)[:, None]
            .expand(-1, candidates, -1)
            .reshape(batch * candidates, self.config.horizon, 2)
        )
        dtype = _active_autocast_dtype(condition)
        condition = condition.to(dtype=dtype)
        intent = intent.to(dtype=dtype)
        flat_noise = None
        if noise is not None:
            expected = (batch, candidates, self.config.horizon, 2)
            if tuple(noise.shape) != expected:
                raise ValueError(f"noise must have shape {expected}")
            flat_noise = noise.reshape(batch * candidates, self.config.horizon, 2).to(dtype=dtype)
        control_logits = self.attack_flow.sample(
            condition,
            intent,
            attack_mechanism_ids.reshape(-1),
            num_steps=integration_steps,
            method=method,  # type: ignore[arg-type]
            noise=flat_noise,
            generator=generator,
            guidance_scale=guidance_scale,
        )
        attacks = integrate_g8_control_logits(
            context.attacker_anchor[:, None].expand(-1, candidates, -1).reshape(-1, 4),
            context.previous_longitudinal_acceleration_mps2[:, None]
            .expand(-1, candidates)
            .reshape(-1),
            context.previous_lateral_acceleration_mps2[:, None].expand(-1, candidates).reshape(-1),
            control_logits,
            config=self.dynamics,
            scene_speed_cap_mps=context.scene_speed_cap_mps[:, None]
            .expand(-1, candidates)
            .reshape(-1),
        )
        return attacks.reshape(batch, candidates, self.config.horizon, 4)

    def sample_attacks_differentiable(
        self,
        context: G8WorldContext,
        attack_mechanism_ids: Tensor,
        direction_ids: Tensor,
        *,
        integration_steps: int = 2,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Euler sample used only for task-feedback training.

        Unlike :meth:`sample_attacks`, this path deliberately retains the
        vector-field graph. Physical controls are still projected by the same
        hard G8 dynamics layer used at runtime.
        """

        if integration_steps <= 0:
            raise ValueError("integration_steps must be positive")
        if attack_mechanism_ids.ndim != 2 or attack_mechanism_ids.shape[0] != context.batch_size:
            raise ValueError("attack_mechanism_ids must have shape [B,K]")
        if tuple(direction_ids.shape) != tuple(attack_mechanism_ids.shape):
            raise ValueError("direction_ids and attack mechanisms must align")
        batch, candidates = attack_mechanism_ids.shape
        flat_direction = direction_ids.reshape(-1)
        condition = context.condition[:, None].expand(-1, candidates, -1).reshape(
            batch * candidates, -1
        ) + self.direction_embedding(flat_direction.long())
        intent = (
            self.flow_intent(context.condition)[:, None]
            .expand(-1, candidates, -1)
            .reshape(batch * candidates, self.config.horizon, 2)
        )
        dtype = _active_autocast_dtype(condition)
        condition = condition.to(dtype=dtype)
        intent = intent.to(dtype=dtype)
        expected = (batch, candidates, self.config.horizon, 2)
        if noise is None:
            trajectory = torch.randn(
                (batch * candidates, self.config.horizon, 2),
                device=condition.device,
                dtype=dtype,
                generator=generator,
            )
        else:
            if tuple(noise.shape) != expected:
                raise ValueError(f"noise must have shape {expected}")
            trajectory = noise.reshape(batch * candidates, self.config.horizon, 2).to(dtype=dtype)
        step_size = 1.0 / integration_steps
        mechanisms = attack_mechanism_ids.reshape(-1)
        for step in range(integration_steps):
            time = torch.full(
                (batch * candidates,),
                step * step_size,
                device=condition.device,
                dtype=dtype,
            )
            trajectory = trajectory + step_size * self.attack_flow(
                trajectory,
                time,
                condition,
                intent,
                mechanisms,
            )
        attacks = integrate_g8_control_logits(
            context.attacker_anchor[:, None].expand(-1, candidates, -1).reshape(-1, 4),
            context.previous_longitudinal_acceleration_mps2[:, None]
            .expand(-1, candidates)
            .reshape(-1),
            context.previous_lateral_acceleration_mps2[:, None].expand(-1, candidates).reshape(-1),
            trajectory,
            config=self.dynamics,
            scene_speed_cap_mps=context.scene_speed_cap_mps[:, None]
            .expand(-1, candidates)
            .reshape(-1),
        )
        return attacks.reshape(batch, candidates, self.config.horizon, 4)

    def predict_response(self, context: G8WorldContext, attacks: Tensor) -> G8ResponsePrediction:
        return self.response_decoder.forward(
            context.condition,
            context.planner_probe,
            attacks,
            ego_anchor=context.ego_anchor,
            previous_longitudinal_acceleration_mps2=(
                context.ego_previous_longitudinal_acceleration_mps2
            ),
            previous_lateral_acceleration_mps2=(
                context.ego_previous_lateral_acceleration_mps2
            ),
            scene_speed_cap_mps=context.ego_scene_speed_cap_mps,
        )

    def trajectory_minimum_road_clearance(
        self,
        context: G8WorldContext,
        trajectories: Tensor,
        *,
        vehicle_size_m: Tensor,
        source: str,
    ) -> tuple[Tensor, Tensor] | None:
        """Return continuous minimum SDF clearance and complete-coverage mask."""

        if context.drivable_sdf_grid is None:
            return None
        if (
            context.drivable_grid_origin_xy is None
            or context.drivable_grid_resolution_m is None
            or context.drivable_geometry_valid is None
        ):
            raise RuntimeError("G8 context contains an incomplete drivable SDF")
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
        coverage = road.valid.all(dim=-1)
        minimum = road.minimum_signed_distance_m.amin(dim=-1)
        return minimum, coverage

    def predicted_ego_minimum_road_clearance(
        self,
        context: G8WorldContext,
        response: G8ResponsePrediction,
        *,
        ego_size_m: Tensor,
    ) -> Tensor | None:
        """Query predicted ego footprints against the metric source SDF."""

        queried = self.trajectory_minimum_road_clearance(
            context,
            response.mean,
            vehicle_size_m=ego_size_m,
            source="worldflow_g8_predicted_ego_response",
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
    ) -> dict[str, Tensor]:
        response = self.predict_response(context, attacks)
        if minimum_road_clearance_m is None:
            minimum_road_clearance_m = self.predicted_ego_minimum_road_clearance(
                context, response, ego_size_m=ego_size_m
            )
        output = self.outcome_head.forward(
            response,
            attacks,
            ego_size_m=ego_size_m,
            attacker_size_m=attacker_size_m,
            minimum_road_clearance_m=minimum_road_clearance_m,
            dt_seconds=self.dynamics.dt_seconds,
        )
        output["predicted_ego_response"] = response.mean
        output["predicted_ego_response_log_scale"] = response.log_scale
        return output


def g8_response_nll(
    prediction: G8ResponsePrediction,
    target: Tensor,
    mask: Tensor,
) -> Tensor:
    """Gaussian response NLL with an explicit future mask."""

    if tuple(target.shape) != tuple(prediction.mean.shape):
        raise ValueError("response target and prediction must align")
    if tuple(mask.shape) != tuple(target.shape[:-1]) or mask.dtype != torch.bool:
        raise ValueError("response mask must be boolean [B,K,T]")
    position_speed_residual = target[..., :3] - prediction.mean[..., :3]
    yaw_residual = torch.atan2(
        torch.sin(target[..., 3] - prediction.mean[..., 3]),
        torch.cos(target[..., 3] - prediction.mean[..., 3]),
    )
    residual = torch.cat((position_speed_residual, yaw_residual[..., None]), dim=-1)
    inverse_variance = torch.exp(-2.0 * prediction.log_scale)
    nll = 0.5 * residual.square() * inverse_variance + prediction.log_scale
    weight = mask[..., None].to(dtype=nll.dtype)
    return (nll * weight).sum() / (weight.sum() * target.shape[-1]).clamp_min(1.0)


__all__ = [
    "G8OutcomeHead",
    "G8PlannerResponseDecoder",
    "G8ResponsePrediction",
    "G8WorldContext",
    "PlannerConditionedWorldFlowG8",
    "WorldFlowG8Config",
    "g8_lognormal_restricted_mean",
    "g8_response_nll",
]
