"""Planner-conditioned world model for accelerated black-box testing.

The model consumes structured traffic histories and many proposed neighboring-
vehicle trajectories.  A scene is encoded once, then reused while candidate
chunks are evaluated.  The default execution path is intentionally single-
device; an optional stage-level ``device_map`` leaves a dependency-free route
for task-parallel multi-device execution.

Predictions are screening signals.  A simulator remains the source of final
closed-loop failure labels.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..drivable_sdf import build_cached_drivable_sdf, query_sdf_footprints
from ..vehicle_geometry import aligned_obb_sat
from .checkpointing import VersionedCheckpointMixin

_FLOAT_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
_INTEGER_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}
_DEVICE_STAGES = ("scene", "attack", "interaction", "heads")
_BEHAVIOR_INTERACTION_FUSIONS = (
    "legacy_additive",
    "behavior_cross_attention_gated_v1",
    "behavior_additive_cross_attention_gated_v2",
    "behavior_temporal_residual_gated_v3",
    "behavior_relative_dynamics_gated_v4",
    "behavior_relative_collision_logit_gated_v5",
    "behavior_relative_collision_hazard_gated_v6",
    "behavior_relative_dynamics_low_rank_gated_v7",
    "behavior_relative_failure_adapter_gated_v8",
    "behavior_invariant_failure_adapter_gated_v9",
    "behavior_invariant_relative_dynamics_low_rank_gated_v10",
    "behavior_invariant_relative_dynamics_decoupled_rank_v11",
    "behavior_invariant_relative_dynamics_multitask_rank_v12",
    "behavior_invariant_relative_dynamics_candidate_set_rank_v13",
    "behavior_invariant_relative_dynamics_candidate_set_residual_rank_v14",
    "behavior_relative_geometry_rate_low_rank_v15",
    "behavior_multiscale_relative_geometry_low_rank_v16",
    "behavior_spatiotemporal_pair_transformer_v17",
    "behavior_invariant_relational_tcn_v18",
    "behavior_invariant_temporal_selection_v19",
    "behavior_physical_temporal_selection_v20",
    "behavior_physical_optimizer_isolated_temporal_selection_v21",
    "behavior_physical_failure_residual_temporal_selection_v22",
    "behavior_stable_union_physical_failure_residual_temporal_selection_v23",
    "behavior_explicit_geometry_failure_temporal_selection_v24",
    "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
    "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
    "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
    "behavior_nominal_residual_collision_first_utility_temporal_selection_v31",
)


def _validate_float_tensor(tensor: Tensor, name: str, ndim: int) -> None:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.ndim != ndim:
        raise ValueError(f"{name} must have rank {ndim}, got shape {tuple(tensor.shape)}")
    if tensor.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"{name} must be floating point, got {tensor.dtype}")


def _checked_mask(
    mask: Tensor | None,
    shape: tuple[int, ...],
    reference: Tensor,
    name: str,
) -> Tensor:
    if mask is None:
        return torch.ones(shape, dtype=torch.bool, device=reference.device)
    if not isinstance(mask, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tuple(mask.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(mask.shape)}")
    if mask.dtype != torch.bool:
        raise TypeError(f"{name} must have boolean dtype")
    if mask.device != reference.device:
        raise ValueError(f"{name} and its data tensor must share a device")
    return mask


def _module_device(module: nn.Module) -> torch.device:
    return next(module.parameters()).device


def _module_dtype(module: nn.Module) -> torch.dtype:
    return next(module.parameters()).dtype


def _deterministic_adaptive_avg_pool2d(
    values: Tensor,
    output_size: tuple[int, int],
) -> Tensor:
    """Match adaptive average pooling using deterministic matrix products.

    PyTorch 2.7 does not provide a deterministic CUDA backward kernel for
    ``adaptive_avg_pool2d``.  The active PCWM intentionally enables strict
    deterministic algorithms, so using that kernel would abort the first
    training step on Blackwell.  Adaptive average pooling is separable: each
    output cell is the mean over one integer height bin and one integer width
    bin.  Explicit bin-weight matrices followed by two matrix products are
    mathematically equivalent and have deterministic CUDA backward support.
    """

    if values.ndim != 4:
        raise ValueError("adaptive pooling input must have shape [B,C,H,W]")
    output_height, output_width = output_size
    if output_height <= 0 or output_width <= 0:
        raise ValueError("adaptive pooling output dimensions must be positive")

    def weights(input_size: int, output_count: int) -> Tensor:
        output_index = torch.arange(output_count, device=values.device)
        input_index = torch.arange(input_size, device=values.device)
        starts = torch.div(
            output_index * input_size,
            output_count,
            rounding_mode="floor",
        )
        ends = torch.div(
            (output_index + 1) * input_size + output_count - 1,
            output_count,
            rounding_mode="floor",
        )
        membership = (input_index[None] >= starts[:, None]) & (
            input_index[None] < ends[:, None]
        )
        counts = (ends - starts).to(dtype=values.dtype).unsqueeze(-1)
        return membership.to(dtype=values.dtype) / counts

    height_weights = weights(values.shape[-2], output_height)
    width_weights = weights(values.shape[-1], output_width)
    height_pooled = torch.matmul(height_weights, values)
    return torch.matmul(height_pooled, width_weights.transpose(0, 1))


@dataclass(frozen=True)
class SceneEncoding:
    """Reusable structured-scene representation produced by ``encode_scene``."""

    memory: Tensor
    global_token: Tensor
    padding_mask: Tensor
    # Raw metric geometry is carried alongside learned scene tokens only for
    # architectures that explicitly query a candidate-conditioned road field.
    drivable_sdf_grid: Tensor | None = None
    drivable_grid_origin_xy: Tensor | None = None
    drivable_grid_resolution_m: Tensor | None = None
    drivable_geometry_valid: Tensor | None = None
    ego_size_m: Tensor | None = None
    attacker_size_m: Tensor | None = None

    @property
    def batch_size(self) -> int:
        return int(self.memory.shape[0])

    @property
    def device(self) -> torch.device:
        return self.memory.device

    @property
    def dtype(self) -> torch.dtype:
        return self.memory.dtype


class _TemporalAgentEncoder(nn.Module):
    def __init__(
        self,
        *,
        state_dim: int,
        history_steps: int,
        model_dim: int,
        num_heads: int,
        feedforward_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.history_steps = history_steps
        self.input_projection = nn.Linear(state_dim, model_dim)
        self.position_embedding = nn.Parameter(torch.empty(1, history_steps, model_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(model_dim)
        nn.init.normal_(self.position_embedding, std=0.02)

    def forward(self, histories: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        # histories [B,A,H,D], mask [B,A,H]
        batch_size, num_agents, history_steps, _ = histories.shape
        flat_history = histories.reshape(batch_size * num_agents, history_steps, -1)
        flat_mask = mask.reshape(batch_size * num_agents, history_steps)
        valid_agent = flat_mask.any(dim=-1)

        # PyTorch attention cannot consume an all-padding row.  Use a harmless
        # temporary token and remove it again during masked pooling.
        safe_mask = flat_mask.clone()
        safe_mask[~valid_agent, 0] = True
        tokens = self.input_projection(flat_history) + self.position_embedding
        tokens = tokens.masked_fill(~flat_mask.unsqueeze(-1), 0.0)
        encoded = self.norm(self.transformer(tokens, src_key_padding_mask=~safe_mask))
        weights = flat_mask.unsqueeze(-1).to(dtype=encoded.dtype)
        pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        pooled = pooled.masked_fill(~valid_agent.unsqueeze(-1), 0.0)
        return pooled.reshape(batch_size, num_agents, -1), valid_agent.reshape(
            batch_size, num_agents
        )


class _MapEncoder(nn.Module):
    def __init__(
        self,
        *,
        map_dim: int,
        max_map_points: int,
        model_dim: int,
        num_heads: int,
        feedforward_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.max_map_points = max_map_points
        self.input_projection = nn.Linear(map_dim, model_dim)
        self.position_embedding = nn.Parameter(torch.empty(1, max_map_points, model_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(model_dim)
        nn.init.normal_(self.position_embedding, std=0.02)

    def forward(self, points: Tensor, mask: Tensor) -> Tensor:
        num_points = points.shape[1]
        safe_mask = mask.clone()
        empty = ~safe_mask.any(dim=-1)
        safe_mask[empty, 0] = True
        tokens = self.input_projection(points) + self.position_embedding[:, :num_points]
        tokens = tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
        encoded = self.norm(self.transformer(tokens, src_key_padding_mask=~safe_mask))
        return encoded.masked_fill(~mask.unsqueeze(-1), 0.0)


class _DrivableSDFEncoder(nn.Module):
    """Compress a signed-distance raster into a small fixed token grid."""

    STEM_CHANNELS = (16, 32, 64)

    def __init__(
        self,
        *,
        model_dim: int,
        distance_scale_m: float,
        token_grid: tuple[int, int],
    ) -> None:
        super().__init__()
        self.distance_scale_m = float(distance_scale_m)
        self.token_grid = token_grid
        # Downsample aggressively while channel counts are small.  Projection
        # to ``model_dim`` happens only after the fixed-size spatial pooling,
        # avoiding a wide high-resolution activation on large map rasters.
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=4, padding=2),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=4, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.token_projection = nn.Linear(64, model_dim)
        token_count = token_grid[0] * token_grid[1]
        self.position_tokens = nn.Parameter(torch.empty(1, token_count, model_dim))
        self.norm = nn.LayerNorm(model_dim)
        nn.init.normal_(self.position_tokens, std=0.02)

    def forward(self, sdf_grid: Tensor) -> Tensor:
        normalized = torch.tanh(sdf_grid[:, None] / self.distance_scale_m)
        features = self.stem(normalized)
        pooled = _deterministic_adaptive_avg_pool2d(features, self.token_grid)
        tokens = self.token_projection(pooled.flatten(2).transpose(1, 2))
        return self.norm(tokens + self.position_tokens)


class _SceneBackbone(nn.Module):
    def __init__(
        self,
        *,
        state_dim: int,
        map_dim: int,
        history_steps: int,
        max_map_points: int,
        model_dim: int,
        num_heads: int,
        feedforward_dim: int,
        temporal_layers: int,
        map_layers: int,
        scene_layers: int,
        dropout: float,
        use_drivable_sdf: bool,
        drivable_sdf_distance_scale_m: float,
        drivable_sdf_token_grid: tuple[int, int],
    ) -> None:
        super().__init__()
        self.agent_encoder = _TemporalAgentEncoder(
            state_dim=state_dim,
            history_steps=history_steps,
            model_dim=model_dim,
            num_heads=num_heads,
            feedforward_dim=feedforward_dim,
            num_layers=temporal_layers,
            dropout=dropout,
        )
        self.map_encoder = _MapEncoder(
            map_dim=map_dim,
            max_map_points=max_map_points,
            model_dim=model_dim,
            num_heads=num_heads,
            feedforward_dim=feedforward_dim,
            num_layers=map_layers,
            dropout=dropout,
        )
        # ego, designated tester vehicle, ordinary neighboring vehicle
        self.agent_role_embedding = nn.Embedding(3, model_dim)
        self.token_type_embedding = nn.Embedding(3, model_dim)
        self.sdf_encoder = (
            _DrivableSDFEncoder(
                model_dim=model_dim,
                distance_scale_m=drivable_sdf_distance_scale_m,
                token_grid=drivable_sdf_token_grid,
            )
            if use_drivable_sdf
            else None
        )
        self.cls_token = nn.Parameter(torch.empty(1, 1, model_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.scene_transformer = nn.TransformerEncoder(layer, num_layers=scene_layers)
        self.scene_norm = nn.LayerNorm(model_dim)
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(
        self,
        ego_history: Tensor,
        attacker_history: Tensor,
        neighbor_history: Tensor,
        map_context: Tensor,
        ego_mask: Tensor,
        attacker_mask: Tensor,
        neighbor_mask: Tensor,
        map_mask: Tensor,
        drivable_sdf_grid: Tensor | None,
        drivable_geometry_valid: Tensor | None,
    ) -> SceneEncoding:
        batch_size, num_neighbors = neighbor_history.shape[:2]
        histories = torch.cat(
            (ego_history[:, None], attacker_history[:, None], neighbor_history), dim=1
        )
        history_mask = torch.cat((ego_mask[:, None], attacker_mask[:, None], neighbor_mask), dim=1)
        agent_tokens, agent_valid = self.agent_encoder(histories, history_mask)
        roles = torch.cat(
            (
                torch.tensor([0, 1], device=histories.device),
                torch.full((num_neighbors,), 2, device=histories.device),
            )
        ).to(dtype=torch.long)
        agent_tokens = (
            agent_tokens
            + self.agent_role_embedding(roles)[None]
            + self.token_type_embedding.weight[0][None, None]
        )
        agent_tokens = agent_tokens.masked_fill(~agent_valid.unsqueeze(-1), 0.0)

        map_tokens = self.map_encoder(map_context, map_mask)
        map_tokens = map_tokens + self.token_type_embedding.weight[1][None, None]
        map_tokens = map_tokens.masked_fill(~map_mask.unsqueeze(-1), 0.0)

        cls = self.cls_token.expand(batch_size, -1, -1)
        token_parts = [cls, agent_tokens, map_tokens]
        padding_parts = [
            torch.zeros((batch_size, 1), dtype=torch.bool, device=cls.device),
            ~agent_valid,
            ~map_mask,
        ]
        if self.sdf_encoder is not None:
            if drivable_sdf_grid is None or drivable_geometry_valid is None:
                raise ValueError("SDF-enabled scene backbone requires drivable geometry")
            sdf_tokens = self.sdf_encoder(drivable_sdf_grid)
            sdf_tokens = sdf_tokens + self.token_type_embedding.weight[2][None, None]
            sdf_tokens = sdf_tokens.masked_fill(
                ~drivable_geometry_valid[:, None, None], 0.0
            )
            # Direct CLS fusion guarantees both the nominal head and response
            # decoder receive the same road-conditioned global representation.
            token_parts[0] = cls + sdf_tokens.mean(dim=1, keepdim=True)
            token_parts.append(sdf_tokens)
            padding_parts.append(
                (~drivable_geometry_valid)[:, None].expand(-1, sdf_tokens.shape[1])
            )
        tokens = torch.cat(token_parts, dim=1)
        padding_mask = torch.cat(padding_parts, dim=1)
        memory = self.scene_norm(self.scene_transformer(tokens, src_key_padding_mask=padding_mask))
        return SceneEncoding(
            memory=memory,
            global_token=memory[:, 0],
            padding_mask=padding_mask,
        )


class _AttackEncoder(nn.Module):
    def __init__(
        self,
        *,
        trajectory_dim: int,
        horizon: int,
        model_dim: int,
        num_heads: int,
        feedforward_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(trajectory_dim, model_dim)
        self.position_embedding = nn.Parameter(torch.empty(1, horizon, model_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(model_dim)
        nn.init.normal_(self.position_embedding, std=0.02)

    def forward(self, candidates: Tensor, mask: Tensor) -> Tensor:
        batch_size, num_candidates, horizon, _ = candidates.shape
        flat_candidates = candidates.reshape(batch_size * num_candidates, horizon, -1)
        flat_mask = mask.reshape(batch_size * num_candidates, horizon)
        tokens = self.input_projection(flat_candidates) + self.position_embedding
        tokens = tokens.masked_fill(~flat_mask.unsqueeze(-1), 0.0)
        encoded = self.norm(self.transformer(tokens, src_key_padding_mask=~flat_mask))
        encoded = encoded.masked_fill(~flat_mask.unsqueeze(-1), 0.0)
        return encoded.reshape(batch_size, num_candidates, horizon, -1)


class _BehaviorCrossAttentionFusion(nn.Module):
    """Keep attack and planner-probe roles separate until learned fusion."""

    def __init__(
        self,
        *,
        model_dim: int,
        num_heads: int,
        dropout: float,
        preserve_additive_at_initialization: bool = False,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(model_dim)
        self.behavior_norm = nn.LayerNorm(model_dim)
        self.attention = nn.MultiheadAttention(
            model_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.modulation = nn.Linear(model_dim, model_dim)
        self.gate = nn.Linear(2 * model_dim, model_dim)
        # V1 begins close to, but not exactly at, its parent. V2 adds this
        # residual on top of the legacy aligned behavior path and initializes
        # it to exact zero, so its initial function is exactly preserved.
        if preserve_additive_at_initialization:
            nn.init.zeros_(self.modulation.weight)
            nn.init.zeros_(self.modulation.bias)
        else:
            nn.init.zeros_(self.modulation.bias)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(
        self,
        attack_tokens: Tensor,
        behavior_tokens: Tensor,
        behavior_mask: Tensor,
    ) -> Tensor:
        # attack_tokens [B,P,K,T,D], behavior_tokens [B,P,T,D]
        batch, planners, candidates, horizon, model_dim = attack_tokens.shape
        expected_behavior = (batch, planners, horizon, model_dim)
        if tuple(behavior_tokens.shape) != expected_behavior:
            raise ValueError(
                "behavior cross-attention tokens must have shape "
                f"{expected_behavior}"
            )
        if tuple(behavior_mask.shape) != (batch, planners, horizon):
            raise ValueError("behavior cross-attention mask must have shape [B,P,T]")
        if behavior_mask.dtype != torch.bool:
            raise TypeError("behavior cross-attention mask must be boolean")
        if bool((~behavior_mask.any(dim=-1)).any().item()):
            raise ValueError("every behavior cross-attention row needs a valid token")

        query = attack_tokens.reshape(
            batch * planners * candidates, horizon, model_dim
        )
        behavior = behavior_tokens[:, :, None].expand(
            batch, planners, candidates, horizon, model_dim
        )
        behavior = behavior.reshape(
            batch * planners * candidates, horizon, model_dim
        )
        padding = (~behavior_mask[:, :, None].expand(
            batch, planners, candidates, horizon
        )).reshape(batch * planners * candidates, horizon)
        attended, _ = self.attention(
            self.query_norm(query),
            self.behavior_norm(behavior),
            self.behavior_norm(behavior),
            key_padding_mask=padding,
            need_weights=False,
        )
        gate = torch.sigmoid(self.gate(torch.cat((query, attended), dim=-1)))
        fused = query + gate * self.modulation(attended)
        return fused.reshape(batch, planners, candidates, horizon, model_dim)


class _BehaviorTemporalResidualFusion(nn.Module):
    """Cheap learned reweighting of already-contextualized behavior tokens."""

    def __init__(self, *, horizon: int, model_dim: int) -> None:
        super().__init__()
        # PlannerBehaviorEncoder has already mixed information across the
        # complete probe sequence.  Learn only how much of each contextualized
        # time/channel feature to add beyond the preserved parent path.
        self.residual_gate = nn.Parameter(
            torch.zeros(1, 1, 1, horizon, model_dim)
        )

    def forward(
        self,
        attack_tokens: Tensor,
        behavior_tokens: Tensor,
        behavior_mask: Tensor,
    ) -> Tensor:
        # attack_tokens [B,P,K,T,D], behavior_tokens [B,P,T,D]
        batch, planners, _, horizon, model_dim = attack_tokens.shape
        if tuple(behavior_tokens.shape) != (batch, planners, horizon, model_dim):
            raise ValueError(
                "behavior temporal-residual tokens must have shape [B,P,T,D]"
            )
        if tuple(behavior_mask.shape) != (batch, planners, horizon):
            raise ValueError(
                "behavior temporal-residual mask must have shape [B,P,T]"
            )
        if behavior_mask.dtype != torch.bool:
            raise TypeError("behavior temporal-residual mask must be boolean")
        observed_behavior = behavior_tokens.masked_fill(
            ~behavior_mask.unsqueeze(-1), 0.0
        )
        residual = torch.tanh(self.residual_gate) * observed_behavior[:, :, None]
        return attack_tokens + residual


class _BehaviorRelativeDynamicsFusion(nn.Module):
    """Candidate-local residual from attack-versus-planner relative motion."""

    def __init__(
        self,
        *,
        model_dim: int,
        hidden_dim: int | None = None,
        invariant_geometry: bool = False,
        geometry_rate_features: bool = False,
        multiscale_geometry: bool = False,
    ) -> None:
        super().__init__()
        # dx, dy, dvx, dvy, squared distance, squared relative speed, and the
        # radial position/velocity product.  The last term exposes approach vs
        # separation without an unstable division by distance.
        self.invariant_geometry = invariant_geometry
        self.geometry_rate_features = geometry_rate_features
        self.multiscale_geometry = multiscale_geometry
        if (geometry_rate_features or multiscale_geometry) and not invariant_geometry:
            raise ValueError("geometry-rate features require invariant geometry")
        if geometry_rate_features and multiscale_geometry:
            raise ValueError("relative geometry feature modes are mutually exclusive")
        feature_dim = (
            8
            if multiscale_geometry
            else (6 if geometry_rate_features else (5 if invariant_geometry else 7))
        )
        bottleneck_dim = model_dim if hidden_dim is None else hidden_dim
        if bottleneck_dim <= 0:
            raise ValueError("relative-dynamics hidden dimension must be positive")
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, model_dim),
        )
        output = self.projection[-1]
        if not isinstance(output, nn.Linear):  # pragma: no cover - construction invariant
            raise RuntimeError("relative-dynamics projection has an invalid output layer")
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

    def forward(
        self,
        attack_tokens: Tensor,
        attack_states: Tensor,
        attack_mask: Tensor,
        behavior_states: Tensor,
        behavior_mask: Tensor,
    ) -> Tensor:
        batch, planners, candidates, horizon, model_dim = attack_tokens.shape
        if tuple(attack_states.shape) != (batch, candidates, horizon, 4):
            raise ValueError("relative-dynamics attack states must have shape [B,K,T,4]")
        if tuple(behavior_states.shape) != (batch, planners, horizon, 4):
            raise ValueError(
                "relative-dynamics behavior states must have shape [B,P,T,4]"
            )
        if tuple(attack_mask.shape) != (batch, candidates, horizon):
            raise ValueError("relative-dynamics attack mask must have shape [B,K,T]")
        if tuple(behavior_mask.shape) != (batch, planners, horizon):
            raise ValueError("relative-dynamics behavior mask must have shape [B,P,T]")
        if attack_mask.dtype != torch.bool or behavior_mask.dtype != torch.bool:
            raise TypeError("relative-dynamics masks must be boolean")
        relative = attack_states[:, None] - behavior_states[:, :, None]
        relative_position = relative[..., :2]
        relative_velocity = relative[..., 2:]
        distance_squared = relative_position.square().sum(dim=-1, keepdim=True)
        speed_squared = relative_velocity.square().sum(dim=-1, keepdim=True)
        radial_motion = (relative_position * relative_velocity).sum(
            dim=-1, keepdim=True
        )
        if self.invariant_geometry:
            distance = distance_squared.clamp_min(1e-6).sqrt()
            closing_speed = -radial_motion / distance
            transverse_motion = (
                relative_position[..., :1] * relative_velocity[..., 1:2]
                - relative_position[..., 1:2] * relative_velocity[..., :1]
            )
            transverse_speed = transverse_motion.abs() / distance
            time_fraction = torch.linspace(
                0.0,
                1.0,
                horizon,
                dtype=relative.dtype,
                device=relative.device,
            ).reshape(1, 1, 1, horizon, 1)
            if self.geometry_rate_features or self.multiscale_geometry:
                relative_speed = speed_squared.clamp_min(1e-6).sqrt()
                position_speed = (distance * relative_speed).clamp_min(1e-6)
                closing_cosine = (-radial_motion / position_speed).clamp(
                    -1.0, 1.0
                )
                transverse_sine = (transverse_motion / position_speed).clamp(
                    -1.0, 1.0
                )
                closing_rate = -radial_motion / distance_squared.clamp_min(1e-6)
                if self.multiscale_geometry:
                    features = torch.cat(
                        (
                            torch.log1p(distance_squared),
                            torch.log1p(speed_squared),
                            torch.asinh(closing_speed),
                            torch.asinh(transverse_speed),
                            closing_cosine,
                            transverse_sine,
                            torch.tanh(closing_rate),
                            time_fraction.expand(
                                batch, planners, candidates, horizon, 1
                            ),
                        ),
                        dim=-1,
                    )
                else:
                    features = torch.cat(
                        (
                            torch.log1p(distance_squared),
                            torch.log1p(speed_squared),
                            closing_cosine,
                            transverse_sine,
                            torch.tanh(closing_rate),
                            time_fraction.expand(
                                batch, planners, candidates, horizon, 1
                            ),
                        ),
                        dim=-1,
                    )
            else:
                features = torch.cat(
                    (
                        torch.log1p(distance_squared),
                        torch.log1p(speed_squared),
                        torch.asinh(closing_speed),
                        torch.asinh(transverse_speed),
                        time_fraction.expand(
                            batch, planners, candidates, horizon, 1
                        ),
                    ),
                    dim=-1,
                )
        else:
            features = torch.cat(
                (relative, distance_squared, speed_squared, radial_motion), dim=-1
            )
        observed = attack_mask[:, None] & behavior_mask[:, :, None]
        residual = self.projection(self.feature_norm(features))
        residual = residual.masked_fill(~observed.unsqueeze(-1), 0.0)
        if residual.shape[-1] != model_dim:  # pragma: no cover - construction invariant
            raise RuntimeError("relative-dynamics residual dimension changed")
        return attack_tokens + residual


class _BehaviorSpatiotemporalPairFusion(nn.Module):
    """Jointly encode raw attack and planner-probe trajectories over time."""

    def __init__(
        self,
        *,
        horizon: int,
        state_dim: int,
        model_dim: int,
        pair_dim: int = 64,
        num_heads: int = 4,
        feedforward_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if min(horizon, state_dim, model_dim, pair_dim, num_heads, feedforward_dim) <= 0:
            raise ValueError("spatiotemporal-pair dimensions must be positive")
        if pair_dim % num_heads:
            raise ValueError("spatiotemporal-pair dimension must divide its heads")
        self.horizon = horizon
        self.state_dim = state_dim
        self.state_projection = nn.Linear(state_dim, pair_dim)
        self.role_embedding = nn.Parameter(torch.empty(1, 1, 2, 1, pair_dim))
        self.time_embedding = nn.Parameter(torch.empty(1, 1, 1, horizon, pair_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=pair_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.output_norm = nn.LayerNorm(pair_dim)
        self.output_projection = nn.Linear(pair_dim, model_dim)
        nn.init.normal_(self.role_embedding, std=0.02)
        nn.init.normal_(self.time_embedding, std=0.02)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        attack_tokens: Tensor,
        attack_states: Tensor,
        attack_mask: Tensor,
        behavior_states: Tensor,
        behavior_mask: Tensor,
    ) -> Tensor:
        batch, planners, candidates, horizon, model_dim = attack_tokens.shape
        if horizon != self.horizon:
            raise ValueError("spatiotemporal-pair horizon changed")
        if tuple(attack_states.shape) != (
            batch,
            candidates,
            horizon,
            self.state_dim,
        ):
            raise ValueError(
                "spatiotemporal-pair attack states must have shape [B,K,T,S]"
            )
        if tuple(behavior_states.shape) != (
            batch,
            planners,
            horizon,
            self.state_dim,
        ):
            raise ValueError(
                "spatiotemporal-pair behavior states must have shape [B,P,T,S]"
            )
        if tuple(attack_mask.shape) != (batch, candidates, horizon):
            raise ValueError(
                "spatiotemporal-pair attack mask must have shape [B,K,T]"
            )
        if tuple(behavior_mask.shape) != (batch, planners, horizon):
            raise ValueError(
                "spatiotemporal-pair behavior mask must have shape [B,P,T]"
            )
        if attack_mask.dtype != torch.bool or behavior_mask.dtype != torch.bool:
            raise TypeError("spatiotemporal-pair masks must be boolean")
        if bool((~behavior_mask.any(dim=-1)).any().item()):
            raise ValueError("every planner probe needs one observed timestep")

        behavior_weights = behavior_mask.to(dtype=behavior_states.dtype).unsqueeze(-1)
        anchor = (behavior_states[..., :2] * behavior_weights).sum(dim=-2) / (
            behavior_weights.sum(dim=-2).clamp_min(1.0)
        )
        expanded_attack = attack_states[:, None].expand(
            batch, planners, candidates, horizon, self.state_dim
        )
        expanded_behavior = behavior_states[:, :, None].expand(
            batch, planners, candidates, horizon, self.state_dim
        )
        expanded_anchor = anchor[:, :, None, None]
        attack_centered = torch.cat(
            (
                expanded_attack[..., :2] - expanded_anchor,
                expanded_attack[..., 2:],
            ),
            dim=-1,
        )
        behavior_centered = torch.cat(
            (
                expanded_behavior[..., :2] - expanded_anchor,
                expanded_behavior[..., 2:],
            ),
            dim=-1,
        )
        paired = torch.stack((attack_centered, behavior_centered), dim=3)
        pair_features = self.state_projection(paired)
        pair_features = (
            pair_features + self.role_embedding + self.time_embedding
        )
        pair_mask = torch.stack(
            (
                attack_mask[:, None].expand(batch, planners, candidates, horizon),
                behavior_mask[:, :, None].expand(
                    batch, planners, candidates, horizon
                ),
            ),
            dim=3,
        )
        flat_features = pair_features.reshape(
            batch * planners * candidates, 2 * horizon, -1
        )
        flat_mask = pair_mask.reshape(batch * planners * candidates, 2 * horizon)
        encoded = self.encoder(
            flat_features,
            src_key_padding_mask=~flat_mask,
        ).reshape(batch, planners, candidates, 2, horizon, -1)
        attack_encoded = self.output_norm(encoded[:, :, :, 0])
        residual = self.output_projection(attack_encoded)
        residual = residual.masked_fill(
            ~attack_mask[:, None].unsqueeze(-1), 0.0
        )
        if residual.shape[-1] != model_dim:  # pragma: no cover
            raise RuntimeError("spatiotemporal-pair residual dimension changed")
        return attack_tokens + residual


class _BehaviorInvariantRelationalTCNFusion(nn.Module):
    """Encode a complete invariant relative-motion sequence with one TCN."""

    def __init__(
        self,
        *,
        model_dim: int,
        hidden_dim: int = 32,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
    ) -> None:
        super().__init__()
        if model_dim <= 0 or hidden_dim <= 0:
            raise ValueError("relational-TCN dimensions must be positive")
        if not dilations or any(dilation <= 0 for dilation in dilations):
            raise ValueError("relational-TCN dilations must be positive")
        self.feature_norm = nn.LayerNorm(5)
        self.input_projection = nn.Linear(5, hidden_dim)
        self.temporal_norms = nn.ModuleList(
            nn.LayerNorm(hidden_dim) for _ in dilations
        )
        self.temporal_blocks = nn.ModuleList(
            nn.Conv1d(
                hidden_dim,
                2 * hidden_dim,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            )
            for dilation in dilations
        )
        self.output_projection = nn.Linear(hidden_dim, model_dim)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        attack_tokens: Tensor,
        attack_states: Tensor,
        attack_mask: Tensor,
        behavior_states: Tensor,
        behavior_mask: Tensor,
    ) -> Tensor:
        batch, planners, candidates, horizon, model_dim = attack_tokens.shape
        if tuple(attack_states.shape) != (batch, candidates, horizon, 4):
            raise ValueError("relational-TCN attack states must have shape [B,K,T,4]")
        if tuple(behavior_states.shape) != (batch, planners, horizon, 4):
            raise ValueError(
                "relational-TCN behavior states must have shape [B,P,T,4]"
            )
        if tuple(attack_mask.shape) != (batch, candidates, horizon):
            raise ValueError("relational-TCN attack mask must have shape [B,K,T]")
        if tuple(behavior_mask.shape) != (batch, planners, horizon):
            raise ValueError("relational-TCN behavior mask must have shape [B,P,T]")
        if attack_mask.dtype != torch.bool or behavior_mask.dtype != torch.bool:
            raise TypeError("relational-TCN masks must be boolean")

        relative = attack_states[:, None] - behavior_states[:, :, None]
        position = relative[..., :2]
        velocity = relative[..., 2:]
        distance_squared = position.square().sum(dim=-1, keepdim=True)
        speed_squared = velocity.square().sum(dim=-1, keepdim=True)
        distance = distance_squared.clamp_min(1e-6).sqrt()
        radial_motion = (position * velocity).sum(dim=-1, keepdim=True)
        closing_speed = -radial_motion / distance
        transverse_motion = (
            position[..., :1] * velocity[..., 1:2]
            - position[..., 1:2] * velocity[..., :1]
        )
        transverse_speed = transverse_motion.abs() / distance
        time_fraction = torch.linspace(
            0.0,
            1.0,
            horizon,
            dtype=relative.dtype,
            device=relative.device,
        ).reshape(1, 1, 1, horizon, 1)
        features = torch.cat(
            (
                torch.log1p(distance_squared),
                torch.log1p(speed_squared),
                torch.asinh(closing_speed),
                torch.asinh(transverse_speed),
                time_fraction.expand(batch, planners, candidates, horizon, 1),
            ),
            dim=-1,
        )
        observed = attack_mask[:, None] & behavior_mask[:, :, None]
        sequence = self.input_projection(self.feature_norm(features))
        flat_mask = observed.reshape(batch * planners * candidates, horizon)
        channel_mask = flat_mask[:, None].to(dtype=sequence.dtype)
        encoded = sequence.reshape(
            batch * planners * candidates, horizon, -1
        ).transpose(1, 2)
        encoded = encoded * channel_mask
        for norm, temporal_block in zip(
            self.temporal_norms, self.temporal_blocks, strict=True
        ):
            normalized = norm(encoded.transpose(1, 2)).transpose(1, 2)
            encoded = (
                encoded + F.glu(temporal_block(normalized), dim=1)
            ) * channel_mask
        encoded = encoded.transpose(1, 2).reshape(
            batch, planners, candidates, horizon, -1
        )
        residual = self.output_projection(encoded)
        residual = residual.masked_fill(~observed.unsqueeze(-1), 0.0)
        if residual.shape[-1] != model_dim:  # pragma: no cover
            raise RuntimeError("relational-TCN residual dimension changed")
        return attack_tokens + residual


class _BehaviorInvariantTemporalSelectionResidual(nn.Module):
    """Rank candidates from relative motion without changing logits.

    The preserved v10 path remains responsible for calibrated failure logits.
    This branch sees only the candidate/probe relative-motion sequence and is
    supervised only by the grouped ranking objective.  Its zero-initialized
    scalar residual makes the initial selection score exactly the v10 failure
    union log-odds, while detaching that base score prevents ranking gradients
    from competing with probability fitting through the failure head.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 32,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        physical_state_geometry: bool = False,
        stable_union_log_odds: bool = False,
        base_score_mode: str = "failure_union",
        residual_limit_logit: float | None = None,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("temporal-selection hidden dimension must be positive")
        if not dilations or any(dilation <= 0 for dilation in dilations):
            raise ValueError("temporal-selection dilations must be positive")
        if base_score_mode not in {"failure_union", "collision"}:
            raise ValueError("temporal-selection base score mode is unsupported")
        if residual_limit_logit is not None and (
            not math.isfinite(float(residual_limit_logit))
            or float(residual_limit_logit) <= 0.0
        ):
            raise ValueError("temporal-selection residual limit must be positive")
        self.physical_state_geometry = physical_state_geometry
        self.stable_union_log_odds = stable_union_log_odds
        self.base_score_mode = base_score_mode
        self.residual_limit_logit = residual_limit_logit
        # Phase-10 tensors reach the model after fit-only normalization.  v20
        # explicitly reverses that transform before mapping speed/yaw to a
        # Cartesian velocity.  The statistics already live in the checkpoint
        # top-level normalization contract, so these runtime buffers stay out
        # of state_dict and do not change v19 checkpoint compatibility.
        self._state_mean: Tensor
        self._state_std: Tensor
        self.register_buffer(
            "_state_mean", torch.zeros(4, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "_state_std", torch.ones(4, dtype=torch.float32), persistent=False
        )
        self._state_normalization_ready = not physical_state_geometry
        self.feature_norm = nn.LayerNorm(5)
        self.input_projection = nn.Linear(5, hidden_dim)
        self.temporal_norms = nn.ModuleList(
            nn.LayerNorm(hidden_dim) for _ in dilations
        )
        self.temporal_blocks = nn.ModuleList(
            nn.Conv1d(
                hidden_dim,
                2 * hidden_dim,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            )
            for dilation in dilations
        )
        self.output_projection = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def set_state_normalization(
        self, state_mean: Tensor, state_std: Tensor
    ) -> None:
        """Bind the fit-only normalization needed to recover physical states."""

        mean = torch.as_tensor(
            state_mean, device=self._state_mean.device, dtype=torch.float32
        )
        std = torch.as_tensor(
            state_std, device=self._state_std.device, dtype=torch.float32
        )
        if tuple(mean.shape) != (4,) or tuple(std.shape) != (4,):
            raise ValueError("physical state normalization must have shape [4]")
        if not torch.all(torch.isfinite(mean)) or not torch.all(torch.isfinite(std)):
            raise ValueError("physical state normalization must be finite")
        if not torch.all(std > 0.0):
            raise ValueError("physical state standard deviations must be positive")
        self._state_mean.copy_(mean)
        self._state_std.copy_(std)
        self._state_normalization_ready = True

    def forward(
        self,
        attack_states: Tensor,
        attack_mask: Tensor,
        behavior_states: Tensor,
        behavior_mask: Tensor,
        failure_logits: Tensor,
    ) -> Tensor:
        if attack_states.ndim != 4 or attack_states.shape[-1] != 4:
            raise ValueError(
                "temporal-selection attack states must have shape [B,K,T,4]"
            )
        batch, candidates, horizon, _ = attack_states.shape
        if behavior_states.ndim != 4 or tuple(behavior_states.shape[:1]) != (batch,):
            raise ValueError(
                "temporal-selection behavior states must have shape [B,P,T,4]"
            )
        planners = behavior_states.shape[1]
        if tuple(behavior_states.shape[2:]) != (horizon, 4):
            raise ValueError(
                "temporal-selection behavior states must share attack horizon"
            )
        if tuple(attack_mask.shape) != (batch, candidates, horizon):
            raise ValueError("temporal-selection attack mask must have shape [B,K,T]")
        if tuple(behavior_mask.shape) != (batch, planners, horizon):
            raise ValueError(
                "temporal-selection behavior mask must have shape [B,P,T]"
            )
        if attack_mask.dtype != torch.bool or behavior_mask.dtype != torch.bool:
            raise TypeError("temporal-selection masks must be boolean")
        if tuple(failure_logits.shape[:3]) != (batch, planners, candidates):
            raise ValueError("temporal-selection failure logits must align with candidates")

        if self.physical_state_geometry:
            if not self._state_normalization_ready:
                raise RuntimeError(
                    "physical temporal selection requires fit-only state normalization"
                )
            attack_physical = (
                attack_states.float() * self._state_std + self._state_mean
            )
            behavior_physical = (
                behavior_states.float() * self._state_std + self._state_mean
            )
            position = (
                attack_physical[:, None, ..., :2]
                - behavior_physical[:, :, None, ..., :2]
            )
            attack_speed = attack_physical[..., 2]
            attack_yaw = attack_physical[..., 3]
            behavior_speed = behavior_physical[..., 2]
            behavior_yaw = behavior_physical[..., 3]
            attack_velocity = torch.stack(
                (
                    attack_speed * torch.cos(attack_yaw),
                    attack_speed * torch.sin(attack_yaw),
                ),
                dim=-1,
            )
            behavior_velocity = torch.stack(
                (
                    behavior_speed * torch.cos(behavior_yaw),
                    behavior_speed * torch.sin(behavior_yaw),
                ),
                dim=-1,
            )
            velocity = (
                attack_velocity[:, None] - behavior_velocity[:, :, None]
            )
            feature_dtype = attack_physical.dtype
        else:
            relative = attack_states[:, None] - behavior_states[:, :, None]
            position = relative[..., :2]
            velocity = relative[..., 2:]
            feature_dtype = relative.dtype
        distance_squared = position.square().sum(dim=-1, keepdim=True)
        speed_squared = velocity.square().sum(dim=-1, keepdim=True)
        distance = distance_squared.clamp_min(1e-6).sqrt()
        radial_motion = (position * velocity).sum(dim=-1, keepdim=True)
        closing_speed = -radial_motion / distance
        transverse_motion = (
            position[..., :1] * velocity[..., 1:2]
            - position[..., 1:2] * velocity[..., :1]
        )
        transverse_speed = transverse_motion.abs() / distance
        time_fraction = torch.linspace(
            0.0,
            1.0,
            horizon,
            dtype=feature_dtype,
            device=attack_states.device,
        ).reshape(1, 1, 1, horizon, 1)
        features = torch.cat(
            (
                torch.log1p(distance_squared),
                torch.log1p(speed_squared),
                torch.asinh(closing_speed),
                torch.asinh(transverse_speed),
                time_fraction.expand(batch, planners, candidates, horizon, 1),
            ),
            dim=-1,
        )
        observed = attack_mask[:, None] & behavior_mask[:, :, None]
        sequence = self.input_projection(self.feature_norm(features))
        flat_mask = observed.reshape(batch * planners * candidates, horizon)
        channel_mask = flat_mask[:, None].to(dtype=sequence.dtype)
        encoded = sequence.reshape(
            batch * planners * candidates, horizon, -1
        ).transpose(1, 2)
        encoded = encoded * channel_mask
        for norm, temporal_block in zip(
            self.temporal_norms, self.temporal_blocks, strict=True
        ):
            normalized = norm(encoded.transpose(1, 2)).transpose(1, 2)
            encoded = (
                encoded + F.glu(temporal_block(normalized), dim=1)
            ) * channel_mask
        encoded = encoded.transpose(1, 2).reshape(
            batch, planners, candidates, horizon, -1
        )
        step_residual = self.output_projection(encoded).squeeze(-1)
        weights = observed.to(dtype=step_residual.dtype)
        residual = (step_residual * weights).sum(dim=-1) / weights.sum(
            dim=-1
        ).clamp_min(1.0)
        if self.residual_limit_logit is not None:
            limit = float(self.residual_limit_logit)
            residual = limit * torch.tanh(residual / limit)
        if self.base_score_mode == "collision":
            if failure_logits.ndim != 4 or failure_logits.shape[-1] < 1:
                raise ValueError("collision-first selection requires a collision head")
            base_score = failure_logits[..., 0]
        else:
            base_score = (
                self._stable_failure_union_log_odds(failure_logits)
                if self.stable_union_log_odds
                else _DetachedFailureRankingResidual._failure_union_log_odds(
                    failure_logits
                )
            )
        return base_score.detach() + residual

    @staticmethod
    def _stable_failure_union_log_odds(failure_logits: Tensor) -> Tensor:
        """Exact independent-union log-odds without sigmoid saturation."""

        if failure_logits.ndim != 4 or failure_logits.shape[-1] < 2:
            raise ValueError("stable failure-union score requires two failure heads")
        collision = failure_logits[..., 0]
        offroad = failure_logits[..., 1]
        # For odds a=exp(z_c), b=exp(z_o), independent union odds are
        # a + b + ab.  logsumexp evaluates log(a+b+ab) without converting
        # through probabilities or clamping a saturated float32 sigmoid.
        return torch.logsumexp(
            torch.stack((collision, offroad, collision + offroad), dim=-1),
            dim=-1,
        )


class _BehaviorPhysicalFailureResidual(nn.Module):
    """Add a physically grounded temporal residual to primary failure logits.

    The preserved PCWM heads remain the base probability model.  This branch
    reverses the fit-only state normalization, reconstructs Cartesian velocity
    from speed and yaw, and encodes the resulting relative-motion sequence.
    Its zero-initialized output changes neither collision nor off-road logits
    at construction time.  It is one shared residual, not an expert router or
    a learned mixture gate.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 32,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("physical-failure hidden dimension must be positive")
        if not dilations or any(dilation <= 0 for dilation in dilations):
            raise ValueError("physical-failure dilations must be positive")
        self._state_mean: Tensor
        self._state_std: Tensor
        self.register_buffer(
            "_state_mean", torch.zeros(4, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "_state_std", torch.ones(4, dtype=torch.float32), persistent=False
        )
        self._state_normalization_ready = False
        self.feature_norm = nn.LayerNorm(5)
        self.input_projection = nn.Linear(5, hidden_dim)
        self.temporal_norms = nn.ModuleList(
            nn.LayerNorm(hidden_dim) for _ in dilations
        )
        self.temporal_blocks = nn.ModuleList(
            nn.Conv1d(
                hidden_dim,
                2 * hidden_dim,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            )
            for dilation in dilations
        )
        # The two outputs correspond exactly to collision and off-road, the
        # frozen primary failure-selection semantics.  Auxiliary failure heads
        # are deliberately left on the preserved PCWM path.
        self.output_projection = nn.Linear(hidden_dim, 2)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def set_state_normalization(
        self, state_mean: Tensor, state_std: Tensor
    ) -> None:
        mean = torch.as_tensor(
            state_mean, device=self._state_mean.device, dtype=torch.float32
        )
        std = torch.as_tensor(
            state_std, device=self._state_std.device, dtype=torch.float32
        )
        if tuple(mean.shape) != (4,) or tuple(std.shape) != (4,):
            raise ValueError("physical state normalization must have shape [4]")
        if not torch.all(torch.isfinite(mean)) or not torch.all(torch.isfinite(std)):
            raise ValueError("physical state normalization must be finite")
        if not torch.all(std > 0.0):
            raise ValueError("physical state standard deviations must be positive")
        self._state_mean.copy_(mean)
        self._state_std.copy_(std)
        self._state_normalization_ready = True

    def forward(
        self,
        attack_states: Tensor,
        attack_mask: Tensor,
        behavior_states: Tensor,
        behavior_mask: Tensor,
    ) -> Tensor:
        if attack_states.ndim != 4 or attack_states.shape[-1] != 4:
            raise ValueError(
                "physical-failure attack states must have shape [B,K,T,4]"
            )
        batch, candidates, horizon, _ = attack_states.shape
        if behavior_states.ndim != 4 or tuple(behavior_states.shape[:1]) != (batch,):
            raise ValueError(
                "physical-failure behavior states must have shape [B,P,T,4]"
            )
        planners = behavior_states.shape[1]
        if tuple(behavior_states.shape[2:]) != (horizon, 4):
            raise ValueError(
                "physical-failure behavior states must share attack horizon"
            )
        if tuple(attack_mask.shape) != (batch, candidates, horizon):
            raise ValueError("physical-failure attack mask must have shape [B,K,T]")
        if tuple(behavior_mask.shape) != (batch, planners, horizon):
            raise ValueError(
                "physical-failure behavior mask must have shape [B,P,T]"
            )
        if attack_mask.dtype != torch.bool or behavior_mask.dtype != torch.bool:
            raise TypeError("physical-failure masks must be boolean")
        if not self._state_normalization_ready:
            raise RuntimeError(
                "physical-failure residual requires fit-only state normalization"
            )

        attack_physical = attack_states.float() * self._state_std + self._state_mean
        behavior_physical = (
            behavior_states.float() * self._state_std + self._state_mean
        )
        position = (
            attack_physical[:, None, ..., :2]
            - behavior_physical[:, :, None, ..., :2]
        )
        attack_velocity = torch.stack(
            (
                attack_physical[..., 2] * torch.cos(attack_physical[..., 3]),
                attack_physical[..., 2] * torch.sin(attack_physical[..., 3]),
            ),
            dim=-1,
        )
        behavior_velocity = torch.stack(
            (
                behavior_physical[..., 2] * torch.cos(behavior_physical[..., 3]),
                behavior_physical[..., 2] * torch.sin(behavior_physical[..., 3]),
            ),
            dim=-1,
        )
        velocity = attack_velocity[:, None] - behavior_velocity[:, :, None]
        distance_squared = position.square().sum(dim=-1, keepdim=True)
        speed_squared = velocity.square().sum(dim=-1, keepdim=True)
        distance = distance_squared.clamp_min(1e-6).sqrt()
        radial_motion = (position * velocity).sum(dim=-1, keepdim=True)
        closing_speed = -radial_motion / distance
        transverse_motion = (
            position[..., :1] * velocity[..., 1:2]
            - position[..., 1:2] * velocity[..., :1]
        )
        transverse_speed = transverse_motion.abs() / distance
        time_fraction = torch.linspace(
            0.0,
            1.0,
            horizon,
            dtype=attack_physical.dtype,
            device=attack_states.device,
        ).reshape(1, 1, 1, horizon, 1)
        features = torch.cat(
            (
                torch.log1p(distance_squared),
                torch.log1p(speed_squared),
                torch.asinh(closing_speed),
                torch.asinh(transverse_speed),
                time_fraction.expand(batch, planners, candidates, horizon, 1),
            ),
            dim=-1,
        )
        observed = attack_mask[:, None] & behavior_mask[:, :, None]
        sequence = self.input_projection(self.feature_norm(features))
        flat_mask = observed.reshape(batch * planners * candidates, horizon)
        channel_mask = flat_mask[:, None].to(dtype=sequence.dtype)
        encoded = sequence.reshape(
            batch * planners * candidates, horizon, -1
        ).transpose(1, 2)
        encoded = encoded * channel_mask
        for norm, temporal_block in zip(
            self.temporal_norms, self.temporal_blocks, strict=True
        ):
            normalized = norm(encoded.transpose(1, 2)).transpose(1, 2)
            encoded = (
                encoded + F.glu(temporal_block(normalized), dim=1)
            ) * channel_mask
        encoded = encoded.transpose(1, 2).reshape(
            batch, planners, candidates, horizon, -1
        )
        step_residual = self.output_projection(encoded)
        weights = observed.unsqueeze(-1).to(dtype=step_residual.dtype)
        return (step_residual * weights).sum(dim=-2) / weights.sum(
            dim=-2
        ).clamp_min(1.0)


class _MaskedTemporalGeometryHead(nn.Module):
    """Small zero-output TCN for one semantically isolated physical head."""

    def __init__(
        self,
        feature_dim: int,
        *,
        hidden_dim: int = 32,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
    ) -> None:
        super().__init__()
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.input_projection = nn.Linear(feature_dim, hidden_dim)
        self.temporal_norms = nn.ModuleList(
            nn.LayerNorm(hidden_dim) for _ in dilations
        )
        self.temporal_blocks = nn.ModuleList(
            nn.Conv1d(
                hidden_dim,
                2 * hidden_dim,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            )
            for dilation in dilations
        )
        self.output_projection = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, features: Tensor, mask: Tensor) -> Tensor:
        if features.ndim != 5 or mask.shape != features.shape[:-1]:
            raise ValueError("geometry features/mask must align as [B,P,K,T,D]")
        batch, planners, candidates, horizon, _ = features.shape
        channel_mask = mask.reshape(batch * planners * candidates, horizon)[:, None]
        sequence = self.input_projection(self.feature_norm(features))
        encoded = sequence.reshape(
            batch * planners * candidates, horizon, -1
        ).transpose(1, 2)
        encoded = encoded * channel_mask.to(dtype=encoded.dtype)
        for norm, temporal_block in zip(
            self.temporal_norms, self.temporal_blocks, strict=True
        ):
            normalized = norm(encoded.transpose(1, 2)).transpose(1, 2)
            encoded = (
                encoded + F.glu(temporal_block(normalized), dim=1)
            ) * channel_mask.to(dtype=encoded.dtype)
        step = self.output_projection(encoded.transpose(1, 2)).squeeze(-1).reshape(
            batch, planners, candidates, horizon
        )
        weights = mask.to(dtype=step.dtype)
        return (step * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1.0)


class _BehaviorExplicitGeometryFailureResidual(nn.Module):
    """Separate OBB-collision and ego-road-clearance residuals for v24.

    Unlike v23's shared relative-motion residual, this module explicitly
    evaluates the predicted ego response against the candidate attack OBB and
    the metric drivable-area SDF.  Collision and off-road use independent
    temporal heads, preventing one failure mode from borrowing the other's
    physical feature as an undocumented shortcut.
    """

    def __init__(self) -> None:
        super().__init__()
        self._state_mean: Tensor
        self._state_std: Tensor
        self.register_buffer(
            "_state_mean", torch.zeros(4, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "_state_std", torch.ones(4, dtype=torch.float32), persistent=False
        )
        self._state_normalization_ready = False
        self.collision_head = _MaskedTemporalGeometryHead(5)
        self.offroad_head = _MaskedTemporalGeometryHead(4)

    def set_state_normalization(
        self, state_mean: Tensor, state_std: Tensor
    ) -> None:
        mean = torch.as_tensor(
            state_mean, device=self._state_mean.device, dtype=torch.float32
        )
        std = torch.as_tensor(
            state_std, device=self._state_std.device, dtype=torch.float32
        )
        if tuple(mean.shape) != (4,) or tuple(std.shape) != (4,):
            raise ValueError("explicit geometry normalization must have shape [4]")
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError("explicit geometry normalization must be finite")
        if not torch.all(std > 0.0):
            raise ValueError("explicit geometry standard deviations must be positive")
        self._state_mean.copy_(mean)
        self._state_std.copy_(std)
        self._state_normalization_ready = True

    def forward(
        self,
        predicted_ego_states: Tensor,
        ego_mask: Tensor,
        attack_states: Tensor,
        attack_mask: Tensor,
        drivable_sdf_grid: Tensor,
        drivable_grid_origin_xy: Tensor,
        drivable_grid_resolution_m: Tensor,
        drivable_geometry_valid: Tensor,
        ego_size_m: Tensor,
        attacker_size_m: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if not self._state_normalization_ready:
            raise RuntimeError(
                "explicit geometry residual requires fit-only state normalization"
            )
        if predicted_ego_states.ndim != 5 or predicted_ego_states.shape[-1] != 4:
            raise ValueError("predicted ego states must have shape [B,P,K,T,4]")
        batch, planners, candidates, horizon, _ = predicted_ego_states.shape
        if tuple(attack_states.shape) != (batch, candidates, horizon, 4):
            raise ValueError("explicit geometry attack states must have shape [B,K,T,4]")
        if tuple(ego_mask.shape) != (batch, planners, candidates, horizon):
            raise ValueError("explicit geometry ego mask has an invalid shape")
        if tuple(attack_mask.shape) != (batch, candidates, horizon):
            raise ValueError("explicit geometry attack mask has an invalid shape")
        if ego_mask.dtype != torch.bool or attack_mask.dtype != torch.bool:
            raise TypeError("explicit geometry trajectory masks must be boolean")
        if tuple(drivable_sdf_grid.shape[:1]) != (batch,):
            raise ValueError("explicit geometry SDF batch differs from trajectories")
        for value, name, shape in (
            (drivable_grid_origin_xy, "drivable_grid_origin_xy", (batch, 2)),
            (drivable_grid_resolution_m, "drivable_grid_resolution_m", (batch,)),
            (drivable_geometry_valid, "drivable_geometry_valid", (batch,)),
            (ego_size_m, "ego_size_m", (batch, 2)),
            (attacker_size_m, "attacker_size_m", (batch, 2)),
        ):
            if tuple(value.shape) != shape:
                raise ValueError(f"{name} must have shape {shape}")

        # The explicit geometry path is an auxiliary failure classifier, not a
        # second trajectory objective.  Stop gradients at its physical inputs
        # so collision/off-road supervision cannot distort the response decoder.
        # This also avoids CUDA grid_sample backward, whose implementation is
        # not deterministic under PyTorch's strict deterministic-algorithm mode.
        ego_physical = (
            predicted_ego_states.float().detach() * self._state_std + self._state_mean
        )
        attack_physical = (
            attack_states.float().detach() * self._state_std + self._state_mean
        )
        pair_mask = ego_mask & attack_mask[:, None]
        obb = aligned_obb_sat(
            ego_physical,
            attack_physical,
            ego_length=ego_size_m[:, 0],
            ego_width=ego_size_m[:, 1],
            attack_length=attacker_size_m[:, 0],
            attack_width=attacker_size_m[:, 1],
            ego_mask=ego_mask,
            attack_mask=attack_mask,
            soft_temperature=0.1,
        )
        relative_position = attack_physical[:, None, ..., :2] - ego_physical[..., :2]
        distance_squared = relative_position.square().sum(dim=-1)
        attack_velocity = torch.stack(
            (
                attack_physical[..., 2] * torch.cos(attack_physical[..., 3]),
                attack_physical[..., 2] * torch.sin(attack_physical[..., 3]),
            ),
            dim=-1,
        )
        ego_velocity = torch.stack(
            (
                ego_physical[..., 2] * torch.cos(ego_physical[..., 3]),
                ego_physical[..., 2] * torch.sin(ego_physical[..., 3]),
            ),
            dim=-1,
        )
        relative_velocity = attack_velocity[:, None] - ego_velocity
        closing_speed = -(
            relative_position * relative_velocity
        ).sum(dim=-1) / distance_squared.clamp_min(1e-6).sqrt()
        time_fraction = torch.linspace(
            0.0,
            1.0,
            horizon,
            device=ego_physical.device,
            dtype=ego_physical.dtype,
        ).reshape(1, 1, 1, horizon)
        hard_margin = torch.nan_to_num(
            obb.collision_margin.float(), neginf=-20.0, posinf=20.0
        ).clamp(-20.0, 20.0)
        soft_margin = torch.nan_to_num(
            obb.soft_collision_margin.float(), neginf=-20.0, posinf=20.0
        ).clamp(-20.0, 20.0)
        collision_features = torch.stack(
            (
                torch.tanh(hard_margin / 2.0),
                torch.tanh(soft_margin / 2.0),
                torch.log1p(distance_squared),
                torch.asinh(closing_speed),
                time_fraction.expand(batch, planners, candidates, horizon),
            ),
            dim=-1,
        )

        geometry = build_cached_drivable_sdf(
            drivable_sdf_grid.float(),
            drivable_grid_origin_xy.float(),
            drivable_grid_resolution_m.float(),
            geometry_valid=drivable_geometry_valid,
            source="pcwm_v24_explicit_metric_sdf",
        )
        road = query_sdf_footprints(
            geometry,
            ego_physical,
            length_m=ego_size_m[:, 0],
            width_m=ego_size_m[:, 1],
        )
        clearance = torch.nan_to_num(
            road.minimum_signed_distance_m.float(),
            nan=0.0,
            neginf=0.0,
            posinf=20.0,
        ).clamp(-20.0, 20.0)
        road_mask = pair_mask & road.valid
        offroad_features = torch.stack(
            (
                torch.tanh(clearance / 5.0),
                torch.sigmoid(-clearance / 0.35),
                road.valid.to(dtype=clearance.dtype),
                time_fraction.expand(batch, planners, candidates, horizon),
            ),
            dim=-1,
        )
        collision_residual = self.collision_head(collision_features, pair_mask)
        offroad_residual = self.offroad_head(offroad_features, road_mask)
        residual = torch.stack((collision_residual, offroad_residual), dim=-1)

        collision_at_step = obb.collision & pair_mask
        step_index = torch.arange(horizon, device=ego_physical.device).reshape(
            1, 1, 1, horizon
        )
        first_overlap = torch.where(
            collision_at_step,
            step_index,
            torch.full_like(step_index, horizon),
        ).amin(dim=-1)
        first_overlap = torch.where(
            first_overlap < horizon,
            first_overlap,
            torch.full_like(first_overlap, -1),
        )
        minimum_road = torch.where(
            road_mask,
            clearance,
            torch.full_like(clearance, torch.inf),
        ).amin(dim=-1)
        approximate_ttc = torch.where(
            closing_speed > 1e-3,
            (-hard_margin).clamp_min(0.0) / closing_speed.clamp_min(1e-3),
            torch.full_like(closing_speed, 30.0),
        ).clamp(0.0, 30.0)
        diagnostics = {
            "geometry_max_collision_margin_m": torch.where(
                pair_mask,
                hard_margin,
                torch.full_like(hard_margin, -torch.inf),
            ).amax(dim=-1),
            "geometry_min_ego_road_clearance_m": minimum_road,
            "geometry_min_approx_ttc_s": torch.where(
                pair_mask,
                approximate_ttc,
                torch.full_like(approximate_ttc, 30.0),
            ).amin(dim=-1),
            "geometry_first_predicted_overlap_step": first_overlap.to(
                dtype=ego_physical.dtype
            ),
            "geometry_road_query_complete": road_mask.any(dim=-1),
        }
        return residual, diagnostics


class _DetachedFailureRankingResidual(nn.Module):
    """Learn candidate ordering without pushing gradients into BCE logits.

    The base score is the exact collision/offroad union log-odds used by the
    legacy ranking loss.  A small zero-output residual is learned from the
    interaction representation.  The base score is always stop-gradient; an
    architecture may additionally detach the representation (v11) or share its
    gradient with the trunk (v12).  Probability fitting and ordering never
    fight through the failure head, and initialization remains numerically
    identical to the preserved parent ranking score.
    """

    def __init__(
        self,
        *,
        model_dim: int,
        hidden_dim: int = 32,
        detach_features: bool = True,
    ) -> None:
        super().__init__()
        if model_dim <= 0 or hidden_dim <= 0:
            raise ValueError("failure-ranking residual dimensions must be positive")
        self.feature_norm = nn.LayerNorm(model_dim)
        self.detach_features = detach_features
        self.residual = nn.Sequential(
            nn.Linear(model_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        output = self.residual[-1]
        if not isinstance(output, nn.Linear):  # pragma: no cover - construction invariant
            raise RuntimeError("failure-ranking residual has an invalid output layer")
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

    @staticmethod
    def _failure_union_log_odds(failure_logits: Tensor) -> Tensor:
        if failure_logits.ndim != 4 or failure_logits.shape[-1] < 2:
            raise ValueError("failure ranking requires failure logits [B,P,K,F>=2]")
        probability = 1.0 - torch.prod(
            1.0 - torch.sigmoid(failure_logits[..., :2]), dim=-1
        )
        epsilon = torch.finfo(probability.dtype).eps
        return torch.logit(probability.clamp(epsilon, 1.0 - epsilon))

    def forward(
        self,
        response_features: Tensor,
        future_mask: Tensor,
        failure_logits: Tensor,
    ) -> Tensor:
        if response_features.ndim != 5:
            raise ValueError("ranking response features must have shape [B,P,K,T,D]")
        if tuple(future_mask.shape) != tuple(response_features.shape[:-1]):
            raise ValueError("ranking future mask must match response features")
        if future_mask.dtype != torch.bool:
            raise TypeError("ranking future mask must be boolean")
        weights = future_mask.unsqueeze(-1).to(dtype=response_features.dtype)
        pooled = (response_features * weights).sum(dim=-2) / weights.sum(
            dim=-2
        ).clamp_min(1.0)
        base_score = self._failure_union_log_odds(failure_logits)
        ranking_features = pooled.detach() if self.detach_features else pooled
        ranking_features = self.feature_norm(ranking_features)
        adapter_input = torch.cat(
            (ranking_features, torch.tanh(base_score.detach()).unsqueeze(-1)),
            dim=-1,
        )
        return base_score.detach() + self.residual(adapter_input).squeeze(-1)


class _CandidateSetFailureRankingResidual(nn.Module):
    """Permutation-equivariant ranking residual over a planner-scene bank.

    PCWM normally scores every attack independently, even though its ranking
    objective is defined over all candidates from one planner and scene.  This
    branch projects pooled candidate responses into a small set-attention space
    before producing a zero-initialized residual over the preserved failure
    union score.  It adds no candidate-order embedding and therefore remains
    equivariant to bank permutations.
    """

    def __init__(
        self,
        *,
        model_dim: int,
        rank_dim: int = 32,
        num_heads: int = 4,
        detach_features: bool = False,
        detach_base_score: bool = True,
    ) -> None:
        super().__init__()
        if model_dim <= 0 or rank_dim <= 0 or num_heads <= 0:
            raise ValueError("candidate-set ranking dimensions must be positive")
        if rank_dim % num_heads:
            raise ValueError("candidate-set rank dimension must divide its heads")
        self.feature_norm = nn.LayerNorm(model_dim)
        self.detach_features = detach_features
        self.detach_base_score = detach_base_score
        self.local_projection = nn.Linear(model_dim, rank_dim)
        self.set_attention = nn.MultiheadAttention(
            rank_dim,
            num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.residual = nn.Sequential(
            nn.LayerNorm(rank_dim * 3),
            nn.Linear(rank_dim * 3, rank_dim),
            nn.GELU(),
            nn.Linear(rank_dim, 1),
        )
        output = self.residual[-1]
        if not isinstance(output, nn.Linear):  # pragma: no cover - construction invariant
            raise RuntimeError("candidate-set ranking has an invalid output layer")
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

    def forward(
        self,
        response_features: Tensor,
        future_mask: Tensor,
        failure_logits: Tensor,
    ) -> Tensor:
        if response_features.ndim != 5:
            raise ValueError(
                "candidate-set response features must have shape [B,P,K,T,D]"
            )
        if tuple(future_mask.shape) != tuple(response_features.shape[:-1]):
            raise ValueError("candidate-set future mask must match response features")
        if future_mask.dtype != torch.bool:
            raise TypeError("candidate-set future mask must be boolean")
        candidate_valid = future_mask.any(dim=-1)
        if bool((~candidate_valid.any(dim=-1)).any().item()):
            raise ValueError("every planner-scene set needs one valid candidate")
        weights = future_mask.unsqueeze(-1).to(dtype=response_features.dtype)
        pooled = (response_features * weights).sum(dim=-2) / weights.sum(
            dim=-2
        ).clamp_min(1.0)
        ranking_features = pooled.detach() if self.detach_features else pooled
        local = F.gelu(
            self.local_projection(self.feature_norm(ranking_features))
        )
        batch, planners, candidates, rank_dim = local.shape
        flat_local = local.reshape(batch * planners, candidates, rank_dim)
        flat_valid = candidate_valid.reshape(batch * planners, candidates)
        attended, _ = self.set_attention(
            flat_local,
            flat_local,
            flat_local,
            key_padding_mask=~flat_valid,
            need_weights=False,
        )
        attended = attended.reshape(batch, planners, candidates, rank_dim)
        comparison = torch.cat(
            (local, attended, local - attended), dim=-1
        )
        residual = self.residual(comparison).squeeze(-1)
        residual = residual.masked_fill(~candidate_valid, 0.0)
        base_score = _DetachedFailureRankingResidual._failure_union_log_odds(
            failure_logits
        )
        base = base_score.detach() if self.detach_base_score else base_score
        return base + residual


class _BehaviorRelativeFailureAdapter(nn.Module):
    """Bounded task-specific residual for collision/offroad prediction.

    The shared decoder remains untouched.  A small bilinear bottleneck combines
    its scene-conditioned response sequence with time-aligned relative motion
    between the candidate attacker and the planner's attack-independent probe.
    Only the two primary failure logits receive the resulting residual.
    """

    def __init__(
        self,
        *,
        model_dim: int,
        rank: int = 16,
        invariant_geometry: bool = False,
        staged_trust_gate: bool = False,
    ) -> None:
        super().__init__()
        if model_dim <= 0 or rank <= 0:
            raise ValueError("relative-failure adapter dimensions must be positive")
        self.invariant_geometry = invariant_geometry
        feature_dim = 5 if invariant_geometry else 7
        self.response_norm = nn.LayerNorm(model_dim)
        self.relative_norm = nn.LayerNorm(feature_dim)
        self.response_projection = nn.Linear(model_dim, rank, bias=False)
        self.relative_projection = nn.Linear(feature_dim, rank, bias=False)
        self.output = nn.Linear(rank, 2)
        # Preserve the complete parent function exactly.  The bounded output
        # also prevents a small task-specific branch from producing arbitrarily
        # large held-out logit corrections.
        self.trust_gate: nn.Parameter | None
        if staged_trust_gate:
            # The randomly initialized expert gives the zero trust gate a
            # useful first-step gradient, while the gate makes its effective
            # residual exactly zero at construction.
            nn.init.zeros_(self.output.bias)
            self.trust_gate = nn.Parameter(torch.zeros(2))
        else:
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)
            self.trust_gate = None

    def forward(
        self,
        response_features: Tensor,
        attack_states: Tensor,
        attack_mask: Tensor,
        behavior_states: Tensor,
        behavior_mask: Tensor,
    ) -> Tensor:
        batch, planners, candidates, horizon, model_dim = response_features.shape
        if tuple(attack_states.shape) != (batch, candidates, horizon, 4):
            raise ValueError("failure-adapter attack states must have shape [B,K,T,4]")
        if tuple(behavior_states.shape) != (batch, planners, horizon, 4):
            raise ValueError(
                "failure-adapter behavior states must have shape [B,P,T,4]"
            )
        if tuple(attack_mask.shape) != (batch, candidates, horizon):
            raise ValueError("failure-adapter attack mask must have shape [B,K,T]")
        if tuple(behavior_mask.shape) != (batch, planners, horizon):
            raise ValueError("failure-adapter behavior mask must have shape [B,P,T]")
        if attack_mask.dtype != torch.bool or behavior_mask.dtype != torch.bool:
            raise TypeError("failure-adapter masks must be boolean")
        observed = attack_mask[:, None] & behavior_mask[:, :, None]
        if bool((~observed.any(dim=-1)).any().item()):
            raise ValueError("every failure-adapter pair needs an overlapping timestep")

        relative = attack_states[:, None] - behavior_states[:, :, None]
        relative_position = relative[..., :2]
        relative_velocity = relative[..., 2:]
        distance_squared = relative_position.square().sum(dim=-1, keepdim=True)
        speed_squared = relative_velocity.square().sum(dim=-1, keepdim=True)
        radial_motion = (relative_position * relative_velocity).sum(
            dim=-1, keepdim=True
        )
        if self.invariant_geometry:
            distance = distance_squared.clamp_min(1e-6).sqrt()
            closing_speed = -radial_motion / distance
            transverse_speed = (
                relative_position[..., :1] * relative_velocity[..., 1:2]
                - relative_position[..., 1:2] * relative_velocity[..., :1]
            ).abs() / distance
            time_fraction = torch.linspace(
                0.0,
                1.0,
                horizon,
                dtype=relative.dtype,
                device=relative.device,
            ).reshape(1, 1, 1, horizon, 1)
            features = torch.cat(
                (
                    torch.log1p(distance_squared),
                    torch.log1p(speed_squared),
                    torch.asinh(closing_speed),
                    torch.asinh(transverse_speed),
                    time_fraction.expand(batch, planners, candidates, horizon, 1),
                ),
                dim=-1,
            )
        else:
            features = torch.cat(
                (relative, distance_squared, speed_squared, radial_motion), dim=-1
            )
        response_rank = torch.tanh(
            self.response_projection(self.response_norm(response_features))
        )
        relative_rank = torch.tanh(
            self.relative_projection(self.relative_norm(features))
        )
        interaction = response_rank * relative_rank
        weights = observed.unsqueeze(-1).to(dtype=interaction.dtype)
        pooled = (interaction * weights).sum(dim=-2) / weights.sum(dim=-2).clamp_min(
            1.0
        )
        residual = torch.tanh(self.output(pooled))
        if self.trust_gate is not None:
            residual = torch.tanh(self.trust_gate) * residual
        return 0.5 * residual


class _BehaviorRelativeCollisionLogitFusion(nn.Module):
    """Low-capacity collision-logit residual from relative trajectory geometry."""

    def __init__(self) -> None:
        super().__init__()
        # The four pooled features are already stabilized below.  A single
        # affine residual deliberately limits capacity after the v4 shared
        # residual improved BCE but degraded candidate ranking.
        self.projection = nn.Linear(4, 1)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(
        self,
        attack_states: Tensor,
        attack_mask: Tensor,
        behavior_states: Tensor,
        behavior_mask: Tensor,
    ) -> Tensor:
        batch, candidates, horizon, state_dim = attack_states.shape
        if state_dim != 4:
            raise ValueError("relative-collision attack states must end in four features")
        planners = behavior_states.shape[1]
        if tuple(behavior_states.shape) != (batch, planners, horizon, 4):
            raise ValueError(
                "relative-collision behavior states must have shape [B,P,T,4]"
            )
        if tuple(attack_mask.shape) != (batch, candidates, horizon):
            raise ValueError("relative-collision attack mask must have shape [B,K,T]")
        if tuple(behavior_mask.shape) != (batch, planners, horizon):
            raise ValueError("relative-collision behavior mask must have shape [B,P,T]")
        if attack_mask.dtype != torch.bool or behavior_mask.dtype != torch.bool:
            raise TypeError("relative-collision masks must be boolean")
        observed = attack_mask[:, None] & behavior_mask[:, :, None]
        if bool((~observed.any(dim=-1)).any().item()):
            raise ValueError("every relative-collision pair needs an overlapping timestep")
        relative = attack_states[:, None] - behavior_states[:, :, None]
        position = relative[..., :2]
        velocity = relative[..., 2:]
        distance_squared = position.square().sum(dim=-1)
        speed_squared = velocity.square().sum(dim=-1)
        closing_speed = -(position * velocity).sum(dim=-1) / distance_squared.clamp_min(
            1e-6
        ).sqrt()
        infinity = torch.full_like(distance_squared, torch.inf)
        negative_infinity = torch.full_like(closing_speed, -torch.inf)
        masked_distance = torch.where(observed, distance_squared, infinity)
        minimum_distance, time_index = masked_distance.min(dim=-1)
        minimum_speed = torch.where(observed, speed_squared, infinity).min(dim=-1).values
        maximum_closing = torch.where(
            observed, closing_speed, negative_infinity
        ).max(dim=-1).values
        time_fraction = time_index.to(dtype=attack_states.dtype) / max(horizon - 1, 1)
        features = torch.stack(
            (
                torch.log1p(minimum_distance),
                torch.asinh(maximum_closing),
                torch.log1p(minimum_speed),
                time_fraction,
            ),
            dim=-1,
        )
        return self.projection(features).squeeze(-1)


class _BehaviorRelativeCollisionHazardFusion(nn.Module):
    """Time-resolved nonlinear collision-logit residual with bounded capacity."""

    def __init__(self, *, hidden_dim: int = 32) -> None:
        super().__init__()
        self.hazard = nn.Sequential(
            nn.Linear(7, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        output = self.hazard[-1]
        if not isinstance(output, nn.Linear):  # pragma: no cover - construction invariant
            raise RuntimeError("relative-collision hazard has an invalid output layer")
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

    def forward(
        self,
        attack_states: Tensor,
        attack_mask: Tensor,
        behavior_states: Tensor,
        behavior_mask: Tensor,
    ) -> Tensor:
        batch, candidates, horizon, state_dim = attack_states.shape
        if state_dim != 4:
            raise ValueError("relative-collision attack states must end in four features")
        planners = behavior_states.shape[1]
        if tuple(behavior_states.shape) != (batch, planners, horizon, 4):
            raise ValueError(
                "relative-collision behavior states must have shape [B,P,T,4]"
            )
        if tuple(attack_mask.shape) != (batch, candidates, horizon):
            raise ValueError("relative-collision attack mask must have shape [B,K,T]")
        if tuple(behavior_mask.shape) != (batch, planners, horizon):
            raise ValueError("relative-collision behavior mask must have shape [B,P,T]")
        if attack_mask.dtype != torch.bool or behavior_mask.dtype != torch.bool:
            raise TypeError("relative-collision masks must be boolean")
        observed = attack_mask[:, None] & behavior_mask[:, :, None]
        if bool((~observed.any(dim=-1)).any().item()):
            raise ValueError("every relative-collision pair needs an overlapping timestep")
        relative = attack_states[:, None] - behavior_states[:, :, None]
        position = relative[..., :2]
        velocity = relative[..., 2:]
        distance_squared = position.square().sum(dim=-1, keepdim=True)
        speed_squared = velocity.square().sum(dim=-1, keepdim=True)
        closing_speed = -(position * velocity).sum(dim=-1, keepdim=True) / (
            distance_squared.clamp_min(1e-6).sqrt()
        )
        features = torch.cat(
            (
                relative,
                torch.log1p(distance_squared),
                torch.log1p(speed_squared),
                torch.asinh(closing_speed),
            ),
            dim=-1,
        )
        step_hazard = self.hazard(features).squeeze(-1)
        weights = observed.to(dtype=step_hazard.dtype)
        return (step_hazard * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(
            1.0
        )


class _InteractionDecoder(nn.Module):
    def __init__(
        self,
        *,
        num_planners: int,
        horizon: int,
        state_dim: int,
        model_dim: int,
        num_heads: int,
        feedforward_dim: int,
        num_layers: int,
        dropout: float,
        behavior_interaction_fusion: str,
    ) -> None:
        super().__init__()
        if behavior_interaction_fusion not in _BEHAVIOR_INTERACTION_FUSIONS:
            raise ValueError("unsupported planner behavior interaction fusion")
        self.behavior_interaction_fusion = behavior_interaction_fusion
        self.planner_embedding = nn.Embedding(num_planners, model_dim)
        self.future_position_embedding = nn.Parameter(torch.empty(1, 1, 1, horizon, model_dim))
        layer = nn.TransformerDecoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.behavior_cross_attention: _BehaviorCrossAttentionFusion | None
        if (
            behavior_interaction_fusion
            == "behavior_additive_cross_attention_gated_v2"
        ):
            # The architecture extension must not perturb initialization of
            # any parameter inherited from the additive parent.  Constructing
            # an extra module would otherwise advance the CPU RNG and change
            # the decoder norm and all downstream heads under the same seed.
            # fork_rng restores the caller's RNG state after initializing only
            # the new residual branch.
            with torch.random.fork_rng(devices=[]):
                self.behavior_cross_attention = _BehaviorCrossAttentionFusion(
                    model_dim=model_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    preserve_additive_at_initialization=True,
                )
        elif behavior_interaction_fusion == "behavior_cross_attention_gated_v1":
            self.behavior_cross_attention = _BehaviorCrossAttentionFusion(
                model_dim=model_dim,
                num_heads=num_heads,
                dropout=dropout,
                preserve_additive_at_initialization=False,
            )
        else:
            self.behavior_cross_attention = None
        self.behavior_temporal_residual: _BehaviorTemporalResidualFusion | None
        if behavior_interaction_fusion == "behavior_temporal_residual_gated_v3":
            self.behavior_temporal_residual = _BehaviorTemporalResidualFusion(
                horizon=horizon,
                model_dim=model_dim,
            )
        else:
            self.behavior_temporal_residual = None
        self.behavior_relative_dynamics: _BehaviorRelativeDynamicsFusion | None
        if behavior_interaction_fusion in {
            "behavior_relative_dynamics_gated_v4",
            "behavior_relative_dynamics_low_rank_gated_v7",
            "behavior_invariant_relative_dynamics_low_rank_gated_v10",
            "behavior_invariant_relative_dynamics_decoupled_rank_v11",
            "behavior_invariant_relative_dynamics_multitask_rank_v12",
            "behavior_invariant_relative_dynamics_candidate_set_rank_v13",
            "behavior_invariant_relative_dynamics_candidate_set_residual_rank_v14",
            "behavior_relative_geometry_rate_low_rank_v15",
            "behavior_multiscale_relative_geometry_low_rank_v16",
            "behavior_spatiotemporal_pair_transformer_v17",
            "behavior_invariant_relational_tcn_v18",
            "behavior_invariant_temporal_selection_v19",
            "behavior_physical_temporal_selection_v20",
            "behavior_physical_optimizer_isolated_temporal_selection_v21",
            "behavior_physical_failure_residual_temporal_selection_v22",
            "behavior_stable_union_physical_failure_residual_temporal_selection_v23",
            "behavior_explicit_geometry_failure_temporal_selection_v24",
            "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
            "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
            "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
            "behavior_nominal_residual_collision_first_utility_temporal_selection_v31",
        }:
            # Keep every inherited parameter and the caller RNG identical to
            # the additive parent.  Only this zero-output residual is new.
            with torch.random.fork_rng(devices=[]):
                self.behavior_relative_dynamics = _BehaviorRelativeDynamicsFusion(
                    model_dim=model_dim,
                    hidden_dim=(
                        32
                        if behavior_interaction_fusion
                        in {
                            "behavior_relative_dynamics_low_rank_gated_v7",
                            "behavior_invariant_relative_dynamics_low_rank_gated_v10",
                            "behavior_invariant_relative_dynamics_decoupled_rank_v11",
                            "behavior_invariant_relative_dynamics_multitask_rank_v12",
                            "behavior_invariant_relative_dynamics_candidate_set_rank_v13",
                            "behavior_invariant_relative_dynamics_candidate_set_residual_rank_v14",
                            "behavior_relative_geometry_rate_low_rank_v15",
                            "behavior_multiscale_relative_geometry_low_rank_v16",
                            "behavior_spatiotemporal_pair_transformer_v17",
                            "behavior_invariant_relational_tcn_v18",
                            "behavior_invariant_temporal_selection_v19",
                            "behavior_physical_temporal_selection_v20",
                            "behavior_physical_optimizer_isolated_temporal_selection_v21",
                            "behavior_physical_failure_residual_temporal_selection_v22",
                            "behavior_stable_union_physical_failure_residual_temporal_selection_v23",
                            "behavior_explicit_geometry_failure_temporal_selection_v24",
                            "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
                            "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
                            "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
                            "behavior_nominal_residual_collision_first_utility_temporal_selection_v31",
                        }
                        else None
                    ),
                    invariant_geometry=(
                        behavior_interaction_fusion
                        in {
                            "behavior_invariant_relative_dynamics_low_rank_gated_v10",
                            "behavior_invariant_relative_dynamics_decoupled_rank_v11",
                            "behavior_invariant_relative_dynamics_multitask_rank_v12",
                            "behavior_invariant_relative_dynamics_candidate_set_rank_v13",
                            "behavior_invariant_relative_dynamics_candidate_set_residual_rank_v14",
                            "behavior_relative_geometry_rate_low_rank_v15",
                            "behavior_multiscale_relative_geometry_low_rank_v16",
                            "behavior_spatiotemporal_pair_transformer_v17",
                            "behavior_invariant_relational_tcn_v18",
                            "behavior_invariant_temporal_selection_v19",
                            "behavior_physical_temporal_selection_v20",
                            "behavior_physical_optimizer_isolated_temporal_selection_v21",
                            "behavior_physical_failure_residual_temporal_selection_v22",
                            "behavior_stable_union_physical_failure_residual_temporal_selection_v23",
                            "behavior_explicit_geometry_failure_temporal_selection_v24",
                            "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
                            "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
                            "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
                            "behavior_nominal_residual_collision_first_utility_temporal_selection_v31",
                        }
                    ),
                    geometry_rate_features=(
                        behavior_interaction_fusion
                        == "behavior_relative_geometry_rate_low_rank_v15"
                    ),
                    multiscale_geometry=(
                        behavior_interaction_fusion
                        == "behavior_multiscale_relative_geometry_low_rank_v16"
                    ),
                )
        else:
            self.behavior_relative_dynamics = None
        self.behavior_pair_interaction: _BehaviorSpatiotemporalPairFusion | None
        if (
            behavior_interaction_fusion
            == "behavior_spatiotemporal_pair_transformer_v17"
        ):
            # This is a second residual on top of the preserved v10 branch.
            # Isolate its initialization so every inherited tensor remains
            # identical to v10 under the same external seed.
            with torch.random.fork_rng(devices=[]):
                self.behavior_pair_interaction = (
                    _BehaviorSpatiotemporalPairFusion(
                        horizon=horizon,
                        state_dim=state_dim,
                        model_dim=model_dim,
                        dropout=dropout,
                    )
                )
        else:
            self.behavior_pair_interaction = None
        self.behavior_relational_tcn: (
            _BehaviorInvariantRelationalTCNFusion | None
        )
        if behavior_interaction_fusion == "behavior_invariant_relational_tcn_v18":
            with torch.random.fork_rng(devices=[]):
                self.behavior_relational_tcn = (
                    _BehaviorInvariantRelationalTCNFusion(model_dim=model_dim)
                )
        else:
            self.behavior_relational_tcn = None
        self.norm = nn.LayerNorm(model_dim)
        nn.init.normal_(self.future_position_embedding, std=0.02)

    def forward(
        self,
        attack_features: Tensor,
        attack_states: Tensor,
        attack_mask: Tensor,
        planner_ids: Tensor,
        scene_memory: Tensor,
        scene_global: Tensor,
        scene_padding_mask: Tensor,
        planner_behavior_context: Tensor | None = None,
        planner_behavior_mask: Tensor | None = None,
        planner_behavior_probe: Tensor | None = None,
        *,
        use_planner_id: bool = True,
    ) -> Tensor:
        batch_size, num_candidates, horizon, model_dim = attack_features.shape
        num_planners = planner_ids.shape[1]
        if not use_planner_id and planner_behavior_context is None:
            raise ValueError(
                "planner_behavior_context is required when use_planner_id=False"
            )
        planner_features = (
            self.planner_embedding(planner_ids)
            if use_planner_id
            else attack_features.new_zeros(batch_size, num_planners, model_dim)
        )
        if planner_behavior_context is None:
            behavior_features = None
        else:
            expected_context = (batch_size, num_planners, horizon, model_dim)
            if tuple(planner_behavior_context.shape) != expected_context:
                raise ValueError(
                    "planner_behavior_context must have shape "
                    f"{expected_context}, got {tuple(planner_behavior_context.shape)}"
                )
            if not planner_behavior_context.is_floating_point():
                raise TypeError("planner_behavior_context must be floating point")
            if planner_behavior_context.device != attack_features.device:
                raise ValueError(
                    "planner_behavior_context and interaction tensors must share a device"
                )
            if not torch.all(torch.isfinite(planner_behavior_context)):
                raise ValueError("planner_behavior_context contains NaN or infinity")
            behavior_features = planner_behavior_context.to(dtype=attack_features.dtype)
            if planner_behavior_mask is None:
                behavior_mask = torch.ones(
                    batch_size,
                    num_planners,
                    horizon,
                    dtype=torch.bool,
                    device=attack_features.device,
                )
            else:
                if tuple(planner_behavior_mask.shape) != (
                    batch_size,
                    num_planners,
                    horizon,
                ):
                    raise ValueError("planner_behavior_mask must have shape [B,P,T]")
                if planner_behavior_mask.dtype != torch.bool:
                    raise TypeError("planner_behavior_mask must have boolean dtype")
                if planner_behavior_mask.device != attack_features.device:
                    raise ValueError(
                        "planner_behavior_mask and interaction tensors must share a device"
                    )
                behavior_mask = planner_behavior_mask
        tokens = (
            attack_features[:, None]
            + planner_features[:, :, None, None]
            + scene_global[:, None, None, None]
            + self.future_position_embedding
        )
        if (
            behavior_features is not None
            and self.behavior_interaction_fusion
            in {
                "legacy_additive",
                "behavior_additive_cross_attention_gated_v2",
                "behavior_temporal_residual_gated_v3",
                "behavior_relative_dynamics_gated_v4",
                "behavior_relative_collision_logit_gated_v5",
                "behavior_relative_collision_hazard_gated_v6",
                "behavior_relative_dynamics_low_rank_gated_v7",
                "behavior_relative_failure_adapter_gated_v8",
                "behavior_invariant_failure_adapter_gated_v9",
                "behavior_invariant_relative_dynamics_low_rank_gated_v10",
                "behavior_invariant_relative_dynamics_decoupled_rank_v11",
                "behavior_invariant_relative_dynamics_multitask_rank_v12",
                "behavior_invariant_relative_dynamics_candidate_set_rank_v13",
                "behavior_invariant_relative_dynamics_candidate_set_residual_rank_v14",
                "behavior_relative_geometry_rate_low_rank_v15",
                "behavior_multiscale_relative_geometry_low_rank_v16",
                "behavior_spatiotemporal_pair_transformer_v17",
                "behavior_invariant_relational_tcn_v18",
                "behavior_invariant_temporal_selection_v19",
                "behavior_physical_temporal_selection_v20",
                "behavior_physical_optimizer_isolated_temporal_selection_v21",
                "behavior_physical_failure_residual_temporal_selection_v22",
                "behavior_stable_union_physical_failure_residual_temporal_selection_v23",
                "behavior_explicit_geometry_failure_temporal_selection_v24",
                "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
                "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
                "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
                "behavior_nominal_residual_collision_first_utility_temporal_selection_v31",
            }
        ):
            tokens = tokens + behavior_features[:, :, None]
        tokens = tokens.expand(batch_size, num_planners, num_candidates, horizon, model_dim)
        if self.behavior_cross_attention is not None and behavior_features is not None:
            tokens = self.behavior_cross_attention(
                tokens,
                behavior_features,
                behavior_mask,
            )
        if self.behavior_temporal_residual is not None and behavior_features is not None:
            tokens = self.behavior_temporal_residual(
                tokens,
                behavior_features,
                behavior_mask,
            )
        if self.behavior_relative_dynamics is not None:
            if behavior_features is None or planner_behavior_probe is None:
                raise ValueError(
                    "relative-dynamics fusion requires planner behavior context and probe"
                )
            tokens = self.behavior_relative_dynamics(
                tokens,
                attack_states,
                attack_mask,
                planner_behavior_probe,
                behavior_mask,
            )
        if self.behavior_pair_interaction is not None:
            if planner_behavior_probe is None:
                raise ValueError(
                    "spatiotemporal-pair fusion requires planner behavior probe"
                )
            tokens = self.behavior_pair_interaction(
                tokens,
                attack_states,
                attack_mask,
                planner_behavior_probe,
                behavior_mask,
            )
        if self.behavior_relational_tcn is not None:
            if planner_behavior_probe is None:
                raise ValueError("relational-TCN fusion requires planner behavior probe")
            tokens = self.behavior_relational_tcn(
                tokens,
                attack_states,
                attack_mask,
                planner_behavior_probe,
                behavior_mask,
            )
        expanded_mask = attack_mask[:, None].expand(
            batch_size, num_planners, num_candidates, horizon
        )
        flat_tokens = tokens.reshape(batch_size * num_planners * num_candidates, horizon, model_dim)
        flat_mask = expanded_mask.reshape(batch_size * num_planners * num_candidates, horizon)
        memory_length = scene_memory.shape[1]
        memory = scene_memory[:, None, None].expand(
            batch_size,
            num_planners,
            num_candidates,
            memory_length,
            model_dim,
        )
        memory = memory.reshape(
            batch_size * num_planners * num_candidates, memory_length, model_dim
        )
        memory_mask = scene_padding_mask[:, None, None].expand(
            batch_size, num_planners, num_candidates, memory_length
        )
        memory_mask = memory_mask.reshape(batch_size * num_planners * num_candidates, memory_length)
        decoded = self.norm(
            self.decoder(
                flat_tokens,
                memory,
                tgt_key_padding_mask=~flat_mask,
                memory_key_padding_mask=memory_mask,
            )
        )
        decoded = decoded.masked_fill(~flat_mask.unsqueeze(-1), 0.0)
        return decoded.reshape(batch_size, num_planners, num_candidates, horizon, model_dim)


class _PredictionHeads(nn.Module):
    def __init__(
        self,
        *,
        model_dim: int,
        trajectory_dim: int,
        num_failure_types: int,
        novelty_dim: int,
        min_log_variance: float,
        max_log_variance: float,
    ) -> None:
        super().__init__()
        self.min_log_variance = min_log_variance
        self.max_log_variance = max_log_variance
        self.ego_mean = nn.Linear(model_dim, trajectory_dim)
        self.ego_log_variance = nn.Linear(model_dim, trajectory_dim)
        self.failure = nn.Linear(model_dim, num_failure_types)
        self.failure_hazard = nn.Linear(model_dim, 1)
        self.novelty = nn.Linear(model_dim, novelty_dim)
        nn.init.zeros_(self.ego_log_variance.weight)
        nn.init.constant_(self.ego_log_variance.bias, -4.0)

    def forward(self, features: Tensor, future_mask: Tensor) -> dict[str, Tensor]:
        # features [B,P,K,T,D], future_mask [B,P,K,T]
        weights = future_mask.unsqueeze(-1).to(dtype=features.dtype)
        pooled = (features * weights).sum(dim=-2) / weights.sum(dim=-2).clamp_min(1.0)
        log_variance = self.ego_log_variance(features).clamp(
            self.min_log_variance, self.max_log_variance
        )
        hazard_logits = self.failure_hazard(features).squeeze(-1)
        novelty = F.normalize(self.novelty(pooled), dim=-1, eps=1e-8)
        return {
            "ego_mean": self.ego_mean(features),
            "ego_logvar": log_variance,
            "failure_logits": self.failure(pooled),
            "failure_hazard": torch.sigmoid(hazard_logits),
            "failure_hazard_logits": hazard_logits,
            "novelty_embedding": novelty,
            # Frozen PCWM interaction representation used by optional
            # downstream outcome descriptors. Exposing it adds no parameters
            # and does not change any existing checkpoint tensor.
            "interaction_embedding": pooled,
            "interaction_sequence": features,
        }


class _NominalEgoHead(nn.Module):
    """Attack-independent ego intent decoded only from the scene token."""

    def __init__(
        self,
        *,
        horizon: int,
        model_dim: int,
        trajectory_dim: int,
        feedforward_dim: int,
        dropout: float,
        min_log_variance: float,
        max_log_variance: float,
    ) -> None:
        super().__init__()
        self.min_log_variance = min_log_variance
        self.max_log_variance = max_log_variance
        self.future_position_tokens = nn.Parameter(torch.empty(1, horizon, model_dim))
        self.decoder = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, feedforward_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, model_dim),
        )
        self.output_norm = nn.LayerNorm(model_dim)
        self.mean = nn.Linear(model_dim, trajectory_dim)
        self.log_variance = nn.Linear(model_dim, trajectory_dim)
        nn.init.normal_(self.future_position_tokens, std=0.02)
        nn.init.zeros_(self.log_variance.weight)
        nn.init.constant_(self.log_variance.bias, -4.0)

    def forward(self, scene_global: Tensor) -> dict[str, Tensor]:
        tokens = scene_global[:, None] + self.future_position_tokens
        features = self.output_norm(tokens + self.decoder(tokens))
        return {
            "nominal_ego_mean": self.mean(features),
            "nominal_ego_logvar": self.log_variance(features).clamp(
                self.min_log_variance, self.max_log_variance
            ),
        }


class PlannerConditionedWorldModel(VersionedCheckpointMixin, nn.Module):
    """Structured world model for ranking neighboring-vehicle test candidates.

    The public API separates :meth:`encode_scene` from
    :meth:`predict_from_scene`; callers can therefore cache the former and rank
    any number of candidate batches without repeating scene attention.
    """

    CHECKPOINT_MODEL_TYPE = "planner_conditioned_world"
    CHECKPOINT_MODEL_VERSION = "4.0.0"

    def __init__(
        self,
        *,
        history_steps: int = 11,
        horizon: int = 30,
        state_dim: int = 4,
        map_dim: int = 2,
        trajectory_dim: int = 4,
        num_planners: int = 3,
        num_failure_types: int = 5,
        novelty_dim: int = 32,
        model_dim: int = 128,
        num_heads: int = 4,
        feedforward_dim: int = 256,
        temporal_layers: int = 1,
        map_layers: int = 1,
        scene_layers: int = 2,
        attack_layers: int = 2,
        interaction_layers: int = 2,
        max_map_points: int = 256,
        dropout: float = 0.1,
        min_log_variance: float = -10.0,
        max_log_variance: float = 5.0,
        default_candidate_chunk_size: int | None = 256,
        use_drivable_sdf: bool = True,
        drivable_sdf_distance_scale_m: float = 10.0,
        drivable_sdf_token_grid: tuple[int, int] = (4, 6),
        behavior_interaction_fusion: str = "legacy_additive",
        device_map: Mapping[str, torch.device | str] | None = None,
    ) -> None:
        super().__init__()
        positive_dimensions = {
            "history_steps": history_steps,
            "horizon": horizon,
            "state_dim": state_dim,
            "map_dim": map_dim,
            "trajectory_dim": trajectory_dim,
            "num_planners": num_planners,
            "num_failure_types": num_failure_types,
            "novelty_dim": novelty_dim,
            "model_dim": model_dim,
            "num_heads": num_heads,
            "feedforward_dim": feedforward_dim,
            "temporal_layers": temporal_layers,
            "map_layers": map_layers,
            "scene_layers": scene_layers,
            "attack_layers": attack_layers,
            "interaction_layers": interaction_layers,
            "max_map_points": max_map_points,
        }
        invalid = [name for name, value in positive_dimensions.items() if value <= 0]
        if invalid:
            raise ValueError(f"dimensions/layer counts must be positive: {invalid}")
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if min_log_variance >= max_log_variance:
            raise ValueError("min_log_variance must be smaller than max_log_variance")
        if default_candidate_chunk_size is not None and default_candidate_chunk_size <= 0:
            raise ValueError("default_candidate_chunk_size must be positive or None")
        if not isinstance(use_drivable_sdf, bool):
            raise TypeError("use_drivable_sdf must be boolean")
        if (
            isinstance(drivable_sdf_distance_scale_m, bool)
            or not isinstance(drivable_sdf_distance_scale_m, (int, float))
            or not math.isfinite(float(drivable_sdf_distance_scale_m))
            or float(drivable_sdf_distance_scale_m) <= 0.0
        ):
            raise ValueError("drivable_sdf_distance_scale_m must be finite and positive")
        if (
            not isinstance(drivable_sdf_token_grid, tuple)
            or len(drivable_sdf_token_grid) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in drivable_sdf_token_grid
            )
        ):
            raise ValueError("drivable_sdf_token_grid must contain two positive integers")
        if behavior_interaction_fusion not in _BEHAVIOR_INTERACTION_FUSIONS:
            raise ValueError(
                "behavior_interaction_fusion must be one of "
                f"{_BEHAVIOR_INTERACTION_FUSIONS}"
            )

        self.history_steps = history_steps
        self.horizon = horizon
        self.state_dim = state_dim
        self.map_dim = map_dim
        self.trajectory_dim = trajectory_dim
        self.num_planners = num_planners
        self.num_failure_types = num_failure_types
        self.novelty_dim = novelty_dim
        self.model_dim = model_dim
        self.max_map_points = max_map_points
        self.default_candidate_chunk_size = default_candidate_chunk_size
        self.use_drivable_sdf = use_drivable_sdf
        self.drivable_sdf_distance_scale_m = float(drivable_sdf_distance_scale_m)
        self.drivable_sdf_token_grid = drivable_sdf_token_grid
        self.behavior_interaction_fusion = behavior_interaction_fusion

        self.scene_backbone = _SceneBackbone(
            state_dim=state_dim,
            map_dim=map_dim,
            history_steps=history_steps,
            max_map_points=max_map_points,
            model_dim=model_dim,
            num_heads=num_heads,
            feedforward_dim=feedforward_dim,
            temporal_layers=temporal_layers,
            map_layers=map_layers,
            scene_layers=scene_layers,
            dropout=dropout,
            use_drivable_sdf=use_drivable_sdf,
            drivable_sdf_distance_scale_m=drivable_sdf_distance_scale_m,
            drivable_sdf_token_grid=drivable_sdf_token_grid,
        )
        self.attack_encoder = _AttackEncoder(
            trajectory_dim=trajectory_dim,
            horizon=horizon,
            model_dim=model_dim,
            num_heads=num_heads,
            feedforward_dim=feedforward_dim,
            num_layers=attack_layers,
            dropout=dropout,
        )
        self.interaction_decoder = _InteractionDecoder(
            num_planners=num_planners,
            horizon=horizon,
            state_dim=trajectory_dim,
            model_dim=model_dim,
            num_heads=num_heads,
            feedforward_dim=feedforward_dim,
            num_layers=interaction_layers,
            dropout=dropout,
            behavior_interaction_fusion=behavior_interaction_fusion,
        )
        self.prediction_heads = _PredictionHeads(
            model_dim=model_dim,
            trajectory_dim=trajectory_dim,
            num_failure_types=num_failure_types,
            novelty_dim=novelty_dim,
            min_log_variance=min_log_variance,
            max_log_variance=max_log_variance,
        )
        self.behavior_nominal_response_residual = behavior_interaction_fusion in {
            "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
            "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
            "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
            "behavior_nominal_residual_collision_first_utility_temporal_selection_v31",
        }
        self.behavior_geometry_anchored_selection = behavior_interaction_fusion in {
            "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
            "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
        }
        self.behavior_geometry_selection_correction_scale = (
            3.0
            if behavior_interaction_fusion
            == "behavior_nominal_residual_geometry_amplified_temporal_selection_v27"
            else 0.0
        )
        if self.behavior_nominal_response_residual:
            # v25 predicts the attack-induced response delta around the actual
            # planner-specific nominal probe.  A zero head therefore starts at
            # the observed nominal response instead of an arbitrary absolute
            # trajectory, which is the intended cross-planner inductive bias.
            nn.init.zeros_(self.prediction_heads.ego_mean.weight)
            nn.init.zeros_(self.prediction_heads.ego_mean.bias)
        self.nominal_head = _NominalEgoHead(
            horizon=horizon,
            model_dim=model_dim,
            trajectory_dim=trajectory_dim,
            feedforward_dim=feedforward_dim,
            dropout=dropout,
            min_log_variance=min_log_variance,
            max_log_variance=max_log_variance,
        )
        self.behavior_relative_failure_adapter: (
            _BehaviorRelativeFailureAdapter | None
        )
        if behavior_interaction_fusion in {
            "behavior_relative_failure_adapter_gated_v8",
            "behavior_invariant_failure_adapter_gated_v9",
        }:
            with torch.random.fork_rng(devices=[]):
                self.behavior_relative_failure_adapter = (
                    _BehaviorRelativeFailureAdapter(
                        model_dim=model_dim,
                        invariant_geometry=(
                            behavior_interaction_fusion
                            == "behavior_invariant_failure_adapter_gated_v9"
                        ),
                        staged_trust_gate=(
                            behavior_interaction_fusion
                            == "behavior_invariant_failure_adapter_gated_v9"
                        ),
                    )
                )
        else:
            self.behavior_relative_failure_adapter = None
        self.behavior_failure_ranking_residual: (
            _DetachedFailureRankingResidual | None
        )
        if behavior_interaction_fusion in {
            "behavior_invariant_relative_dynamics_decoupled_rank_v11",
            "behavior_invariant_relative_dynamics_multitask_rank_v12",
        }:
            # This zero-output branch must not advance initialization of any
            # inherited parameter or perturb the parent ranking score.
            with torch.random.fork_rng(devices=[]):
                self.behavior_failure_ranking_residual = (
                    _DetachedFailureRankingResidual(
                        model_dim=model_dim,
                        detach_features=(
                            behavior_interaction_fusion
                            == "behavior_invariant_relative_dynamics_decoupled_rank_v11"
                        ),
                    )
                )
        else:
            self.behavior_failure_ranking_residual = None
        self.behavior_candidate_set_ranking_residual: (
            _CandidateSetFailureRankingResidual | None
        )
        if behavior_interaction_fusion in {
            "behavior_invariant_relative_dynamics_candidate_set_rank_v13",
            "behavior_invariant_relative_dynamics_candidate_set_residual_rank_v14",
        }:
            with torch.random.fork_rng(devices=[]):
                self.behavior_candidate_set_ranking_residual = (
                    _CandidateSetFailureRankingResidual(
                        model_dim=model_dim,
                        detach_features=(
                            behavior_interaction_fusion
                            == "behavior_invariant_relative_dynamics_candidate_set_residual_rank_v14"
                        ),
                        detach_base_score=(
                            behavior_interaction_fusion
                            == "behavior_invariant_relative_dynamics_candidate_set_rank_v13"
                        ),
                    )
                )
        else:
            self.behavior_candidate_set_ranking_residual = None
        self.behavior_temporal_selection_residual: (
            _BehaviorInvariantTemporalSelectionResidual | None
        )
        if behavior_interaction_fusion in {
            "behavior_invariant_temporal_selection_v19",
            "behavior_physical_temporal_selection_v20",
            "behavior_physical_optimizer_isolated_temporal_selection_v21",
            "behavior_physical_failure_residual_temporal_selection_v22",
            "behavior_stable_union_physical_failure_residual_temporal_selection_v23",
            "behavior_explicit_geometry_failure_temporal_selection_v24",
            "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
            "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
            "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
            "behavior_nominal_residual_collision_first_utility_temporal_selection_v31",
        }:
            # Preserve every v10 parameter at identical initialization.  This
            # is an independent ranking path, not another interaction fusion.
            with torch.random.fork_rng(devices=[]):
                self.behavior_temporal_selection_residual = (
                    _BehaviorInvariantTemporalSelectionResidual(
                        physical_state_geometry=(
                            behavior_interaction_fusion
                            in {
                                "behavior_physical_temporal_selection_v20",
                                "behavior_physical_optimizer_isolated_temporal_selection_v21",
                                "behavior_physical_failure_residual_temporal_selection_v22",
                                "behavior_stable_union_physical_failure_residual_temporal_selection_v23",
                                "behavior_explicit_geometry_failure_temporal_selection_v24",
                                "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
                                "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
                                "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
                                "behavior_nominal_residual_collision_first_utility_temporal_selection_v31",
                            }
                        ),
                        stable_union_log_odds=(
                            behavior_interaction_fusion
                            in {
                                "behavior_stable_union_physical_failure_residual_temporal_selection_v23",
                                "behavior_explicit_geometry_failure_temporal_selection_v24",
                                "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
                                "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
                                "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
                                "behavior_nominal_residual_collision_first_utility_temporal_selection_v31",
                            }
                        ),
                        base_score_mode=(
                            "collision"
                            if behavior_interaction_fusion
                            == "behavior_nominal_residual_collision_first_utility_temporal_selection_v31"
                            else "failure_union"
                        ),
                        residual_limit_logit=(
                            2.0
                            if behavior_interaction_fusion
                            == "behavior_nominal_residual_collision_first_utility_temporal_selection_v31"
                            else None
                        ),
                    )
                )
        else:
            self.behavior_temporal_selection_residual = None
        self.behavior_physical_failure_residual: (
            _BehaviorPhysicalFailureResidual | None
        )
        if behavior_interaction_fusion in {
            "behavior_physical_failure_residual_temporal_selection_v22",
            "behavior_stable_union_physical_failure_residual_temporal_selection_v23",
            "behavior_explicit_geometry_failure_temporal_selection_v24",
            "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
            "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
            "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
            "behavior_nominal_residual_collision_first_utility_temporal_selection_v31",
        }:
            # Add one zero-output physical probability residual while keeping
            # every inherited v21 tensor at identical initialization.
            with torch.random.fork_rng(devices=[]):
                self.behavior_physical_failure_residual = (
                    _BehaviorPhysicalFailureResidual()
                )
        else:
            self.behavior_physical_failure_residual = None
        self.behavior_explicit_geometry_failure_residual: (
            _BehaviorExplicitGeometryFailureResidual | None
        )
        if behavior_interaction_fusion in {
            "behavior_explicit_geometry_failure_temporal_selection_v24",
            "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
            "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
            "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
        }:
            # v24 is additive and zero-output at initialization, preserving
            # every v23 prediction before the new geometry branch is trained.
            with torch.random.fork_rng(devices=[]):
                self.behavior_explicit_geometry_failure_residual = (
                    _BehaviorExplicitGeometryFailureResidual()
                )
        else:
            self.behavior_explicit_geometry_failure_residual = None
        self.behavior_relative_collision_logit: (
            _BehaviorRelativeCollisionLogitFusion | None
        )
        if behavior_interaction_fusion == "behavior_relative_collision_logit_gated_v5":
            with torch.random.fork_rng(devices=[]):
                self.behavior_relative_collision_logit = (
                    _BehaviorRelativeCollisionLogitFusion()
                )
        else:
            self.behavior_relative_collision_logit = None
        self.behavior_relative_collision_hazard: (
            _BehaviorRelativeCollisionHazardFusion | None
        )
        if behavior_interaction_fusion == "behavior_relative_collision_hazard_gated_v6":
            with torch.random.fork_rng(devices=[]):
                self.behavior_relative_collision_hazard = (
                    _BehaviorRelativeCollisionHazardFusion()
                )
        else:
            self.behavior_relative_collision_hazard = None
        self._device_map: dict[str, torch.device] = {}
        if device_map is not None:
            self.set_device_map(device_map)

    @property
    def device_map(self) -> dict[str, torch.device]:
        """Return the explicit logical-stage placement, if configured."""
        return dict(self._device_map)

    def set_physical_state_normalization(
        self, state_mean: Tensor, state_std: Tensor
    ) -> None:
        """Bind fit-only state statistics to the v20 physical ranking branch."""

        selection = self.behavior_temporal_selection_residual
        risk = self.behavior_physical_failure_residual
        geometry = self.behavior_explicit_geometry_failure_residual
        if self.behavior_interaction_fusion in {
            "behavior_physical_temporal_selection_v20",
            "behavior_physical_optimizer_isolated_temporal_selection_v21",
        }:
            if selection is None or not selection.physical_state_geometry:
                raise RuntimeError("physical temporal-selection branch disappeared")
            selection.set_state_normalization(state_mean, state_std)
            return
        if self.behavior_interaction_fusion in {
            "behavior_physical_failure_residual_temporal_selection_v22",
            "behavior_stable_union_physical_failure_residual_temporal_selection_v23",
            "behavior_explicit_geometry_failure_temporal_selection_v24",
            "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
            "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
            "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
            "behavior_nominal_residual_collision_first_utility_temporal_selection_v31",
        }:
            if (
                selection is None
                or not selection.physical_state_geometry
                or risk is None
            ):
                raise RuntimeError("v22 physical branches disappeared")
            selection.set_state_normalization(state_mean, state_std)
            risk.set_state_normalization(state_mean, state_std)
            if self.behavior_interaction_fusion in {
                "behavior_explicit_geometry_failure_temporal_selection_v24",
                "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
                "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
                "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
            }:
                if geometry is None:
                    raise RuntimeError("v24 explicit geometry branch disappeared")
                geometry.set_state_normalization(state_mean, state_std)
            return
        raise ValueError("physical state normalization is unsupported by this fusion")

    def set_device_map(
        self, device_map: Mapping[str, torch.device | str]
    ) -> PlannerConditionedWorldModel:
        """Place logical stages without importing a distributed framework.

        Supported keys are ``scene``, ``attack``, ``interaction``, and
        ``heads``.  Partial maps are valid; unspecified stages remain where
        they currently reside.  Call this after any whole-model ``to(...)``.
        """
        unknown = set(device_map).difference(_DEVICE_STAGES)
        if unknown:
            raise ValueError(
                f"unknown device_map stages {sorted(unknown)}; expected {_DEVICE_STAGES}"
            )
        modules = {
            "scene": self.scene_backbone,
            "attack": self.attack_encoder,
            "interaction": self.interaction_decoder,
            "heads": self.prediction_heads,
        }
        for stage, value in device_map.items():
            device = torch.device(value)
            modules[stage].to(device=device)
            if stage == "heads":
                self.nominal_head.to(device=device)
                if self.behavior_relative_collision_logit is not None:
                    self.behavior_relative_collision_logit.to(device=device)
                if self.behavior_relative_collision_hazard is not None:
                    self.behavior_relative_collision_hazard.to(device=device)
                if self.behavior_relative_failure_adapter is not None:
                    self.behavior_relative_failure_adapter.to(device=device)
                if self.behavior_failure_ranking_residual is not None:
                    self.behavior_failure_ranking_residual.to(device=device)
                if self.behavior_candidate_set_ranking_residual is not None:
                    self.behavior_candidate_set_ranking_residual.to(device=device)
                if self.behavior_temporal_selection_residual is not None:
                    self.behavior_temporal_selection_residual.to(device=device)
                if self.behavior_physical_failure_residual is not None:
                    self.behavior_physical_failure_residual.to(device=device)
                if self.behavior_explicit_geometry_failure_residual is not None:
                    self.behavior_explicit_geometry_failure_residual.to(device=device)
            self._device_map[stage] = device
        return self

    def _validate_scene_inputs(
        self,
        ego_history: Tensor,
        attacker_history: Tensor,
        neighbor_history: Tensor,
        map_context: Tensor,
    ) -> tuple[int, int, int]:
        _validate_float_tensor(ego_history, "ego_history", 3)
        _validate_float_tensor(attacker_history, "attacker_history", 3)
        _validate_float_tensor(neighbor_history, "neighbor_history", 4)
        _validate_float_tensor(map_context, "map_context", 3)
        batch_size = ego_history.shape[0]
        expected_agent = (batch_size, self.history_steps, self.state_dim)
        if tuple(ego_history.shape) != expected_agent:
            raise ValueError(
                f"ego_history must have shape {expected_agent}, got {tuple(ego_history.shape)}"
            )
        if tuple(attacker_history.shape) != expected_agent:
            raise ValueError(
                "attacker_history must have shape "
                f"{expected_agent}, got {tuple(attacker_history.shape)}"
            )
        num_neighbors = neighbor_history.shape[1]
        expected_neighbors = (
            batch_size,
            num_neighbors,
            self.history_steps,
            self.state_dim,
        )
        if tuple(neighbor_history.shape) != expected_neighbors:
            raise ValueError(
                "neighbor_history must have shape "
                f"{expected_neighbors}, got {tuple(neighbor_history.shape)}"
            )
        num_map_points = map_context.shape[1]
        if num_map_points <= 0 or num_map_points > self.max_map_points:
            raise ValueError(f"map_context must contain 1..{self.max_map_points} points")
        expected_map = (batch_size, num_map_points, self.map_dim)
        if tuple(map_context.shape) != expected_map:
            raise ValueError(
                f"map_context must have shape {expected_map}, got {tuple(map_context.shape)}"
            )
        tensors = (attacker_history, neighbor_history, map_context)
        if any(tensor.device != ego_history.device for tensor in tensors):
            raise ValueError("all structured scene tensors must share a device")
        if any(tensor.dtype != ego_history.dtype for tensor in tensors):
            raise ValueError("all structured scene tensors must share a dtype")
        return batch_size, num_neighbors, num_map_points

    def encode_scene(
        self,
        ego_history: Tensor,
        attacker_history: Tensor,
        neighbor_history: Tensor,
        map_context: Tensor,
        *,
        ego_history_mask: Tensor | None = None,
        attacker_history_mask: Tensor | None = None,
        neighbor_history_mask: Tensor | None = None,
        map_mask: Tensor | None = None,
        drivable_sdf_grid: Tensor | None = None,
        drivable_geometry_valid: Tensor | None = None,
        drivable_grid_origin_xy: Tensor | None = None,
        drivable_grid_resolution_m: Tensor | None = None,
        drivable_metric_metadata_valid: Tensor | None = None,
        ego_size_m: Tensor | None = None,
        ego_size_valid: Tensor | None = None,
        attacker_size_m: Tensor | None = None,
        attacker_size_valid: Tensor | None = None,
    ) -> SceneEncoding:
        """Encode one scene batch once for reuse across candidate batches."""
        batch_size, num_neighbors, num_map_points = self._validate_scene_inputs(
            ego_history, attacker_history, neighbor_history, map_context
        )
        ego_mask = _checked_mask(
            ego_history_mask,
            (batch_size, self.history_steps),
            ego_history,
            "ego_history_mask",
        )
        attacker_mask = _checked_mask(
            attacker_history_mask,
            (batch_size, self.history_steps),
            attacker_history,
            "attacker_history_mask",
        )
        neighbor_mask = _checked_mask(
            neighbor_history_mask,
            (batch_size, num_neighbors, self.history_steps),
            neighbor_history,
            "neighbor_history_mask",
        )
        checked_map_mask = _checked_mask(
            map_mask,
            (batch_size, num_map_points),
            map_context,
            "map_mask",
        )
        if not torch.all(ego_mask.any(dim=-1)):
            raise ValueError("every ego history must contain at least one valid step")
        if not torch.all(attacker_mask.any(dim=-1)):
            raise ValueError("every attacker history must contain at least one valid step")

        checked_sdf: Tensor | None = None
        checked_drivable_valid: Tensor | None = None
        if not self.use_drivable_sdf:
            if drivable_sdf_grid is not None or drivable_geometry_valid is not None:
                raise ValueError(
                    "model was constructed with use_drivable_sdf=False but SDF input was supplied"
                )
        else:
            if drivable_sdf_grid is None or drivable_geometry_valid is None:
                raise ValueError(
                    "drivable_sdf_grid and drivable_geometry_valid are required when "
                    "use_drivable_sdf=True"
                )
            _validate_float_tensor(drivable_sdf_grid, "drivable_sdf_grid", 3)
            if (
                drivable_sdf_grid.shape[0] != batch_size
                or min(drivable_sdf_grid.shape[1:]) <= 0
            ):
                raise ValueError("drivable_sdf_grid must have shape [B,H,W] with H,W > 0")
            if drivable_sdf_grid.device != ego_history.device:
                raise ValueError("drivable_sdf_grid and scene tensors must share a device")
            if drivable_sdf_grid.dtype != ego_history.dtype:
                raise ValueError("drivable_sdf_grid and scene tensors must share a dtype")
            if not torch.all(torch.isfinite(drivable_sdf_grid)):
                raise ValueError("drivable_sdf_grid contains NaN or infinity")
            if not isinstance(drivable_geometry_valid, Tensor):
                raise TypeError("drivable_geometry_valid must be a torch.Tensor")
            if tuple(drivable_geometry_valid.shape) != (batch_size,):
                raise ValueError("drivable_geometry_valid must have shape [B]")
            if drivable_geometry_valid.dtype != torch.bool:
                raise TypeError("drivable_geometry_valid must have boolean dtype")
            if drivable_geometry_valid.device != ego_history.device:
                raise ValueError(
                    "drivable_geometry_valid and scene tensors must share a device"
                )
            if not torch.all(drivable_geometry_valid):
                raise ValueError(
                    "invalid drivable geometry is rejected in SDF-enabled PCWM"
                )
            checked_sdf = drivable_sdf_grid
            checked_drivable_valid = drivable_geometry_valid

        explicit_geometry = self.behavior_interaction_fusion in {
            "behavior_explicit_geometry_failure_temporal_selection_v24",
            "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
            "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
            "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
        }
        metric_values = {
            "drivable_grid_origin_xy": drivable_grid_origin_xy,
            "drivable_grid_resolution_m": drivable_grid_resolution_m,
            "drivable_metric_metadata_valid": drivable_metric_metadata_valid,
            "ego_size_m": ego_size_m,
            "ego_size_valid": ego_size_valid,
            "attacker_size_m": attacker_size_m,
            "attacker_size_valid": attacker_size_valid,
        }
        if explicit_geometry and any(value is None for value in metric_values.values()):
            missing = sorted(
                name for name, value in metric_values.items() if value is None
            )
            raise ValueError(
                "v24 explicit geometry requires metric SDF and vehicle dimensions: "
                f"{missing}"
            )
        if any(value is not None for value in metric_values.values()):
            if any(value is None for value in metric_values.values()):
                raise ValueError("partial explicit geometry metadata is not allowed")
            float_values = {
                "drivable_grid_origin_xy": (
                    drivable_grid_origin_xy,
                    (batch_size, 2),
                ),
                "drivable_grid_resolution_m": (
                    drivable_grid_resolution_m,
                    (batch_size,),
                ),
                "ego_size_m": (ego_size_m, (batch_size, 2)),
                "attacker_size_m": (attacker_size_m, (batch_size, 2)),
            }
            for name, (value, shape) in float_values.items():
                if not isinstance(value, Tensor) or not value.is_floating_point():
                    raise TypeError(f"{name} must be a floating-point tensor")
                if tuple(value.shape) != shape:
                    raise ValueError(f"{name} must have shape {shape}")
                if value.device != ego_history.device or not torch.isfinite(value).all():
                    raise ValueError(f"{name} must be finite and share the scene device")
            if not torch.all(drivable_grid_resolution_m > 0.0):  # type: ignore[operator]
                raise ValueError("drivable_grid_resolution_m must be positive")
            if not torch.all(ego_size_m > 0.0) or not torch.all(  # type: ignore[operator]
                attacker_size_m > 0.0  # type: ignore[operator]
            ):
                raise ValueError("vehicle dimensions must be positive")
            for name, value in {
                "drivable_metric_metadata_valid": drivable_metric_metadata_valid,
                "ego_size_valid": ego_size_valid,
                "attacker_size_valid": attacker_size_valid,
            }.items():
                if not isinstance(value, Tensor) or value.dtype != torch.bool:
                    raise TypeError(f"{name} must be a boolean tensor")
                if tuple(value.shape) != (batch_size,) or value.device != ego_history.device:
                    raise ValueError(f"{name} must have shape [B] on the scene device")
                if explicit_geometry and not torch.all(value):
                    raise ValueError(f"v24 rejects invalid {name}")

        device = _module_device(self.scene_backbone)
        encoded = self.scene_backbone(
            ego_history.to(device=device),
            attacker_history.to(device=device),
            neighbor_history.to(device=device),
            map_context.to(device=device),
            ego_mask.to(device=device),
            attacker_mask.to(device=device),
            neighbor_mask.to(device=device),
            checked_map_mask.to(device=device),
            None if checked_sdf is None else checked_sdf.to(device=device),
            (
                None
                if checked_drivable_valid is None
                else checked_drivable_valid.to(device=device)
            ),
        )
        if not explicit_geometry:
            return encoded
        return SceneEncoding(
            memory=encoded.memory,
            global_token=encoded.global_token,
            padding_mask=encoded.padding_mask,
            drivable_sdf_grid=checked_sdf.to(device=device),  # type: ignore[union-attr]
            drivable_grid_origin_xy=drivable_grid_origin_xy.to(  # type: ignore[union-attr]
                device=device
            ),
            drivable_grid_resolution_m=drivable_grid_resolution_m.to(  # type: ignore[union-attr]
                device=device
            ),
            drivable_geometry_valid=checked_drivable_valid.to(  # type: ignore[union-attr]
                device=device
            ),
            ego_size_m=ego_size_m.to(device=device),  # type: ignore[union-attr]
            attacker_size_m=attacker_size_m.to(device=device),  # type: ignore[union-attr]
        )

    def _validate_scene_encoding(self, scene: SceneEncoding) -> None:
        if not isinstance(scene, SceneEncoding):
            raise TypeError("scene must be a SceneEncoding returned by encode_scene")
        if scene.memory.ndim != 3 or scene.memory.shape[-1] != self.model_dim:
            raise ValueError(f"scene.memory must have shape [B,L,{self.model_dim}]")
        expected_global = (scene.memory.shape[0], self.model_dim)
        if tuple(scene.global_token.shape) != expected_global:
            raise ValueError(f"scene.global_token must have shape {expected_global}")
        if tuple(scene.padding_mask.shape) != tuple(scene.memory.shape[:2]):
            raise ValueError("scene.padding_mask must match scene.memory [B,L]")
        if scene.padding_mask.dtype != torch.bool:
            raise TypeError("scene.padding_mask must have boolean dtype")
        if (
            scene.global_token.device != scene.memory.device
            or scene.padding_mask.device != scene.memory.device
        ):
            raise ValueError("SceneEncoding tensors must share a device")
        if scene.global_token.dtype != scene.memory.dtype:
            raise ValueError("SceneEncoding floating tensors must share a dtype")
        if self.behavior_interaction_fusion in {
            "behavior_explicit_geometry_failure_temporal_selection_v24",
            "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
            "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
            "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
        }:
            required = {
                "drivable_sdf_grid": scene.drivable_sdf_grid,
                "drivable_grid_origin_xy": scene.drivable_grid_origin_xy,
                "drivable_grid_resolution_m": scene.drivable_grid_resolution_m,
                "drivable_geometry_valid": scene.drivable_geometry_valid,
                "ego_size_m": scene.ego_size_m,
                "attacker_size_m": scene.attacker_size_m,
            }
            if any(value is None for value in required.values()):
                raise ValueError("v24 SceneEncoding lacks explicit metric geometry")

    def _prepare_planner_ids(self, planner_ids: Tensor, batch_size: int) -> Tensor:
        if not isinstance(planner_ids, Tensor):
            raise TypeError("planner_ids must be a torch.Tensor")
        if planner_ids.dtype not in _INTEGER_DTYPES:
            raise TypeError("planner_ids must have an integer dtype")
        if planner_ids.ndim == 1:
            if planner_ids.numel() == 0:
                raise ValueError("planner_ids must contain at least one planner")
            planner_ids = planner_ids[None].expand(batch_size, -1)
        elif planner_ids.ndim == 2:
            if planner_ids.shape[0] != batch_size or planner_ids.shape[1] == 0:
                raise ValueError(f"planner_ids must have shape [P] or [{batch_size},P]")
        else:
            raise ValueError(
                f"planner_ids must have rank 1 or 2, got shape {tuple(planner_ids.shape)}"
            )
        if torch.any(planner_ids < 0) or torch.any(planner_ids >= self.num_planners):
            raise ValueError(f"planner_ids must be in [0, {self.num_planners - 1}]")
        return planner_ids.to(dtype=torch.long)

    def _validate_candidates(
        self,
        scene: SceneEncoding,
        attack_candidates: Tensor,
        attack_mask: Tensor | None,
    ) -> Tensor:
        _validate_float_tensor(attack_candidates, "attack_candidates", 4)
        batch_size, num_candidates = attack_candidates.shape[:2]
        expected = (
            scene.batch_size,
            num_candidates,
            self.horizon,
            self.trajectory_dim,
        )
        if num_candidates <= 0 or tuple(attack_candidates.shape) != expected:
            raise ValueError(
                f"attack_candidates must have shape {expected} with K > 0, "
                f"got {tuple(attack_candidates.shape)}"
            )
        checked = _checked_mask(
            attack_mask,
            (batch_size, num_candidates, self.horizon),
            attack_candidates,
            "attack_mask",
        )
        if not torch.all(checked.any(dim=-1)):
            raise ValueError("every attack candidate must contain at least one valid step")
        return checked

    def predict_from_scene(
        self,
        scene: SceneEncoding,
        attack_candidates: Tensor,
        planner_ids: Tensor | None,
        *,
        planner_behavior_context: Tensor | None = None,
        planner_behavior_mask: Tensor | None = None,
        planner_behavior_probe: Tensor | None = None,
        use_planner_id: bool = True,
        attack_mask: Tensor | None = None,
        candidate_chunk_size: int | None = None,
    ) -> dict[str, Tensor]:
        """Predict responses for candidate chunks using one cached scene encoding."""
        self._validate_scene_encoding(scene)
        checked_attack_mask = self._validate_candidates(scene, attack_candidates, attack_mask)
        if planner_ids is None:
            if use_planner_id or planner_behavior_context is None:
                raise ValueError(
                    "planner_ids may be omitted only for context-only behavior conditioning"
                )
            if (
                planner_behavior_context.ndim != 4
                or planner_behavior_context.shape[0] != scene.batch_size
            ):
                raise ValueError(
                    "planner_behavior_context must have shape [B,P,T,D] when planner_ids is omitted"
                )
            planner_ids = torch.zeros(
                scene.batch_size,
                planner_behavior_context.shape[1],
                dtype=torch.long,
                device=attack_candidates.device,
            )
        planner_ids = self._prepare_planner_ids(planner_ids, scene.batch_size)
        num_candidates = attack_candidates.shape[1]
        chunk_size = (
            self.default_candidate_chunk_size
            if candidate_chunk_size is None
            else candidate_chunk_size
        )
        if chunk_size is None:
            chunk_size = num_candidates
        if not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("candidate_chunk_size must be a positive integer or None")
        if (
            self.behavior_candidate_set_ranking_residual is not None
            and chunk_size < num_candidates
        ):
            raise ValueError(
                "candidate-set ranking requires one complete planner-scene bank"
            )

        interaction_device = _module_device(self.interaction_decoder)
        scene_memory = scene.memory.to(device=interaction_device)
        scene_global = scene.global_token.to(device=interaction_device)
        scene_padding = scene.padding_mask.to(device=interaction_device)
        prepared_planners = planner_ids.to(device=interaction_device)
        prepared_behavior_context: Tensor | None = None
        prepared_behavior_mask: Tensor | None = None
        prepared_behavior_probe: Tensor | None = None
        if planner_behavior_context is not None:
            if not isinstance(planner_behavior_context, Tensor):
                raise TypeError("planner_behavior_context must be a torch.Tensor")
            expected_context = (
                scene.batch_size,
                prepared_planners.shape[1],
                self.horizon,
                self.model_dim,
            )
            if tuple(planner_behavior_context.shape) != expected_context:
                raise ValueError(
                    "planner_behavior_context must have shape "
                    f"{expected_context}, got {tuple(planner_behavior_context.shape)}"
                )
            if not planner_behavior_context.is_floating_point():
                raise TypeError("planner_behavior_context must be floating point")
            if not torch.all(torch.isfinite(planner_behavior_context)):
                raise ValueError("planner_behavior_context contains NaN or infinity")
            prepared_behavior_context = planner_behavior_context.to(
                device=interaction_device,
                dtype=_module_dtype(self.interaction_decoder),
            )
            if planner_behavior_mask is not None:
                if not isinstance(planner_behavior_mask, Tensor):
                    raise TypeError("planner_behavior_mask must be a torch.Tensor")
                if tuple(planner_behavior_mask.shape) != expected_context[:-1]:
                    raise ValueError("planner_behavior_mask must have shape [B,P,T]")
                if planner_behavior_mask.dtype != torch.bool:
                    raise TypeError("planner_behavior_mask must have boolean dtype")
                if planner_behavior_mask.device != planner_behavior_context.device:
                    raise ValueError(
                        "planner_behavior_mask and planner_behavior_context must share a device"
                    )
                prepared_behavior_mask = planner_behavior_mask.to(
                    device=interaction_device
                )
        elif planner_behavior_mask is not None:
            raise ValueError("planner_behavior_mask requires planner_behavior_context")
        if planner_behavior_probe is not None:
            if not isinstance(planner_behavior_probe, Tensor):
                raise TypeError("planner_behavior_probe must be a torch.Tensor")
            expected_probe = (
                scene.batch_size,
                prepared_planners.shape[1],
                self.horizon,
                self.trajectory_dim,
            )
            if tuple(planner_behavior_probe.shape) != expected_probe:
                raise ValueError(
                    "planner_behavior_probe must have shape "
                    f"{expected_probe}, got {tuple(planner_behavior_probe.shape)}"
                )
            if not planner_behavior_probe.is_floating_point():
                raise TypeError("planner_behavior_probe must be floating point")
            if not torch.all(torch.isfinite(planner_behavior_probe)):
                raise ValueError("planner_behavior_probe contains NaN or infinity")
            prepared_behavior_probe = planner_behavior_probe.to(
                device=interaction_device,
                dtype=_module_dtype(self.interaction_decoder),
            )
        if self.behavior_interaction_fusion in {
            "behavior_relative_dynamics_gated_v4",
            "behavior_relative_collision_logit_gated_v5",
            "behavior_relative_collision_hazard_gated_v6",
            "behavior_relative_dynamics_low_rank_gated_v7",
            "behavior_relative_failure_adapter_gated_v8",
            "behavior_invariant_failure_adapter_gated_v9",
            "behavior_invariant_relative_dynamics_low_rank_gated_v10",
            "behavior_invariant_relative_dynamics_decoupled_rank_v11",
            "behavior_invariant_relative_dynamics_multitask_rank_v12",
            "behavior_invariant_relative_dynamics_candidate_set_rank_v13",
            "behavior_invariant_relative_dynamics_candidate_set_residual_rank_v14",
            "behavior_relative_geometry_rate_low_rank_v15",
            "behavior_multiscale_relative_geometry_low_rank_v16",
            "behavior_spatiotemporal_pair_transformer_v17",
            "behavior_invariant_relational_tcn_v18",
            "behavior_invariant_temporal_selection_v19",
            "behavior_physical_temporal_selection_v20",
            "behavior_physical_optimizer_isolated_temporal_selection_v21",
            "behavior_physical_failure_residual_temporal_selection_v22",
            "behavior_stable_union_physical_failure_residual_temporal_selection_v23",
            "behavior_nominal_residual_collision_first_utility_temporal_selection_v31",
        } and prepared_behavior_probe is None:
            raise ValueError("relative-behavior fusion requires planner_behavior_probe")
        attack_device = _module_device(self.attack_encoder)
        heads_device = _module_device(self.prediction_heads)

        chunks: dict[str, list[Tensor]] = {}
        for start in range(0, num_candidates, chunk_size):
            stop = min(start + chunk_size, num_candidates)
            candidates = attack_candidates[:, start:stop].to(
                device=attack_device, dtype=_module_dtype(self.attack_encoder)
            )
            mask = checked_attack_mask[:, start:stop].to(device=attack_device)
            attack_features = self.attack_encoder(candidates, mask)
            interaction_mask = mask.to(device=interaction_device)
            response_features = self.interaction_decoder(
                attack_features.to(device=interaction_device),
                candidates.to(
                    device=interaction_device,
                    dtype=_module_dtype(self.interaction_decoder),
                ),
                interaction_mask,
                prepared_planners,
                scene_memory,
                scene_global,
                scene_padding,
                prepared_behavior_context,
                prepared_behavior_mask,
                prepared_behavior_probe,
                use_planner_id=use_planner_id,
            )
            head_mask = interaction_mask[:, None].expand(
                scene.batch_size,
                prepared_planners.shape[1],
                stop - start,
                self.horizon,
            )
            output = self.prediction_heads(
                response_features.to(device=heads_device),
                head_mask.to(device=heads_device),
            )
            if self.behavior_nominal_response_residual:
                if prepared_behavior_probe is None:  # pragma: no cover - guarded above
                    raise RuntimeError("nominal-response residual lacks behavior probe")
                probe_mask = (
                    prepared_behavior_mask
                    if prepared_behavior_mask is not None
                    else torch.ones(
                        scene.batch_size,
                        prepared_planners.shape[1],
                        self.horizon,
                        dtype=torch.bool,
                        device=heads_device,
                    )
                ).to(device=heads_device)
                nominal_anchor = prepared_behavior_probe.to(
                    device=heads_device,
                    dtype=output["ego_mean"].dtype,
                )
                nominal_anchor = nominal_anchor.masked_fill(
                    ~probe_mask.unsqueeze(-1), 0.0
                )
                output["ego_response_delta_mean"] = output["ego_mean"]
                output["ego_mean"] = (
                    output["ego_mean"] + nominal_anchor[:, :, None]
                )
            if self.behavior_relative_failure_adapter is not None:
                if prepared_behavior_probe is None:  # pragma: no cover - guarded above
                    raise RuntimeError("relative-failure behavior probe disappeared")
                primary_residual = self.behavior_relative_failure_adapter(
                    response_features.to(
                        device=heads_device,
                        dtype=_module_dtype(self.behavior_relative_failure_adapter),
                    ),
                    candidates.to(
                        device=heads_device,
                        dtype=_module_dtype(self.behavior_relative_failure_adapter),
                    ),
                    mask.to(device=heads_device),
                    prepared_behavior_probe.to(
                        device=heads_device,
                        dtype=_module_dtype(self.behavior_relative_failure_adapter),
                    ),
                    (
                        prepared_behavior_mask.to(device=heads_device)
                        if prepared_behavior_mask is not None
                        else torch.ones(
                            scene.batch_size,
                            prepared_planners.shape[1],
                            self.horizon,
                            dtype=torch.bool,
                            device=heads_device,
                        )
                    ),
                )
                if output["failure_logits"].shape[-1] < 2:
                    raise RuntimeError("relative-failure adapter requires two failure heads")
                failure_residual = F.pad(
                    primary_residual,
                    (0, output["failure_logits"].shape[-1] - 2),
                )
                output["failure_logits"] = output["failure_logits"] + failure_residual
            relative_collision_module = (
                self.behavior_relative_collision_logit
                if self.behavior_relative_collision_logit is not None
                else self.behavior_relative_collision_hazard
            )
            if relative_collision_module is not None:
                if prepared_behavior_probe is None:  # pragma: no cover - guarded above
                    raise RuntimeError("relative-collision behavior probe disappeared")
                collision_residual = relative_collision_module(
                    candidates.to(
                        device=heads_device,
                        dtype=_module_dtype(relative_collision_module),
                    ),
                    mask.to(device=heads_device),
                    prepared_behavior_probe.to(
                        device=heads_device,
                        dtype=_module_dtype(relative_collision_module),
                    ),
                    (
                        prepared_behavior_mask.to(device=heads_device)
                        if prepared_behavior_mask is not None
                        else torch.ones(
                            scene.batch_size,
                            prepared_planners.shape[1],
                            self.horizon,
                            dtype=torch.bool,
                            device=heads_device,
                        )
                    ),
                )
                failure_residual = torch.zeros_like(output["failure_logits"])
                failure_residual[..., 0] = collision_residual
                output["failure_logits"] = (
                    output["failure_logits"] + failure_residual
                )
            if self.behavior_physical_failure_residual is not None:
                if prepared_behavior_probe is None:  # pragma: no cover - guarded above
                    raise RuntimeError("physical-failure behavior probe disappeared")
                primary_residual = self.behavior_physical_failure_residual(
                    candidates.to(
                        device=heads_device,
                        dtype=_module_dtype(self.behavior_physical_failure_residual),
                    ),
                    mask.to(device=heads_device),
                    prepared_behavior_probe.to(
                        device=heads_device,
                        dtype=_module_dtype(self.behavior_physical_failure_residual),
                    ),
                    (
                        prepared_behavior_mask.to(device=heads_device)
                        if prepared_behavior_mask is not None
                        else torch.ones(
                            scene.batch_size,
                            prepared_planners.shape[1],
                            self.horizon,
                            dtype=torch.bool,
                            device=heads_device,
                        )
                    ),
                )
                if output["failure_logits"].shape[-1] < 2:
                    raise RuntimeError("physical-failure residual requires two heads")
                output["failure_logits"] = output["failure_logits"] + F.pad(
                    primary_residual,
                    (0, output["failure_logits"].shape[-1] - 2),
                )
            # v26 keeps probability logits fully geometry-aware, but anchors
            # fixed-budget ranking to the stable v23-equivalent path before
            # the explicit OBB/SDF residual.  The later assignment to
            # output["failure_logits"] is out-of-place, so this tensor remains
            # an immutable autograd reference to the pre-geometry logits.
            selection_anchor_failure_logits = (
                output["failure_logits"]
                if self.behavior_geometry_anchored_selection
                else None
            )
            if self.behavior_explicit_geometry_failure_residual is not None:
                metric_values = (
                    scene.drivable_sdf_grid,
                    scene.drivable_grid_origin_xy,
                    scene.drivable_grid_resolution_m,
                    scene.drivable_geometry_valid,
                    scene.ego_size_m,
                    scene.attacker_size_m,
                )
                if any(value is None for value in metric_values):  # pragma: no cover
                    raise RuntimeError("v24 explicit geometry disappeared")
                geometry_residual, geometry_diagnostics = (
                    self.behavior_explicit_geometry_failure_residual(
                        output["ego_mean"].to(
                            device=heads_device,
                            dtype=_module_dtype(
                                self.behavior_explicit_geometry_failure_residual
                            ),
                        ),
                        head_mask.to(device=heads_device),
                        candidates.to(
                            device=heads_device,
                            dtype=_module_dtype(
                                self.behavior_explicit_geometry_failure_residual
                            ),
                        ),
                        mask.to(device=heads_device),
                        scene.drivable_sdf_grid.to(device=heads_device),  # type: ignore[union-attr]
                        scene.drivable_grid_origin_xy.to(  # type: ignore[union-attr]
                            device=heads_device
                        ),
                        scene.drivable_grid_resolution_m.to(  # type: ignore[union-attr]
                            device=heads_device
                        ),
                        scene.drivable_geometry_valid.to(  # type: ignore[union-attr]
                            device=heads_device
                        ),
                        scene.ego_size_m.to(device=heads_device),  # type: ignore[union-attr]
                        scene.attacker_size_m.to(  # type: ignore[union-attr]
                            device=heads_device
                        ),
                    )
                )
                if output["failure_logits"].shape[-1] < 2:
                    raise RuntimeError("explicit geometry requires two failure heads")
                output["failure_logits"] = output["failure_logits"] + F.pad(
                    geometry_residual,
                    (0, output["failure_logits"].shape[-1] - 2),
                )
                output.update(geometry_diagnostics)
            if self.behavior_failure_ranking_residual is not None:
                output["failure_ranking_score"] = (
                    self.behavior_failure_ranking_residual(
                        response_features.to(
                            device=heads_device,
                            dtype=_module_dtype(
                                self.behavior_failure_ranking_residual
                            ),
                        ),
                        head_mask.to(device=heads_device),
                        output["failure_logits"],
                    )
                )
            if self.behavior_candidate_set_ranking_residual is not None:
                output["failure_ranking_score"] = (
                    self.behavior_candidate_set_ranking_residual(
                        response_features.to(
                            device=heads_device,
                            dtype=_module_dtype(
                                self.behavior_candidate_set_ranking_residual
                            ),
                        ),
                        head_mask.to(device=heads_device),
                        output["failure_logits"],
                    )
                )
            if self.behavior_temporal_selection_residual is not None:
                if prepared_behavior_probe is None:  # pragma: no cover - guarded above
                    raise RuntimeError("temporal-selection behavior probe disappeared")
                output["failure_ranking_score"] = (
                    self.behavior_temporal_selection_residual(
                        candidates.to(
                            device=heads_device,
                            dtype=_module_dtype(
                                self.behavior_temporal_selection_residual
                            ),
                        ),
                        mask.to(device=heads_device),
                        prepared_behavior_probe.to(
                            device=heads_device,
                            dtype=_module_dtype(
                                self.behavior_temporal_selection_residual
                            ),
                        ),
                        (
                            prepared_behavior_mask.to(device=heads_device)
                            if prepared_behavior_mask is not None
                            else torch.ones(
                                scene.batch_size,
                                prepared_planners.shape[1],
                                self.horizon,
                                dtype=torch.bool,
                                device=heads_device,
                            )
                        ),
                        (
                            selection_anchor_failure_logits
                            if selection_anchor_failure_logits is not None
                            else output["failure_logits"]
                        ),
                    )
                )
                if self.behavior_geometry_selection_correction_scale > 0.0:
                    if selection_anchor_failure_logits is None:  # pragma: no cover
                        raise RuntimeError("amplified geometry selection lacks its anchor")
                    stable_union = (
                        self.behavior_temporal_selection_residual
                        ._stable_failure_union_log_odds
                    )
                    geometry_correction = stable_union(
                        output["failure_logits"]
                    ) - stable_union(selection_anchor_failure_logits)
                    output["failure_ranking_score"] = (
                        output["failure_ranking_score"]
                        + self.behavior_geometry_selection_correction_scale
                        * geometry_correction.detach()
                    )
            for key, value in output.items():
                chunks.setdefault(key, []).append(value)
        return {key: torch.cat(values, dim=2) for key, values in chunks.items()}

    def predict_nominal_from_scene(self, scene: SceneEncoding) -> dict[str, Tensor]:
        """Predict attack-independent nominal ego intent from one cached scene.

        This path consumes only ``SceneEncoding.global_token`` and learned
        future-position tokens.  It has no access to attack candidates, planner
        identities, response features, or failure heads.
        """

        self._validate_scene_encoding(scene)
        device = _module_device(self.nominal_head)
        dtype = _module_dtype(self.nominal_head)
        return self.nominal_head(scene.global_token.to(device=device, dtype=dtype))

    def forward(
        self,
        ego_history: Tensor,
        attacker_history: Tensor,
        neighbor_history: Tensor,
        map_context: Tensor,
        attack_candidates: Tensor,
        planner_ids: Tensor | None,
        *,
        planner_behavior_context: Tensor | None = None,
        planner_behavior_mask: Tensor | None = None,
        planner_behavior_probe: Tensor | None = None,
        use_planner_id: bool = True,
        ego_history_mask: Tensor | None = None,
        attacker_history_mask: Tensor | None = None,
        neighbor_history_mask: Tensor | None = None,
        map_mask: Tensor | None = None,
        attack_mask: Tensor | None = None,
        drivable_sdf_grid: Tensor | None = None,
        drivable_geometry_valid: Tensor | None = None,
        drivable_grid_origin_xy: Tensor | None = None,
        drivable_grid_resolution_m: Tensor | None = None,
        drivable_metric_metadata_valid: Tensor | None = None,
        ego_size_m: Tensor | None = None,
        ego_size_valid: Tensor | None = None,
        attacker_size_m: Tensor | None = None,
        attacker_size_valid: Tensor | None = None,
        candidate_chunk_size: int | None = None,
    ) -> dict[str, Tensor]:
        scene = self.encode_scene(
            ego_history,
            attacker_history,
            neighbor_history,
            map_context,
            ego_history_mask=ego_history_mask,
            attacker_history_mask=attacker_history_mask,
            neighbor_history_mask=neighbor_history_mask,
            map_mask=map_mask,
            drivable_sdf_grid=drivable_sdf_grid,
            drivable_geometry_valid=drivable_geometry_valid,
            drivable_grid_origin_xy=drivable_grid_origin_xy,
            drivable_grid_resolution_m=drivable_grid_resolution_m,
            drivable_metric_metadata_valid=drivable_metric_metadata_valid,
            ego_size_m=ego_size_m,
            ego_size_valid=ego_size_valid,
            attacker_size_m=attacker_size_m,
            attacker_size_valid=attacker_size_valid,
        )
        return self.predict_from_scene(
            scene,
            attack_candidates,
            planner_ids,
            planner_behavior_context=planner_behavior_context,
            planner_behavior_mask=planner_behavior_mask,
            planner_behavior_probe=planner_behavior_probe,
            use_planner_id=use_planner_id,
            attack_mask=attack_mask,
            candidate_chunk_size=candidate_chunk_size,
        )

    @staticmethod
    def _trajectory_nll(
        mean: Tensor,
        log_variance: Tensor,
        target: Tensor,
        mask: Tensor,
        sample_weight: Tensor | None = None,
    ) -> Tensor:
        mean32 = mean.float()
        target32 = target.to(device=mean.device, dtype=torch.float32)
        log_variance32 = log_variance.float().clamp(-20.0, 10.0)
        weights = mask.to(device=mean.device, dtype=torch.float32).unsqueeze(-1)
        if sample_weight is not None:
            row_weight = sample_weight.to(device=mean.device, dtype=torch.float32).reshape(
                (mean.shape[0],) + (1,) * (weights.ndim - 1)
            )
            weights = weights * row_weight
        safe_target = torch.where(weights.bool(), target32, mean32.detach())
        values = 0.5 * (
            (mean32 - safe_target).square() * torch.exp(-log_variance32)
            + log_variance32
        )
        denominator = weights.sum() * mean.shape[-1]
        return (values * weights).sum() / denominator.clamp_min(1.0)

    @staticmethod
    def _survival_time_loss(
        hazard_logits: Tensor,
        failure_time: Tensor,
        future_mask: Tensor,
        observation_mask: Tensor | None = None,
        sample_weight: Tensor | None = None,
    ) -> Tensor:
        horizon = hazard_logits.shape[-1]
        if tuple(failure_time.shape) != tuple(hazard_logits.shape[:-1]):
            raise ValueError("failure_time must have shape [B,P,K] matching predictions")
        if failure_time.dtype not in _INTEGER_DTYPES:
            raise TypeError("failure_time must have an integer dtype")
        failure_time = failure_time.to(device=hazard_logits.device, dtype=torch.long)
        if torch.any(failure_time < -1) or torch.any(failure_time >= horizon):
            raise ValueError(f"failure_time values must be -1 or in [0, {horizon - 1}]")
        steps = torch.arange(horizon, device=hazard_logits.device)
        event = failure_time >= 0
        before = steps < failure_time.unsqueeze(-1)
        at_event = steps == failure_time.unsqueeze(-1)
        censored = ~event
        survival_mask = before | (censored.unsqueeze(-1) & future_mask)
        survival_mask &= future_mask
        event_mask = at_event & event.unsqueeze(-1) & future_mask
        if observation_mask is not None:
            if tuple(observation_mask.shape) != tuple(failure_time.shape):
                raise ValueError("failure_time_mask must have shape [B,P,K] matching failure_time")
            if observation_mask.dtype != torch.bool:
                raise TypeError("failure_time_mask must have boolean dtype")
            observed = observation_mask.to(device=hazard_logits.device).unsqueeze(-1)
            survival_mask &= observed
            event_mask &= observed
        logits = hazard_logits.float()
        losses = F.softplus(logits) * survival_mask + F.softplus(-logits) * event_mask
        weights = torch.ones_like(losses)
        if sample_weight is not None:
            weights = weights * sample_weight.to(
                device=losses.device, dtype=losses.dtype
            ).reshape((losses.shape[0],) + (1,) * (losses.ndim - 1))
        denominator = (survival_mask * weights).sum() + (event_mask * weights).sum()
        return (losses * weights).sum() / denominator.clamp_min(1)

    @staticmethod
    def _ranking_loss(
        failure_logits: Tensor,
        failure_target: Tensor,
        failure_target_mask: Tensor | None = None,
        failure_indices: tuple[int, ...] | None = None,
        ranking_scores: Tensor | None = None,
        hard_negative_fraction: float = 1.0,
    ) -> Tensor:
        logits = failure_logits.float()
        target = failure_target.to(device=logits.device).float()
        if failure_target_mask is None:
            observed = torch.ones_like(target, dtype=torch.bool)
        else:
            if tuple(failure_target_mask.shape) != tuple(target.shape):
                raise ValueError("failure_target_mask must match failure_target [B,P,K,F]")
            if failure_target_mask.dtype != torch.bool:
                raise TypeError("failure_target_mask must have boolean dtype")
            observed = failure_target_mask.to(device=logits.device)
        if failure_indices is None:
            # Exact legacy behavior for callers that did not freeze a primary
            # failure union.
            candidate_observed = observed.any(dim=-1)
            scores = logits.masked_fill(~observed, -torch.inf).amax(dim=-1)
            scores = torch.where(
                candidate_observed, scores, torch.zeros_like(scores)
            )
            positive = ((target > 0.5) & observed).any(dim=-1)
        else:
            if (
                not failure_indices
                or len(set(failure_indices)) != len(failure_indices)
                or any(
                    isinstance(index, bool)
                    or not isinstance(index, int)
                    or index < 0
                    or index >= logits.shape[-1]
                    for index in failure_indices
                )
            ):
                raise ValueError("ranking failure indices are invalid")
            selected_logits = logits[..., list(failure_indices)]
            selected_target = target[..., list(failure_indices)]
            selected_observed = observed[..., list(failure_indices)]
            candidate_observed = selected_observed.all(dim=-1)
            probabilities = torch.sigmoid(selected_logits)
            union_probability = 1.0 - torch.prod(1.0 - probabilities, dim=-1)
            epsilon = torch.finfo(union_probability.dtype).eps
            derived_scores = torch.logit(
                union_probability.clamp(epsilon, 1.0 - epsilon)
            )
            if ranking_scores is None:
                scores = derived_scores
            else:
                expected_scores = tuple(target.shape[:-1])
                if tuple(ranking_scores.shape) != expected_scores:
                    raise ValueError(
                        "dedicated ranking scores must have shape [B,P,K]"
                    )
                if not ranking_scores.is_floating_point():
                    raise TypeError("dedicated ranking scores must be floating point")
                if not torch.all(torch.isfinite(ranking_scores)):
                    raise ValueError(
                        "dedicated ranking scores contain NaN or infinity"
                    )
                scores = ranking_scores.to(
                    device=logits.device, dtype=logits.dtype
                )
            scores = torch.where(
                candidate_observed, scores, torch.zeros_like(scores)
            )
            positive = (
                (selected_target > 0.5) & selected_observed
            ).any(dim=-1) & candidate_observed
        negative = candidate_observed & ~positive
        if failure_indices is not None:
            if (
                not math.isfinite(float(hard_negative_fraction))
                or not 0.0 < float(hard_negative_fraction) <= 1.0
            ):
                raise ValueError("hard_negative_fraction must lie in (0,1]")
            if hard_negative_fraction < 1.0:
                candidate_count = scores.shape[-1]
                flat_scores = scores.reshape(-1, candidate_count)
                flat_negative = negative.reshape(-1, candidate_count)
                flat_hard = torch.zeros_like(flat_negative)
                for group_index in range(flat_scores.shape[0]):
                    negative_indices = torch.nonzero(
                        flat_negative[group_index], as_tuple=False
                    ).flatten()
                    if not len(negative_indices):
                        continue
                    keep = max(
                        1,
                        int(
                            math.ceil(
                                float(hard_negative_fraction)
                                * int(negative_indices.numel())
                            )
                        ),
                    )
                    local = torch.topk(
                        flat_scores[group_index, negative_indices],
                        k=keep,
                        largest=True,
                        sorted=False,
                    ).indices
                    flat_hard[group_index, negative_indices[local]] = True
                negative = flat_hard.reshape_as(negative)
            pair_mask = positive.unsqueeze(-1) & negative.unsqueeze(-2)
            pair_losses = F.softplus(
                -(scores.unsqueeze(-1) - scores.unsqueeze(-2))
            )
            pair_count = pair_mask.sum(dim=(-2, -1))
            valid = pair_count > 0
            group_loss = (pair_losses * pair_mask).sum(
                dim=(-2, -1)
            ) / pair_count.clamp_min(1)
            if torch.any(valid):
                return group_loss[valid].mean()
            return scores.sum() * 0.0
        positive_count = positive.sum(dim=-1)
        negative_count = negative.sum(dim=-1)
        valid = (positive_count > 0) & (negative_count > 0)
        positive_mean = (scores * positive).sum(dim=-1) / positive_count.clamp_min(1)
        negative_mean = (scores * negative).sum(dim=-1) / negative_count.clamp_min(1)
        values = F.softplus(-(positive_mean - negative_mean))
        if torch.any(valid):
            return values[valid].mean()
        return scores.sum() * 0.0

    @staticmethod
    def _selection_union_bce_loss(
        ranking_scores: Tensor,
        failure_target: Tensor,
        failure_target_mask: Tensor,
        failure_indices: tuple[int, ...],
        sample_weight: Tensor | None = None,
    ) -> Tensor:
        """Calibrate one candidate score to the observed primary-failure union."""

        if (
            not failure_indices
            or len(set(failure_indices)) != len(failure_indices)
            or any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                or index >= failure_target.shape[-1]
                for index in failure_indices
            )
        ):
            raise ValueError("selection-union failure indices are invalid")
        expected_scores = tuple(failure_target.shape[:-1])
        if tuple(ranking_scores.shape) != expected_scores:
            raise ValueError("selection-union scores must have shape [B,P,K]")
        if not ranking_scores.is_floating_point() or not torch.all(
            torch.isfinite(ranking_scores)
        ):
            raise ValueError("selection-union scores must be finite floating point")
        if tuple(failure_target_mask.shape) != tuple(failure_target.shape):
            raise ValueError("selection-union mask must match failure target")
        if failure_target_mask.dtype != torch.bool:
            raise TypeError("selection-union mask must be boolean")
        selected_target = failure_target[..., list(failure_indices)].to(
            device=ranking_scores.device
        )
        selected_mask = failure_target_mask[..., list(failure_indices)].to(
            device=ranking_scores.device
        )
        observed = selected_mask.all(dim=-1)
        union_target = ((selected_target > 0.5) & selected_mask).any(dim=-1).to(
            dtype=torch.float32
        )
        values = F.binary_cross_entropy_with_logits(
            ranking_scores.float(), union_target, reduction="none"
        )
        weights = observed.to(dtype=values.dtype)
        if sample_weight is not None:
            if tuple(sample_weight.shape) != (failure_target.shape[0],):
                raise ValueError("selection-union sample_weight must have shape [B]")
            weights = weights * sample_weight.to(
                device=values.device, dtype=values.dtype
            ).reshape((values.shape[0],) + (1,) * (values.ndim - 1))
        denominator = weights.sum()
        if float(denominator) <= 0.0:
            return ranking_scores.sum() * 0.0
        return (values * weights).sum() / denominator

    @staticmethod
    def _selection_global_topk_loss(
        ranking_scores: Tensor,
        failure_target: Tensor,
        failure_target_mask: Tensor,
        failure_indices: tuple[int, ...],
        *,
        topk_fraction: float = 0.1,
        temperature: float = 0.5,
    ) -> Tensor:
        """Push globally high-scoring positives above the fixed-budget negatives."""

        if not math.isfinite(float(topk_fraction)) or not 0.0 < float(
            topk_fraction
        ) <= 1.0:
            raise ValueError("selection top-k fraction must lie in (0,1]")
        if not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
            raise ValueError("selection top-k temperature must be finite and positive")
        if (
            not failure_indices
            or len(set(failure_indices)) != len(failure_indices)
            or any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                or index >= failure_target.shape[-1]
                for index in failure_indices
            )
        ):
            raise ValueError("selection top-k failure indices are invalid")
        if tuple(ranking_scores.shape) != tuple(failure_target.shape[:-1]):
            raise ValueError("selection top-k scores must have shape [B,P,K]")
        if not ranking_scores.is_floating_point() or not torch.all(
            torch.isfinite(ranking_scores)
        ):
            raise ValueError("selection top-k scores must be finite floating point")
        if tuple(failure_target_mask.shape) != tuple(failure_target.shape):
            raise ValueError("selection top-k mask must match failure target")
        if failure_target_mask.dtype != torch.bool:
            raise TypeError("selection top-k mask must be boolean")
        selected_target = failure_target[..., list(failure_indices)].to(
            device=ranking_scores.device
        )
        selected_mask = failure_target_mask[..., list(failure_indices)].to(
            device=ranking_scores.device
        )
        observed = selected_mask.all(dim=-1)
        union_target = ((selected_target > 0.5) & selected_mask).any(dim=-1)
        scores = ranking_scores.float()[observed]
        labels = union_target[observed]
        positive_scores = scores[labels]
        negative_scores = scores[~labels]
        if not positive_scores.numel() or not negative_scores.numel():
            return ranking_scores.sum() * 0.0
        budget = max(1, int(math.ceil(float(topk_fraction) * int(scores.numel()))))
        positive_keep = min(budget, int(positive_scores.numel()))
        negative_keep = min(budget, int(negative_scores.numel()))
        top_positive = torch.topk(
            positive_scores, k=positive_keep, largest=True, sorted=False
        ).values
        top_negative = torch.topk(
            negative_scores, k=negative_keep, largest=True, sorted=False
        ).values
        scaled_margin = (
            top_positive[:, None] - top_negative[None, :]
        ) / float(temperature)
        return float(temperature) * F.softplus(-scaled_margin).mean()

    def training_loss(
        self,
        ego_history: Tensor,
        attacker_history: Tensor,
        neighbor_history: Tensor,
        map_context: Tensor,
        attack_candidates: Tensor,
        planner_ids: Tensor | None,
        ego_target: Tensor,
        failure_target: Tensor,
        *,
        planner_behavior_context: Tensor | None = None,
        planner_behavior_mask: Tensor | None = None,
        planner_behavior_probe: Tensor | None = None,
        use_planner_id: bool = True,
        failure_time: Tensor | None = None,
        failure_target_mask: Tensor | None = None,
        failure_time_mask: Tensor | None = None,
        ego_history_mask: Tensor | None = None,
        attacker_history_mask: Tensor | None = None,
        neighbor_history_mask: Tensor | None = None,
        map_mask: Tensor | None = None,
        attack_mask: Tensor | None = None,
        drivable_sdf_grid: Tensor | None = None,
        drivable_geometry_valid: Tensor | None = None,
        drivable_grid_origin_xy: Tensor | None = None,
        drivable_grid_resolution_m: Tensor | None = None,
        drivable_metric_metadata_valid: Tensor | None = None,
        ego_size_m: Tensor | None = None,
        ego_size_valid: Tensor | None = None,
        attacker_size_m: Tensor | None = None,
        attacker_size_valid: Tensor | None = None,
        ego_target_mask: Tensor | None = None,
        nominal_ego_target: Tensor | None = None,
        nominal_ego_target_mask: Tensor | None = None,
        sample_weight: Tensor | None = None,
        nominal_sample_weight: Tensor | None = None,
        candidate_chunk_size: int | None = None,
        trajectory_weight: float = 1.0,
        nominal_weight: float = 1.0,
        failure_weight: float = 1.0,
        time_weight: float = 0.25,
        ranking_weight: float = 0.1,
        ranking_hard_negative_fraction: float = 1.0,
        selection_union_bce_weight: float = 0.0,
        selection_global_topk_weight: float = 0.0,
        selection_global_topk_fraction: float = 0.1,
        selection_global_topk_temperature: float = 0.5,
        ranking_failure_indices: tuple[int, ...] | None = None,
        physics_kinematic_weight: float = 0.0,
        physics_state_mean: Tensor | None = None,
        physics_state_std: Tensor | None = None,
        physics_dt_seconds: float = 0.1,
        physics_position_scale_m: float = 0.25,
    ) -> dict[str, Tensor]:
        """Return response, nominal-intent, event, timing, and ranking losses."""
        if sample_weight is not None:
            if tuple(sample_weight.shape) != (ego_history.shape[0],):
                raise ValueError("sample_weight must have shape [B]")
            if not sample_weight.is_floating_point():
                raise TypeError("sample_weight must be floating point")
            if sample_weight.device != attack_candidates.device:
                raise ValueError("sample_weight and attack_candidates must share a device")
            if not torch.all(torch.isfinite(sample_weight)) or torch.any(
                sample_weight <= 0
            ):
                raise ValueError("sample_weight must be finite and positive")
        if nominal_sample_weight is not None:
            if tuple(nominal_sample_weight.shape) != (ego_history.shape[0],):
                raise ValueError("nominal_sample_weight must have shape [B]")
            if not nominal_sample_weight.is_floating_point():
                raise TypeError("nominal_sample_weight must be floating point")
            if nominal_sample_weight.device != attack_candidates.device:
                raise ValueError(
                    "nominal_sample_weight and attack_candidates must share a device"
                )
            if not torch.all(torch.isfinite(nominal_sample_weight)) or torch.any(
                nominal_sample_weight <= 0
            ):
                raise ValueError(
                    "nominal_sample_weight must be finite and positive"
                )
        scene = self.encode_scene(
            ego_history,
            attacker_history,
            neighbor_history,
            map_context,
            ego_history_mask=ego_history_mask,
            attacker_history_mask=attacker_history_mask,
            neighbor_history_mask=neighbor_history_mask,
            map_mask=map_mask,
            drivable_sdf_grid=drivable_sdf_grid,
            drivable_geometry_valid=drivable_geometry_valid,
            drivable_grid_origin_xy=drivable_grid_origin_xy,
            drivable_grid_resolution_m=drivable_grid_resolution_m,
            drivable_metric_metadata_valid=drivable_metric_metadata_valid,
            ego_size_m=ego_size_m,
            ego_size_valid=ego_size_valid,
            attacker_size_m=attacker_size_m,
            attacker_size_valid=attacker_size_valid,
        )
        prediction = self.predict_from_scene(
            scene,
            attack_candidates,
            planner_ids,
            planner_behavior_context=planner_behavior_context,
            planner_behavior_mask=planner_behavior_mask,
            planner_behavior_probe=planner_behavior_probe,
            use_planner_id=use_planner_id,
            attack_mask=attack_mask,
            candidate_chunk_size=candidate_chunk_size,
        )
        nominal_prediction = self.predict_nominal_from_scene(scene)
        batch_size, num_planners, num_candidates = prediction["failure_logits"].shape[:3]
        expected_ego = (
            batch_size,
            num_planners,
            num_candidates,
            self.horizon,
            self.trajectory_dim,
        )
        _validate_float_tensor(ego_target, "ego_target", 5)
        if tuple(ego_target.shape) != expected_ego:
            raise ValueError(
                f"ego_target must have shape {expected_ego}, got {tuple(ego_target.shape)}"
            )
        if ego_target.device != attack_candidates.device:
            raise ValueError("ego_target and attack_candidates must share a device")
        if ego_target.dtype != attack_candidates.dtype:
            raise ValueError("ego_target and attack_candidates must share a dtype")
        expected_failure = (
            batch_size,
            num_planners,
            num_candidates,
            self.num_failure_types,
        )
        if (
            not isinstance(failure_target, Tensor)
            or tuple(failure_target.shape) != expected_failure
        ):
            raise ValueError(
                "failure_target must have shape "
                f"{expected_failure}, got {tuple(getattr(failure_target, 'shape', ()))}"
            )
        if failure_target.device != attack_candidates.device:
            raise ValueError("failure_target and attack_candidates must share a device")
        if failure_target.dtype != torch.bool and failure_target.dtype not in _FLOAT_DTYPES:
            raise TypeError("failure_target must be boolean or floating point")

        checked_attack_mask = _checked_mask(
            attack_mask,
            (batch_size, num_candidates, self.horizon),
            attack_candidates,
            "attack_mask",
        )
        future_mask = checked_attack_mask[:, None].expand(
            batch_size, num_planners, num_candidates, self.horizon
        )
        if ego_target_mask is not None:
            if ego_target_mask.dtype != torch.bool:
                raise TypeError("ego_target_mask must have boolean dtype")
            if ego_target_mask.device != attack_candidates.device:
                raise ValueError("ego_target_mask and targets must share a device")
            allowed_shapes = {
                (batch_size, self.horizon),
                (batch_size, num_candidates, self.horizon),
                (batch_size, num_planners, num_candidates, self.horizon),
            }
            if tuple(ego_target_mask.shape) not in allowed_shapes:
                raise ValueError("ego_target_mask must have shape [B,T], [B,K,T], or [B,P,K,T]")
            if ego_target_mask.ndim == 2:
                target_mask = ego_target_mask[:, None, None]
            elif ego_target_mask.ndim == 3:
                target_mask = ego_target_mask[:, None]
            else:
                target_mask = ego_target_mask
            future_mask = future_mask & target_mask.expand_as(future_mask)

        trajectory_nll = self._trajectory_nll(
            prediction["ego_mean"],
            prediction["ego_logvar"],
            ego_target,
            future_mask,
            sample_weight,
        )
        if nominal_ego_target is None:
            if nominal_ego_target_mask is not None:
                raise ValueError(
                    "nominal_ego_target_mask requires nominal_ego_target"
                )
            nominal_nll = nominal_prediction["nominal_ego_mean"].sum() * 0.0
        else:
            _validate_float_tensor(nominal_ego_target, "nominal_ego_target", 3)
            expected_nominal = (
                batch_size,
                self.horizon,
                self.trajectory_dim,
            )
            if tuple(nominal_ego_target.shape) != expected_nominal:
                raise ValueError(
                    "nominal_ego_target must have shape "
                    f"{expected_nominal}, got {tuple(nominal_ego_target.shape)}"
                )
            if nominal_ego_target.device != attack_candidates.device:
                raise ValueError(
                    "nominal_ego_target and attack_candidates must share a device"
                )
            if nominal_ego_target.dtype != attack_candidates.dtype:
                raise ValueError(
                    "nominal_ego_target and attack_candidates must share a dtype"
                )
            nominal_mask = _checked_mask(
                nominal_ego_target_mask,
                (batch_size, self.horizon),
                nominal_ego_target,
                "nominal_ego_target_mask",
            )
            nominal_nll = self._trajectory_nll(
                nominal_prediction["nominal_ego_mean"],
                nominal_prediction["nominal_ego_logvar"],
                nominal_ego_target,
                nominal_mask,
                (
                    nominal_sample_weight
                    if nominal_sample_weight is not None
                    else sample_weight
                ),
            )
        failure_elementwise = F.binary_cross_entropy_with_logits(
            prediction["failure_logits"].float(),
            failure_target.to(device=prediction["failure_logits"].device, dtype=torch.float32),
            reduction="none",
        )
        if failure_target_mask is None:
            checked_failure_mask = torch.ones_like(failure_elementwise, dtype=torch.bool)
        else:
            if tuple(failure_target_mask.shape) != expected_failure:
                raise ValueError(
                    "failure_target_mask must have shape "
                    f"{expected_failure}, got {tuple(failure_target_mask.shape)}"
                )
            if failure_target_mask.dtype != torch.bool:
                raise TypeError("failure_target_mask must have boolean dtype")
            if failure_target_mask.device != attack_candidates.device:
                raise ValueError("failure_target_mask and attack_candidates must share a device")
            checked_failure_mask = failure_target_mask.to(device=failure_elementwise.device)
        failure_weights = checked_failure_mask.to(failure_elementwise.dtype)
        if sample_weight is not None:
            failure_weights = failure_weights * sample_weight.to(
                device=failure_elementwise.device,
                dtype=failure_elementwise.dtype,
            ).reshape((batch_size, 1, 1, 1))
        failure_values = (failure_elementwise * failure_weights).sum() / (
            failure_weights.sum().clamp_min(1)
        )
        if failure_time is None:
            time_nll = prediction["failure_hazard_logits"].sum() * 0.0
        else:
            if failure_time.device != attack_candidates.device:
                raise ValueError("failure_time and attack_candidates must share a device")
            checked_time_mask = failure_time_mask
            if (
                checked_time_mask is not None
                and checked_time_mask.device != attack_candidates.device
            ):
                raise ValueError("failure_time_mask and attack_candidates must share a device")
            time_nll = self._survival_time_loss(
                prediction["failure_hazard_logits"],
                failure_time,
                future_mask.to(device=prediction["failure_hazard_logits"].device),
                checked_time_mask,
                sample_weight,
            )
        ranking = self._ranking_loss(
            prediction["failure_logits"],
            failure_target,
            checked_failure_mask,
            ranking_failure_indices,
            prediction.get("failure_ranking_score"),
            ranking_hard_negative_fraction,
        )
        if not math.isfinite(float(selection_union_bce_weight)) or float(
            selection_union_bce_weight
        ) < 0.0:
            raise ValueError("selection_union_bce_weight must be finite and non-negative")
        if selection_union_bce_weight > 0.0:
            ranking_scores = prediction.get("failure_ranking_score")
            if ranking_scores is None:
                raise ValueError(
                    "selection-union calibration requires a dedicated ranking score"
                )
            if ranking_failure_indices is None:
                raise ValueError(
                    "selection-union calibration requires frozen failure indices"
                )
            selection_union_bce = self._selection_union_bce_loss(
                ranking_scores,
                failure_target,
                checked_failure_mask,
                ranking_failure_indices,
                sample_weight,
            )
        else:
            selection_union_bce = prediction["failure_logits"].sum() * 0.0
        if not math.isfinite(float(selection_global_topk_weight)) or float(
            selection_global_topk_weight
        ) < 0.0:
            raise ValueError("selection_global_topk_weight must be finite and non-negative")
        if selection_global_topk_weight > 0.0:
            ranking_scores = prediction.get("failure_ranking_score")
            if ranking_scores is None or ranking_failure_indices is None:
                raise ValueError(
                    "global top-k selection requires a dedicated score and failure indices"
                )
            selection_global_topk = self._selection_global_topk_loss(
                ranking_scores,
                failure_target,
                checked_failure_mask,
                ranking_failure_indices,
                topk_fraction=selection_global_topk_fraction,
                temperature=selection_global_topk_temperature,
            )
        else:
            selection_global_topk = prediction["failure_logits"].sum() * 0.0
        if physics_kinematic_weight < 0.0 or not math.isfinite(
            float(physics_kinematic_weight)
        ):
            raise ValueError("physics_kinematic_weight must be finite and non-negative")
        if physics_kinematic_weight > 0.0:
            if physics_state_mean is None or physics_state_std is None:
                raise ValueError(
                    "nonzero physics loss requires fit-only state normalization"
                )
            if tuple(physics_state_mean.shape) != (4,) or tuple(
                physics_state_std.shape
            ) != (4,):
                raise ValueError("physics state normalization must have shape [4]")
            if not torch.all(torch.isfinite(physics_state_mean)) or not torch.all(
                torch.isfinite(physics_state_std)
            ) or not torch.all(physics_state_std > 0.0):
                raise ValueError("physics state normalization must be finite and positive")
            from worldflowtest.physics_informed_trajectory import (
                physics_informed_trajectory_loss,
            )

            heads_device = prediction["ego_mean"].device
            state_mean = physics_state_mean.to(
                device=heads_device, dtype=torch.float32
            )
            state_std = physics_state_std.to(
                device=heads_device, dtype=torch.float32
            )
            predicted_physical = prediction["ego_mean"].float() * state_std + state_mean
            collision_time = torch.full(
                predicted_physical.shape[:-2],
                -1,
                device=heads_device,
                dtype=torch.long,
            )
            if failure_time is not None:
                source_time = failure_time.to(device=heads_device, dtype=torch.long)
                collision_observed = (
                    failure_target[..., 0].to(device=heads_device) > 0.5
                ) & checked_failure_mask[..., 0].to(device=heads_device)
                if failure_time_mask is not None:
                    collision_observed = collision_observed & failure_time_mask.to(
                        device=heads_device, dtype=torch.bool
                    )
                collision_observed = collision_observed & (source_time >= 0)
                collision_time = torch.where(
                    collision_observed, source_time, collision_time
                )
            physics = physics_informed_trajectory_loss(
                predicted_physical,
                future_mask.to(device=heads_device),
                dt_seconds=physics_dt_seconds,
                collision_time_index=collision_time,
                sample_weight=sample_weight,
                position_scale_m=physics_position_scale_m,
                kinematic_weight=1.0,
                limit_weight=0.0,
            )["kinematic_consistency"]
        else:
            physics = prediction["ego_mean"].sum() * 0.0
        total = (
            trajectory_weight * trajectory_nll
            + nominal_weight * nominal_nll
            + failure_weight * failure_values
            + time_weight * time_nll
            + ranking_weight * ranking
            + selection_union_bce_weight * selection_union_bce
            + selection_global_topk_weight * selection_global_topk
            + physics_kinematic_weight * physics
        )
        return {
            "loss": total,
            "trajectory_nll": trajectory_nll,
            "nominal_nll": nominal_nll,
            "failure_bce": failure_values,
            "time_nll": time_nll,
            "ranking_loss": ranking,
            "selection_union_bce": selection_union_bce,
            "selection_global_topk": selection_global_topk,
            "physics_kinematic": physics,
        }


__all__ = ["PlannerConditionedWorldModel", "SceneEncoding"]
