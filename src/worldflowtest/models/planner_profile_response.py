"""Few-probe planner characterization for total-cost WorldFlow validation.

The model observes a small, outcome-independent support set of nominal planner
responses and predicts a nominal response for every query scene.  It never
receives attacked outcomes.  The predicted query response has the same shape
as the per-scene behavior probe consumed by the frozen Flow/World model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from .checkpointing import VersionedCheckpointMixin
from .planner_behavior import PlannerBehaviorEncoder


@dataclass(frozen=True)
class PlannerProfileResponseConfig:
    """Architecture contract for few-probe planner response prediction."""

    history_steps: int = 11
    horizon: int = 30
    state_dim: int = 4
    map_dim: int = 2
    model_dim: int = 192
    num_heads: int = 6
    feedforward_dim: int = 768
    scene_layers: int = 2
    support_layers: int = 2
    response_layers: int = 2
    max_map_points: int = 256
    dropout: float = 0.1
    minimum_log_variance: float = -8.0
    maximum_log_variance: float = 4.0
    residual_to_constant_velocity: bool = False

    def __post_init__(self) -> None:
        dimensions = (
            self.history_steps,
            self.horizon,
            self.state_dim,
            self.map_dim,
            self.model_dim,
            self.num_heads,
            self.feedforward_dim,
            self.scene_layers,
            self.support_layers,
            self.response_layers,
            self.max_map_points,
        )
        if any(isinstance(value, bool) or value <= 0 for value in dimensions):
            raise ValueError("planner-profile dimensions must be positive")
        if self.model_dim % self.num_heads:
            raise ValueError("model_dim must be divisible by num_heads")
        if not math.isfinite(self.dropout) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0,1)")
        if self.minimum_log_variance >= self.maximum_log_variance:
            raise ValueError("planner-profile log-variance bounds are reversed")


class _SceneEncoder(nn.Module):
    """Encode local histories and map geometry without a planner id."""

    def __init__(self, config: PlannerProfileResponseConfig) -> None:
        super().__init__()
        cfg = config
        self.history_steps = cfg.history_steps
        self.state_dim = cfg.state_dim
        self.map_dim = cfg.map_dim
        self.model_dim = cfg.model_dim
        self.history_projection = nn.Linear(2 * cfg.state_dim, cfg.model_dim)
        self.history_position = nn.Parameter(
            torch.empty(1, cfg.history_steps, cfg.model_dim)
        )
        history_layer = nn.TransformerEncoderLayer(
            d_model=cfg.model_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.feedforward_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.history_encoder = nn.TransformerEncoder(
            history_layer, num_layers=cfg.scene_layers
        )
        self.map_projection = nn.Sequential(
            nn.Linear(cfg.map_dim, cfg.model_dim),
            nn.GELU(),
            nn.Linear(cfg.model_dim, cfg.model_dim),
        )
        self.fusion = nn.Sequential(
            nn.LayerNorm(2 * cfg.model_dim),
            nn.Linear(2 * cfg.model_dim, cfg.model_dim),
            nn.GELU(),
            nn.Linear(cfg.model_dim, cfg.model_dim),
            nn.LayerNorm(cfg.model_dim),
        )
        nn.init.normal_(self.history_position, std=0.02)

    @staticmethod
    def _masked_mean(values: Tensor, mask: Tensor, axis: int) -> Tensor:
        weights = mask[..., None].to(dtype=values.dtype)
        return (values * weights).sum(dim=axis) / weights.sum(dim=axis).clamp_min(
            1.0
        )

    def forward(
        self,
        ego_history: Tensor,
        attacker_history: Tensor,
        map_context: Tensor,
        *,
        ego_history_mask: Tensor,
        attacker_history_mask: Tensor,
        map_mask: Tensor,
    ) -> Tensor:
        prefix = ego_history.shape[:-2]
        expected_history = (*prefix, self.history_steps, self.state_dim)
        expected_map = (*prefix, map_context.shape[-2], self.map_dim)
        if (
            tuple(ego_history.shape) != expected_history
            or tuple(attacker_history.shape) != expected_history
            or tuple(map_context.shape) != expected_map
        ):
            raise ValueError("planner-profile scene tensor shapes differ")
        if (
            tuple(ego_history_mask.shape) != expected_history[:-1]
            or tuple(attacker_history_mask.shape) != expected_history[:-1]
            or tuple(map_mask.shape) != expected_map[:-1]
        ):
            raise ValueError("planner-profile scene mask shapes differ")
        if any(
            mask.dtype != torch.bool
            for mask in (ego_history_mask, attacker_history_mask, map_mask)
        ):
            raise TypeError("planner-profile scene masks must be boolean")
        joint_mask = ego_history_mask & attacker_history_mask
        if not bool(joint_mask.any(dim=-1).all().item()) or not bool(
            map_mask.any(dim=-1).all().item()
        ):
            raise ValueError("every planner-profile scene needs history and map data")
        flat_count = math.prod(prefix)
        history = torch.cat((ego_history, attacker_history), dim=-1).reshape(
            flat_count, self.history_steps, 2 * self.state_dim
        )
        flat_history_mask = joint_mask.reshape(flat_count, self.history_steps)
        history_tokens = self.history_projection(history)
        history_tokens = history_tokens + self.history_position.to(
            dtype=history_tokens.dtype
        )
        history_tokens = self.history_encoder(
            history_tokens.masked_fill(~flat_history_mask[..., None], 0.0),
            src_key_padding_mask=~flat_history_mask,
        )
        history_token = self._masked_mean(
            history_tokens, flat_history_mask, axis=1
        )

        map_points = map_context.shape[-2]
        flat_map_mask = map_mask.reshape(flat_count, map_points)
        map_tokens = self.map_projection(
            map_context.reshape(flat_count, map_points, self.map_dim)
        )
        map_token = self._masked_mean(map_tokens, flat_map_mask, axis=1)
        fused = self.fusion(torch.cat((history_token, map_token), dim=-1))
        return torch.reshape(
            fused,
            tuple(int(value) for value in prefix) + (self.model_dim,),
        )


class PlannerProfileResponseModel(VersionedCheckpointMixin, nn.Module):
    """Predict query-scene planner responses from a fixed support set."""

    CHECKPOINT_MODEL_TYPE = "planner_profile_response_model"
    CHECKPOINT_MODEL_VERSION = "1.0.0"

    def __init__(
        self, config: PlannerProfileResponseConfig | None = None
    ) -> None:
        super().__init__()
        self.config = config or PlannerProfileResponseConfig()
        cfg = self.config
        self.scene_encoder = _SceneEncoder(cfg)
        self.behavior_encoder = PlannerBehaviorEncoder(
            horizon=cfg.horizon,
            feature_dim=cfg.state_dim,
            model_dim=cfg.model_dim,
            num_heads=cfg.num_heads,
            feedforward_dim=cfg.feedforward_dim,
            num_layers=cfg.response_layers,
            dropout=cfg.dropout,
        )
        self.support_fusion = nn.Sequential(
            nn.LayerNorm(2 * cfg.model_dim),
            nn.Linear(2 * cfg.model_dim, cfg.model_dim),
            nn.GELU(),
            nn.Linear(cfg.model_dim, cfg.model_dim),
        )
        support_layer = nn.TransformerEncoderLayer(
            d_model=cfg.model_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.feedforward_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.support_encoder = nn.TransformerEncoder(
            support_layer, num_layers=cfg.support_layers
        )
        self.query_to_support = nn.MultiheadAttention(
            cfg.model_dim,
            cfg.num_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.query_fusion = nn.Sequential(
            nn.LayerNorm(3 * cfg.model_dim),
            nn.Linear(3 * cfg.model_dim, cfg.model_dim),
            nn.GELU(),
            nn.Linear(cfg.model_dim, cfg.model_dim),
        )
        self.future_position = nn.Parameter(
            torch.empty(1, 1, cfg.horizon, cfg.model_dim)
        )
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.model_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.feedforward_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.response_decoder = nn.TransformerEncoder(
            decoder_layer, num_layers=cfg.response_layers
        )
        self.response_mean = nn.Linear(cfg.model_dim, cfg.state_dim)
        self.response_log_variance = nn.Linear(cfg.model_dim, cfg.state_dim)
        nn.init.normal_(self.future_position, std=0.02)

    @staticmethod
    def _scene_kwargs(value: dict[str, Tensor], prefix: str) -> dict[str, Tensor]:
        required = (
            "ego_history",
            "attacker_history",
            "map_context",
            "ego_history_mask",
            "attacker_history_mask",
            "map_mask",
        )
        missing = [name for name in required if f"{prefix}_{name}" not in value]
        if missing:
            raise KeyError(f"planner-profile inputs lack {prefix} fields: {missing}")
        return {name: value[f"{prefix}_{name}"] for name in required}

    def forward(self, **inputs: Tensor) -> dict[str, Tensor]:
        support = self._scene_kwargs(inputs, "support")
        query = self._scene_kwargs(inputs, "query")
        response = inputs.get("support_planner_response")
        response_mask = inputs.get("support_planner_response_mask")
        support_mask = inputs.get("support_mask")
        if response is None or response_mask is None or support_mask is None:
            raise KeyError("planner-profile support response/masks are required")
        if response.ndim != 4:
            raise ValueError("support response must have shape [B,S,T,F]")
        batch, supports, horizon, state_dim = response.shape
        cfg = self.config
        if (horizon, state_dim) != (cfg.horizon, cfg.state_dim) or supports <= 0:
            raise ValueError("support response dimensions differ from the model")
        if tuple(response_mask.shape) != (batch, supports, horizon):
            raise ValueError("support response mask must have shape [B,S,T]")
        if tuple(support_mask.shape) != (batch, supports):
            raise ValueError("support mask must have shape [B,S]")
        if response_mask.dtype != torch.bool or support_mask.dtype != torch.bool:
            raise TypeError("planner-profile masks must be boolean")
        if not bool(support_mask.any(dim=-1).all().item()):
            raise ValueError("every planner profile needs one support scene")
        checked_response_mask = response_mask & support_mask[..., None]
        safe_response_mask = checked_response_mask.clone()
        # The behavior encoder requires every flattened support row to contain
        # a timestep.  Masked padding rows receive one zero timestep and are
        # removed again by support_mask before aggregation.
        safe_response_mask[..., 0] |= ~support_mask
        safe_response = response.masked_fill(~support_mask[..., None, None], 0.0)

        support_scene = self.scene_encoder(**support)
        query_scene = self.scene_encoder(**query)
        if tuple(support_scene.shape[:2]) != (batch, supports):
            raise ValueError("support scenes do not align with support responses")
        if query_scene.ndim != 3 or query_scene.shape[0] != batch:
            raise ValueError("query scenes must have shape [B,Q,...]")
        behavior = self.behavior_encoder(
            safe_response,
            safe_response_mask,
        )
        weights = safe_response_mask[..., None].to(dtype=behavior.dtype)
        behavior_token = (behavior * weights).sum(dim=2) / weights.sum(
            dim=2
        ).clamp_min(1.0)
        support_tokens = self.support_fusion(
            torch.cat((support_scene, behavior_token), dim=-1)
        )
        support_tokens = self.support_encoder(
            support_tokens.masked_fill(~support_mask[..., None], 0.0),
            src_key_padding_mask=~support_mask,
        )
        support_weights = support_mask[..., None].to(dtype=support_tokens.dtype)
        planner_token = (support_tokens * support_weights).sum(
            dim=1
        ) / support_weights.sum(dim=1).clamp_min(1.0)

        attended, _ = self.query_to_support(
            query_scene,
            support_tokens,
            support_tokens,
            key_padding_mask=~support_mask,
            need_weights=False,
        )
        queries = query_scene.shape[1]
        planner_for_query = planner_token[:, None].expand(-1, queries, -1)
        query_token = self.query_fusion(
            torch.cat((query_scene, attended, planner_for_query), dim=-1)
        )
        response_tokens = query_token[:, :, None] + self.future_position.to(
            dtype=query_token.dtype
        )
        decoded = self.response_decoder(
            response_tokens.reshape(
                batch * queries, cfg.horizon, cfg.model_dim
            )
        ).reshape(batch, queries, cfg.horizon, cfg.model_dim)
        mean = self.response_mean(decoded)
        if cfg.residual_to_constant_velocity:
            baseline = inputs.get("query_response_baseline")
            if baseline is None or tuple(baseline.shape) != tuple(mean.shape):
                raise ValueError(
                    "residual planner-profile model needs query_response_baseline"
                )
            mean = mean + baseline
        log_variance = self.response_log_variance(decoded).clamp(
            min=cfg.minimum_log_variance,
            max=cfg.maximum_log_variance,
        )
        return {
            "planner_response_mean": mean,
            "planner_response_log_variance": log_variance,
            "planner_profile_token": planner_token,
            "query_scene_token": query_token,
        }

    @classmethod
    def checkpoint_config(cls, value: Any) -> PlannerProfileResponseConfig:
        if not isinstance(value, dict):
            raise TypeError("planner-profile checkpoint config must be a mapping")
        return PlannerProfileResponseConfig(**value)


__all__ = [
    "PlannerProfileResponseConfig",
    "PlannerProfileResponseModel",
]
