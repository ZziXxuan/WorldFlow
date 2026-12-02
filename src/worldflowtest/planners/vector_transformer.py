"""Object-centric vector Transformer for the independent IL planner.

The network consumes exactly the ego-local history/map arrays shared by the
offline ScenarioNet converter and the online MetaDrive observation adapter. It
does not share parameters with the attacker proposal model or response world
model.  Its output is a 30-step ego trajectory, which is converted to native
MetaDrive controls by a separately specified geometric tracker.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class VectorPlannerConfig:
    history_steps: int = 11
    horizon: int = 30
    neighbor_count: int = 8
    map_points: int = 64
    model_dim: int = 256
    heads: int = 8
    scene_layers: int = 4
    decoder_layers: int = 2
    feedforward_dim: int = 1024
    dropout: float = 0.1
    dt: float = 0.1
    maximum_speed_mps: float = 45.0

    def validate(self) -> None:
        for name in (
            "history_steps",
            "horizon",
            "neighbor_count",
            "map_points",
            "model_dim",
            "heads",
            "scene_layers",
            "decoder_layers",
            "feedforward_dim",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"vector planner {name} must be positive")
        if self.model_dim % self.heads:
            raise ValueError("vector planner model_dim must be divisible by heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("vector planner dropout must be in [0,1)")
        if self.dt <= 0.0 or self.maximum_speed_mps <= 0.0:
            raise ValueError("vector planner physical scales must be positive")

    def to_mapping(self) -> dict[str, object]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "VectorPlannerConfig":
        allowed = set(cls.__dataclass_fields__)
        if set(value) != allowed:
            raise ValueError(
                "vector planner config keys mismatch: "
                f"missing={sorted(allowed.difference(value))}, "
                f"unknown={sorted(set(value).difference(allowed))}"
            )
        config = cls(**value)  # type: ignore[arg-type]
        config.validate()
        return config


def _masked_mean(values: Tensor, mask: Tensor, dimension: int) -> Tensor:
    weights = mask.to(dtype=values.dtype).unsqueeze(-1)
    return (values * weights).sum(dimension) / weights.sum(dimension).clamp_min(1.0)


def _state_features(states: Tensor) -> Tensor:
    """Map ``[x,y,speed,yaw]`` to numerically scaled continuous features."""

    xy = states[..., :2] / 50.0
    speed = states[..., 2:3] / 20.0
    yaw = states[..., 3:4]
    return torch.cat((xy, speed, torch.sin(yaw), torch.cos(yaw)), dim=-1)


class VectorTrajectoryPlanner(nn.Module):
    """PlanTF-inspired agent/map encoder with a learned trajectory decoder."""

    def __init__(self, config: VectorPlannerConfig | None = None) -> None:
        super().__init__()
        self.config = config or VectorPlannerConfig()
        self.config.validate()
        cfg = self.config
        self.state_encoder = nn.Sequential(
            nn.Linear(5, cfg.model_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.model_dim),
        )
        self.time_embedding = nn.Parameter(
            torch.empty(cfg.history_steps, cfg.model_dim)
        )
        self.agent_role_embedding = nn.Parameter(
            torch.empty(2 + cfg.neighbor_count, cfg.model_dim)
        )
        self.map_encoder = nn.Sequential(
            nn.Linear(2, cfg.model_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.model_dim),
        )
        self.map_role_embedding = nn.Parameter(torch.empty(1, cfg.model_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.model_dim,
            nhead=cfg.heads,
            dim_feedforward=cfg.feedforward_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.scene_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=cfg.scene_layers, norm=nn.LayerNorm(cfg.model_dim)
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=cfg.model_dim,
            nhead=cfg.heads,
            dim_feedforward=cfg.feedforward_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=cfg.decoder_layers, norm=nn.LayerNorm(cfg.model_dim)
        )
        self.horizon_embedding = nn.Parameter(torch.empty(cfg.horizon, cfg.model_dim))
        self.output_head = nn.Sequential(
            nn.Linear(cfg.model_dim, cfg.model_dim), nn.GELU(), nn.Linear(cfg.model_dim, 4)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.time_embedding, std=0.02)
        nn.init.normal_(self.agent_role_embedding, std=0.02)
        nn.init.normal_(self.map_role_embedding, std=0.02)
        nn.init.normal_(self.horizon_embedding, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        *,
        ego_history: Tensor,
        adversary_history: Tensor,
        neighbor_history: Tensor,
        map_context: Tensor,
        ego_history_mask: Tensor,
        adversary_history_mask: Tensor,
        neighbor_history_mask: Tensor,
        map_mask: Tensor,
    ) -> Tensor:
        cfg = self.config
        expected_agent = (cfg.history_steps, 4)
        if ego_history.shape[-2:] != expected_agent:
            raise ValueError("vector planner ego history shape mismatch")
        if adversary_history.shape != ego_history.shape:
            raise ValueError("vector planner adversary history shape mismatch")
        if neighbor_history.shape[-3:] != (
            cfg.neighbor_count,
            cfg.history_steps,
            4,
        ):
            raise ValueError("vector planner neighbor history shape mismatch")
        if map_context.shape[-2:] != (cfg.map_points, 2):
            raise ValueError("vector planner map context shape mismatch")
        batch = ego_history.shape[0]
        agents = torch.cat(
            (ego_history[:, None], adversary_history[:, None], neighbor_history), dim=1
        )
        agent_masks = torch.cat(
            (
                ego_history_mask[:, None],
                adversary_history_mask[:, None],
                neighbor_history_mask,
            ),
            dim=1,
        ).bool()
        if agents.shape[:3] != (
            batch,
            2 + cfg.neighbor_count,
            cfg.history_steps,
        ):
            raise ValueError("vector planner agent batch shape mismatch")
        temporal = self.state_encoder(_state_features(agents))
        temporal = temporal + self.time_embedding[None, None]
        agent_tokens = _masked_mean(temporal, agent_masks, dimension=2)
        agent_tokens = agent_tokens + self.agent_role_embedding[None]
        agent_valid = agent_masks.any(dim=-1)

        map_tokens = self.map_encoder(map_context / 50.0) + self.map_role_embedding
        map_valid = map_mask.bool()
        tokens = torch.cat((agent_tokens, map_tokens), dim=1)
        valid = torch.cat((agent_valid, map_valid), dim=1)
        # Ego is contractually current/valid, so no row can be entirely masked.
        if not bool(agent_valid[:, 0].all()):
            raise ValueError("vector planner requires a valid current ego state")
        encoded = self.scene_encoder(tokens, src_key_padding_mask=~valid)
        queries = self.horizon_embedding[None].expand(batch, -1, -1)
        decoded = self.decoder(queries, encoded, memory_key_padding_mask=~valid)
        residual = self.output_head(decoded)

        current_speed = ego_history[:, -1, 2].clamp(0.0, cfg.maximum_speed_mps)
        times = (
            torch.arange(1, cfg.horizon + 1, device=ego_history.device, dtype=ego_history.dtype)
            * cfg.dt
        )
        base = torch.zeros(batch, cfg.horizon, 4, device=ego_history.device, dtype=ego_history.dtype)
        base[..., 0] = current_speed[:, None] * times[None]
        base[..., 2] = current_speed[:, None]
        # Residual scales encode metres, metres, m/s and radians respectively.
        scales = residual.new_tensor((20.0, 8.0, 8.0, math.pi / 2.0))
        trajectory = base + torch.tanh(residual) * scales
        trajectory_speed = trajectory[..., 2].clamp(0.0, cfg.maximum_speed_mps)
        trajectory_yaw = torch.atan2(
            torch.sin(trajectory[..., 3]), torch.cos(trajectory[..., 3])
        )
        trajectory = torch.stack(
            (trajectory[..., 0], trajectory[..., 1], trajectory_speed, trajectory_yaw),
            dim=-1,
        )
        if not bool(torch.isfinite(trajectory).all()):
            raise FloatingPointError("vector planner emitted NaN or infinity")
        return trajectory


__all__ = ["VectorPlannerConfig", "VectorTrajectoryPlanner"]
