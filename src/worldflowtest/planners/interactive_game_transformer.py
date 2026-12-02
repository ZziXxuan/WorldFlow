"""Hierarchical interactive Transformer for joint ego/adversary planning.

This is a compact, independently implemented GameFormer-inspired planner.  It
does not claim to reproduce GameFormer: the explicit contract here is a
shared scene encoder followed by hierarchical best-response decoding.  Every
level consumes the previous joint ego/adversary prediction and refines both
trajectories, making the interaction mechanism testable by ablation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class InteractiveGamePlannerConfig:
    history_steps: int = 11
    horizon: int = 30
    neighbor_count: int = 8
    map_points: int = 64
    model_dim: int = 256
    heads: int = 8
    scene_layers: int = 4
    game_levels: int = 3
    decoder_layers_per_level: int = 1
    response_layers: int = 1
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
            "game_levels",
            "decoder_layers_per_level",
            "response_layers",
            "feedforward_dim",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"interactive game planner {name} must be positive")
        if self.model_dim % self.heads:
            raise ValueError("interactive game planner model_dim must be divisible by heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("interactive game planner dropout must be in [0,1)")
        if self.dt <= 0.0 or self.maximum_speed_mps <= 0.0:
            raise ValueError("interactive game planner physical scales must be positive")

    def to_mapping(self) -> dict[str, object]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> InteractiveGamePlannerConfig:
        allowed = set(cls.__dataclass_fields__)
        if set(value) != allowed:
            raise ValueError(
                "interactive game planner config keys mismatch: "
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
    xy = states[..., :2] / 50.0
    speed = states[..., 2:3] / 20.0
    yaw = states[..., 3:4]
    return torch.cat((xy, speed, torch.sin(yaw), torch.cos(yaw)), dim=-1)


class InteractiveGameTransformer(nn.Module):
    """Encode a scene once and perform several learned joint response levels."""

    def __init__(self, config: InteractiveGamePlannerConfig | None = None) -> None:
        super().__init__()
        self.config = config or InteractiveGamePlannerConfig()
        self.config.validate()
        cfg = self.config
        self.state_encoder = nn.Sequential(
            nn.Linear(5, cfg.model_dim), nn.GELU(), nn.LayerNorm(cfg.model_dim)
        )
        self.time_embedding = nn.Parameter(torch.empty(cfg.history_steps, cfg.model_dim))
        self.agent_role_embedding = nn.Parameter(
            torch.empty(2 + cfg.neighbor_count, cfg.model_dim)
        )
        self.map_encoder = nn.Sequential(
            nn.Linear(2, cfg.model_dim), nn.GELU(), nn.LayerNorm(cfg.model_dim)
        )
        self.map_role_embedding = nn.Parameter(torch.empty(1, cfg.model_dim))
        scene_layer = nn.TransformerEncoderLayer(
            d_model=cfg.model_dim,
            nhead=cfg.heads,
            dim_feedforward=cfg.feedforward_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.scene_encoder = nn.TransformerEncoder(
            scene_layer, num_layers=cfg.scene_layers, norm=nn.LayerNorm(cfg.model_dim)
        )
        response_layer = nn.TransformerEncoderLayer(
            d_model=cfg.model_dim,
            nhead=cfg.heads,
            dim_feedforward=cfg.feedforward_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.response_encoder = nn.TransformerEncoder(
            response_layer,
            num_layers=cfg.response_layers,
            norm=nn.LayerNorm(cfg.model_dim),
        )
        self.response_state_encoder = nn.Sequential(
            nn.Linear(5, cfg.model_dim), nn.GELU(), nn.LayerNorm(cfg.model_dim)
        )
        self.plan_agent_embedding = nn.Parameter(torch.empty(2, cfg.model_dim))
        self.horizon_embedding = nn.Parameter(torch.empty(cfg.horizon, cfg.model_dim))
        self.level_embedding = nn.Parameter(torch.empty(cfg.game_levels, cfg.model_dim))
        self.game_decoders = nn.ModuleList()
        self.output_heads = nn.ModuleList()
        for _ in range(cfg.game_levels):
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=cfg.model_dim,
                nhead=cfg.heads,
                dim_feedforward=cfg.feedforward_dim,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.game_decoders.append(
                nn.TransformerDecoder(
                    decoder_layer,
                    num_layers=cfg.decoder_layers_per_level,
                    norm=nn.LayerNorm(cfg.model_dim),
                )
            )
            self.output_heads.append(
                nn.Sequential(
                    nn.Linear(cfg.model_dim, cfg.model_dim),
                    nn.GELU(),
                    nn.Linear(cfg.model_dim, 4),
                )
            )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for parameter in (
            self.time_embedding,
            self.agent_role_embedding,
            self.map_role_embedding,
            self.plan_agent_embedding,
            self.horizon_embedding,
            self.level_embedding,
        ):
            nn.init.normal_(parameter, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _scene(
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
    ) -> tuple[Tensor, Tensor]:
        cfg = self.config
        if ego_history.shape[-2:] != (cfg.history_steps, 4):
            raise ValueError("interactive game ego history shape mismatch")
        if adversary_history.shape != ego_history.shape:
            raise ValueError("interactive game adversary history shape mismatch")
        if neighbor_history.shape[-3:] != (cfg.neighbor_count, cfg.history_steps, 4):
            raise ValueError("interactive game neighbor history shape mismatch")
        if map_context.shape[-2:] != (cfg.map_points, 2):
            raise ValueError("interactive game map context shape mismatch")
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
        temporal = self.state_encoder(_state_features(agents))
        temporal = temporal + self.time_embedding[None, None]
        agent_tokens = _masked_mean(temporal, agent_masks, dimension=2)
        agent_tokens = agent_tokens + self.agent_role_embedding[None]
        agent_valid = agent_masks.any(dim=-1)
        if not bool(agent_valid[:, :2].all()):
            raise ValueError("interactive game planner requires valid ego and adversary anchors")
        map_tokens = self.map_encoder(map_context / 50.0) + self.map_role_embedding
        valid = torch.cat((agent_valid, map_mask.bool()), dim=1)
        tokens = torch.cat((agent_tokens, map_tokens), dim=1)
        encoded = self.scene_encoder(tokens, src_key_padding_mask=~valid)
        return encoded, ~valid

    def _kinematic_base(self, ego_history: Tensor, adversary_history: Tensor) -> Tensor:
        cfg = self.config
        current = torch.stack((ego_history[:, -1], adversary_history[:, -1]), dim=1)
        times = (
            torch.arange(1, cfg.horizon + 1, device=current.device, dtype=current.dtype)
            * cfg.dt
        )
        direction = torch.stack((torch.cos(current[..., 3]), torch.sin(current[..., 3])), dim=-1)
        position = current[..., None, :2] + (
            current[..., None, 2:3] * times[None, None, :, None] * direction[..., None, :]
        )
        speed = current[..., None, 2:3].expand(-1, -1, cfg.horizon, -1)
        yaw = current[..., None, 3:4].expand(-1, -1, cfg.horizon, -1)
        return torch.cat((position, speed, yaw), dim=-1)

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
        scene, scene_padding = self._scene(
            ego_history=ego_history,
            adversary_history=adversary_history,
            neighbor_history=neighbor_history,
            map_context=map_context,
            ego_history_mask=ego_history_mask,
            adversary_history_mask=adversary_history_mask,
            neighbor_history_mask=neighbor_history_mask,
            map_mask=map_mask,
        )
        batch = ego_history.shape[0]
        base = self._kinematic_base(ego_history, adversary_history)
        queries = (
            self.plan_agent_embedding[:, None, :]
            + self.horizon_embedding[None, :, :]
        ).reshape(1, 2 * cfg.horizon, cfg.model_dim)
        queries = queries.expand(batch, -1, -1)
        scales = base.new_tensor((20.0, 8.0, 8.0, math.pi / 2.0))
        levels: list[Tensor] = []
        previous: Tensor | None = None
        for level, (decoder, head) in enumerate(zip(self.game_decoders, self.output_heads)):
            memory = scene
            padding = scene_padding
            if previous is not None:
                response = self.response_state_encoder(_state_features(previous))
                response = response + self.plan_agent_embedding[None, :, None]
                response = response + self.horizon_embedding[None, None]
                response = self.response_encoder(
                    response.reshape(batch, 2 * cfg.horizon, cfg.model_dim)
                )
                memory = torch.cat((scene, response), dim=1)
                padding = torch.cat(
                    (
                        scene_padding,
                        torch.zeros(
                            batch,
                            2 * cfg.horizon,
                            dtype=torch.bool,
                            device=scene_padding.device,
                        ),
                    ),
                    dim=1,
                )
            decoded = decoder(
                queries + self.level_embedding[level][None, None],
                memory,
                memory_key_padding_mask=padding,
            )
            residual = head(decoded).reshape(batch, 2, cfg.horizon, 4)
            prediction = base + torch.tanh(residual) * scales
            speed = prediction[..., 2].clamp(0.0, cfg.maximum_speed_mps)
            yaw = torch.atan2(torch.sin(prediction[..., 3]), torch.cos(prediction[..., 3]))
            prediction = torch.stack(
                (prediction[..., 0], prediction[..., 1], speed, yaw), dim=-1
            )
            if not bool(torch.isfinite(prediction).all()):
                raise FloatingPointError("interactive game planner emitted NaN or infinity")
            levels.append(prediction)
            previous = prediction
        return torch.stack(levels, dim=1)


__all__ = ["InteractiveGamePlannerConfig", "InteractiveGameTransformer"]
