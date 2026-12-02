"""Attack-independent behavioral conditioning for black-box planners.

The discrete planner id used by PCWM identifies a known implementation, but it
cannot distinguish multiple checkpoints of the same planner family or describe
an unseen policy.  This encoder converts one nominal, no-attack response probe
into a time-aligned context that can be cached once and reused for every attack
candidate in the same scene.

Only observed planner motion enters this module.  Failure labels, attacked
rollouts, and simulator outcome fields are deliberately outside its API.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .checkpointing import VersionedCheckpointMixin


class PlannerBehaviorEncoder(VersionedCheckpointMixin, nn.Module):
    """Encode a nominal planner trajectory as a time-aligned behavior token.

    Inputs have shape ``[B,P,T,F]`` where ``P`` may contain several black-box
    planners evaluated on the same scene.  The output ``[B,P,T,D]`` matches the
    interaction decoder horizon and can therefore condition all candidate
    responses without repeating the nominal rollout.
    """

    CHECKPOINT_MODEL_TYPE = "planner_behavior_encoder"
    CHECKPOINT_MODEL_VERSION = "2.0.0"

    def __init__(
        self,
        *,
        horizon: int,
        feature_dim: int = 4,
        model_dim: int = 128,
        num_heads: int = 4,
        feedforward_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        dimensions = {
            "horizon": horizon,
            "feature_dim": feature_dim,
            "model_dim": model_dim,
            "num_heads": num_heads,
            "feedforward_dim": feedforward_dim,
            "num_layers": num_layers,
        }
        invalid = [name for name, value in dimensions.items() if value <= 0]
        if invalid:
            raise ValueError(f"planner behavior dimensions must be positive: {invalid}")
        if model_dim % num_heads:
            raise ValueError("planner behavior model_dim must be divisible by num_heads")
        if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
            raise ValueError("planner behavior dropout must lie in [0,1)")

        self.horizon = int(horizon)
        self.feature_dim = int(feature_dim)
        self.model_dim = int(model_dim)
        # Raw state, velocity-like first differences, and acceleration-like
        # second differences separate where a black-box planner is going from
        # how quickly its nominal response changes.  Phase-10 has no legacy
        # behavior checkpoints, so v2 is frozen before primary training.
        self.input_projection = nn.Linear(3 * feature_dim, model_dim)
        self.position_embedding = nn.Parameter(torch.empty(1, 1, horizon, model_dim))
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
        self.output_norm = nn.LayerNorm(model_dim)
        nn.init.normal_(self.position_embedding, std=0.02)

    def forward(
        self,
        nominal_response: Tensor,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        if not isinstance(nominal_response, Tensor):
            raise TypeError("nominal_response must be a torch.Tensor")
        if nominal_response.ndim != 4:
            raise ValueError("nominal_response must have shape [B,P,T,F]")
        batch, planners, horizon, feature_dim = nominal_response.shape
        expected_tail = (self.horizon, self.feature_dim)
        if planners <= 0 or (horizon, feature_dim) != expected_tail:
            raise ValueError(
                "nominal_response must have shape "
                f"[B,P,{self.horizon},{self.feature_dim}] with P > 0"
            )
        if not nominal_response.is_floating_point():
            raise TypeError("nominal_response must be floating point")
        if not torch.all(torch.isfinite(nominal_response)):
            raise ValueError("nominal_response contains NaN or infinity")

        if valid_mask is None:
            mask = torch.ones(
                batch,
                planners,
                horizon,
                dtype=torch.bool,
                device=nominal_response.device,
            )
        else:
            if not isinstance(valid_mask, Tensor):
                raise TypeError("valid_mask must be a torch.Tensor")
            if tuple(valid_mask.shape) != (batch, planners, horizon):
                raise ValueError("valid_mask must have shape [B,P,T]")
            if valid_mask.dtype != torch.bool:
                raise TypeError("valid_mask must have boolean dtype")
            if valid_mask.device != nominal_response.device:
                raise ValueError("valid_mask and nominal_response must share a device")
            mask = valid_mask
        if bool((~mask.any(dim=-1)).any().item()):
            raise ValueError("every nominal planner probe needs a valid timestep")

        differences = torch.zeros_like(nominal_response)
        differences[:, :, 1:] = nominal_response[:, :, 1:] - nominal_response[:, :, :-1]
        # A difference across a padding boundary is not observed behavior.
        difference_mask = mask.clone()
        difference_mask[:, :, 1:] &= mask[:, :, :-1]
        differences = differences.masked_fill(~difference_mask[..., None], 0.0)
        second_differences = torch.zeros_like(nominal_response)
        second_differences[:, :, 2:] = differences[:, :, 2:] - differences[:, :, 1:-1]
        second_difference_mask = difference_mask.clone()
        second_difference_mask[:, :, 2:] &= difference_mask[:, :, 1:-1]
        second_differences = second_differences.masked_fill(
            ~second_difference_mask[..., None], 0.0
        )
        features = torch.cat(
            (nominal_response, differences, second_differences), dim=-1
        )
        flat_features = features.reshape(batch * planners, horizon, 3 * feature_dim)
        flat_mask = mask.reshape(batch * planners, horizon)
        dtype = self.input_projection.weight.dtype
        tokens = self.input_projection(flat_features.to(dtype=dtype))
        tokens = tokens + self.position_embedding.reshape(1, horizon, self.model_dim).to(
            dtype=dtype
        )
        tokens = tokens.masked_fill(~flat_mask[..., None], 0.0)
        encoded = self.output_norm(
            self.transformer(tokens, src_key_padding_mask=~flat_mask)
        )
        encoded = encoded.masked_fill(~flat_mask[..., None], 0.0)
        return encoded.reshape(batch, planners, horizon, self.model_dim)


__all__ = ["PlannerBehaviorEncoder"]
