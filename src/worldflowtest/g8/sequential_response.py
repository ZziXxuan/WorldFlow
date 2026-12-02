"""Non-anticipatory native planner response, separate from generation intent.

The fixed nominal probe is an acquired prior, not a future attacked response.
Each hypothesis integrates native innovations using only attack states through
that transition. Episode weights use attack-independent world/actor context.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .closed_loop_response import ClosedLoopNativeResponseDecoder
from .dynamics import G8DynamicsConfig
from .model import G8ResponsePrediction, WorldFlowG8Config, _normalized_states
from .native_response import NativeResponseTransitionDecoder
from .response_distribution import mixture_state_summary


class SequentialPlannerResponseDecoder(nn.Module):
    """Causal time encoder and native transition memory; no displaced-pose prior."""

    def __init__(self, config: WorldFlowG8Config, dynamics: G8DynamicsConfig, *, closed_loop: bool = False) -> None:
        super().__init__()
        if not config.native_response_dynamics or config.native_response_hypotheses < 2:
            raise ValueError("sequential response requires a native trajectory mixture")
        self.config = config
        self.dynamics = dynamics
        dim = config.model_dim
        self.input_projection = nn.Linear(8, dim)
        self.context_projection = nn.Linear(dim, dim)
        self.position = nn.Parameter(torch.empty(1, config.horizon, dim))
        nn.init.normal_(self.position, std=.02)
        self.decoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            dim, config.num_heads, config.feedforward_dim, config.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        ), config.response_layers)
        self.norm = nn.LayerNorm(dim)
        self.response_scale = nn.Linear(dim, 4)
        nn.init.zeros_(self.response_scale.weight)
        nn.init.zeros_(self.response_scale.bias)
        transition_type = ClosedLoopNativeResponseDecoder if closed_loop else NativeResponseTransitionDecoder
        self.native_transition = transition_type(
            dim, dt_seconds=dynamics.dt_seconds, hypotheses=config.native_response_hypotheses,
        )

    def forward(
        self, condition: Tensor, planner_probe: Tensor, attacks: Tensor,
        temporal_mask: Tensor | None = None, *, ego_anchor: Tensor | None = None,
        previous_longitudinal_acceleration_mps2: Tensor | None = None,
        previous_lateral_acceleration_mps2: Tensor | None = None,
        scene_speed_cap_mps: Tensor | None = None,
    ) -> G8ResponsePrediction:
        # The inherited call signature retains runtime compatibility. Attacker
        # control caps above are deliberately not imposed on emergency ego motion.
        if attacks.ndim != 4 or attacks.shape[-2:] != (self.config.horizon, 4):
            raise ValueError("attacks must be [B,K,T,4]")
        b, k, t, _ = attacks.shape
        d, h = self.config.model_dim, self.config.native_response_hypotheses
        if condition.shape != (b, d) or planner_probe.shape != (b, t, 4):
            raise ValueError("response context/probe shapes do not align")
        if ego_anchor is None or ego_anchor.shape != (b, 4):
            raise ValueError("sequential response requires the observed ego anchor [B,4]")
        mask = torch.ones((b, k, t), dtype=torch.bool, device=attacks.device) if temporal_mask is None else temporal_mask
        if mask.shape != (b, k, t) or mask.dtype != torch.bool or mask.device != attacks.device:
            raise ValueError("response mask must be boolean [B,K,T] on the attack device")
        if not bool(mask.any(-1).all()) or bool((mask[..., 1:] & ~mask[..., :-1]).any()):
            raise ValueError("response observations must be nonempty contiguous prefixes")
        nominal = planner_probe[:, None].expand(-1, k, -1, -1)
        inputs = torch.cat((_normalized_states(attacks), _normalized_states(nominal)), -1)
        inputs = torch.where(mask[..., None], inputs, 0.)
        # No direction/mechanism/contact-time embedding enters this condition.
        context = self.context_projection(condition)[:, None].expand(-1, k, -1).reshape(b * k, d)
        tokens = self.input_projection(inputs).reshape(b * k, t, d) + context[:, None] + self.position
        causal = torch.ones((t, t), device=attacks.device, dtype=torch.bool).triu(1)
        flat_mask = mask.reshape(b * k, t)
        encoded = self.norm(self.decoder(tokens, mask=causal, src_key_padding_mask=~flat_mask))
        # The nominal probe is the ONLY state prior: no legacy bidirectional
        # position residual is stacked before this transition decoder.
        flat_anchor = ego_anchor[:, None].expand(-1, k, -1).reshape(b * k, 4)
        if isinstance(self.native_transition, ClosedLoopNativeResponseDecoder):
            means, scale_delta, logits, mode_features = self.native_transition.closed_loop_distribution(
                flat_anchor, nominal.reshape(b * k, t, 4), encoded, flat_mask,
                attacks.reshape(b * k, t, 4), context,
            )
            scale_prior = self.response_scale(mode_features).reshape(b, k, h, t, 4)
            step_features = mode_features.reshape(b, k, h, t, d)
        else:
            means, scale_delta, logits = self.native_transition.distribution(
                flat_anchor, nominal.reshape(b * k, t, 4), encoded, flat_mask,
                mixture_context=context,
            )
            scale_prior = self.response_scale(encoded).reshape(b, k, 1, t, 4)
            step_features = encoded.reshape(b, k, t, d)
        means = means.reshape(b, k, h, t, 4)
        scales = (scale_prior + scale_delta.reshape(b, k, h, t, 4)).clamp(
                      self.config.response_min_log_scale, self.config.response_max_log_scale)
        logits = logits.reshape(b, k, h)
        mean, log_scale = mixture_state_summary(means, scales, logits)
        features = encoded.reshape(b, k, t, d)
        pooled = (features * mask[..., None]).sum(-2) / mask.sum(-1).clamp_min(1)[..., None]
        return G8ResponsePrediction(
            mean=mean, log_scale=log_scale, interaction_features=pooled,
            component_means=means, component_log_scales=scales, component_logits=logits,
            step_interaction_features=step_features,
        )
