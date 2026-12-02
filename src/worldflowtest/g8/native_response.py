"""Learn native ego transitions separately from intervention admissibility.

The four simulator observables are planar position, speed, and body heading.
Body-frame displacement is allowed to include lateral slip and contact motion;
it is not forced to follow the heading by an attacker comfort envelope. Speed
is integrated in log1p coordinates to retain a non-negative state. This is an
empirical transition model, not a claim of exact rigid-body force simulation.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def native_response_transitions(
    anchor: Tensor, trajectory: Tensor, *, dt_seconds: float
) -> Tensor:
    """Encode a state trace as body displacement/log-speed/yaw rates [B,T,4]."""
    if trajectory.ndim != 3 or trajectory.shape[-1] != 4:
        raise ValueError("native response must have shape [B,T,4]")
    if trajectory.shape[1] == 0 or anchor.shape != (trajectory.shape[0], 4):
        raise ValueError("native response requires a matching anchor and nonempty horizon")
    if anchor.device != trajectory.device or anchor.dtype != trajectory.dtype:
        raise ValueError("native states must share dtype and device")
    if not anchor.is_floating_point():
        raise TypeError("native states must be floating point")
    if not math.isfinite(dt_seconds) or dt_seconds <= 0:
        raise ValueError("native transition timestep must be finite and positive")
    previous = torch.cat((anchor[:, None], trajectory[:, :-1]), dim=1)
    displacement = trajectory[..., :2] - previous[..., :2]
    cosine, sine = previous[..., 3].cos(), previous[..., 3].sin()
    longitudinal = cosine * displacement[..., 0] + sine * displacement[..., 1]
    lateral = -sine * displacement[..., 0] + cosine * displacement[..., 1]
    speed_delta = trajectory[..., 2].clamp_min(0).log1p() - previous[..., 2].clamp_min(0).log1p()
    yaw_delta = trajectory[..., 3] - previous[..., 3]
    yaw_delta = torch.atan2(yaw_delta.sin(), yaw_delta.cos())
    return torch.stack((longitudinal, lateral, speed_delta, yaw_delta), -1) / dt_seconds


def integrate_native_response_transitions(
    anchor: Tensor, transitions: Tensor, *, dt_seconds: float
) -> Tensor:
    """Compose learned native increments without imposing attacker limits."""
    if transitions.ndim != 3 or transitions.shape[-1] != 4:
        raise ValueError("native transitions must have shape [B,T,4]")
    if transitions.shape[1] == 0 or anchor.shape != (transitions.shape[0], 4):
        raise ValueError("native integration requires matching nonempty states")
    if anchor.device != transitions.device or anchor.dtype != transitions.dtype:
        raise ValueError("native integration tensors must share dtype and device")
    if not anchor.is_floating_point():
        raise TypeError("native integration tensors must be floating point")
    if not math.isfinite(dt_seconds) or dt_seconds <= 0:
        raise ValueError("native transition timestep must be finite and positive")
    position = anchor[:, :2]
    log_speed = anchor[:, 2].clamp_min(0).log1p()
    yaw = anchor[:, 3]
    states = []
    for increment in (transitions * dt_seconds).unbind(dim=1):
        cosine, sine = yaw.cos(), yaw.sin()
        world_delta = torch.stack(
            (cosine * increment[:, 0] - sine * increment[:, 1],
             sine * increment[:, 0] + cosine * increment[:, 1]), dim=-1
        )
        position = position + world_delta
        log_speed = (log_speed + increment[:, 2]).clamp_min(0)
        yaw = yaw + increment[:, 3]
        yaw = torch.atan2(yaw.sin(), yaw.cos())
        states.append(torch.cat((position, log_speed.expm1()[:, None], yaw[:, None]), -1))
    return torch.stack(states, dim=1)


class NativeResponseTransitionDecoder(nn.Module):
    """Causal recurrent corrections to the inherited response prior.

    Zero-initialized correction preserves the prior numerically. The GRU
    learns temporal response innovations from native supervision; no teacher
    model or generated pseudo-labels are involved. The scale buffer expresses
    units for optimization and is not an upper bound on predicted motion.
    """

    transition_scales: Tensor

    def __init__(self, model_dim: int, *, dt_seconds: float, hypotheses: int = 1) -> None:
        super().__init__()
        self.dt_seconds = dt_seconds
        self.hypotheses = hypotheses
        self.input_norm = nn.LayerNorm(model_dim + 4)
        self.memory = nn.GRU(model_dim + 4, model_dim, num_layers=2, batch_first=True)
        self.output = nn.Linear(model_dim, 4)
        self.register_buffer("transition_scales", torch.tensor([10.0, 10.0, 1.0, 1.0]))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.modal_output = nn.Linear(model_dim, hypotheses * 8) if hypotheses > 1 else None
        self.modal_weight = nn.Linear(model_dim, hypotheses) if hypotheses > 1 else None
        if self.modal_output is not None and self.modal_weight is not None:
            nn.init.normal_(self.modal_output.weight, std=1e-3)
            nn.init.zeros_(self.modal_output.bias)
            nn.init.zeros_(self.modal_weight.weight)
            nn.init.zeros_(self.modal_weight.bias)

    def _rates_and_hidden(
        self, anchor: Tensor, prior: Tensor, features: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        if features.shape[:2] != prior.shape[:2] or mask.shape != prior.shape[:2]:
            raise ValueError("native response features/mask must align with the prior")
        if mask.dtype != torch.bool:
            raise TypeError("native response mask must be boolean")
        prior_rates = native_response_transitions(
            anchor.float(), prior.float(), dt_seconds=self.dt_seconds
        )
        inputs = torch.cat(
            (features, (prior_rates / self.transition_scales).to(features.dtype)), -1
        )
        inputs = torch.where(mask[..., None], inputs, torch.zeros_like(inputs))
        # Native guidance differentiates through the model in eval mode.
        # cuDNN RNN eval does not keep the backward reserve needed there.
        with torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled
            and (self.training or not torch.is_grad_enabled())
        ):
            hidden, _ = self.memory(self.input_norm(inputs))
        rates = prior_rates + self.output(hidden).float() * self.transition_scales
        rates = torch.where(mask[..., None], rates, prior_rates)
        return rates, hidden

    def forward(self, anchor: Tensor, prior: Tensor, features: Tensor, mask: Tensor) -> Tensor:
        rates, _ = self._rates_and_hidden(anchor, prior, features, mask)
        with torch.autocast(device_type=prior.device.type, enabled=False):
            return integrate_native_response_transitions(
                anchor.float(), rates.float(), dt_seconds=self.dt_seconds
            ).to(prior.dtype)

    def distribution(
        self, anchor: Tensor, prior: Tensor, features: Tensor, mask: Tensor,
        *, mixture_context: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self.modal_output is None or self.modal_weight is None:
            raise ValueError("response mixture requires multiple hypotheses")
        rates, hidden = self._rates_and_hidden(anchor, prior, features, mask)
        batch, horizon, _ = prior.shape
        raw = self.modal_output(hidden).float().reshape(batch, horizon, self.hypotheses, 8)
        raw = raw.transpose(1, 2)
        innovations = raw[..., :4] * self.transition_scales
        innovations = torch.where(mask[:, None, :, None], innovations, 0.0)
        modal_rates = rates[:, None] + innovations
        modal_anchor = anchor[:, None].expand(-1, self.hypotheses, -1).reshape(-1, 4)
        with torch.autocast(device_type=prior.device.type, enabled=False):
            means = integrate_native_response_transitions(
                modal_anchor.float(), modal_rates.reshape(-1, horizon, 4).float(),
                dt_seconds=self.dt_seconds,
            ).reshape(batch, self.hypotheses, horizon, 4)
        if mixture_context is not None and mixture_context.shape != (batch, hidden.shape[-1]):
            raise ValueError("episode mixture context must be [B,D]")
        pooled = ((hidden * mask[..., None]).sum(1) / mask.sum(1).clamp_min(1)[:, None]
                  if mixture_context is None else mixture_context)
        return means, raw[..., 4:], self.modal_weight(pooled).float()
