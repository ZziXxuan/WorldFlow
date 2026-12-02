"""State-feedback native response rollouts, without a teacher at inference.

Each hypothesis owns its ego state and recurrent memory. The next transition
reads that predicted state and the current attack endpoint. This is a learned
net simulator transition (including contact), not an exact planner-action law.
"""

from __future__ import annotations

from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .native_response import NativeResponseTransitionDecoder, native_response_transitions


def joint_response_features(ego: Tensor, nominal: Tensor, attacker: Tensor) -> Tensor:
    """Twelve metric/unit-normalized observables; no hard ego motion limits."""
    error = ego[..., :2] - nominal[..., :2]
    c, s = nominal[..., 3].cos(), nominal[..., 3].sin()
    heading = ego[..., 3] - nominal[..., 3]
    relative = attacker[..., :2] - ego[..., :2]
    ec, es = ego[..., 3].cos(), ego[..., 3].sin()
    angle = attacker[..., 3] - ego[..., 3]
    return torch.stack((
        (c * error[..., 0] + s * error[..., 1]) / 10,
        (-s * error[..., 0] + c * error[..., 1]) / 10,
        (ego[..., 2] - nominal[..., 2]) / 15, heading.sin(), heading.cos() - 1,
        (ec * relative[..., 0] + es * relative[..., 1]) / 10,
        (-es * relative[..., 0] + ec * relative[..., 1]) / 10,
        (attacker[..., 2] * angle.cos() - ego[..., 2]) / 15,
        attacker[..., 2] * angle.sin() / 15, angle.sin(), angle.cos(), ego[..., 2] / 15,
    ), -1)


def _gru_step(x: Tensor, hidden: Tensor, wi: Tensor, wh: Tensor, bi: Tensor, bh: Tensor) -> Tensor:
    """PyTorch GRU gate order, explicit for differentiable per-step state feedback."""
    ir, iz, inn = F.linear(x, wi, bi).chunk(3, -1)
    hr, hz, hn = F.linear(hidden, wh, bh).chunk(3, -1)
    reset, update = (ir + hr).sigmoid(), (iz + hz).sigmoid()
    candidate = (inn + reset * hn).tanh()
    return candidate + update * (hidden - candidate)


class ClosedLoopNativeResponseDecoder(NativeResponseTransitionDecoder):
    """Replace sequence-then-integration with interleaved memory/state updates.

    Existing GRU and hypothesis-head weights are reused. Zero state-input
    projection gives the old rollout up to backend roundoff, not an extra
    trajectory correction after it. Training opens a state-to-memory path.
    """

    def __init__(self, model_dim: int, *, dt_seconds: float, hypotheses: int) -> None:
        super().__init__(model_dim, dt_seconds=dt_seconds, hypotheses=hypotheses)
        self.state_input = nn.Linear(12, model_dim, bias=False)
        nn.init.zeros_(self.state_input.weight)

    def closed_loop_distribution(
        self, anchor: Tensor, prior: Tensor, features: Tensor, mask: Tensor,
        attacks: Tensor, mixture_context: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.modal_output is None or self.modal_weight is None:
            raise ValueError("closed-loop response requires multiple hypotheses")
        n, t, d = features.shape
        h = self.hypotheses
        if prior.shape != (n, t, 4) or attacks.shape != prior.shape or anchor.shape != (n, 4):
            raise ValueError("closed-loop native states do not align")
        if mask.shape != (n, t) or mask.dtype != torch.bool or mixture_context.shape != (n, d):
            raise ValueError("closed-loop mask/context do not align")
        prior_rates = native_response_transitions(anchor.float(), prior.float(), dt_seconds=self.dt_seconds)
        previous_prior = torch.cat((anchor[:, None], prior[:, :-1]), 1).float()
        state = anchor[:, None].expand(-1, h, -1).float()
        position, yaw = state[..., :2], state[..., 3]
        log_speed = state[..., 2].clamp_min(0).log1p()
        hidden0 = features.new_zeros(n * h, d)
        hidden1 = features.new_zeros(n * h, d)
        outputs, scales, event_features = [], [], []
        mode_weight = self.modal_output.weight.reshape(h, 8, d)
        mode_bias = self.modal_output.bias.reshape(h, 8)
        # functional_call temporarily replaces parameters with detached tensors.
        # getattr supports both representations without breaking the input VJP.
        gru0 = tuple(cast(Tensor, getattr(self.memory, name + '_l0')) for name in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh'))
        gru1 = tuple(cast(Tensor, getattr(self.memory, name + '_l1')) for name in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh'))
        for step in range(t):
            # Never teacher-force native ego labels into a free-running rollout.
            feedback = joint_response_features(
                state, previous_prior[:, step, None], attacks[:, step, None].float())
            conditioned = features[:, step, None] + self.state_input(feedback.to(features.dtype))
            rate_prior = prior_rates[:, step, None].expand(-1, h, -1)
            memory_input = torch.cat((conditioned, (rate_prior / self.transition_scales).to(features.dtype)), -1)
            active = mask[:, step, None, None]
            memory_input = torch.where(active, memory_input, 0.).reshape(n * h, d + 4)
            next0 = _gru_step(self.input_norm(memory_input), hidden0, *gru0)
            next1 = _gru_step(next0, hidden1, *gru1)
            hidden0 = torch.where(active.expand(-1, h, 1).reshape(n * h, 1), next0, hidden0)
            hidden1 = torch.where(active.expand(-1, h, 1).reshape(n * h, 1), next1, hidden1)
            hidden = hidden1.reshape(n, h, d)
            raw = torch.einsum('nhd,hqd->nhq', hidden, mode_weight).float() + mode_bias.float()
            rates = rate_prior + (self.output(hidden).float() + raw[..., :4]) * self.transition_scales
            rates = torch.where(active, rates, rate_prior)
            # Keep log-speed internally, avoiding repeated exp/log round trips.
            increment = rates * self.dt_seconds
            c, s = yaw.cos(), yaw.sin()
            position = position + torch.stack((c * increment[..., 0] - s * increment[..., 1],
                                               s * increment[..., 0] + c * increment[..., 1]), -1)
            log_speed = (log_speed + increment[..., 2]).clamp_min(0)
            yaw = yaw + increment[..., 3]
            yaw = torch.atan2(yaw.sin(), yaw.cos())
            state = torch.cat((position, log_speed.expm1()[..., None], yaw[..., None]), -1)
            outputs.append(state)
            scales.append(raw[..., 4:])
            event_features.append(conditioned)
        return (torch.stack(outputs, -2), torch.stack(scales, -2),
                self.modal_weight(mixture_context).float(), torch.stack(event_features, -2))
