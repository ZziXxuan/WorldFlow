"""Trainable causal geometry first passage with a contact-realization delay.

A shared logistic clearance threshold determines latent first passage. An
independent nonnegative exponential delay spreads its mass over later observed
transitions. Unobserved delayed mass remains in the censored no-event outcome.
This is an explicit two-parameter model assumption, not injected epsilon mass,
not full correlated response uncertainty, and not a change to native labels.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .geometry_events import geometry_first_passage


def delayed_geometry_first_passage(
    margin_m: Tensor,
    direction_logits: Tensor,
    time_mask: Tensor,
    *,
    clearance_scale_m: Tensor,
    delay_scale_s: Tensor,
    dt_seconds: float,
    minimum_response_s: float,
) -> dict[str, Tensor]:
    """Native-event-NLL-compatible log probabilities, with causal prefix masks.

    margin/mask [B,K,T], directions [B,K,T,8], both scales [B,K].
    Positive margin means overlap. Delay is measured in seconds, not frames.
    Finite positive scales and finite margins give finite log support at every
    observed transition even if its margin is not a new maximum.
    """
    # Reuse strict shape/device/prefix validation; never use its rounded CDF
    # subtraction to compute likelihoods.
    geometry_first_passage(
        margin_m,
        direction_logits,
        time_mask,
        clearance_scale_m=clearance_scale_m,
        dt_seconds=dt_seconds,
        minimum_response_s=minimum_response_s,
    )
    if delay_scale_s.shape != margin_m.shape[:2] or not delay_scale_s.is_floating_point():
        raise ValueError("delay scale must be floating [B,K]")
    if delay_scale_s.device != margin_m.device or not bool(torch.isfinite(delay_scale_s).all()):
        raise ValueError("finite delay on the same device required")
    if not bool((delay_scale_s > 0).all()):
        raise ValueError("strictly positive delay required")
    dtype = torch.float64 if margin_m.dtype == torch.float64 else torch.float32
    x = (margin_m.to(dtype) / clearance_scale_m.to(dtype)[..., None]).masked_fill(
        ~time_mask, -torch.inf
    )
    maximum = x.cummax(-1).values
    # F(a)-F(b) = sigmoid(a)*sigmoid(-b)*(1-exp(b-a)). Never subtract
    # two near-one CDFs. Evaluate log1mexp only with a strictly negative input.
    a, b = maximum[..., 1:], maximum[..., :-1]
    record = a > b
    safe_difference = torch.where(record, b - a, torch.full_like(a, -1))
    increments = F.logsigmoid(a) + F.logsigmoid(-b) + torch.log(-torch.expm1(safe_difference))
    latent_log_mass = torch.cat(
        (F.logsigmoid(maximum[..., :1]), increments.masked_fill(~record, -torch.inf)), -1
    )
    horizon = margin_m.shape[-1]
    rate_dt = dt_seconds / delay_scale_s.to(dtype)
    log_delay_bin = torch.log(-torch.expm1(-rate_dt))
    # Stable log-domain causal convolution. Every destination has the finite
    # first latent mass term, so no all-minus-infinity logsumexp backward.
    steps = []
    for destination in range(horizon):
        lag = torch.arange(destination, -1, -1, device=x.device, dtype=dtype)
        steps.append(
            torch.logsumexp(
                latent_log_mass[..., : destination + 1]
                + log_delay_bin[..., None]
                - rate_dt[..., None] * lag,
                -1,
            )
        )
    log_step = torch.stack(steps, -1).masked_fill(~time_mask, -torch.inf)
    count = time_mask.sum(-1)
    index = torch.arange(horizon, device=x.device, dtype=dtype)
    # Exact survival: no latent contact by observed prefix OR latent contact
    # whose realization delay exceeds the remainder of that prefix.
    log_latent_none = F.logsigmoid(-maximum.gather(-1, (count - 1)[..., None]).squeeze(-1))
    tail = (latent_log_mass - rate_dt[..., None] * (count[..., None] - index)).masked_fill(
        ~time_mask, -torch.inf
    )
    log_none = torch.logaddexp(log_latent_none, torch.logsumexp(tail, -1))
    log_collision = torch.logsumexp(log_step, -1)
    log_event = log_step[..., None] + direction_logits.to(dtype).log_softmax(-1)
    log_mode = torch.logsumexp(log_event, -2)
    time = (index + 1) * dt_seconds
    late = time >= minimum_response_s - 1e-6
    joint = log_event.exp()
    return {
        "event_log_probability": log_event,
        "event_step_log_probability": log_step,
        "no_event_log_probability": log_none,
        "collision_log_probability": log_collision,
        "collision_logit": log_collision - log_none,
        "collision_probability": log_collision.exp(),
        "direction_logits": log_mode - log_collision[..., None],
        "direction_probability": (log_mode - log_collision[..., None]).exp(),
        "collision_direction_probability": log_mode.exp(),
        "eligible_first_contact_direction_probability": joint[..., late, :].sum(-2),
        "early_first_contact_probability": joint[..., ~late, :].sum((-1, -2)),
        "ttc_mean_s": (log_step.exp() * time).sum(-1) + log_none.exp() * count * dt_seconds,
        "ttc_given_contact_mean_s": ((log_step - log_collision[..., None]).exp() * time).sum(-1),
    }


class GeometryFirstContactDistribution(nn.Module):
    """Fit global clearance/delay scales with native event NLL, not pseudo-labels.

    This module is not installed in any existing checkpoint or runner. It has
    no unrestricted learned risk offset. Parameters require calibration before
    its probabilities can be used as the generator's opponent.
    """

    def __init__(self, clearance_scale_m: float = 0.1, delay_scale_s: float = 0.1):
        super().__init__()
        if any(not math.isfinite(v) or v <= 0 for v in (clearance_scale_m, delay_scale_s)):
            raise ValueError("positive finite initial scales required")
        self.log_clearance_scale = nn.Parameter(torch.tensor(math.log(clearance_scale_m)))
        self.log_delay_scale = nn.Parameter(torch.tensor(math.log(delay_scale_s)))

    def forward(self, margin_m, direction_logits, time_mask, *, dt_seconds, minimum_response_s):
        return delayed_geometry_first_passage(
            margin_m,
            direction_logits,
            time_mask,
            clearance_scale_m=self.log_clearance_scale.exp().expand(margin_m.shape[:2]),
            delay_scale_s=self.log_delay_scale.exp().expand(margin_m.shape[:2]),
            dt_seconds=dt_seconds,
            minimum_response_s=minimum_response_s,
        )
