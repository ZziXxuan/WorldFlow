"""Experimental trajectory-level random-clearance first passage, NOT production.

A single logistic clearance threshold is shared over the trajectory. The CDF
of contact by t is sigmoid(max_{s<=t} margin_s / scale). Unlike independent
per-step contact draws, repeated identical geometry adds no event probability.
This assumption is not a calibrated response distribution. In particular, a
non-record margin has zero first-event mass: do not plug into native_event_nll
without addressing that restricted support. Native labels are never inputs.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def geometry_first_passage(
    margin_m: Tensor,
    direction_logits: Tensor,
    time_mask: Tensor,
    *,
    clearance_scale_m: Tensor,
    dt_seconds: float,
    minimum_response_s: float,
) -> dict[str, Tensor]:
    """Return diagnostic probability masses for positive-on-overlap SAT margins.

    Shapes: margin/mask [B,K,T], direction [B,K,T,8], scale [B,K].
    Scale describes a shared signed-clearance error, NOT the response decoder's
    four marginal standard deviations or a vehicle safety tolerance.
    """
    if margin_m.ndim != 3 or not margin_m.is_floating_point():
        raise ValueError("floating margins must be [B,K,T]")
    if direction_logits.shape != (*margin_m.shape, 8) or not direction_logits.is_floating_point():
        raise ValueError("floating directions must be [B,K,T,8]")
    if time_mask.shape != margin_m.shape or time_mask.dtype != torch.bool:
        raise ValueError("boolean prefix mask required")
    if margin_m.shape[-1] == 0 or not bool(time_mask.any(-1).all()):
        raise ValueError("nonempty observed prefixes required")
    if bool((time_mask[..., 1:] & ~time_mask[..., :-1]).any()):
        raise ValueError("observations must be contiguous prefixes")
    if clearance_scale_m.shape != margin_m.shape[:2] or not clearance_scale_m.is_floating_point():
        raise ValueError("floating clearance scale must be [B,K]")
    if any(x.device != margin_m.device for x in (direction_logits, time_mask, clearance_scale_m)):
        raise ValueError("all inputs must share a device")
    if not all(
        bool(torch.isfinite(x).all()) for x in (margin_m, direction_logits, clearance_scale_m)
    ):
        raise ValueError("finite inputs required, including padded values")
    if not bool((clearance_scale_m > 0).all()):
        raise ValueError("strictly positive clearance scale required")
    if not math.isfinite(dt_seconds) or dt_seconds <= 0:
        raise ValueError("positive finite dt required")
    if not math.isfinite(minimum_response_s) or minimum_response_s < 0:
        raise ValueError("nonnegative finite response time required")
    dtype = torch.float64 if margin_m.dtype == torch.float64 else torch.float32
    scaled = margin_m.to(dtype) / clearance_scale_m.to(dtype)[..., None]
    cdf = scaled.sigmoid().masked_fill(~time_mask, 0).cummax(-1).values
    previous = torch.cat((torch.zeros_like(cdf[..., :1]), cdf[..., :-1]), -1)
    step_mass = cdf - previous
    mode_mass = step_mass[..., None] * direction_logits.to(dtype).softmax(-1)
    time = torch.arange(1, margin_m.shape[-1] + 1, device=margin_m.device, dtype=dtype) * dt_seconds
    late = time >= minimum_response_s - 1e-6
    return {
        "event_probability": mode_mass,
        "event_step_probability": step_mass,
        "collision_probability": cdf[..., -1],
        "no_event_probability": 1 - cdf[..., -1],
        "collision_direction_probability": mode_mass.sum(-2),
        "eligible_first_contact_direction_probability": mode_mass[..., late, :].sum(-2),
        "early_first_contact_probability": mode_mass[..., ~late, :].sum((-1, -2)),
        "restricted_mean_time_s": (step_mass * time).sum(-1)
        + (1 - cdf[..., -1]) * time_mask.sum(-1) * dt_seconds,
    }
