"""A normalized first-event time/direction distribution, including no contact.

All steps, including too-early contacts, consume survival probability. Excluding
early events from attack credit must not relabel a later contact as the first.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor


def first_event_distribution(
    hazard_logits: Tensor,
    direction_logits: Tensor,
    time_mask: Tensor,
    *,
    dt_seconds: float,
    minimum_response_s: float,
) -> dict[str, Tensor]:
    if hazard_logits.ndim != 3 or direction_logits.shape != (*hazard_logits.shape, 8):
        raise ValueError("event logits must be [B,K,T] and [B,K,T,8]")
    if time_mask.dtype != torch.bool or time_mask.shape != hazard_logits.shape:
        raise ValueError("event mask must be boolean [B,K,T]")
    if not bool(time_mask.any(-1).all()) or bool((time_mask[..., 1:] & ~time_mask[..., :-1]).any()):
        raise ValueError("event observations must be nonempty contiguous prefixes")
    if not 0 < dt_seconds or not 0 <= minimum_response_s:
        raise ValueError("event time scales must be nonnegative, dt strictly positive")
    if not torch.isfinite(hazard_logits).all() or not torch.isfinite(direction_logits).all():
        raise ValueError("event logits must be finite")
    if hazard_logits.device != direction_logits.device or time_mask.device != hazard_logits.device:
        raise ValueError("event tensors must share a device")
    logits = hazard_logits.float()
    log_no_step = F.logsigmoid(-logits).masked_fill(~time_mask, 0.0)
    cumulative = log_no_step.cumsum(-1)
    before = torch.cat((torch.zeros_like(cumulative[..., :1]), cumulative[..., :-1]), -1)
    log_step = (before + F.logsigmoid(logits)).masked_fill(~time_mask, -torch.inf)
    log_mode_step = log_step[..., None] + F.log_softmax(direction_logits.float(), -1)
    log_mode = torch.logsumexp(log_mode_step, -2)
    log_collision = torch.logsumexp(log_step, -1)
    log_no_event = cumulative[..., -1]
    time = torch.arange(1, logits.shape[-1] + 1, device=logits.device).float() * dt_seconds
    late = time >= minimum_response_s - 1e-6
    event_mass = log_mode_step.exp()
    late_mass = (event_mass * late[None, None, :, None]).sum(-2)
    conditional_time = (log_step - log_collision[..., None]).exp()
    restricted_mean = (log_step.exp() * time).sum(-1) + log_no_event.exp() * time_mask.sum(
        -1
    ) * dt_seconds
    return {
        "event_log_probability": log_mode_step,
        "event_step_log_probability": log_step,
        "no_event_log_probability": log_no_event,
        "collision_log_probability": log_collision,
        "collision_logit": log_collision - log_no_event,
        "collision_probability": log_collision.exp(),
        "direction_logits": log_mode - log_collision[..., None],
        "direction_probability": (log_mode - log_collision[..., None]).exp(),
        "collision_direction_probability": log_mode.exp(),
        "eligible_first_contact_direction_probability": late_mass,
        "early_first_contact_probability": (event_mass * (~late)[None, None, :, None]).sum(
            (-1, -2)
        ),
        "ttc_mean_s": restricted_mean,
        "ttc_given_contact_mean_s": (conditional_time * time).sum(-1),
    }


def native_event_nll(
    prediction: Mapping[str, Tensor], batch: Mapping[str, Tensor], *, dt_seconds: float
) -> Tensor:
    """One likelihood per known native outcome; marginalize unknown time/direction.

    A known no-collision prefix is right censored. Unknown collision labels do
    not become negatives. Native outcomes are never recomputed from predictions.
    """
    log_event = prediction["event_log_probability"][:, 0]
    n, horizon, _ = log_event.shape
    known = batch["collision_mask"].bool()
    collision = batch["collision_target"] > 0.5
    time_known = known & collision & batch["ttc_mask"]
    direction_known = (
        known
        & collision
        & batch["collision_direction_mask"]
        & batch["collision_direction_reliable"]
    )
    ttc = batch["ttc_target_s"].float()
    safe_ttc = torch.where(time_known, ttc, torch.full_like(ttc, dt_seconds))
    if not bool(torch.isfinite(safe_ttc).all()):
        raise ValueError("known native contact time must be finite")
    # Native timestamps represent the first contacted transition; ignore only
    # float32 rounding at the exact transition boundary, not whole time steps.
    index = torch.ceil(safe_ttc / dt_seconds - 1e-5).long() - 1
    if bool((time_known & ((index < 0) | (index >= horizon))).any()):
        raise ValueError("known native contact lies outside observed horizon")
    index = index.clamp(0, horizon - 1)
    observed = batch["ego_future_mask"] & batch["attack_future_mask"]
    if bool((time_known & ~observed.gather(1, index[:, None])[:, 0]).any()):
        raise ValueError("known native contact lies in an unobserved transition")
    directions = batch["collision_direction_target"].long()
    if bool((direction_known & ((directions < 0) | (directions >= 8))).any()):
        raise ValueError("known native contact direction outside eight classes")
    directions = directions.clamp(0, 7)
    rows = torch.arange(n, device=log_event.device)
    # Use finite dummy gathers for unknown-time rows even with masked prefixes.
    joint = log_event[rows, index, directions]
    at_time = prediction["event_step_log_probability"][:, 0][rows, index]
    at_direction = torch.logsumexp(log_event, 1)[rows, directions]
    contact = prediction["collision_log_probability"][:, 0]
    contact = torch.where(direction_known, at_direction, contact)
    contact = torch.where(time_known, torch.where(direction_known, joint, at_time), contact)
    log_likelihood = torch.where(collision, contact, prediction["no_event_log_probability"][:, 0])
    return torch.where(known, -log_likelihood, 0.0).sum() / known.sum().clamp_min(1)


def credited_mode_mass(prediction: Mapping[str, Tensor]) -> Tensor:
    """Already-joint contact/direction mass: multiply validity/offroad exactly once."""
    return cast(
        Tensor,
        (
            prediction["eligible_first_contact_direction_probability"].float()
            * prediction["validity_probability"].float()[..., None]
            * (1 - prediction["offroad_probability"].float())[..., None]
        ),
    )
