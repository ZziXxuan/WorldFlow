"""Execution-validity constraints for attacker interactions with third parties."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def constant_velocity_third_party_min_distance(
    candidates: Tensor,
    candidate_mask: Tensor,
    neighbor_history: Tensor,
    neighbor_history_mask: Tensor,
    *,
    dt_seconds: float,
) -> Tensor:
    """Predict minimum attacker-to-other-neighbor center distance in meters.

    The ego and designated attacker are not part of ``neighbor_history``. Each
    third party is extrapolated from its last valid state with constant speed
    and yaw.  The result has shape ``[B,K]`` and is infinity when a scene has no
    observed third party.  This is an execution-admissibility signal, not a
    simulator failure label.
    """

    if candidates.ndim != 4 or candidates.shape[-1] != 4:
        raise ValueError("candidates must have shape [B,K,T,4]")
    batch_size, candidate_count, horizon, _ = candidates.shape
    if candidate_mask.shape != (batch_size, candidate_count, horizon):
        raise ValueError("candidate_mask must have shape [B,K,T]")
    if candidate_mask.dtype != torch.bool:
        raise TypeError("candidate_mask must be boolean")
    if neighbor_history.ndim != 4 or neighbor_history.shape[0] != batch_size:
        raise ValueError("neighbor_history must have shape [B,N,H,4]")
    if neighbor_history.shape[-1] != 4:
        raise ValueError("neighbor_history must end in four state components")
    if neighbor_history_mask.shape != neighbor_history.shape[:-1]:
        raise ValueError("neighbor_history_mask must match [B,N,H]")
    if neighbor_history_mask.dtype != torch.bool:
        raise TypeError("neighbor_history_mask must be boolean")
    tensors = (candidate_mask, neighbor_history, neighbor_history_mask)
    if any(value.device != candidates.device for value in tensors):
        raise ValueError("interaction-validity tensors must share a device")
    if not math.isfinite(dt_seconds) or dt_seconds <= 0.0:
        raise ValueError("dt_seconds must be finite and positive")

    neighbor_count = int(neighbor_history.shape[1])
    if neighbor_count == 0:
        return torch.full(
            (batch_size, candidate_count),
            torch.inf,
            dtype=torch.float32,
            device=candidates.device,
        )
    history_steps = int(neighbor_history.shape[2])
    indices = torch.arange(history_steps, device=candidates.device)
    last_indices = torch.where(
        neighbor_history_mask,
        indices.view(1, 1, -1),
        torch.full_like(indices.view(1, 1, -1), -1),
    ).amax(dim=-1)
    neighbor_present = last_indices >= 0
    safe_indices = last_indices.clamp_min(0)
    gather = safe_indices[..., None, None].expand(-1, -1, 1, 4)
    last_state = neighbor_history.float().gather(2, gather).squeeze(2)

    times = (
        torch.arange(1, horizon + 1, device=candidates.device, dtype=torch.float32)
        * float(dt_seconds)
    )
    direction = torch.stack(
        (torch.cos(last_state[..., 3]), torch.sin(last_state[..., 3])), dim=-1
    )
    neighbor_position = (
        last_state[..., None, :2]
        + last_state[..., None, 2:3] * direction[..., None, :] * times[None, None, :, None]
    )
    delta = (
        candidates.float()[:, :, None, :, :2]
        - neighbor_position[:, None, :, :, :]
    )
    distance = torch.linalg.vector_norm(delta, dim=-1)
    valid = candidate_mask[:, :, None, :] & neighbor_present[:, None, :, None]
    distance = distance.masked_fill(~valid, torch.inf)
    return distance.amin(dim=(-1, -2))


def recorded_future_third_party_min_distance(
    candidates: Tensor,
    candidate_mask: Tensor,
    candidate_actor_indices: Tensor,
    actor_nominal_future: Tensor,
    actor_nominal_future_mask: Tensor,
) -> Tensor:
    """Return distance to every *other* actor's recorded nominal future.

    Unlike constant-velocity extrapolation, this uses the replay future already
    present in the actor-set world input.  The designated actor is removed per
    candidate, so the result measures only unintended third-party interaction.
    It is an outcome-independent geometric guard, not a collision label.
    """

    if candidates.ndim != 4 or candidates.shape[-1] != 4:
        raise ValueError("candidates must have shape [B,K,T,4]")
    batch, candidate_count, horizon, _ = candidates.shape
    if candidate_mask.shape != (batch, candidate_count, horizon):
        raise ValueError("candidate_mask must have shape [B,K,T]")
    if candidate_mask.dtype != torch.bool:
        raise TypeError("candidate_mask must be boolean")
    if (
        actor_nominal_future.ndim != 4
        or actor_nominal_future.shape[0] != batch
        or actor_nominal_future.shape[2:] != (horizon, 4)
    ):
        raise ValueError("actor_nominal_future must have shape [B,A,T,4]")
    if (
        actor_nominal_future_mask.shape != actor_nominal_future.shape[:-1]
        or actor_nominal_future_mask.dtype != torch.bool
    ):
        raise ValueError("actor_nominal_future_mask must be boolean [B,A,T]")
    if candidate_actor_indices.shape != (batch, candidate_count):
        raise ValueError("candidate_actor_indices must have shape [B,K]")
    if candidate_actor_indices.is_floating_point() or candidate_actor_indices.is_complex():
        raise TypeError("candidate_actor_indices must be integer")
    tensors = (
        candidate_mask,
        candidate_actor_indices,
        actor_nominal_future,
        actor_nominal_future_mask,
    )
    if any(value.device != candidates.device for value in tensors):
        raise ValueError("recorded-future interaction tensors must share one device")
    if not torch.isfinite(candidates).all() or not torch.isfinite(
        actor_nominal_future
    ).all():
        raise ValueError("recorded-future interaction states must be finite")
    actor_count = int(actor_nominal_future.shape[1])
    if actor_count == 0 or torch.any(
        (candidate_actor_indices < 0) | (candidate_actor_indices >= actor_count)
    ):
        raise ValueError("candidate actor index lies outside the actor set")

    delta = (
        candidates.float()[:, :, None, :, :2]
        - actor_nominal_future.float()[:, None, :, :, :2]
    )
    distance = torch.linalg.vector_norm(delta, dim=-1)
    actor_ids = torch.arange(actor_count, device=candidates.device)
    other_actor = actor_ids.view(1, 1, actor_count) != candidate_actor_indices[..., None]
    valid = (
        candidate_mask[:, :, None]
        & actor_nominal_future_mask[:, None]
        & other_actor[..., None]
    )
    return distance.masked_fill(~valid, torch.inf).amin(dim=(-1, -2))


def third_party_execution_validity_probability(
    minimum_center_distance_m: Tensor,
    *,
    invalid_logit_distance_weight: float,
    invalid_logit_bias: float,
    distance_clip_m: float,
) -> Tensor:
    """Return train-fitted probability of avoiding a third-party contact."""

    if minimum_center_distance_m.ndim != 2:
        raise ValueError("minimum_center_distance_m must have shape [B,K]")
    values = (
        invalid_logit_distance_weight,
        invalid_logit_bias,
        distance_clip_m,
    )
    if not all(math.isfinite(value) for value in values) or distance_clip_m <= 0.0:
        raise ValueError("validity calibration parameters must be finite with positive clip")
    if torch.isnan(minimum_center_distance_m).any():
        raise ValueError("minimum_center_distance_m must not contain NaN")
    distance = minimum_center_distance_m.float().clamp(0.0, float(distance_clip_m))
    invalid_logit = (
        float(invalid_logit_distance_weight) * distance + float(invalid_logit_bias)
    )
    return torch.sigmoid(-invalid_logit)


def expected_valid_failure_probability(
    failure_probability: Tensor,
    execution_validity_probability: Tensor,
    *,
    validity_strength: float,
) -> Tensor:
    """Softly penalize likely-invalid attacks without reducing simulator budget."""

    if failure_probability.ndim != 3:
        raise ValueError("failure_probability must have shape [B,P,K]")
    if execution_validity_probability.shape != (
        failure_probability.shape[0],
        failure_probability.shape[2],
    ):
        raise ValueError("execution validity must have shape [B,K]")
    if execution_validity_probability.device != failure_probability.device:
        raise ValueError("failure and validity probabilities must share a device")
    if not math.isfinite(validity_strength) or not 0.0 <= validity_strength <= 1.0:
        raise ValueError("validity_strength must lie in [0, 1]")
    factor = (
        (1.0 - float(validity_strength))
        + float(validity_strength) * execution_validity_probability.float()
    )
    return (failure_probability.float() * factor[:, None]).clamp_(0.0, 1.0)


__all__ = [
    "constant_velocity_third_party_min_distance",
    "expected_valid_failure_probability",
    "recorded_future_third_party_min_distance",
    "third_party_execution_validity_probability",
]
