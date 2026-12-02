"""Interpretable PCWM collision modes for budgeted game selection.

The simulator remains the authority for observed outcomes.  These features
only describe the collision geometry predicted by the planner-conditioned
world model and are used to allocate a small simulator budget across distinct
attack families, contact sectors, and event-time bins.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .vehicle_geometry import aligned_obb_sat


CONTACT_SECTORS = ("front", "rear", "left", "right")
TIME_BINS = ("early", "middle", "late")


@dataclass(frozen=True)
class PredictedCollisionOutcomes:
    """Dense outcome features and their auditable hard descriptors."""

    features: Tensor
    feature_names: tuple[str, ...]
    contact_sector_index: Tensor
    time_bin_index: Tensor
    peak_collision_step: Tensor
    peak_collision_margin_m: Tensor


def predicted_collision_outcomes(
    predicted_ego: Tensor,
    candidates: Tensor,
    collision_probability: Tensor,
    attack_mask: Tensor,
    *,
    ego_size_m: Tensor,
    attacker_size_m: Tensor,
    risk_type_ids: Tensor,
    risk_type_names: tuple[str, ...],
) -> PredictedCollisionOutcomes:
    """Build risk-weighted mode features in physical local coordinates.

    Parameters follow ``[B,P,K,T,4]`` for ego responses, ``[B,K,T,4]`` for
    attacker candidates and ``[B,P,K]`` for collision probability.  Every
    feature lies in ``[0,1]``.  The calibrated/geometry collision probability
    is validated here because it establishes that the descriptor came from a
    collision-aware screening pass, but it is deliberately *not* multiplied
    into the categorical modes.  Failure likelihood already appears in the
    selector's base payoff; multiplying twice makes coverage vanish whenever
    absolute probabilities are small even if their ranking is informative.
    """

    if predicted_ego.ndim != 5 or predicted_ego.shape[-1] != 4:
        raise ValueError("predicted_ego must have shape [B,P,K,T,4]")
    if candidates.ndim != 4 or candidates.shape[-1] != 4:
        raise ValueError("candidates must have shape [B,K,T,4]")
    batch, planners, candidate_count, horizon, _ = predicted_ego.shape
    if tuple(candidates.shape) != (batch, candidate_count, horizon, 4):
        raise ValueError("candidates do not align with predicted_ego")
    if tuple(collision_probability.shape) != (batch, planners, candidate_count):
        raise ValueError("collision_probability must have shape [B,P,K]")
    if tuple(attack_mask.shape) != (batch, candidate_count, horizon):
        raise ValueError("attack_mask must have shape [B,K,T]")
    if tuple(ego_size_m.shape) != (batch, 2) or tuple(attacker_size_m.shape) != (
        batch,
        2,
    ):
        raise ValueError("vehicle sizes must have shape [B,2]")
    if tuple(risk_type_ids.shape) != (batch, candidate_count):
        raise ValueError("risk_type_ids must have shape [B,K]")
    if not risk_type_names:
        raise ValueError("risk_type_names cannot be empty")
    tensors = (
        candidates,
        collision_probability,
        attack_mask,
        ego_size_m,
        attacker_size_m,
        risk_type_ids,
    )
    if any(value.device != predicted_ego.device for value in tensors):
        raise ValueError("all collision-outcome tensors must share one device")
    if not predicted_ego.is_floating_point() or not candidates.is_floating_point():
        raise TypeError("trajectory tensors must be floating point")
    if not collision_probability.is_floating_point():
        raise TypeError("collision_probability must be floating point")
    if not torch.isfinite(collision_probability).all() or torch.any(
        (collision_probability < 0.0) | (collision_probability > 1.0)
    ):
        raise ValueError("collision_probability must be finite and lie in [0,1]")
    if risk_type_ids.is_floating_point() or risk_type_ids.is_complex():
        raise TypeError("risk_type_ids must be integer")
    if torch.any(risk_type_ids < 0) or torch.any(risk_type_ids >= len(risk_type_names)):
        raise ValueError("risk_type_ids are outside risk_type_names")

    finite_ego = torch.isfinite(predicted_ego).all(dim=-1)
    pair_mask = attack_mask[:, None] & finite_ego
    obb = aligned_obb_sat(
        predicted_ego.float(),
        candidates.float(),
        ego_length=ego_size_m[:, 0].float(),
        ego_width=ego_size_m[:, 1].float(),
        attack_length=attacker_size_m[:, 0].float(),
        attack_width=attacker_size_m[:, 1].float(),
        ego_mask=pair_mask,
        attack_mask=attack_mask,
    )
    margins = obb.collision_margin
    peak_margin, peak_step = margins.max(dim=-1)
    gather_index = peak_step[..., None, None].expand(-1, -1, -1, 1, 4)
    ego_at_peak = predicted_ego.float().gather(dim=3, index=gather_index).squeeze(3)
    expanded_candidates = candidates[:, None].expand(-1, planners, -1, -1, -1)
    attack_at_peak = expanded_candidates.float().gather(
        dim=3, index=gather_index
    ).squeeze(3)
    relative = attack_at_peak[..., :2] - ego_at_peak[..., :2]
    ego_yaw = ego_at_peak[..., 3]
    longitudinal = relative[..., 0] * ego_yaw.cos() + relative[..., 1] * ego_yaw.sin()
    lateral = -relative[..., 0] * ego_yaw.sin() + relative[..., 1] * ego_yaw.cos()
    half_length = 0.5 * (ego_size_m[:, 0] + attacker_size_m[:, 0])
    half_width = 0.5 * (ego_size_m[:, 1] + attacker_size_m[:, 1])
    sector_scores = torch.stack(
        (
            longitudinal / half_length[:, None, None],
            -longitudinal / half_length[:, None, None],
            lateral / half_width[:, None, None],
            -lateral / half_width[:, None, None],
        ),
        dim=-1,
    )
    sector_index = sector_scores.argmax(dim=-1)
    time_index = torch.div(peak_step * len(TIME_BINS), horizon, rounding_mode="floor").clamp(
        max=len(TIME_BINS) - 1
    )

    risk_one_hot = F.one_hot(
        risk_type_ids.long(), num_classes=len(risk_type_names)
    ).to(dtype=torch.float32)[:, None].expand(-1, planners, -1, -1)
    sector_one_hot = F.one_hot(
        sector_index, num_classes=len(CONTACT_SECTORS)
    ).to(dtype=torch.float32)
    time_one_hot = F.one_hot(time_index, num_classes=len(TIME_BINS)).to(
        dtype=torch.float32
    )
    features = torch.cat(
        (risk_one_hot, sector_one_hot, time_one_hot),
        dim=-1,
    )
    valid_pair = pair_mask.any(dim=-1)
    features = features.masked_fill(~valid_pair[..., None], 0.0).clamp_(0.0, 1.0)
    feature_names = tuple(
        [f"risk:{name}" for name in risk_type_names]
        + [f"contact:{name}" for name in CONTACT_SECTORS]
        + [f"time:{name}" for name in TIME_BINS]
    )
    return PredictedCollisionOutcomes(
        features=features,
        feature_names=feature_names,
        contact_sector_index=sector_index,
        time_bin_index=time_index,
        peak_collision_step=peak_step,
        peak_collision_margin_m=peak_margin,
    )


__all__ = [
    "CONTACT_SECTORS",
    "TIME_BINS",
    "PredictedCollisionOutcomes",
    "predicted_collision_outcomes",
]
