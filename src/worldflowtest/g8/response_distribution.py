"""Trajectory-coherent response mixtures and one first-contact event law.

Mixture assignment is shared by an entire response, never reselected per step.
Native labels supervise a joint time/direction event or a censored prefix.
Geometry is evaluated on each response hypothesis, not their average pose.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..u3.events import first_event_distribution
from .collision_geometry import g8_collision_geometry, g8_direction_geometry_logits


def joint_model_development_loss(metrics: Mapping[str, float]) -> float:
    """Fixed internal checkpoint criterion, never a native acceleration metric."""
    response = float(metrics['planner_response'])
    positive_response = max(response, 0.) + math.log1p(math.exp(-abs(response)))
    value = (positive_response + metrics['native_joint_event']
             + .25 * metrics['native_joint_generation']
             + .25 * (metrics['validity'] + metrics['offroad']))
    if not math.isfinite(value) or value < 0:
        raise ValueError('joint development criterion must be finite and nonnegative')
    return max(value, 1e-8)


def response_mixture_nll(
    means: Tensor, log_scales: Tensor, logits: Tensor, target: Tensor, mask: Tensor
) -> Tensor:
    """Per-response likelihood: Cartesian Gaussian observations, circular yaw."""
    if means.shape != log_scales.shape or means.shape[:-3] != target.shape[:-2]:
        raise ValueError("response mixture and target shapes do not align")
    if means.shape[-2:] != target.shape[-2:] or logits.shape != means.shape[:-2]:
        raise ValueError("response hypotheses must share a horizon and mixture logits")
    if mask.shape != target.shape[:-1] or mask.dtype != torch.bool:
        raise ValueError("response observation mask must be boolean")
    delta = target.float().unsqueeze(-3) - means.float()
    scale = log_scales.float()
    xyz_nll = (0.5 * (delta[..., :3] * (-scale[..., :3]).exp()).square()
               + scale[..., :3] + 0.5 * math.log(2 * math.pi)).sum(-1)
    # A von Mises law avoids treating -pi and pi as different observations.
    concentration = (-2 * scale[..., 3]).exp()
    yaw_nll = (concentration * (1 - delta[..., 3].cos())
               + torch.special.i0e(concentration).log() + math.log(2 * math.pi))
    step_nll = xyz_nll + yaw_nll
    trajectory_nll = torch.where(mask.unsqueeze(-2), step_nll, 0.0).sum(-1)
    log_likelihood = torch.logsumexp(F.log_softmax(logits.float(), -1) - trajectory_nll, -1)
    return -log_likelihood / (4 * mask.sum(-1)).clamp_min(1)


def phase_balanced_response_mixture_nll(
    means: Tensor, scales: Tensor, logits: Tensor, target: Tensor,
    observed: Tensor, precontact: Tensor,
) -> Tensor:
    """Balance pre-impact likelihood and conditional post-impact likelihood.

    P(full)=P(prefix)*P(suffix|prefix) keeps one hypothesis for the trajectory;
    the suffix does not retrospectively choose a different prefix mode. Native
    raw first-impact evidence, including invalid impacts, supplies the split.
    Neither phase observes padding, nor is an unobserved suffix made negative.
    """
    if precontact.dtype != torch.bool or precontact.shape != observed.shape:
        raise ValueError("precontact mask must align with observed states")
    if bool((precontact & ~observed).any()):
        raise ValueError("precontact states must be observed")
    if bool((precontact[..., 1:] & ~precontact[..., :-1]).any()) or bool((observed[..., 1:] & ~observed[..., :-1]).any()):
        raise ValueError("response phases require contiguous observed/precontact prefixes")
    n_pre = precontact.sum(-1)
    n_all = observed.sum(-1)
    n_post = n_all - n_pre
    pre = response_mixture_nll(means, scales, logits, target, precontact)
    full = response_mixture_nll(means, scales, logits, target, observed)
    # Undo the per-state normalization before forming the conditional law.
    post = (full * n_all - pre * n_pre) / n_post.clamp_min(1)
    return (torch.where(n_pre > 0, pre, 0.) + torch.where(n_post > 0, post, 0.)) / (
        (n_pre > 0).long() + (n_post > 0).long()).clamp_min(1)


def mixture_state_summary(means: Tensor, scales: Tensor, logits: Tensor) -> tuple[Tensor, Tensor]:
    """Display/legacy diagnostics only; these average poses must not guide contact."""
    weight = logits.float().softmax(-1)[..., None, None]
    average = (weight * means.float()).sum(-3)
    yaw = torch.atan2(
        (weight[..., 0] * means[..., 3].float().sin()).sum(-2),
        (weight[..., 0] * means[..., 3].float().cos()).sum(-2),
    )
    average = torch.cat((average[..., :3], yaw[..., None]), -1)
    delta = means.float() - average.unsqueeze(-3)
    yaw_delta = torch.atan2(delta[..., 3].sin(), delta[..., 3].cos())
    delta = torch.cat((delta[..., :3], yaw_delta[..., None]), -1)
    variance = (weight * ((2 * scales.float()).exp() + delta.square())).sum(-3)
    return average, 0.5 * variance.clamp_min(1e-10).log()


class MixtureFirstContactHead(nn.Module):
    """Learn a normalized native first-event law for every response hypothesis."""

    def __init__(self, model_dim: int, *, temperature_m: float, direction_temperature: float,
                 geometry_anchored_direction: bool = False, learned_event_precision: bool = False) -> None:
        super().__init__()
        self.temperature_m = temperature_m
        self.direction_temperature = direction_temperature
        self.geometry_anchored_direction = geometry_anchored_direction
        if not isinstance(learned_event_precision, bool):
            raise TypeError('learned_event_precision must be boolean')
        if learned_event_precision and not geometry_anchored_direction:
            raise ValueError('event precision requires geometry-anchored directions')
        self.learned_event_precision = learned_event_precision
        self.event_residual = nn.Sequential(
            nn.LayerNorm(model_dim + 7), nn.Linear(model_dim + 7, model_dim),
            nn.SiLU(), nn.Linear(model_dim, 3 if learned_event_precision else 2 if geometry_anchored_direction else 9),
        )
        nn.init.zeros_(self.event_residual[-1].weight)
        nn.init.zeros_(self.event_residual[-1].bias)

    def forward(
        self, means: Tensor, logits: Tensor, features: Tensor, attacks: Tensor,
        ego_size: Tensor, attacker_size: Tensor, mask: Tensor, *, dt_seconds: float,
    ) -> dict[str, Tensor]:
        batch, candidates, modes, horizon, _ = means.shape
        expanded_attack = attacks[:, :, None].expand_as(means)
        ego_sizes = ego_size[:, None, None].expand(batch, candidates, modes, 2)
        attacker_sizes = attacker_size[:, None, None].expand_as(ego_sizes)
        time_mask = mask[:, :, None].expand(batch, candidates, modes, horizon)
        geometry = g8_collision_geometry(
            means, expanded_attack, ego_size_m=ego_sizes, attacker_size_m=attacker_sizes,
            time_mask=time_mask, dt_seconds=dt_seconds,
        )
        relative = expanded_attack[..., :2] - means[..., :2]
        cosine, sine = means[..., 3].cos(), means[..., 3].sin()
        x = (relative[..., 0] * cosine + relative[..., 1] * sine) / (
            0.5 * (ego_sizes[..., None, 0] + attacker_sizes[..., None, 0])
        )
        y = (-relative[..., 0] * sine + relative[..., 1] * cosine) / (
            0.5 * (ego_sizes[..., None, 1] + attacker_sizes[..., None, 1])
        )
        margin = geometry.collision_margin_by_step_m
        heading = expanded_attack[..., 3] - means[..., 3]
        time = torch.arange(1, horizon + 1, device=means.device).float() / horizon
        scalars = torch.stack((x, y, (expanded_attack[..., 2] - means[..., 2]) / 10,
                               heading.sin(), heading.cos(), margin.masked_fill(~time_mask, 0),
                               time.expand_as(margin)), -1)
        if features.ndim == 5:
            if features.shape[:4] != (batch, candidates, modes, horizon):
                raise ValueError("hypothesis event features must align with response modes")
            condition = features
        elif features.ndim == 4:
            if features.shape[:3] != (batch, candidates, horizon):
                raise ValueError("step interaction features must align with the event horizon")
            condition = features[:, :, None].expand(-1, -1, modes, -1, -1)
        elif features.ndim == 3:
            condition = features[:, :, None, None].expand(-1, -1, modes, horizon, -1)
        else:
            raise ValueError("event features must be [B,K,D], [B,K,T,D] or [B,K,H,T,D]")
        residual = self.event_residual(torch.cat((condition, scalars), -1).to(features.dtype)).float()
        hazard = margin.masked_fill(~time_mask, 0).float() / self.temperature_m + residual[..., 0]
        if self.learned_event_precision:
            # Native first-event likelihood learns the width as well as the
            # location of the conditional hazard. Positive scaling keeps its
            # sign/zero crossing for fixed features. It does NOT guarantee a
            # sharper marginal time law, correct responses or faster testing.
            # Zero initialization is exactly the inherited unit-scale head.
            event_precision = F.softplus(residual[..., 2] + math.log(math.expm1(1.)))
            hazard = hazard * event_precision
        # Coincident centers have no geometric bearing: use a uniform prior,
        # not atan2(0, 0), whose derivative is undefined.
        bearing_known = (x != 0) | (y != 0)
        directions = g8_direction_geometry_logits(
            torch.where(bearing_known, x.float(), 1.),
            torch.where(bearing_known, y.float(), 0.), temperature=self.direction_temperature
        )
        directions = torch.where(bearing_known[..., None], directions, 0.)
        if self.geometry_anchored_direction:
            # A positive circular precision can express uncertainty, but cannot
            # invent a bearing different from this hypothesis' actual geometry.
            # At zero initialization precision=1; the inherited hazard is kept.
            precision = F.softplus(residual[..., 1] + math.log(math.expm1(1.)))
            directions = directions * precision[..., None]
        else:
            directions = directions + residual[..., 1:]
        per_mode = first_event_distribution(
            hazard.reshape(-1, modes, horizon), directions.reshape(-1, modes, horizon, 8),
            time_mask.reshape(-1, modes, horizon), dt_seconds=dt_seconds, minimum_response_s=0,
        )
        weights = F.log_softmax(logits.float(), -1)
        raw_event = torch.logsumexp(
            per_mode["event_log_probability"].reshape(batch, candidates, modes, horizon, 8).masked_fill(~time_mask[..., None], 0.)
            + weights[..., None, None], -3,
        )
        log_event = raw_event.masked_fill(~mask[..., None], -torch.inf)
        mode_survival = F.logsigmoid(-hazard).masked_fill(~time_mask, 0).cumsum(-1)
        mode_survival = F.pad(mode_survival, (1, 0), value=0)
        survival = torch.logsumexp(mode_survival + weights[..., None], -2)
        no_event = survival[..., -1]
        step = torch.logsumexp(raw_event, -1).masked_fill(~mask, -torch.inf)
        contact = torch.logsumexp(step, -1)
        mode = torch.logsumexp(log_event, -2)
        # Evaluate marginals via normalized log odds/softmax, so roundoff in
        # nested logsumexp cannot return a probability slightly above one.
        normalizer = torch.logaddexp(contact, no_event)
        collision_logit = contact - no_event
        collision_log = F.logsigmoid(collision_logit)
        no_event_log = F.logsigmoid(-collision_logit)
        direction_log = F.log_softmax(mode, -1)
        collision_probability = collision_log.exp()
        direction_probability = direction_log.exp()
        # The hazard law is already normalized analytically. Full-horizon
        # roundoff correction would create a spurious tail-to-prefix Jacobian.
        # Preserve historical behavior only for the old pooled-feature branch.
        if features.ndim == 3:
            log_event = log_event - normalizer[..., None, None]
            step = step - normalizer[..., None]
        time_seconds = time * horizon * dt_seconds
        return {
            "event_log_probability": log_event,
            "event_step_log_probability": step,
            "survival_log_probability": survival,
            "no_event_log_probability": no_event_log,
            "collision_log_probability": collision_log,
            "collision_logit": collision_logit,
            "collision_probability": collision_probability,
            "direction_logits": direction_log,
            "direction_probability": direction_probability,
            "collision_direction_probability": collision_probability[..., None] * direction_probability,
            "ttc_mean_s": (step.exp() * time_seconds).sum(-1)
            + no_event_log.exp() * mask.sum(-1) * dt_seconds,
            "component_collision_margin_m": margin,
        }


def censored_native_joint_nll(prediction: Mapping[str, Tensor], data: Mapping[str, Tensor], *, dt_seconds: float) -> Tensor:
    """Respect each observed prefix and never convert unavailable evidence to negatives."""
    events = prediction["event_log_probability"]
    observed = data["native_ego_response_mask"].bool()
    if bool((observed[..., 1:] & ~observed[..., :-1]).any()):
        raise ValueError("native response observations must form a contiguous prefix")
    known = (data["collision_mask"].bool() & data["edge_mask"].bool()
             & data["attack_effect_mask"].bool() & (data["validity_target"] > 0.5)
             & observed.any(-1))
    collision = data["collision_target"] > 0.5
    timed = known & collision & data["ttc_mask"].bool()
    directed = known & collision & data["collision_direction_mask"].bool()
    safe_time = torch.where(timed, data["ttc_target_s"], dt_seconds)
    if not bool(torch.isfinite(safe_time).all()):
        raise ValueError("observed contact time must be finite")
    index = torch.ceil(safe_time / dt_seconds - 1e-5).long() - 1
    # Native timestamps have measured source dt (not exactly model dt).
    # Preserve the authoritative discrete contact transition, never move it
    # to a neighboring step by dividing those seconds by nominal 0.1 s.
    if 'native_first_contact_index' in data:
        exact_index = data['native_first_contact_index']
        if exact_index.shape != index.shape or exact_index.dtype != torch.long:
            raise ValueError('native first-contact index must be int64 with the edge shape')
        index = torch.where(timed, exact_index, index)
    count = observed.sum(-1)
    if bool((timed & ((index < 0) | (index >= count))).any()):
        raise ValueError("native first contact must lie inside the observed response")
    safe_index = index.clamp(0, events.shape[-2] - 1)
    direction = data["collision_direction_target"].long()
    if bool((directed & ((direction < 0) | (direction >= 8))).any()):
        raise ValueError("native first-contact direction out of range")
    safe_direction = direction.clamp(0, 7)
    joint = events.gather(-2, safe_index[..., None, None].expand(*safe_index.shape, 1, 8))[..., 0, :]
    at_time = torch.logsumexp(joint, -1)
    joint = joint.gather(-1, safe_direction[..., None])[..., 0]
    # P(contact within observed prefix), with unknown time/direction marginalized.
    safe_observed = observed | (~known)[..., None]
    available = events.masked_fill(~safe_observed[..., None], -torch.inf)
    at_direction = torch.logsumexp(available, -2).gather(-1, safe_direction[..., None])[..., 0]
    any_contact = torch.logsumexp(available.flatten(-2), -1)
    positive = torch.where(directed, at_direction, any_contact)
    positive = torch.where(timed, torch.where(directed, joint, at_time), positive)
    negative = prediction["survival_log_probability"].gather(-1, count[..., None])[..., 0]
    nll = -torch.where(collision, positive, negative)
    return torch.where(known, nll, 0.0).sum() / known.sum().clamp_min(1)
