"""Differentiable planner-response guidance for physical G8 Flow proposals."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Real

import torch
import torch.nn.functional as F
from torch import Tensor

from .collision_geometry import (
    G8_CONTACT_DIRECTIONS,
    g8_collision_geometry,
    g8_direction_geometry_logits,
    g8_first_contact_weights,
)
from .dynamics import g8_control_targets_from_trajectory, integrate_g8_control_logits
from .model import G8ResponsePrediction, G8WorldContext, PlannerConditionedWorldFlowG8


@dataclass(frozen=True)
class G8GuidanceConfig:
    """Optimization contract for one parallel, prediction-only guidance pass."""

    steps: int = 16
    learning_rate: float = 0.08
    maximum_control_logit_residual: float = 3.0
    collision_weight: float = 4.0
    direction_weight: float = 12.0
    pretarget_collision_weight: float = 3.0
    road_weight: float = 48.0
    flow_prior_weight: float = 0.02
    control_smoothness_weight: float = 0.01
    minimum_ttc_s: float = 0.8
    collision_temperature_m: float = 0.20
    minimum_road_clearance_m: float = 0.0
    road_temperature_m: float = 0.20
    invalid_coverage_shortfall_m: float = 8.0
    gradient_clip_norm_per_candidate: float = 8.0
    execution_validity_weight: float = 0.0
    target_contact_weight: float = 0.0
    target_position_weight: float = 0.0
    target_contact_penetration_m: float = 0.15
    response_source: str = "learned"
    optimization_start: str = "flow"
    response_risk_aggregation: str = "expectation"
    response_risk_temperature: float = 0.25
    require_direction_non_decreasing: bool = False
    parametric_aim_point: bool = False
    # Attacker-only curvature bound (m). ``None`` keeps the model's envelope;
    # the ego response decoder never sees this bound.
    attack_minimum_turning_radius_m: float | None = None
    # Accept a predicted ego contact before the target step when its first
    # contact is mature and geometrically in the requested sector. ``False``
    # keeps the legacy rule that rejects every pre-target contact.
    allow_direction_consistent_early_contact: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.steps, bool) or not isinstance(self.steps, int):
            raise TypeError("G8 guidance steps must be an integer")
        if self.steps <= 0:
            raise ValueError("G8 guidance steps must be positive")
        for name, value in vars(self).items():
            if name in {
                "steps",
                "minimum_road_clearance_m",
                "execution_validity_weight",
                "target_contact_weight",
                "target_position_weight",
                "response_source",
                "optimization_start",
                "response_risk_aggregation",
                "require_direction_non_decreasing",
                "parametric_aim_point",
                "attack_minimum_turning_radius_m",
                "allow_direction_consistent_early_contact",
            }:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise ValueError(f"G8 guidance {name} must be finite and positive")
        if not math.isfinite(self.minimum_road_clearance_m):
            raise ValueError("minimum road clearance must be finite")
        if (
            isinstance(self.execution_validity_weight, bool)
            or not isinstance(self.execution_validity_weight, Real)
            or not math.isfinite(float(self.execution_validity_weight))
            or self.execution_validity_weight < 0.0
        ):
            raise ValueError("execution validity weight must be finite and non-negative")
        if (
            isinstance(self.target_contact_weight, bool)
            or not isinstance(self.target_contact_weight, Real)
            or not math.isfinite(float(self.target_contact_weight))
            or self.target_contact_weight < 0.0
        ):
            raise ValueError("target contact weight must be finite and non-negative")
        if (
            isinstance(self.target_position_weight, bool)
            or not isinstance(self.target_position_weight, Real)
            or not math.isfinite(float(self.target_position_weight))
            or self.target_position_weight < 0.0
        ):
            raise ValueError("target position weight must be finite and non-negative")
        radius = self.attack_minimum_turning_radius_m
        if radius is not None and (
            isinstance(radius, bool)
            or not isinstance(radius, Real)
            or not math.isfinite(float(radius))
            or float(radius) <= 0.0
        ):
            raise ValueError("attack minimum turning radius must be positive and finite")
        if self.response_source not in {"learned", "nominal_probe"}:
            raise ValueError("G8 guidance response source must be learned or nominal_probe")
        if self.optimization_start not in {"flow", "neutral"}:
            raise ValueError("G8 guidance optimization start must be flow or neutral")
        if self.response_risk_aggregation not in {"expectation", "minimax"}:
            raise ValueError(
                "G8 guidance response risk aggregation must be expectation or minimax"
            )


@dataclass(frozen=True)
class G8GuidanceResult:
    """Physical candidates plus prediction-only optimization diagnostics."""

    initial_candidates: Tensor
    candidates: Tensor
    accepted: Tensor
    initial_late_collision_margin_m: Tensor
    final_late_collision_margin_m: Tensor
    initial_target_collision_margin_m: Tensor
    final_target_collision_margin_m: Tensor
    initial_target_position_error_m: Tensor
    final_target_position_error_m: Tensor
    initial_requested_direction_probability: Tensor
    final_requested_direction_probability: Tensor
    initial_geometric_requested_direction_probability: Tensor
    final_geometric_requested_direction_probability: Tensor
    final_predicted_ego_at_contact: Tensor
    final_aim_point_xy: Tensor
    final_aim_bearing_error_rad: Tensor
    final_candidate_bearing_error_rad: Tensor
    final_predicted_ego_at_contact_by_mode: Tensor
    final_aim_point_xy_by_mode: Tensor
    final_response_mode_probabilities: Tensor
    final_minimum_road_clearance_m: Tensor
    final_road_query_complete: Tensor
    final_pretarget_collision_margin_m: Tensor
    initial_execution_validity_probability: Tensor
    final_execution_validity_probability: Tensor
    objective_history: tuple[float, ...]


@dataclass(frozen=True)
class _GuidanceTerms:
    per_candidate_objective: Tensor
    late_collision_margin_m: Tensor
    target_collision_margin_m: Tensor
    target_position_error_m: Tensor
    requested_direction_probability: Tensor
    geometric_requested_direction_probability: Tensor
    predicted_ego_at_contact: Tensor
    aim_point_xy: Tensor
    aim_bearing_error_rad: Tensor
    candidate_bearing_error_rad: Tensor
    predicted_ego_at_contact_by_mode: Tensor
    aim_point_xy_by_mode: Tensor
    response_mode_probabilities: Tensor
    minimum_road_clearance_m: Tensor
    road_query_complete: Tensor
    pretarget_collision_margin_m: Tensor
    execution_validity_probability: Tensor


def _expected_vector(parts: list[Tensor], probabilities: Tensor) -> Tensor:
    """Probability-weighted mean of a per-mode vector field (diagnostic only)."""

    return (torch.stack(parts, dim=-1) * probabilities[..., None, :]).sum(-1)


def _expected_pose(parts: list[Tensor], probabilities: Tensor) -> Tensor:
    """Weighted mean pose; yaw uses a circular mean (diagnostic only)."""

    stacked = torch.stack(parts, dim=-1)
    weights = probabilities[..., None, :]
    mean = (stacked * weights).sum(-1)
    yaw = stacked[..., 3, :]
    circular = torch.atan2(
        (yaw.sin() * probabilities).sum(-1), (yaw.cos() * probabilities).sum(-1)
    )
    return torch.cat([mean[..., :3], circular[..., None]], dim=-1)


def _soft_worst_case(values: Tensor, *, temperature: float) -> Tensor:
    """Smooth maximum over response modes with an equal-value fixed point."""

    if values.ndim < 1 or values.shape[-1] < 1:
        raise ValueError("response-mode objectives require a nonempty final axis")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("response-risk temperature must be finite and positive")
    return temperature * (
        torch.logsumexp(values / temperature, dim=-1)
        - math.log(values.shape[-1])
    )


def _validate_inputs(
    model: PlannerConditionedWorldFlowG8,
    context: G8WorldContext,
    seeds: Tensor,
    direction_ids: Tensor,
    ego_size_m: Tensor,
    attacker_size_m: Tensor,
    target_contact_steps: Tensor | None,
) -> None:
    expected = (context.batch_size, direction_ids.shape[1], model.config.horizon, 4)
    if seeds.ndim != 4 or tuple(seeds.shape) != expected:
        raise ValueError(f"G8 guidance seeds must have shape {expected}")
    if tuple(direction_ids.shape) != tuple(seeds.shape[:2]):
        raise ValueError("G8 guidance direction ids must align with candidates")
    if direction_ids.is_floating_point() or direction_ids.is_complex():
        raise TypeError("G8 guidance direction ids must be integer")
    if torch.any((direction_ids < 0) | (direction_ids >= 8)):
        raise ValueError("G8 guidance direction ids lie outside the taxonomy")
    for value, name in ((ego_size_m, "ego"), (attacker_size_m, "attacker")):
        if tuple(value.shape) != (context.batch_size, 2):
            raise ValueError(f"G8 guidance {name} sizes must have shape [B,2]")
        if not torch.isfinite(value).all() or torch.any(value <= 0.0):
            raise ValueError(f"G8 guidance {name} sizes must be finite and positive")
    if target_contact_steps is not None:
        if tuple(target_contact_steps.shape) != tuple(direction_ids.shape):
            raise ValueError("G8 target contact steps must align with candidates")
        if target_contact_steps.is_floating_point() or target_contact_steps.is_complex():
            raise TypeError("G8 target contact steps must be integer")
        if torch.any((target_contact_steps < 1) | (target_contact_steps > model.config.horizon)):
            raise ValueError("G8 target contact steps lie outside the prediction horizon")
    tensors = (seeds, direction_ids, ego_size_m, attacker_size_m)
    if any(value.device != context.condition.device for value in tensors):
        raise ValueError("G8 guidance inputs and context must share one device")
    if (
        target_contact_steps is not None
        and target_contact_steps.device != context.condition.device
    ):
        raise ValueError("G8 guidance inputs and context must share one device")
    if not seeds.is_floating_point() or not torch.isfinite(seeds).all():
        raise ValueError("G8 guidance seeds must be finite floating point")


def _guidance_terms(
    model: PlannerConditionedWorldFlowG8,
    context: G8WorldContext,
    candidates: Tensor,
    direction_ids: Tensor,
    ego_size_m: Tensor,
    attacker_size_m: Tensor,
    *,
    control_residual: Tensor,
    config: G8GuidanceConfig,
    target_contact_steps: Tensor | None,
    response_override: Tensor | None = None,
    cached_response: G8ResponsePrediction | None = None,
) -> _GuidanceTerms:
    _batch, count, horizon, _ = candidates.shape
    response_prediction = cached_response if cached_response is not None else (
        model.predict_response(context, candidates)
        if config.response_source == "learned" or config.execution_validity_weight > 0.0
        else None
    )
    if (response_override is None and config.response_source == "learned"
        and response_prediction is not None and response_prediction.component_means is not None):
        assert response_prediction.component_logits is not None
        probabilities = response_prediction.component_logits.float().softmax(-1)
        parts = [
            _guidance_terms(
                model, context, candidates, direction_ids, ego_size_m, attacker_size_m,
                control_residual=control_residual, config=config,
                target_contact_steps=target_contact_steps,
                response_override=response_prediction.component_means[:, :, mode],
                cached_response=response_prediction,
            ) for mode in range(probabilities.shape[-1])
        ]

        if config.response_risk_aggregation == "minimax":
            mode_objectives = torch.stack(
                [part.per_candidate_objective for part in parts], dim=-1
            )
            return _GuidanceTerms(
                per_candidate_objective=_soft_worst_case(
                    mode_objectives,
                    temperature=config.response_risk_temperature,
                ),
                late_collision_margin_m=torch.stack(
                    [part.late_collision_margin_m for part in parts], dim=-1
                ).amin(-1),
                target_collision_margin_m=torch.stack(
                    [part.target_collision_margin_m for part in parts], dim=-1
                ).amin(-1),
                target_position_error_m=torch.stack(
                    [part.target_position_error_m for part in parts], dim=-1
                ).amax(-1),
                requested_direction_probability=torch.stack(
                    [part.requested_direction_probability for part in parts], dim=-1
                ).amin(-1),
                geometric_requested_direction_probability=torch.stack(
                    [part.geometric_requested_direction_probability for part in parts], dim=-1
                ).amin(-1),
                predicted_ego_at_contact=parts[0].predicted_ego_at_contact,
                aim_point_xy=parts[0].aim_point_xy,
                aim_bearing_error_rad=parts[0].aim_bearing_error_rad,
                candidate_bearing_error_rad=torch.stack(
                    [p.candidate_bearing_error_rad for p in parts], dim=-1
                ).amax(-1),
                predicted_ego_at_contact_by_mode=torch.stack(
                    [p.predicted_ego_at_contact for p in parts], dim=-2
                ),
                aim_point_xy_by_mode=torch.stack(
                    [p.aim_point_xy for p in parts], dim=-2
                ),
                response_mode_probabilities=torch.full_like(
                    torch.stack([p.predicted_ego_at_contact[..., 0] for p in parts], dim=-1),
                    1.0 / len(parts),
                ),
                minimum_road_clearance_m=torch.stack(
                    [part.minimum_road_clearance_m for part in parts], dim=-1
                ).amin(-1),
                road_query_complete=torch.stack(
                    [part.road_query_complete for part in parts], dim=-1
                ).all(-1),
                pretarget_collision_margin_m=torch.stack(
                    [part.pretarget_collision_margin_m for part in parts], dim=-1
                ).amax(-1),
                execution_validity_probability=torch.stack(
                    [part.execution_validity_probability for part in parts], dim=-1
                ).amin(-1),
            )

        def expected(name: str) -> Tensor:
            return (torch.stack([getattr(part, name) for part in parts], -1) * probabilities).sum(-1)

        outcome = model.outcome_head(
            response_prediction, candidates, ego_size_m=ego_size_m,
            attacker_size_m=attacker_size_m, minimum_road_clearance_m=None,
            dt_seconds=model.dynamics.dt_seconds,
            time_mask=context.planner_probe_mask[:, None].expand(-1, count, -1)
            if context.planner_probe_mask is not None else None,
        )
        first_late = max(0, min(horizon - 1, math.ceil(config.minimum_ttc_s / model.dynamics.dt_seconds) - 1))
        late_events = outcome["event_log_probability"][..., first_late:, :]
        log_late = torch.logsumexp(late_events.flatten(-2), -1)
        joint_mode = torch.logsumexp(late_events, -2).gather(-1, direction_ids[..., None])[..., 0]
        old_direction_cost = torch.stack([
            -p.requested_direction_probability.float().clamp_min(1e-8).log() for p in parts
        ], -1)
        base = (expected("per_candidate_objective")
                + config.collision_weight * expected("late_collision_margin_m")
                - config.direction_weight * (old_direction_cost * probabilities).sum(-1))
        return _GuidanceTerms(
            per_candidate_objective=base - config.collision_weight * log_late
            - config.direction_weight * (joint_mode - log_late),
            late_collision_margin_m=expected("late_collision_margin_m"),
            target_collision_margin_m=expected("target_collision_margin_m"),
            target_position_error_m=expected("target_position_error_m"),
            requested_direction_probability=(joint_mode - log_late).exp(),
            geometric_requested_direction_probability=expected(
                "geometric_requested_direction_probability"
            ),
            predicted_ego_at_contact=_expected_pose(
                [p.predicted_ego_at_contact for p in parts], probabilities
            ),
            aim_point_xy=_expected_vector(
                [p.aim_point_xy for p in parts], probabilities
            ),
            aim_bearing_error_rad=expected("aim_bearing_error_rad"),
            candidate_bearing_error_rad=expected("candidate_bearing_error_rad"),
            predicted_ego_at_contact_by_mode=torch.stack(
                [p.predicted_ego_at_contact for p in parts], dim=-2
            ),
            aim_point_xy_by_mode=torch.stack(
                [p.aim_point_xy for p in parts], dim=-2
            ),
            response_mode_probabilities=probabilities,
            minimum_road_clearance_m=parts[0].minimum_road_clearance_m,
            road_query_complete=parts[0].road_query_complete,
            pretarget_collision_margin_m=torch.stack([p.pretarget_collision_margin_m for p in parts], -1).amax(-1),
            execution_validity_probability=expected("execution_validity_probability"),
        )
    if config.response_source == "learned":
        if response_prediction is None:
            raise AssertionError("learned G8 guidance has no response prediction")
        response = response_prediction.mean if response_override is None else response_override
    else:
        response = context.planner_probe[:, None].expand(-1, count, -1, -1)
    geometry = g8_collision_geometry(
        response,
        candidates,
        ego_size_m=ego_size_m[:, None].expand(-1, count, -1),
        attacker_size_m=attacker_size_m[:, None].expand(-1, count, -1),
        dt_seconds=model.dynamics.dt_seconds,
    )
    first_late_step = max(
        0,
        min(
            horizon - 1,
            math.ceil(config.minimum_ttc_s / model.dynamics.dt_seconds) - 1,
        ),
    )
    late_margins = geometry.collision_margin_by_step_m[..., first_late_step:]
    relative_late_step = late_margins.argmax(dim=-1)
    late_margin = late_margins.gather(-1, relative_late_step[..., None])[..., 0]
    ego_steps = response
    attacker_steps = candidates
    relative = attacker_steps[..., :2] - ego_steps[..., :2]
    cosine = ego_steps[..., 3].cos()
    sine = ego_steps[..., 3].sin()
    longitudinal = (relative[..., 0] * cosine + relative[..., 1] * sine) / (
        0.5 * (ego_size_m[:, None, None, 0] + attacker_size_m[:, None, None, 0])
    )
    lateral = (-relative[..., 0] * sine + relative[..., 1] * cosine) / (
        0.5 * (ego_size_m[:, None, None, 1] + attacker_size_m[:, None, None, 1])
    )
    all_direction_logits_by_step = g8_direction_geometry_logits(
        longitudinal,
        lateral,
        temperature=model.config.direction_geometry_temperature,
    )
    # A collision direction is defined at first contact, not at deepest
    # overlap. Build a differentiable discrete-time first-contact hazard and
    # use it to aggregate per-step bearing probabilities. A small closest-
    # approach fallback retains gradients before any contact is plausible.
    contact_weight = g8_first_contact_weights(
        late_margins,
        temperature_m=config.collision_temperature_m,
    )
    direction_probability = (
        contact_weight[..., None]
        * torch.softmax(all_direction_logits_by_step[..., first_late_step:, :].float(), dim=-1)
    ).sum(dim=-2)
    if target_contact_steps is not None:
        target_index = target_contact_steps.long() - 1
        target_margin = geometry.collision_margin_by_step_m.gather(
            -1, target_index[..., None]
        )[..., 0]
        target_direction_logits = all_direction_logits_by_step.gather(
            -2,
            target_index[..., None, None].expand(-1, -1, 1, len(G8_CONTACT_DIRECTIONS)),
        )[..., 0, :]
        requested_probability = torch.softmax(target_direction_logits.float(), dim=-1).gather(
            -1, direction_ids[..., None].long()
        )[..., 0]
        target_ego = response.gather(
            -2, target_index[..., None, None].expand(-1, -1, 1, 4)
        )[..., 0, :]
        target_attacker = candidates.gather(
            -2, target_index[..., None, None].expand(-1, -1, 1, 4)
        )[..., 0, :]
        target_angle = direction_ids.to(dtype=candidates.dtype) * (math.pi / 4.0)
        target_cosine = target_angle.cos()
        target_sine = target_angle.sin()
        half_length = 0.5 * (
            ego_size_m[:, None, 0] + attacker_size_m[:, None, 0]
        )
        half_width = 0.5 * (
            ego_size_m[:, None, 1] + attacker_size_m[:, None, 1]
        )
        if config.parametric_aim_point:
            # Parametric point on the same contact ellipse. Its size-normalised
            # bearing atan2(hw*sin/hw, hl*cos/hl) equals target_angle exactly, so
            # the aim point and the direction label share one angle convention.
            # Radial shrink cancels in the normalised bearing. Cardinal angles
            # reproduce the legacy point bit-for-bit.
            parametric_x = half_length * target_cosine
            parametric_y = half_width * target_sine
            parametric_radius = torch.hypot(parametric_x, parametric_y)
            shrink = (
                (parametric_radius - config.target_contact_penetration_m).clamp_min(0.05)
                / parametric_radius.clamp_min(1.0e-6)
            )
            local_x = parametric_x * shrink
            local_y = parametric_y * shrink
        else:
            contact_radius = torch.rsqrt(
                (target_cosine / half_length).square()
                + (target_sine / half_width).square()
            )
            contact_radius = (contact_radius - config.target_contact_penetration_m).clamp_min(0.05)
            local_x = contact_radius * target_cosine
            local_y = contact_radius * target_sine
        ego_cosine = target_ego[..., 3].cos()
        ego_sine = target_ego[..., 3].sin()
        target_xy = torch.stack(
            (
                target_ego[..., 0] + local_x * ego_cosine - local_y * ego_sine,
                target_ego[..., 1] + local_x * ego_sine + local_y * ego_cosine,
            ),
            dim=-1,
        )
        target_position_error = torch.linalg.vector_norm(
            target_attacker[..., :2] - target_xy, dim=-1
        )
        predicted_ego_at_contact = target_ego
        aim_point_xy = target_xy
        _want = target_angle
        _aim_n = torch.atan2(local_y / half_width, local_x / half_length)
        _rel = target_attacker[..., :2] - target_ego[..., :2]
        _c, _s = target_ego[..., 3].cos(), target_ego[..., 3].sin()
        _cand_n = torch.atan2(
            (-_rel[..., 0] * _s + _rel[..., 1] * _c) / half_width,
            (_rel[..., 0] * _c + _rel[..., 1] * _s) / half_length,
        )
        aim_bearing_error_rad = torch.atan2((_aim_n - _want).sin(), (_aim_n - _want).cos()).abs()
        candidate_bearing_error_rad = torch.atan2(
            (_cand_n - _want).sin(), (_cand_n - _want).cos()
        ).abs()
        step_index = torch.arange(horizon, device=candidates.device)
        before_target = step_index[None, None, :] < target_index[..., None]
        pretarget_margin = geometry.collision_margin_by_step_m.masked_fill(
            ~before_target, -torch.inf
        ).amax(dim=-1)
        pretarget_penalty = (
            F.softplus(pretarget_margin.float() / config.collision_temperature_m)
            * config.collision_temperature_m
        )
        if config.allow_direction_consistent_early_contact:
            early_contact = (geometry.collision_margin_by_step_m > 0.0) & before_target
            first_early = early_contact.float().argmax(dim=-1)
            early_direction = all_direction_logits_by_step.gather(
                -2,
                first_early[..., None, None].expand(-1, -1, 1, len(G8_CONTACT_DIRECTIONS)),
            )[..., 0, :].argmax(dim=-1)
            consistent_early = (
                early_contact.any(dim=-1)
                & (first_early >= first_late_step)
                & (early_direction == direction_ids.long())
            )
            pretarget_margin = torch.where(
                consistent_early, torch.full_like(pretarget_margin, -torch.inf), pretarget_margin
            )
            pretarget_penalty = torch.where(
                consistent_early, torch.zeros_like(pretarget_penalty), pretarget_penalty
            )
    else:
        target_margin = late_margin
        target_position_error = torch.zeros_like(late_margin)
        predicted_ego_at_contact = torch.zeros(
            (*late_margin.shape, 4), dtype=candidates.dtype, device=candidates.device
        )
        aim_point_xy = torch.zeros(
            (*late_margin.shape, 2), dtype=candidates.dtype, device=candidates.device
        )
        aim_bearing_error_rad = torch.zeros_like(late_margin)
        candidate_bearing_error_rad = torch.zeros_like(late_margin)
        requested_probability = direction_probability.gather(
            -1, direction_ids[..., None].long()
        )[..., 0]
        if first_late_step:
            pretarget_margin = geometry.collision_margin_by_step_m[..., :first_late_step].amax(
                dim=-1
            )
            pretarget_penalty = (
                F.softplus(pretarget_margin.float() / config.collision_temperature_m)
                * config.collision_temperature_m
            )
        else:
            pretarget_margin = torch.full_like(late_margin, -torch.inf)
            pretarget_penalty = torch.zeros_like(late_margin)
    direction_cross_entropy = -requested_probability.clamp_min(1.0e-8).log()

    queried_road = model.trajectory_minimum_road_clearance(
        context,
        candidates,
        vehicle_size_m=attacker_size_m,
        source="worldflow_g8_guided_attacker",
    )
    if queried_road is None:
        raise RuntimeError("G8 guidance requires a drivable SDF")
    minimum_clearance, road_complete = queried_road
    fail_closed_clearance = torch.where(
        road_complete,
        minimum_clearance,
        torch.full_like(
            minimum_clearance,
            config.minimum_road_clearance_m - config.invalid_coverage_shortfall_m,
        ),
    )
    road_shortfall = (
        F.softplus(
            (config.minimum_road_clearance_m - fail_closed_clearance.float())
            / config.road_temperature_m
        )
        * config.road_temperature_m
    )
    smoothness = torch.diff(control_residual, dim=-2).square().mean(dim=(-1, -2))
    flow_prior = control_residual.square().mean(dim=(-1, -2))
    if config.execution_validity_weight > 0.0:
        if response_prediction is None:
            raise AssertionError("validity guidance has no learned response prediction")
        outcome = model.outcome_head(
            response_prediction,
            candidates,
            ego_size_m=ego_size_m,
            attacker_size_m=attacker_size_m,
            minimum_road_clearance_m=None,
            dt_seconds=model.dynamics.dt_seconds,
        )
        validity_log_probability = F.logsigmoid(outcome["validity_logit"].float())
        validity_probability = validity_log_probability.exp()
        validity_penalty = -validity_log_probability
    else:
        validity_probability = torch.ones_like(late_margin)
        validity_penalty = torch.zeros_like(late_margin)
    objective = (
        -config.collision_weight * late_margin.float()
        - config.target_contact_weight * target_margin.float()
        + config.target_position_weight * target_position_error.float().square()
        + config.direction_weight * direction_cross_entropy
        + config.pretarget_collision_weight * pretarget_penalty
        + config.road_weight * road_shortfall.square()
        + config.flow_prior_weight * flow_prior
        + config.control_smoothness_weight * smoothness
        + config.execution_validity_weight * validity_penalty
    )
    return _GuidanceTerms(
        per_candidate_objective=objective,
        late_collision_margin_m=late_margin,
        target_collision_margin_m=target_margin,
        target_position_error_m=target_position_error,
        requested_direction_probability=requested_probability,
        geometric_requested_direction_probability=requested_probability,
        predicted_ego_at_contact=predicted_ego_at_contact,
        aim_point_xy=aim_point_xy,
        aim_bearing_error_rad=aim_bearing_error_rad,
        candidate_bearing_error_rad=candidate_bearing_error_rad,
        predicted_ego_at_contact_by_mode=predicted_ego_at_contact[..., None, :],
        aim_point_xy_by_mode=aim_point_xy[..., None, :],
        response_mode_probabilities=torch.ones_like(predicted_ego_at_contact[..., :1]),
        minimum_road_clearance_m=minimum_clearance,
        road_query_complete=road_complete,
        pretarget_collision_margin_m=pretarget_margin,
        execution_validity_probability=validity_probability,
    )


def refine_g8_flow_candidates(
    model: PlannerConditionedWorldFlowG8,
    context: G8WorldContext,
    seeds: Tensor,
    direction_ids: Tensor,
    *,
    ego_size_m: Tensor,
    attacker_size_m: Tensor,
    target_contact_steps: Tensor | None = None,
    config: G8GuidanceConfig | None = None,
) -> G8GuidanceResult:
    """Guide parallel Flow seeds with a frozen planner-response world model."""

    cfg = config or G8GuidanceConfig()
    _validate_inputs(
        model,
        context,
        seeds,
        direction_ids,
        ego_size_m,
        attacker_size_m,
        target_contact_steps,
    )
    if (
        cfg.target_contact_weight > 0.0 or cfg.target_position_weight > 0.0
    ) and target_contact_steps is None:
        raise ValueError("positive target guidance weight requires target contact steps")
    # Context encoding belongs to the frozen model. Detaching it makes each
    # optimizer iteration an independent graph over control residuals only.
    context = G8WorldContext(
        condition=context.condition.detach(),
        planner_probe=context.planner_probe.detach(),
        attacker_anchor=context.attacker_anchor.detach(),
        previous_longitudinal_acceleration_mps2=(
            context.previous_longitudinal_acceleration_mps2.detach()
        ),
        previous_lateral_acceleration_mps2=(context.previous_lateral_acceleration_mps2.detach()),
        raw_previous_longitudinal_acceleration_mps2=(
            context.raw_previous_longitudinal_acceleration_mps2.detach()
        ),
        raw_previous_lateral_acceleration_mps2=(
            context.raw_previous_lateral_acceleration_mps2.detach()
        ),
        scene_speed_cap_mps=context.scene_speed_cap_mps.detach(),
        drivable_sdf_grid=(
            None if context.drivable_sdf_grid is None else context.drivable_sdf_grid.detach()
        ),
        drivable_grid_origin_xy=(
            None
            if context.drivable_grid_origin_xy is None
            else context.drivable_grid_origin_xy.detach()
        ),
        drivable_grid_resolution_m=(
            None
            if context.drivable_grid_resolution_m is None
            else context.drivable_grid_resolution_m.detach()
        ),
        drivable_geometry_valid=(
            None
            if context.drivable_geometry_valid is None
            else context.drivable_geometry_valid.detach()
        ),
        planner_probe_mask=(
            None
            if context.planner_probe_mask is None
            else context.planner_probe_mask.detach()
        ),
        ego_anchor=(
            None if context.ego_anchor is None else context.ego_anchor.detach()
        ),
        ego_previous_longitudinal_acceleration_mps2=(
            None
            if context.ego_previous_longitudinal_acceleration_mps2 is None
            else context.ego_previous_longitudinal_acceleration_mps2.detach()
        ),
        ego_previous_lateral_acceleration_mps2=(
            None
            if context.ego_previous_lateral_acceleration_mps2 is None
            else context.ego_previous_lateral_acceleration_mps2.detach()
        ),
        ego_scene_speed_cap_mps=(
            None
            if context.ego_scene_speed_cap_mps is None
            else context.ego_scene_speed_cap_mps.detach()
        ),
    )
    batch, count, horizon, _ = seeds.shape
    flat_seeds = seeds.detach().float().reshape(-1, horizon, 4)
    flat_anchor = context.attacker_anchor[:, None].expand(-1, count, -1).reshape(-1, 4)
    flow_reference_logits = g8_control_targets_from_trajectory(
        flat_anchor,
        flat_seeds,
        config=model.dynamics,
    ).detach()
    attack_dynamics = (
        model.dynamics
        if cfg.attack_minimum_turning_radius_m is None
        else replace(
            model.dynamics,
            minimum_turning_radius_m=float(cfg.attack_minimum_turning_radius_m),
        )
    )
    optimization_base_logits = (
        flow_reference_logits
        if cfg.optimization_start == "flow"
        else torch.zeros_like(flow_reference_logits)
    )
    residual_logits = torch.zeros_like(flow_reference_logits, requires_grad=True)
    optimizer = torch.optim.Adam((residual_logits,), lr=cfg.learning_rate)
    original_requires_grad = tuple(parameter.requires_grad for parameter in model.parameters())
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    def current_control_logits() -> Tensor:
        return optimization_base_logits + cfg.maximum_control_logit_residual * torch.tanh(
            residual_logits
        )

    def control_residual_from_flow() -> Tensor:
        return (current_control_logits() - flow_reference_logits).reshape(
            batch, count, horizon, 2
        )

    def integrate() -> Tensor:
        control_logits = current_control_logits()
        physical = integrate_g8_control_logits(
            flat_anchor,
            context.previous_longitudinal_acceleration_mps2[:, None].expand(-1, count).reshape(-1),
            context.previous_lateral_acceleration_mps2[:, None].expand(-1, count).reshape(-1),
            control_logits,
            config=attack_dynamics,
            scene_speed_cap_mps=context.scene_speed_cap_mps[:, None].expand(-1, count).reshape(-1),
        )
        return physical.reshape(batch, count, horizon, 4)

    if cfg.attack_minimum_turning_radius_m is not None:
        # Project the seeds onto the curvature-bounded envelope so the initial
        # comparison and the rejected-candidate fallback are guard-feasible too.
        with torch.no_grad():
            seeds = integrate().detach()

    history: list[float] = []
    try:
        with torch.no_grad():
            initial_terms = _guidance_terms(
                model,
                context,
                seeds,
                direction_ids,
                ego_size_m,
                attacker_size_m,
                control_residual=torch.zeros_like(residual_logits).reshape(
                    batch, count, horizon, 2
                ),
                config=cfg,
                target_contact_steps=target_contact_steps,
            )
        for _ in range(cfg.steps):
            optimizer.zero_grad(set_to_none=True)
            candidates = integrate()
            residual = control_residual_from_flow()
            terms = _guidance_terms(
                model,
                context,
                candidates,
                direction_ids,
                ego_size_m,
                attacker_size_m,
                control_residual=residual,
                config=cfg,
                target_contact_steps=target_contact_steps,
            )
            loss = terms.per_candidate_objective.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("G8 guidance objective became non-finite")
            loss.backward()  # type: ignore[no-untyped-call]
            if residual_logits.grad is None or not torch.isfinite(residual_logits.grad).all():
                raise FloatingPointError("G8 guidance gradient became non-finite")
            gradient = residual_logits.grad
            norm = gradient.square().sum(dim=(-1, -2)).sqrt().clamp_min(1.0e-12)
            scale = (cfg.gradient_clip_norm_per_candidate / norm).clamp(max=1.0)
            gradient.mul_(scale[:, None, None])
            optimizer.step()
            history.append(float(loss.detach().cpu()))
        with torch.no_grad():
            refined = integrate()
            residual = control_residual_from_flow()
            refined_terms = _guidance_terms(
                model,
                context,
                refined,
                direction_ids,
                ego_size_m,
                attacker_size_m,
                control_residual=residual,
                config=cfg,
                target_contact_steps=target_contact_steps,
            )
            validity_non_decreasing = (
                refined_terms.execution_validity_probability
                >= initial_terms.execution_validity_probability
            )
            if cfg.execution_validity_weight == 0.0:
                validity_non_decreasing = torch.ones_like(validity_non_decreasing)
            collision_improved = (
                refined_terms.target_collision_margin_m
                > initial_terms.target_collision_margin_m
                if target_contact_steps is not None
                else refined_terms.late_collision_margin_m
                > initial_terms.late_collision_margin_m
            )
            position_improved = (
                refined_terms.target_position_error_m
                < initial_terms.target_position_error_m
                if cfg.target_position_weight > 0.0
                else torch.ones_like(collision_improved)
            )
            direction_non_decreasing = (
                refined_terms.requested_direction_probability
                >= initial_terms.requested_direction_probability
            )
            if not cfg.require_direction_non_decreasing:
                direction_non_decreasing = torch.ones_like(direction_non_decreasing)
            accepted = (
                (refined_terms.per_candidate_objective < initial_terms.per_candidate_objective)
                & collision_improved
                & position_improved
                & validity_non_decreasing
                & direction_non_decreasing
                & refined_terms.road_query_complete
                & (refined_terms.minimum_road_clearance_m >= cfg.minimum_road_clearance_m)
                & (refined_terms.pretarget_collision_margin_m < 0.0)
                & torch.isfinite(refined).all(dim=(-1, -2))
            )
            final = torch.where(accepted[..., None, None], refined, seeds)
            final_terms = _guidance_terms(
                model,
                context,
                final,
                direction_ids,
                ego_size_m,
                attacker_size_m,
                control_residual=torch.where(
                    accepted[..., None, None], residual, torch.zeros_like(residual)
                ),
                config=cfg,
                target_contact_steps=target_contact_steps,
            )
    finally:
        for parameter, requires_grad in zip(
            model.parameters(), original_requires_grad, strict=True
        ):
            parameter.requires_grad_(requires_grad)
    return G8GuidanceResult(
        initial_candidates=seeds.detach(),
        candidates=final,
        accepted=accepted,
        initial_late_collision_margin_m=initial_terms.late_collision_margin_m,
        final_late_collision_margin_m=final_terms.late_collision_margin_m,
        initial_target_collision_margin_m=initial_terms.target_collision_margin_m,
        final_target_collision_margin_m=final_terms.target_collision_margin_m,
        initial_target_position_error_m=initial_terms.target_position_error_m,
        final_target_position_error_m=final_terms.target_position_error_m,
        initial_requested_direction_probability=(initial_terms.requested_direction_probability),
        final_requested_direction_probability=final_terms.requested_direction_probability,
        initial_geometric_requested_direction_probability=(
            initial_terms.geometric_requested_direction_probability
        ),
        final_geometric_requested_direction_probability=(
            final_terms.geometric_requested_direction_probability
        ),
        final_predicted_ego_at_contact=final_terms.predicted_ego_at_contact,
        final_aim_point_xy=final_terms.aim_point_xy,
        final_aim_bearing_error_rad=final_terms.aim_bearing_error_rad,
        final_candidate_bearing_error_rad=final_terms.candidate_bearing_error_rad,
        final_predicted_ego_at_contact_by_mode=(
            final_terms.predicted_ego_at_contact_by_mode
        ),
        final_aim_point_xy_by_mode=final_terms.aim_point_xy_by_mode,
        final_response_mode_probabilities=final_terms.response_mode_probabilities,
        final_minimum_road_clearance_m=final_terms.minimum_road_clearance_m,
        final_road_query_complete=final_terms.road_query_complete,
        final_pretarget_collision_margin_m=final_terms.pretarget_collision_margin_m,
        initial_execution_validity_probability=(initial_terms.execution_validity_probability),
        final_execution_validity_probability=(final_terms.execution_validity_probability),
        objective_history=tuple(history),
    )


__all__ = [
    "G8GuidanceConfig",
    "G8GuidanceResult",
    "_soft_worst_case",
    "refine_g8_flow_candidates",
]
