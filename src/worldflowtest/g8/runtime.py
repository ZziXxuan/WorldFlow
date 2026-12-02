"""Parallel G8 candidate generation and native-round coverage accounting."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .collision_geometry import G8_CONTACT_DIRECTIONS, g8_collision_geometry
from .dynamics import G8DynamicsConfig
from .guidance import G8GuidanceConfig, G8GuidanceResult, refine_g8_flow_candidates
from .model import G8WorldContext, PlannerConditionedWorldFlowG8, WorldFlowG8Config

G8_MINIMUM_MEANINGFUL_TTC_S = 0.8
G8_TTC_GATE_TEMPERATURE_S = 0.2


@dataclass(frozen=True)
class G8CandidateRound:
    trajectories: Tensor
    requested_direction: Tensor
    attack_mechanism: Tensor
    score: Tensor
    selected_indices: Tensor
    selected_available: Tensor
    selected_trajectories: Tensor
    selected_scores: Tensor
    selected_mechanisms: Tensor
    predictions: dict[str, Tensor]
    guidance: G8GuidanceResult | None


@dataclass(frozen=True)
class G8PortfolioSelection:
    """Unique candidates assigned to still-undiscovered native directions."""

    candidate_indices: Tensor
    target_directions: Tensor
    scores: Tensor
    selection_sources: tuple[str, ...]


@dataclass(frozen=True)
class G8CandidateWidthDecision:
    """Attack-independent compute route derived from nominal planner supports."""

    use_wide_portfolio: bool
    actor_proposals_per_direction: int
    samples_per_actor_mechanism: int
    mean_absolute_jerk_mps3: float
    mean_absolute_yaw_acceleration_radps2: float
    route: str


@dataclass(frozen=True)
class G8ResponseExpertDecision:
    """Attack-independent response route from nominal planner motion."""

    response_expert_id: int
    mean_absolute_jerk_mps3: float
    mean_absolute_yaw_acceleration_radps2: float
    route: str


def g8_sobol_normal_noise(
    sample_count: int,
    edge_count: int,
    primitive_dim: int,
    *,
    seed: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return deterministic low-discrepancy Gaussian Flow latents.

    One Sobol point jointly covers every candidate edge so each edge receives
    the same number of stratified latent draws.  This replaces repeated IID
    draws only; it does not read model scores or native outcomes.
    """

    counts = (sample_count, edge_count, primitive_dim)
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in counts):
        raise ValueError("Sobol Flow counts must be positive integers")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Sobol Flow seed must be a non-negative integer")
    if not dtype.is_floating_point:
        raise TypeError("Sobol Flow dtype must be floating point")
    engine = torch.quasirandom.SobolEngine(
        edge_count * primitive_dim,
        scramble=True,
        seed=seed,
    )
    uniform = engine.draw(sample_count, dtype=torch.float64)
    epsilon = torch.finfo(torch.float64).eps
    normal = math.sqrt(2.0) * torch.erfinv(
        2.0 * uniform.clamp(epsilon, 1.0 - epsilon) - 1.0
    )
    return normal.reshape(sample_count, edge_count, primitive_dim).to(
        device=device,
        dtype=dtype,
    )


def route_g8_response_expert(
    support_responses: Tensor,
    *,
    planner_family_id: int,
    dt_seconds: float,
    interactive_minimum_mean_jerk_mps3: float,
    interactive_maximum_mean_jerk_mps3: float,
    interactive_maximum_mean_yaw_acceleration_radps2: float,
) -> G8ResponseExpertDecision:
    """Route analytic, general learned, or interactive learned response dynamics.

    This route is computed once from the fixed nominal support set.  It never
    uses candidate scores, collision labels, or native attacked outcomes.  The
    middle jerk band with low yaw acceleration captures reactive longitudinal
    interaction without treating either near-constant or physically rough
    learned trajectories as the same response regime.
    """

    thresholds = (
        interactive_minimum_mean_jerk_mps3,
        interactive_maximum_mean_jerk_mps3,
        interactive_maximum_mean_yaw_acceleration_radps2,
    )
    if any(not math.isfinite(value) or value <= 0.0 for value in thresholds):
        raise ValueError("response-route thresholds must be finite and positive")
    if (
        interactive_minimum_mean_jerk_mps3
        >= interactive_maximum_mean_jerk_mps3
    ):
        raise ValueError("interactive response jerk band must have positive width")
    motion = route_g8_candidate_width(
        support_responses,
        planner_family_id=planner_family_id,
        dt_seconds=dt_seconds,
        narrow_actor_proposals_per_direction=1,
        narrow_samples_per_actor_mechanism=1,
        wide_actor_proposals_per_direction=1,
        wide_samples_per_actor_mechanism=1,
        learned_maximum_mean_jerk_mps3=(
            interactive_maximum_mean_jerk_mps3
        ),
        learned_maximum_mean_yaw_acceleration_radps2=(
            interactive_maximum_mean_yaw_acceleration_radps2
        ),
    )
    interactive = (
        planner_family_id == 1
        and motion.mean_absolute_jerk_mps3
        >= interactive_minimum_mean_jerk_mps3
        and motion.mean_absolute_jerk_mps3
        <= interactive_maximum_mean_jerk_mps3
        and motion.mean_absolute_yaw_acceleration_radps2
        <= interactive_maximum_mean_yaw_acceleration_radps2
    )
    return G8ResponseExpertDecision(
        response_expert_id=(0 if planner_family_id == 0 else 2 if interactive else 1),
        mean_absolute_jerk_mps3=motion.mean_absolute_jerk_mps3,
        mean_absolute_yaw_acceleration_radps2=(
            motion.mean_absolute_yaw_acceleration_radps2
        ),
        route=(
            "analytic_response_transformer"
            if planner_family_id == 0
            else "interactive_learned_response_transformer"
            if interactive
            else "general_learned_response_transformer"
        ),
    )


def route_g8_candidate_width(
    support_responses: Tensor,
    *,
    planner_family_id: int,
    dt_seconds: float,
    narrow_actor_proposals_per_direction: int,
    narrow_samples_per_actor_mechanism: int,
    wide_actor_proposals_per_direction: int,
    wide_samples_per_actor_mechanism: int,
    learned_maximum_mean_jerk_mps3: float,
    learned_maximum_mean_yaw_acceleration_radps2: float,
) -> G8CandidateWidthDecision:
    """Choose GPU candidate width before any attacked outcome is observed.

    Analytic planners use the wide path. Learned planners use it only when
    their fixed nominal support trajectories are sufficiently smooth for
    winner-take-all selection over a large pool to remain calibrated. This
    routes compute, not collision labels, and never inspects query attacks.
    """

    if planner_family_id not in {0, 1}:
        raise ValueError("planner family must be analytic=0 or learned=1")
    if (
        support_responses.ndim != 3
        or support_responses.shape[0] < 2
        or support_responses.shape[1] < 3
        or support_responses.shape[2] != 4
    ):
        raise ValueError("planner supports must have shape [S,T,4] with S>=2,T>=3")
    if not support_responses.is_floating_point() or not bool(
        torch.isfinite(support_responses).all()
    ):
        raise ValueError("planner supports must be finite floating-point states")
    counts = (
        narrow_actor_proposals_per_direction,
        narrow_samples_per_actor_mechanism,
        wide_actor_proposals_per_direction,
        wide_samples_per_actor_mechanism,
    )
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in counts):
        raise ValueError("candidate-width counts must be positive integers")
    if (
        wide_actor_proposals_per_direction < narrow_actor_proposals_per_direction
        or wide_samples_per_actor_mechanism < narrow_samples_per_actor_mechanism
    ):
        raise ValueError("wide candidate counts cannot be smaller than narrow counts")
    scalars = (
        dt_seconds,
        learned_maximum_mean_jerk_mps3,
        learned_maximum_mean_yaw_acceleration_radps2,
    )
    if any(not math.isfinite(value) or value <= 0.0 for value in scalars):
        raise ValueError("candidate-width motion scales must be finite and positive")

    states = support_responses.float()
    acceleration = torch.diff(states[..., 2], dim=-1) / dt_seconds
    jerk = torch.diff(acceleration, dim=-1) / dt_seconds
    yaw_delta = torch.atan2(
        torch.sin(torch.diff(states[..., 3], dim=-1)),
        torch.cos(torch.diff(states[..., 3], dim=-1)),
    )
    yaw_rate = yaw_delta / dt_seconds
    yaw_acceleration = torch.diff(yaw_rate, dim=-1) / dt_seconds
    mean_jerk = float(jerk.abs().mean().cpu())
    mean_yaw_acceleration = float(yaw_acceleration.abs().mean().cpu())
    stable_learned = (
        mean_jerk <= learned_maximum_mean_jerk_mps3
        and mean_yaw_acceleration
        <= learned_maximum_mean_yaw_acceleration_radps2
    )
    use_wide = planner_family_id == 0 or stable_learned
    return G8CandidateWidthDecision(
        use_wide_portfolio=use_wide,
        actor_proposals_per_direction=(
            wide_actor_proposals_per_direction
            if use_wide
            else narrow_actor_proposals_per_direction
        ),
        samples_per_actor_mechanism=(
            wide_samples_per_actor_mechanism
            if use_wide
            else narrow_samples_per_actor_mechanism
        ),
        mean_absolute_jerk_mps3=mean_jerk,
        mean_absolute_yaw_acceleration_radps2=mean_yaw_acceleration,
        route=(
            "analytic_wide_gpu_portfolio"
            if planner_family_id == 0
            else "stable_learned_wide_gpu_portfolio"
            if stable_learned
            else "rough_learned_conservative_gpu_portfolio"
        ),
    )


def g8_native_portfolio_score_matrix(
    predictions: Mapping[str, Tensor],
    *,
    minimum_meaningful_ttc_s: float = G8_MINIMUM_MEANINGFUL_TTC_S,
    ttc_gate_temperature_s: float = G8_TTC_GATE_TEMPERATURE_S,
    collision_confidence_exponent: float = 1.0,
) -> Tensor:
    """Return the differentiable runtime score for every candidate/direction.

    Direction probabilities are conditional on collision.  Multiplying the
    already-joint ``collision_direction_probability`` by collision again
    would incorrectly square collision confidence and distort diversity.
    """

    collision = predictions["collision_probability"]
    direction = predictions["direction_probability"]
    validity = predictions["validity_probability"]
    offroad = predictions["offroad_probability"]
    ttc = predictions["ttc_mean_s"]
    if direction.shape != (*collision.shape, len(G8_CONTACT_DIRECTIONS)):
        raise ValueError("G8 portfolio direction probabilities must have shape [...,K,8]")
    if any(value.shape != collision.shape for value in (validity, offroad, ttc)):
        raise ValueError("G8 portfolio scalar predictions must share shape [...,K]")
    if not math.isfinite(minimum_meaningful_ttc_s) or minimum_meaningful_ttc_s < 0.0:
        raise ValueError("G8 portfolio minimum TTC must be finite and non-negative")
    if not math.isfinite(ttc_gate_temperature_s) or ttc_gate_temperature_s <= 0.0:
        raise ValueError("G8 portfolio TTC temperature must be finite and positive")
    if (
        not math.isfinite(collision_confidence_exponent)
        or collision_confidence_exponent <= 0.0
    ):
        raise ValueError("G8 collision confidence exponent must be finite and positive")
    probability_tensors = (collision, direction, validity, offroad)
    if any(
        not bool(torch.isfinite(value).all())
        or bool(torch.any((value < 0.0) | (value > 1.0)))
        for value in probability_tensors
    ):
        raise ValueError("G8 portfolio probabilities must be finite and lie in [0,1]")
    if not bool(torch.isfinite(ttc).all()):
        raise ValueError("G8 portfolio TTC predictions must be finite")
    maturity = torch.sigmoid(
        (ttc - minimum_meaningful_ttc_s) / ttc_gate_temperature_s
    )
    quality: Tensor = (
        collision.pow(collision_confidence_exponent)
        * validity
        * (torch.ones_like(offroad) - offroad)
        * maturity
    )
    matrix: Tensor = quality.unsqueeze(-1) * direction
    if not bool(torch.isfinite(matrix).all()) or bool(torch.any(matrix < 0.0)):
        raise ValueError("G8 portfolio score matrix is invalid")
    return matrix


def select_g8_native_portfolio(
    predictions: Mapping[str, Tensor],
    hard_admissible: Tensor,
    discovered_direction_ids: frozenset[int],
    *,
    parallel_slots: int = 8,
    minimum_meaningful_ttc_s: float = G8_MINIMUM_MEANINGFUL_TTC_S,
    ttc_gate_temperature_s: float = G8_TTC_GATE_TEMPERATURE_S,
    minimum_score: float = 0.0,
    candidate_target_directions: Tensor | None = None,
    exploration_slots: int = 0,
    exploration_uncertainty_weight: float = 0.0,
    minimum_exploration_score: float = 0.0,
    collision_confidence_exponent: float = 1.0,
    maximum_candidates_per_direction: int = 1,
    exploration_requires_argmax_consistency: bool = False,
    candidate_diversity_groups: Tensor | None = None,
) -> G8PortfolioSelection:
    """Assign a diverse candidate beam to every uncovered G8 direction.

    This is an outcome-adaptive compute allocator. It consumes only predictions
    made before native execution; discoveries themselves still come solely
    from valid native collisions.  The default beam width of one is the legacy
    behavior. Wider beams are filled in layers, so every reachable missing
    direction receives one candidate before any direction receives a second.
    """

    if isinstance(parallel_slots, bool) or parallel_slots <= 0:
        raise ValueError("G8 portfolio parallel_slots must be positive")
    if (
        isinstance(maximum_candidates_per_direction, bool)
        or not isinstance(maximum_candidates_per_direction, int)
        or maximum_candidates_per_direction <= 0
    ):
        raise ValueError("G8 candidates per direction must be a positive integer")
    if any(value not in range(len(G8_CONTACT_DIRECTIONS)) for value in discovered_direction_ids):
        raise ValueError("discovered G8 direction lies outside the taxonomy")
    if hard_admissible.ndim != 1 or hard_admissible.dtype != torch.bool:
        raise TypeError("G8 portfolio hard mask must be boolean [K]")
    count = int(hard_admissible.shape[0])
    direction_probability = predictions["direction_probability"]
    if tuple(direction_probability.shape) != (count, len(G8_CONTACT_DIRECTIONS)):
        raise ValueError("G8 portfolio direction probabilities must have shape [K,8]")
    one_dimensional = (
        predictions["collision_probability"],
        predictions["validity_probability"],
        predictions["offroad_probability"],
        predictions["ttc_mean_s"],
    )
    if any(tuple(value.shape) != (count,) for value in one_dimensional):
        raise ValueError("G8 portfolio scalar predictions must have shape [K]")
    if any(value.device != hard_admissible.device for value in predictions.values()):
        raise ValueError("G8 portfolio predictions and hard mask must share a device")
    if candidate_target_directions is not None:
        if (
            tuple(candidate_target_directions.shape) != (count,)
            or candidate_target_directions.is_floating_point()
            or candidate_target_directions.is_complex()
        ):
            raise TypeError("candidate target directions must be integer [K]")
        if candidate_target_directions.device != hard_admissible.device:
            raise ValueError("candidate target directions must share the portfolio device")
        if torch.any(
            (candidate_target_directions < 0)
            | (candidate_target_directions >= len(G8_CONTACT_DIRECTIONS))
        ):
            raise ValueError("candidate target direction lies outside the taxonomy")
    if candidate_diversity_groups is not None:
        if (
            tuple(candidate_diversity_groups.shape) != (count,)
            or candidate_diversity_groups.is_floating_point()
            or candidate_diversity_groups.is_complex()
        ):
            raise TypeError("candidate diversity groups must be integer [K]")
        if candidate_diversity_groups.device != hard_admissible.device:
            raise ValueError("candidate diversity groups must share the portfolio device")
        if torch.any(candidate_diversity_groups < 0):
            raise ValueError("candidate diversity groups must be non-negative")
    if (
        isinstance(minimum_score, bool)
        or not math.isfinite(minimum_score)
        or not 0.0 <= minimum_score <= 1.0
    ):
        raise ValueError("G8 portfolio minimum score must lie in [0,1]")
    if isinstance(exploration_slots, bool) or exploration_slots < 0:
        raise ValueError("G8 portfolio exploration slots must be non-negative")
    for value, name in (
        (exploration_uncertainty_weight, "exploration uncertainty weight"),
        (minimum_exploration_score, "minimum exploration score"),
    ):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"G8 portfolio {name} must lie in [0,1]")
    matrix = g8_native_portfolio_score_matrix(
        predictions,
        minimum_meaningful_ttc_s=minimum_meaningful_ttc_s,
        ttc_gate_temperature_s=ttc_gate_temperature_s,
        collision_confidence_exponent=collision_confidence_exponent,
    )
    maturity = torch.sigmoid(
        (predictions["ttc_mean_s"] - minimum_meaningful_ttc_s)
        / ttc_gate_temperature_s
    )
    missing = tuple(
        direction
        for direction in range(len(G8_CONTACT_DIRECTIONS))
        if direction not in discovered_direction_ids
    )
    pairs: list[tuple[float, int, int]] = []
    score_cpu = matrix.detach().cpu()
    hard_cpu = hard_admissible.detach().cpu()
    target_cpu = (
        None if candidate_target_directions is None else candidate_target_directions.detach().cpu()
    )
    group_cpu = (
        None if candidate_diversity_groups is None else candidate_diversity_groups.detach().cpu()
    )
    for candidate in range(count):
        if not bool(hard_cpu[candidate].item()):
            continue
        for direction in missing:
            if target_cpu is not None and int(target_cpu[candidate].item()) != direction:
                continue
            score = float(score_cpu[candidate, direction].item())
            if score < minimum_score:
                continue
            pairs.append((score, direction, candidate))
    pairs.sort(key=lambda value: (-value[0], value[1], value[2]))
    used_candidates: set[int] = set()
    selected_per_direction = {direction: 0 for direction in missing}
    selected_groups: dict[int, set[int]] = {
        direction: set() for direction in missing
    }
    selected: list[tuple[float, int, int]] = []
    selection_sources: list[str] = []
    target_count = min(
        parallel_slots,
        len(missing) * maximum_candidates_per_direction,
    )
    for beam_rank in range(maximum_candidates_per_direction):
        for score, direction, candidate in pairs:
            if len(selected) == target_count:
                break
            if (
                candidate in used_candidates
                or selected_per_direction[direction] != beam_rank
            ):
                continue
            group = None if group_cpu is None else int(group_cpu[candidate].item())
            if group is not None and group in selected_groups[direction]:
                continue
            selected.append((score, direction, candidate))
            selection_sources.append(
                "posterior_mean_above_opportunity_cost"
                if beam_rank == 0
                else "posterior_mean_diverse_direction_beam"
            )
            used_candidates.add(candidate)
            selected_per_direction[direction] += 1
            if group is not None:
                selected_groups[direction].add(group)
        if len(selected) == target_count:
            break
    used_directions = {
        direction for direction, count_selected in selected_per_direction.items()
        if count_selected > 0
    }
    if exploration_slots and len(selected) < target_count:
        uncertainty = predictions.get("response_uncertainty")
        if uncertainty is None or tuple(uncertainty.shape) != (count,):
            raise ValueError("G8 exploration requires response uncertainty [K]")
        if uncertainty.device != hard_admissible.device:
            raise ValueError("G8 exploration uncertainty must share the portfolio device")
        if not torch.isfinite(uncertainty).all() or torch.any(uncertainty < 0.0):
            raise ValueError("G8 exploration uncertainty must be finite and non-negative")
        normalized_uncertainty = uncertainty / (1.0 + uncertainty)
        optimistic_collision = (
            predictions["collision_probability"]
            + exploration_uncertainty_weight * normalized_uncertainty
        ).clamp(max=1.0)
        optimistic_quality = (
            optimistic_collision.pow(collision_confidence_exponent)
            * predictions["validity_probability"]
            * (1.0 - predictions["offroad_probability"])
            * maturity
        )
        optimistic_matrix = optimistic_quality[:, None] * direction_probability
        optimistic_cpu = optimistic_matrix.detach().cpu()
        direction_argmax_cpu = direction_probability.argmax(dim=-1).detach().cpu()
        exploration_pairs: list[tuple[float, float, int, int]] = []
        for candidate in range(count):
            if not bool(hard_cpu[candidate].item()) or candidate in used_candidates:
                continue
            for direction in missing:
                if direction in used_directions:
                    continue
                if target_cpu is not None and int(target_cpu[candidate].item()) != direction:
                    continue
                if (
                    exploration_requires_argmax_consistency
                    and int(direction_argmax_cpu[candidate].item()) != direction
                ):
                    continue
                optimistic_score = float(optimistic_cpu[candidate, direction].item())
                if optimistic_score < minimum_exploration_score:
                    continue
                exploration_pairs.append(
                    (
                        optimistic_score,
                        float(score_cpu[candidate, direction].item()),
                        direction,
                        candidate,
                    )
                )
        exploration_pairs.sort(key=lambda value: (-value[0], value[2], value[3]))
        extra_target = min(
            exploration_slots,
            target_count - len(selected),
        )
        extras = 0
        for _optimistic, posterior_mean, direction, candidate in exploration_pairs:
            if candidate in used_candidates or direction in used_directions:
                continue
            selected.append((posterior_mean, direction, candidate))
            selection_sources.append("uncertainty_optimistic_exploration")
            used_candidates.add(candidate)
            used_directions.add(direction)
            extras += 1
            if extras == extra_target:
                break
    device = hard_admissible.device
    return G8PortfolioSelection(
        candidate_indices=torch.tensor(
            [value[2] for value in selected], dtype=torch.long, device=device
        ),
        target_directions=torch.tensor(
            [value[1] for value in selected], dtype=torch.long, device=device
        ),
        scores=torch.tensor([value[0] for value in selected], dtype=torch.float32, device=device),
        selection_sources=tuple(selection_sources),
    )


def load_worldflow_g8_checkpoint(
    path: str | Path, device: torch.device | str
) -> tuple[PlannerConditionedWorldFlowG8, dict[str, Any]]:
    source = Path(path).expanduser().resolve(strict=True)
    payload = torch.load(source, map_location=device, weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("G8 checkpoint payload must be a mapping")
    if payload.get("schema") != PlannerConditionedWorldFlowG8.CHECKPOINT_SCHEMA:
        raise ValueError("unsupported WorldFlow-G8 checkpoint schema")
    taxonomy = payload.get("taxonomy")
    if not isinstance(taxonomy, dict) or taxonomy != {
        "collision_directions": list(G8_CONTACT_DIRECTIONS),
        "attack_mechanisms": ["cut-in", "hard-brake"],
        "event_time_representation": "continuous_ttc_seconds",
        "event_time_distribution": "right_censored_lognormal",
        "event_time_point_estimator": "restricted_mean_at_prediction_horizon",
    }:
        raise ValueError("G8 checkpoint taxonomy differs from the runtime")
    for key in ("model_config", "dynamics_config", "model_state_dict"):
        if key not in payload:
            raise ValueError(f"G8 checkpoint lacks {key}")
    model = PlannerConditionedWorldFlowG8(
        WorldFlowG8Config(**payload["model_config"]),
        G8DynamicsConfig(**payload["dynamics_config"]),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model, payload


def g8_candidate_request_grid(
    batch_size: int,
    samples_per_direction_mechanism: int,
    *,
    device: torch.device | str,
) -> tuple[Tensor, Tensor]:
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(samples_per_direction_mechanism, bool) or samples_per_direction_mechanism <= 0:
        raise ValueError("samples per G8 direction/mechanism must be positive")
    directions = torch.arange(len(G8_CONTACT_DIRECTIONS), device=device)
    directions = directions[:, None, None].expand(-1, 2, samples_per_direction_mechanism)
    mechanisms = torch.arange(2, device=device)[None, :, None].expand(
        len(G8_CONTACT_DIRECTIONS), -1, samples_per_direction_mechanism
    )
    return (
        directions.reshape(1, -1).expand(batch_size, -1),
        mechanisms.reshape(1, -1).expand(batch_size, -1),
    )


def generate_g8_candidate_round(
    model: PlannerConditionedWorldFlowG8,
    context: G8WorldContext,
    *,
    ego_size_m: Tensor,
    attacker_size_m: Tensor,
    samples_per_direction_mechanism: int = 4,
    integration_steps: int = 8,
    guidance_scale: float = 1.0,
    minimum_meaningful_ttc_s: float = 0.8,
    ttc_gate_temperature_s: float = 0.2,
    generator: torch.Generator | None = None,
    guidance_config: G8GuidanceConfig | None = None,
    reachable_direction_conditioning: bool = True,
) -> G8CandidateRound:
    """Generate 64 candidates and choose one per requested G8 direction.

    Candidate ranking is only a compute-allocation mechanism.  A direction is
    counted as discovered solely after the selected trajectory is executed and
    labeled by the native simulator.
    """

    if integration_steps <= 0:
        raise ValueError("G8 integration_steps must be positive")
    if (
        not math.isfinite(minimum_meaningful_ttc_s)
        or minimum_meaningful_ttc_s < 0.0
        or not math.isfinite(ttc_gate_temperature_s)
        or ttc_gate_temperature_s <= 0.0
    ):
        raise ValueError("G8 TTC gate settings are invalid")
    directions, mechanisms = g8_candidate_request_grid(
        context.batch_size,
        samples_per_direction_mechanism,
        device=context.condition.device,
    )
    with torch.no_grad():
        attacks = model.sample_attacks(
            context,
            mechanisms,
            directions,
            integration_steps=integration_steps,
            method="heun",
            guidance_scale=guidance_scale,
            generator=generator,
        )
    guidance: G8GuidanceResult | None = None
    if guidance_config is not None:
        guidance_directions = directions
        if reachable_direction_conditioning:
            with torch.no_grad():
                seed_response = model.predict_response(context, attacks).mean
                seed_geometry = g8_collision_geometry(
                    seed_response,
                    attacks,
                    ego_size_m=ego_size_m[:, None].expand(-1, attacks.shape[1], -1),
                    attacker_size_m=attacker_size_m[:, None].expand(-1, attacks.shape[1], -1),
                    dt_seconds=model.dynamics.dt_seconds,
                )
                guidance_directions = torch.where(
                    seed_geometry.collision,
                    seed_geometry.first_contact_direction,
                    seed_geometry.closest_approach_direction,
                )
        guidance = refine_g8_flow_candidates(
            model,
            context,
            attacks,
            guidance_directions,
            ego_size_m=ego_size_m,
            attacker_size_m=attacker_size_m,
            config=guidance_config,
        )
        attacks = guidance.candidates
        directions = guidance_directions
    with torch.no_grad():
        prediction = model.predict_outcomes(
            context,
            attacks,
            ego_size_m=ego_size_m,
            attacker_size_m=attacker_size_m,
        )
    requested_probability = prediction["collision_direction_probability"].gather(
        -1, directions[..., None]
    )[..., 0]
    maturity = torch.sigmoid(
        (prediction["ttc_mean_s"] - minimum_meaningful_ttc_s) / ttc_gate_temperature_s
    )
    score = (
        requested_probability
        * prediction["validity_probability"]
        * (1.0 - prediction["offroad_probability"])
        * maturity
    )
    selected: list[Tensor] = []
    available: list[Tensor] = []
    for direction in range(len(G8_CONTACT_DIRECTIONS)):
        eligible = directions == direction
        available.append(eligible.any(dim=1))
        masked_score = torch.where(eligible, score, torch.full_like(score, -torch.inf))
        selected.append(masked_score.argmax(dim=1))
    selected_indices = torch.stack(selected, dim=1)
    selected_available = torch.stack(available, dim=1)
    rows = torch.arange(context.batch_size, device=attacks.device)[:, None]
    selected_scores = score[rows, selected_indices]
    selected_scores = torch.where(
        selected_available,
        selected_scores,
        torch.full_like(selected_scores, -torch.inf),
    )
    return G8CandidateRound(
        trajectories=attacks,
        requested_direction=directions,
        attack_mechanism=mechanisms,
        score=score,
        selected_indices=selected_indices,
        selected_available=selected_available,
        selected_trajectories=attacks[rows, selected_indices],
        selected_scores=selected_scores,
        selected_mechanisms=mechanisms[rows, selected_indices],
        predictions=prediction,
        guidance=guidance,
    )


class G8NativeCoverageTracker:
    """Count native valid directions by simulator work and parallel round."""

    def __init__(self) -> None:
        self._directions: set[int] = set()
        self._rounds = 0
        self._native_rollouts = 0
        self._conditioning_rollouts = 0
        self._conditioning_since_last_native_batch = 0
        self._valid_collisions = 0
        self._round_to_k: dict[int, int] = {}
        self._rollouts_to_k: dict[int, int] = {}
        self._end_to_end_rollouts_to_k: dict[int, int] = {}
        self._valid_collisions_to_k: dict[int, int] = {}
        self._first_discovery_rollout_by_direction: dict[int, int] = {}
        self._first_discovery_end_to_end_rollout_by_direction: dict[int, int] = {}
        self._last_discovery_rollout = 0
        self._batch_ledger: list[dict[str, Any]] = []
        self._simulator_transitions = 0
        self._simulator_transition_categories: dict[str, int] = {}
        self._simulator_transitions_to_k: dict[int, int] = {}
        self._simulator_transition_accounting_complete = True
        self._simulator_transition_accounting_observed = False

    @property
    def discovered_direction_ids(self) -> frozenset[int]:
        """Native directions already established by valid collisions."""

        return frozenset(self._directions)

    @property
    def simulator_transitions(self) -> int:
        """Planner-controlled MetaDrive transitions charged so far."""

        return self._simulator_transitions

    def observe_simulator_transitions(self, count: int, *, category: str) -> None:
        """Charge exact planner-controlled MetaDrive transitions before a batch."""

        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("simulator-transition count must be a non-negative int")
        if not isinstance(category, str) or not category:
            raise ValueError("simulator-transition category must be non-empty")
        self._simulator_transition_accounting_observed = True
        self._simulator_transitions += count
        self._simulator_transition_categories[category] = (
            self._simulator_transition_categories.get(category, 0) + count
        )

    def mark_simulator_transition_accounting_incomplete(self) -> None:
        """Fail closed when consumed simulator work cannot be reconstructed."""

        self._simulator_transition_accounting_complete = False

    def observe_conditioning_rollouts(
        self,
        count: int,
        *,
        simulator_transitions: int | None = None,
    ) -> None:
        """Charge completed native rollouts used to condition the planner model."""

        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("planner-conditioning rollout count must be a non-negative int")
        if simulator_transitions is None:
            if count:
                self._simulator_transition_accounting_complete = False
        else:
            self.observe_simulator_transitions(
                simulator_transitions,
                category="planner_conditioning",
            )
        self._conditioning_rollouts += count
        self._conditioning_since_last_native_batch += count

    def observe_round(
        self,
        collision: Tensor,
        invalid_attack: Tensor,
        collision_direction: Tensor,
        *,
        simulator_transitions: int | None = None,
    ) -> None:
        expected = tuple(collision.shape)
        if (
            collision.ndim != 1
            or tuple(invalid_attack.shape) != expected
            or tuple(collision_direction.shape) != expected
        ):
            raise ValueError("native G8 outcome tensors must align as [N]")
        if collision.dtype != torch.bool or invalid_attack.dtype != torch.bool:
            raise TypeError("native collision and invalid flags must be boolean")
        valid_collision = collision & ~invalid_attack
        observed = collision_direction[valid_collision].detach().cpu().tolist()
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in range(len(G8_CONTACT_DIRECTIONS))
            for value in observed
        ):
            raise ValueError("native collision direction lies outside G8")
        directions_before = frozenset(self._directions)
        batch_rollouts = collision.numel()
        if simulator_transitions is None:
            if batch_rollouts:
                self._simulator_transition_accounting_complete = False
        else:
            self.observe_simulator_transitions(
                simulator_transitions,
                category="attacked_execution",
            )
        batch_valid_collisions = int(valid_collision.sum().item())
        self._rounds += 1
        self._native_rollouts += batch_rollouts
        self._valid_collisions += batch_valid_collisions
        self._directions.update(observed)
        new_directions = sorted(self._directions - directions_before)
        for direction in new_directions:
            # Concurrent requests are submitted before any result is known.
            # Every discovery in the same batch is therefore charged the same
            # conservative cumulative simulator-attempt count.
            self._first_discovery_rollout_by_direction[direction] = self._native_rollouts
            self._first_discovery_end_to_end_rollout_by_direction[direction] = (
                self._conditioning_rollouts + self._native_rollouts
            )
        for target in range(1, len(G8_CONTACT_DIRECTIONS) + 1):
            if len(self._directions) >= target and target not in self._round_to_k:
                self._round_to_k[target] = self._rounds
                # A native batch is the indivisible execution unit: every
                # request in this round was submitted before its outcomes were
                # known. Charging the cumulative batch total avoids claiming a
                # cheaper discovery from an arbitrary within-batch row order.
                self._rollouts_to_k[target] = self._native_rollouts
                self._end_to_end_rollouts_to_k[target] = (
                    self._conditioning_rollouts + self._native_rollouts
                )
                self._simulator_transitions_to_k[target] = self._simulator_transitions
                self._valid_collisions_to_k[target] = self._valid_collisions
        attempts_since_previous_discovery = None
        if new_directions:
            attempts_since_previous_discovery = self._native_rollouts - self._last_discovery_rollout
            self._last_discovery_rollout = self._native_rollouts
        self._batch_ledger.append(
            {
                "batch_index": self._rounds,
                "batch_native_rollouts": batch_rollouts,
                "planner_conditioning_rollouts_since_previous_native_batch": (
                    self._conditioning_since_last_native_batch
                ),
                "batch_valid_collisions": batch_valid_collisions,
                "batch_valid_collision_yield": (
                    batch_valid_collisions / batch_rollouts if batch_rollouts else None
                ),
                "new_directions": [G8_CONTACT_DIRECTIONS[index] for index in new_directions],
                "attempts_since_previous_discovery_batch": (attempts_since_previous_discovery),
                "cumulative_native_rollouts": self._native_rollouts,
                "cumulative_planner_conditioning_rollouts": self._conditioning_rollouts,
                "cumulative_end_to_end_native_rollouts": (
                    self._conditioning_rollouts + self._native_rollouts
                ),
                "cumulative_valid_collisions": self._valid_collisions,
                "cumulative_distinct_directions": len(self._directions),
            }
        )
        self._conditioning_since_last_native_batch = 0

    def report(self) -> dict[str, Any]:
        transition_accounting_complete = (
            self._simulator_transition_accounting_complete
            and self._simulator_transition_accounting_observed
        )
        return {
            "parallel_rounds": self._rounds,
            "native_rollouts": self._native_rollouts,
            "planner_conditioning_rollouts": self._conditioning_rollouts,
            "total_end_to_end_native_rollouts": (
                self._conditioning_rollouts + self._native_rollouts
            ),
            "distinct_native_collision_directions": [
                G8_CONTACT_DIRECTIONS[index] for index in sorted(self._directions)
            ],
            "rounds_to_k_directions": {
                str(target): self._round_to_k.get(target)
                for target in range(1, len(G8_CONTACT_DIRECTIONS) + 1)
            },
            "rollouts_to_k_directions": {
                str(target): self._rollouts_to_k.get(target)
                for target in range(1, len(G8_CONTACT_DIRECTIONS) + 1)
            },
            "end_to_end_rollouts_to_k_directions": {
                str(target): self._end_to_end_rollouts_to_k.get(target)
                for target in range(1, len(G8_CONTACT_DIRECTIONS) + 1)
            },
            "native_attempt_accounting": {
                "attempt_definition": "one_attacked_native_simulator_execution",
                "total_attempts": self._native_rollouts,
                "valid_collision_attempts": self._valid_collisions,
                "attempts_per_valid_collision": (
                    self._native_rollouts / self._valid_collisions
                    if self._valid_collisions
                    else None
                ),
                "attempts_per_discovered_direction": (
                    self._native_rollouts / len(self._directions) if self._directions else None
                ),
                "valid_collisions_to_k_directions": {
                    str(target): self._valid_collisions_to_k.get(target)
                    for target in range(1, len(G8_CONTACT_DIRECTIONS) + 1)
                },
                "first_discovery_attempt_by_direction": {
                    G8_CONTACT_DIRECTIONS[direction]: (
                        self._first_discovery_rollout_by_direction.get(direction)
                    )
                    for direction in range(len(G8_CONTACT_DIRECTIONS))
                },
                "parallel_batch_ledger": list(self._batch_ledger),
                "within_batch_order_claimed": False,
            },
            "end_to_end_attempt_accounting": {
                "attempt_definition": (
                    "one_completed_planner_conditioning_or_attacked_native_simulator_rollout"
                ),
                "planner_conditioning_rollouts": self._conditioning_rollouts,
                "attacked_native_rollouts": self._native_rollouts,
                "total_rollouts": self._conditioning_rollouts + self._native_rollouts,
                "first_discovery_rollout_by_direction": {
                    G8_CONTACT_DIRECTIONS[direction]: (
                        self._first_discovery_end_to_end_rollout_by_direction.get(direction)
                    )
                    for direction in range(len(G8_CONTACT_DIRECTIONS))
                },
                "unassigned_conditioning_rollouts_after_last_native_batch": (
                    self._conditioning_since_last_native_batch
                ),
            },
            "native_transition_accounting": {
                "complete": transition_accounting_complete,
                "unit": "one_planner_controlled_metadrive_transition",
                "total_transitions": (
                    self._simulator_transitions if transition_accounting_complete else None
                ),
                "transitions_to_k_directions": {
                    str(target): (
                        self._simulator_transitions_to_k.get(target)
                        if transition_accounting_complete
                        else None
                    )
                    for target in range(1, len(G8_CONTACT_DIRECTIONS) + 1)
                },
                "categories": (
                    dict(sorted(self._simulator_transition_categories.items()))
                    if transition_accounting_complete
                    else None
                ),
                "parallelism_changes_this_cost": False,
                "wall_clock_is_this_cost": False,
            },
            "primary_acceleration_unit": (
                "planner_controlled_metadrive_transitions"
                if transition_accounting_complete
                else "end_to_end_native_simulator_rollouts"
            ),
            "rollout_acceleration_unit": "end_to_end_native_simulator_rollouts",
            "attack_acceleration_unit": "attacked_native_simulator_rollouts",
            "parallel_acceleration_unit": "native_parallel_rounds",
            # Retained for old report consumers; new comparisons should use
            # the two explicit units above.
            "acceleration_unit": "native_parallel_rounds",
            "world_model_predictions_count_as_discoveries": False,
        }


__all__ = [
    "G8CandidateRound",
    "G8CandidateWidthDecision",
    "G8NativeCoverageTracker",
    "G8PortfolioSelection",
    "g8_candidate_request_grid",
    "generate_g8_candidate_round",
    "load_worldflow_g8_checkpoint",
    "route_g8_candidate_width",
    "select_g8_native_portfolio",
]
