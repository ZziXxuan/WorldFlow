"""Actor-bound joint Flow. Every token has its own physical initial state."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ..g8.dynamics import (
    G8DynamicsConfig,
    g8_control_targets_from_trajectory,
    integrate_g8_control_logits,
)
from ..g8.guidance import G8GuidanceConfig, refine_g8_flow_candidates
from ..g8.model import G8WorldContext
from ..g9.model import (
    G9AttackPortfolio,
    G9PortfolioConditions,
    G9SetFlowVectorField,
    PlannerConditionedSetFlowWorldModelG9,
    WorldFlowG9Config,
)
from ..g9.runtime import load_worldflow_g9_checkpoint
from .supervision import boundary_support

U2_SCHEMA = "worldflowtest.actor_bound_joint_native_feedback_u2_v1"


def index_context(context: G8WorldContext, index: Tensor) -> G8WorldContext:
    return replace(
        context,
        **{
            f.name: (
                getattr(context, f.name).index_select(0, index)
                if isinstance(getattr(context, f.name), Tensor)
                else getattr(context, f.name)
            )
            for f in fields(G8WorldContext)
        },
    )


def cat_context(contexts: list[G8WorldContext]) -> G8WorldContext:
    return G8WorldContext(
        **{
            f.name: (
                torch.cat([getattr(c, f.name) for c in contexts], 0)
                if isinstance(getattr(contexts[0], f.name), Tensor)
                else None
            )
            for f in fields(G8WorldContext)
        }
    )


def select_complementary_expert_proposals(
    direction_mass: Tensor,
) -> tuple[Tensor, Tensor]:
    """Select one proposal per expert by their expected direction-set union."""

    if direction_mass.ndim != 4 or direction_mass.shape[2:] != (2, 8):
        raise ValueError("proposal direction mass must have shape [P,E,2,8]")
    if direction_mass.shape[0] < 2 or direction_mass.shape[1] == 0:
        raise ValueError("set coverage requires at least two proposals and one edge")
    if not torch.isfinite(direction_mass).all() or bool(
        ((direction_mass < 0.0) | (direction_mass > 1.0)).any()
    ):
        raise ValueError("proposal direction mass must contain probabilities")
    exploration = direction_mass[:, :, 0].permute(1, 0, 2)
    repair = direction_mass[:, :, 1].permute(1, 0, 2)
    union = 1.0 - (1.0 - exploration[:, :, None]) * (
        1.0 - repair[:, None]
    )
    pair_score = union.sum(dim=-1)
    proposal_count = direction_mass.shape[0]
    flat = pair_score.flatten(1).argmax(dim=1)
    selected = torch.stack(
        (flat // proposal_count, flat % proposal_count), dim=-1
    )
    best_score = pair_score.flatten(1).gather(1, flat[:, None])[:, 0]
    return selected, best_score


def select_feasible_complementary_expert_proposals(
    direction_mass: Tensor,
    feasible: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Select the best complementary pair without choosing an infeasible path.

    An expert is allowed to abstain when none of its proposals passes the exact
    outcome-blind physical guard.  The returned availability mask makes that
    abstention explicit; downstream native scheduling remains the authority on
    whether the selected trajectory is dispatched.
    """

    if direction_mass.ndim != 4 or direction_mass.shape[2:] != (2, 8):
        raise ValueError("proposal direction mass must have shape [P,E,2,8]")
    if feasible.shape != direction_mass.shape[:3] or feasible.dtype != torch.bool:
        raise ValueError("proposal feasibility must be boolean [P,E,2]")
    if direction_mass.shape[0] < 2 or direction_mass.shape[1] == 0:
        raise ValueError("feasible set coverage requires multiple proposals and an edge")
    if not torch.isfinite(direction_mass).all() or bool(
        ((direction_mass < 0.0) | (direction_mass > 1.0)).any()
    ):
        raise ValueError("proposal direction mass must contain probabilities")

    proposal_count, edge_count = direction_mass.shape[:2]
    selected = torch.zeros((edge_count, 2), dtype=torch.long, device=direction_mass.device)
    selected_available = torch.zeros(
        (edge_count, 2), dtype=torch.bool, device=direction_mass.device
    )
    best_score = torch.zeros(edge_count, dtype=direction_mass.dtype, device=direction_mass.device)
    negative = torch.finfo(direction_mass.dtype).min

    for edge in range(edge_count):
        exploration_ok = feasible[:, edge, 0]
        repair_ok = feasible[:, edge, 1]
        if bool(exploration_ok.any()) and bool(repair_ok.any()):
            exploration = direction_mass[:, edge, 0]
            repair = direction_mass[:, edge, 1]
            union = 1.0 - (1.0 - exploration[:, None]) * (1.0 - repair[None])
            score = union.sum(dim=-1)
            admissible_pairs = exploration_ok[:, None] & repair_ok[None]
            flat = score.masked_fill(~admissible_pairs, negative).flatten().argmax()
            selected[edge, 0] = flat // proposal_count
            selected[edge, 1] = flat % proposal_count
            selected_available[edge] = True
            best_score[edge] = score.flatten()[flat]
            continue

        # A missing expert must not suppress an otherwise useful feasible one.
        for expert, available in enumerate((exploration_ok, repair_ok)):
            if bool(available.any()):
                scores = direction_mass[:, edge, expert].sum(dim=-1)
                choice = scores.masked_fill(~available, negative).argmax()
                selected[edge, expert] = choice
                selected_available[edge, expert] = True
                best_score[edge] = best_score[edge] + scores[choice]
    return selected, best_score, selected_available


class BoundField(G9SetFlowVectorField):
    """Same G18 tensors; set attention now spans correctly bound actor edges."""

    def bound(
        self,
        controls: Tensor,
        time: Tensor,
        context: Tensor,
        conditions: G9PortfolioConditions,
        state: Tensor,
    ) -> Tensor:
        # One scene, arbitrary number of supported actor-direction edges.
        n, t, _ = controls.shape
        direction = conditions.direction_targets[:, 0]
        ttc = conditions.desired_ttc_seconds[:, 0] / (t * 0.1)
        phase = torch.stack((ttc, (math.pi * ttc).sin(), (math.pi * ttc).cos()), -1)
        time = time.expand(n)
        tf = torch.stack(
            (
                time,
                (math.pi * time).sin(),
                (math.pi * time).cos(),
                (2 * math.pi * time).sin(),
                (2 * math.pi * time).cos(),
            ),
            -1,
        )
        token = (
            self.condition_projection(context)
            + self.direction_embedding(direction)
            + conditions.mechanism_probability[:, 0].to(self.mechanism_embedding.weight.dtype)
            @ self.mechanism_embedding.weight
            + self.ttc_projection(phase)
            + self.time_projection(tf)
            + state
        )
        if self.contact_projection is not None:
            token = token + self.contact_projection(conditions.contact_state[:, 0])
        x = (
            self.control_projection(controls)
            + token[:, None]
            + self.temporal_position[0]
            + self.slot_position[0, direction]
        )
        x = self.temporal_encoder(x)
        shared = self.set_encoder(x.mean(1)[None])[0]
        return self.output(x + shared[:, None])


class WorldFlowU2(PlannerConditionedSetFlowWorldModelG9):
    def __init__(self, config: WorldFlowG9Config, dynamics: G8DynamicsConfig) -> None:
        if config.variable_horizon_flow or not config.dual_expert_mixture:
            raise ValueError("U2 trial retains fixed-horizon dual experts")
        super().__init__(config, dynamics)
        # G18's exploration field intentionally has no contact-state projection.
        self.set_flow = BoundField(self.set_flow.config)
        self.repair_set_flow = BoundField(self.repair_set_flow.config)
        self.u2_test_state = nn.Sequential(
            nn.Linear(9, config.model_dim), nn.SiLU(), nn.Linear(config.model_dim, config.model_dim)
        )
        nn.init.zeros_(self.u2_test_state[-1].weight)
        nn.init.zeros_(self.u2_test_state[-1].bias)
        self._native_cache: dict[int, G9AttackPortfolio] = {}
        self._native_support: dict[int, Tensor] = {}

    def state_embedding(self, covered: Tensor, budget: int) -> Tensor:
        if covered.shape != (8,) or covered.dtype != torch.bool or budget < 1:
            raise ValueError("invalid test state")
        return self.u2_test_state(
            torch.cat((covered.float(), covered.new_tensor([budget / 164], dtype=torch.float32)))
        )

    def bound_conditions(
        self,
        context: G8WorldContext,
        directions: Tensor,
        covered: Tensor,
        budget: int,
        ttc: Tensor | None = None,
    ) -> G9PortfolioConditions:
        state = self.state_embedding(covered, budget)
        result = self.direction_conditions(
            context,
            directions[:, None],
            slot_condition_residual=state[None, None].expand(len(directions), 1, -1),
        )
        if ttc is None:
            return result
        if ttc.shape != directions.shape or ttc.device != directions.device:
            raise ValueError("U2 factual/assigned TTC must match the bound direction rows")
        if not torch.isfinite(ttc).all() or bool(
            (
                (ttc < self.config.minimum_response_time_s)
                | (ttc > self.config.horizon * self.dynamics.dt_seconds)
            ).any()
        ):
            raise ValueError("U2 factual/assigned TTC outside supported horizon")
        return replace(result, desired_ttc_seconds=ttc[:, None])

    def generate_bound(
        self,
        context: G8WorldContext,
        directions: Tensor,
        covered: Tensor,
        budget: int,
        *,
        generator: torch.Generator,
        steps: int,
        ttc: Tensor | None = None,
        initial_noise: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, G9PortfolioConditions]:
        if context.batch_size != len(directions) or len(directions) == 0:
            raise ValueError("every generated edge needs a bound physical context")
        conditions = self.bound_conditions(context, directions, covered, budget, ttc)
        state = self.state_embedding(covered, budget)
        shape = (len(directions), self.config.horizon, 2)
        if initial_noise is None:
            noise = torch.randn(shape, device=generator.device, generator=generator).to(
                context.condition.device
            )
        else:
            if (
                initial_noise.shape not in {shape, (2, *shape)}
                or not torch.isfinite(initial_noise).all()
            ):
                raise ValueError("initial Flow noise must be finite and match bound edges")
            if (
                initial_noise.device != context.condition.device
                or initial_noise.dtype != torch.float32
            ):
                raise ValueError("initial Flow noise must be float32 on the model device")
            noise = initial_noise
        outputs = []
        for expert, field in enumerate((self.set_flow, self.repair_set_flow)):
            z = (noise if noise.ndim == 3 else noise[expert]).clone()
            for step in range(steps):
                time = z.new_tensor(step / steps)
                # Same Heun solver in learning and native generation.
                v = field.bound(z, time, context.condition, conditions, state)
                v2 = field.bound(
                    z + v / steps, time + 1 / steps, context.condition, conditions, state
                )
                z = z + (v + v2) / (2 * steps)
            if expert:
                z = z + conditions.control_prior_logits[:, 0]
            outputs.append(z)
        controls = torch.stack(outputs, 1)
        trajectories = []
        for expert in range(2):
            trajectories.append(
                integrate_g8_control_logits(
                    context.attacker_anchor,
                    context.previous_longitudinal_acceleration_mps2,
                    context.previous_lateral_acceleration_mps2,
                    controls[:, expert],
                    config=self.dynamics,
                    scene_speed_cap_mps=context.scene_speed_cap_mps,
                )
            )
        return torch.stack(trajectories, 1), controls, conditions

    @torch.no_grad()
    def prime_native_scene(
        self,
        items: list[tuple[str, G8WorldContext]],
        assignment: Any,
        covered: frozenset[int],
        *,
        steps: int,
        seed: int,
        assignment_ttc: bool,
        budget: int = 164,
        noise_device: str | None = None,
        expert_noise_coupling: str = "shared",
        proposals_per_edge: int = 1,
        outcome_sizes: dict[str, tuple[Tensor, Tensor]] | None = None,
        set_coverage_proposal_selection: bool = False,
        exact_proposal_feasibility: Callable[[tuple[tuple[str, int], ...], Tensor, Tensor | None], Tensor]
        | None = None,
        response_game_steps: int = 0,
    ) -> None:
        self.native_noise_binding = None
        self._native_cache.clear()
        self._native_support.clear()
        by_actor = {name: (i, c) for i, (name, c) in enumerate(items)}
        supported = {
            name: bool(
                boundary_support(
                    c.attacker_anchor,
                    c.previous_longitudinal_acceleration_mps2,
                    c.previous_lateral_acceleration_mps2,
                    self.dynamics,
                    c.scene_speed_cap_mps,
                ).all()
            )
            for name, (_, c) in by_actor.items()
        }
        edges = []
        for row in assignment.assignments:
            for option in row.ranked_reachable_actors:
                if option.actor_id in by_actor and supported[option.actor_id]:
                    edges.append((option.actor_id, row.direction_id, option.contact_time_s))
        if not edges:
            return
        # This exact actor/direction binding also defines the training packet.
        context = cat_context([by_actor[a][1] for a, _, _ in edges])
        device = context.condition.device
        directions = torch.tensor([d for _, d, _ in edges], device=device)
        seen = torch.tensor([d in covered for d in range(8)], device=device)
        ttc = torch.tensor([t for _, _, t in edges], device=device) if assignment_ttc else None
        if expert_noise_coupling not in {"shared", "independent", "antithetic", "quadrature"}:
            raise ValueError(
                "expert Flow noise coupling must be shared, independent, antithetic or quadrature"
            )
        if proposals_per_edge not in {1, 2, 4, 8}:
            raise ValueError("latent proposals per edge must be one of 1, 2, 4 or 8")
        if set_coverage_proposal_selection and proposals_per_edge == 1:
            raise ValueError("set-coverage proposal selection requires multiple proposals")
        if exact_proposal_feasibility is not None and not set_coverage_proposal_selection:
            raise ValueError("exact proposal feasibility requires set-coverage selection")
        if response_game_steps not in {0, 4, 8, 16}:
            raise ValueError("response game steps must be zero, four, eight or sixteen")
        if response_game_steps and (
            proposals_per_edge == 1
            or not set_coverage_proposal_selection
            or exact_proposal_feasibility is None
        ):
            raise ValueError(
                "response game requires multiple proposals, exact feasibility and set coverage"
            )
        if proposals_per_edge > 1 and (
            outcome_sizes is None or not set(by_actor) <= set(outcome_sizes)
        ):
            raise ValueError("latent proposal selection requires every actor's vehicle sizes")
        rng_device = device if noise_device is None else torch.device(noise_device)
        generator = torch.Generator(device=rng_device).manual_seed(seed)
        ego_size_m = attacker_size_m = None
        if outcome_sizes is not None:
            ego_size_m = torch.cat(
                [outcome_sizes[actor][0] for actor, _, _ in edges], dim=0
            ).to(device)
            attacker_size_m = torch.cat(
                [outcome_sizes[actor][1] for actor, _, _ in edges], dim=0
            ).to(device)

        def draw_coupled_noise() -> Tensor:
            exploration = torch.randn(
                (len(edges), self.config.horizon, 2),
                device=rng_device,
                generator=generator,
                dtype=torch.float32,
            )
            if expert_noise_coupling == "shared":
                return exploration
            if expert_noise_coupling == "independent":
                repair = torch.randn(
                    exploration.shape,
                    device=rng_device,
                    generator=generator,
                    dtype=torch.float32,
                )
                return torch.stack((exploration, repair))
            if expert_noise_coupling == "antithetic":
                return torch.stack((exploration, -exploration))
            # Norm-preserving 90-degree rotation: both marginals remain Gaussian.
            repair = torch.stack((-exploration[..., 1], exploration[..., 0]), dim=-1)
            return torch.stack((exploration, repair))

        proposal_noise: list[Tensor] = []
        proposal_trajectories: list[Tensor] = []
        proposal_controls: list[Tensor] = []
        proposal_conditions: list[G9PortfolioConditions] = []
        proposal_game_diagnostics: list[dict[str, Any] | None] = []
        for _ in range(proposals_per_edge):
            initial_noise = draw_coupled_noise()
            trajectories, controls, conditions = self.generate_bound(
                context,
                directions,
                seen,
                budget,
                steps=steps,
                ttc=ttc,
                generator=generator,
                initial_noise=initial_noise.to(device),
            )
            game_diagnostics = None
            if response_game_steps:
                if ego_size_m is None or attacker_size_m is None:
                    raise RuntimeError("response game lacks bound vehicle sizes")
                target_steps = (
                    conditions.desired_ttc_seconds[:, 0].float()
                    / self.dynamics.dt_seconds
                ).round().long().clamp(1, self.config.horizon)
                with torch.enable_grad():
                    guided = refine_g8_flow_candidates(
                        self,
                        context,
                        trajectories,
                        directions[:, None].expand(-1, 2),
                        ego_size_m=ego_size_m,
                        attacker_size_m=attacker_size_m,
                        target_contact_steps=target_steps[:, None].expand(-1, 2),
                        config=G8GuidanceConfig(
                            steps=response_game_steps,
                            collision_weight=2.0,
                            target_contact_weight=32.0,
                            target_position_weight=8.0,
                            pretarget_collision_weight=12.0,
                            execution_validity_weight=2.0,
                            response_source="learned",
                        ),
                    )
                trajectories = guided.candidates
                controls = g8_control_targets_from_trajectory(
                    context.attacker_anchor[:, None]
                    .expand(-1, 2, -1)
                    .reshape(-1, 4),
                    trajectories.reshape(-1, self.config.horizon, 4),
                    config=self.dynamics,
                ).reshape(len(edges), 2, self.config.horizon, 2)
                game_diagnostics = {
                    "accepted": guided.accepted.detach().cpu().tolist(),
                    "initial_target_collision_margin_m": (
                        guided.initial_target_collision_margin_m.detach().cpu().tolist()
                    ),
                    "final_target_collision_margin_m": (
                        guided.final_target_collision_margin_m.detach().cpu().tolist()
                    ),
                    "initial_target_position_error_m": (
                        guided.initial_target_position_error_m.detach().cpu().tolist()
                    ),
                    "final_target_position_error_m": (
                        guided.final_target_position_error_m.detach().cpu().tolist()
                    ),
                }
            proposal_noise.append(initial_noise)
            proposal_trajectories.append(trajectories)
            proposal_controls.append(controls)
            proposal_conditions.append(conditions)
            proposal_game_diagnostics.append(game_diagnostics)

        selected_proposals = torch.zeros(
            (len(edges), 2), dtype=torch.long, device=device
        )
        selection_scores: Tensor | None = None
        selection_direction_mass: Tensor | None = None
        selected_pair_scores: Tensor | None = None
        proposal_feasibility: Tensor | None = None
        selected_proposal_available: Tensor | None = None
        if proposals_per_edge == 1:
            trajectories = proposal_trajectories[0]
            controls = proposal_controls[0]
            conditions = proposal_conditions[0]
            noise_cpu = proposal_noise[0].detach().cpu().contiguous()
        else:
            assert outcome_sizes is not None
            if ego_size_m is None or attacker_size_m is None:
                raise RuntimeError("latent proposal selection lacks bound vehicle sizes")
            discovered = seen[None].expand(len(edges), -1)
            score_rows = []
            direction_mass_rows = []
            for candidate, conditions_row in zip(
                proposal_trajectories, proposal_conditions, strict=True
            ):
                expert_scores = []
                expert_direction_mass = []
                for expert in range(2):
                    predictions = self.predict_outcomes(
                        context,
                        candidate[:, expert, None],
                        ego_size_m=ego_size_m,
                        attacker_size_m=attacker_size_m,
                        time_mask=conditions_row.temporal_mask,
                    )
                    expert_scores.append(
                        self._new_mode_utility(predictions, discovered)[:, 0]
                    )
                    valid_collision = (
                        predictions["collision_probability"].float()
                        * predictions["validity_probability"].float()
                        * (1.0 - predictions["offroad_probability"].float())
                    )
                    expert_direction_mass.append(
                        valid_collision[..., None]
                        * predictions["collision_direction_probability"].float()
                        * (~discovered)[:, None].float()
                    )
                score_rows.append(torch.stack(expert_scores, dim=-1))
                direction_mass_rows.append(
                    torch.stack(expert_direction_mass, dim=2)[:, 0]
                )
            selection_scores = torch.stack(score_rows)
            selection_direction_mass = torch.stack(direction_mass_rows)
            if set_coverage_proposal_selection:
                if exact_proposal_feasibility is None:
                    selected_proposals, selected_pair_scores = (
                        select_complementary_expert_proposals(selection_direction_mass)
                    )
                else:
                    all_trajectories = torch.stack(proposal_trajectories)
                    proposal_feasibility = exact_proposal_feasibility(
                        tuple((actor, direction) for actor, direction, _ in edges),
                        all_trajectories,
                        proposal_conditions[0].temporal_mask,
                    )
                    if (
                        proposal_feasibility.shape
                        != (proposals_per_edge, len(edges), 2)
                        or proposal_feasibility.dtype != torch.bool
                        or proposal_feasibility.device != device
                    ):
                        raise ValueError(
                            "exact proposal feasibility must be boolean [P,E,2] on model device"
                        )
                    (
                        selected_proposals,
                        selected_pair_scores,
                        selected_proposal_available,
                    ) = select_feasible_complementary_expert_proposals(
                        selection_direction_mass, proposal_feasibility
                    )
            else:
                selected_proposals = selection_scores.argmax(dim=0)
            all_trajectories = torch.stack(proposal_trajectories)
            all_controls = torch.stack(proposal_controls)
            edge_index = torch.arange(len(edges), device=device)[:, None]
            expert_index = torch.arange(2, device=device)[None]
            trajectories = all_trajectories[
                selected_proposals, edge_index, expert_index
            ]
            controls = all_controls[selected_proposals, edge_index, expert_index]
            conditions = proposal_conditions[0]
            noise_cpu = torch.stack(proposal_noise).detach().cpu().contiguous()
        self.native_noise_binding = {
            "schema": "worldflow.native_flow_initial_noise_v1",
            "seed": seed,
            "rng_device_type": rng_device.type,
            "expert_noise_coupling": expert_noise_coupling,
            "shape": list(noise_cpu.shape),
            "dtype": str(noise_cpu.dtype),
            "sha256": hashlib.sha256(noise_cpu.numpy().tobytes()).hexdigest(),
            "ordered_actor_direction_edges": [[a, d] for a, d, _ in edges],
            "proposals_per_edge": proposals_per_edge,
            "proposal_selection_policy": (
                "single_draw_legacy"
                if proposals_per_edge == 1
                else "maximum_expected_expert_pair_direction_set_union"
                if set_coverage_proposal_selection
                else "maximum_predicted_valid_uncovered_direction_probability"
            ),
            "selected_proposal_by_edge_expert": selected_proposals.cpu().tolist(),
            "proposal_selection_scores": (
                None if selection_scores is None else selection_scores.cpu().tolist()
            ),
            "proposal_direction_mass": (
                None
                if selection_direction_mass is None
                else selection_direction_mass.cpu().tolist()
            ),
            "selected_expert_pair_union_score": (
                None if selected_pair_scores is None else selected_pair_scores.cpu().tolist()
            ),
            "exact_proposal_feasibility_applied": proposal_feasibility is not None,
            "proposal_feasibility": (
                None
                if proposal_feasibility is None
                else proposal_feasibility.cpu().tolist()
            ),
            "selected_proposal_available": (
                None
                if selected_proposal_available is None
                else selected_proposal_available.cpu().tolist()
            ),
            "response_game_steps": response_game_steps,
            "response_game_diagnostics": proposal_game_diagnostics,
        }
        for actor, (_, original) in by_actor.items():
            target = [i for i, (a, _, _) in enumerate(edges) if a == actor]
            if not target:
                continue
            ids = directions[target]
            c = self.direction_conditions(original, torch.arange(8, device=device)[None])
            replacements = {}
            for f in fields(G9PortfolioConditions):
                value = getattr(conditions, f.name)
                base = getattr(c, f.name)
                if value is not None and base is not None:
                    base = base.clone()
                    base[0, ids] = value[target, 0]
                    replacements[f.name] = base
            c = replace(c, **replacements)
            paths = (
                original.attacker_anchor[:, None, None, None]
                .expand(1, 8, 2, self.config.horizon, 4)
                .clone()
            )
            logits = torch.zeros(1, 8, 2, self.config.horizon, 2, device=device)
            paths[0, ids] = trajectories[target]
            logits[0, ids] = controls[target]
            self._native_cache[id(original)] = G9AttackPortfolio(
                paths[:, :, 0],
                logits[:, :, 0],
                c,
                exploration_control_logits=logits[:, :, 0],
                repair_control_logits=logits[:, :, 1],
                exploration_trajectories=paths[:, :, 0],
                repair_trajectories=paths[:, :, 1],
            )
            self._native_support[id(original)] = torch.zeros(
                8, device=device, dtype=torch.bool
            ).scatter_(0, ids, True)
        self.native_joint_seed = seed

    def sample_attack_set(self, context: G8WorldContext, **kwargs: Any) -> G9AttackPortfolio:
        if id(context) not in self._native_cache:
            raise RuntimeError("U2 requires a jointly generated, actor-bound scene packet")
        return self._native_cache[id(context)]


def load_u2(path: Path, device: torch.device) -> tuple[WorldFlowU2, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("schema") != U2_SCHEMA:
        raise ValueError("invalid U2 checkpoint")
    if any(
        payload.get(k) is not False
        for k in ("validation_split_accessed", "sealed_test_accessed", "scientific_claims_allowed")
    ):
        raise ValueError("U2 accepts only train-development checkpoints")
    model = WorldFlowU2(
        WorldFlowG9Config(**payload["model_config"]), G8DynamicsConfig(**payload["dynamics_config"])
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.eval(), payload


def initialize(path: Path, device: torch.device) -> WorldFlowU2:
    donor, _ = load_worldflow_g9_checkpoint(path, device)
    model = WorldFlowU2(donor.config, donor.dynamics).to(device)
    missing = model.load_state_dict(donor.state_dict(), strict=False)
    if missing.unexpected_keys or any(
        not key.startswith("u2_test_state.") for key in missing.missing_keys
    ):
        raise ValueError("U2 migration changed unexpected parameters")
    return model
