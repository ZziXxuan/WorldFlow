"""Measure amortized Contact-Flow collision discovery on fixed Waymo train worlds.

The dataset supplies a replayable world and black-box planner nominal responses.
The learned model jointly proposes attacks for the live actor set, predicts the
planner response/outcomes, and allocates one parallel native batch to still
uncovered physical first-contact directions.  Only MetaDrive outcomes establish
collision coverage.  This is train-runtime development evidence, not validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import multiprocessing as mp
import sys
import time
import traceback
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

PROJECT = Path(__file__).resolve().parents[1]
for item in (PROJECT, PROJECT / "src"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from scripts.collect_amortized_contact_flow_idm import _source_actor_candidates
from scripts.phase111_planner_primary_common import VIEW_MANIFEST
from scripts.run_idm_eight_direction_cem_development import _prepare_actor
from scripts.run_worldflow_g10_idm_development import (
    EXTERNAL_VIEW_SCHEMAS,
    _execute_tasks,
    _load_source_scenario,
    _native_summary,
    _NativeWorkerTask,
    _observe,
    _open_adapter,
    _view_entries,
    external_view_entries,
)
from worldflowtest.amortized_contact_flow import (
    CONTACT_MANIFOLD_COORDINATE_FIELDS,
    AmortizedContactFlowWorldModel,
    AmortizedContactPortfolio,
    AmortizedWorldContext,
    load_amortized_contact_checkpoint,
)
from worldflowtest.amortized_contact_native_io import (
    GUIDED_RESPONSE_ACQUISITION_SCHEMA,
    ONPOLICY_CONTACT_ACQUISITION_SCHEMA,
    native_attack_trace_payload,
    write_amortized_contact_context,
)
from worldflowtest.contact_decoder_acquisition import contact_decoder_contract
from worldflowtest.drivable_sdf import query_sdf_footprints
from worldflowtest.evaluation_planner_profile import load_planner_profile_checkpoint
from worldflowtest.g8.collision_geometry import G8_CONTACT_DIRECTIONS
from worldflowtest.g8.dynamics import g8_anchor_has_feasible_first_interval
from worldflowtest.g8.native_development import G8_ATTACK_MINIMUM_TURNING_RADIUS_M
from worldflowtest.g8.guidance import G8GuidanceConfig, refine_g8_flow_candidates
import worldflowtest.g8.guidance as _g8_guidance_module

_GUIDANCE_CONJUNCT_NAMES = (
    "objective_decreased",
    "collision_margin_improved",
    "position_error_decreased",
    "validity_non_decreasing",
    "road_query_complete",
    "road_clearance_sufficient",
    "no_pretarget_collision",
    "finite",
)


def _probe_refine_g8_flow_candidates(*args, **kwargs):
    """Diagnostic copy only: the identical guidance call plus refined-candidate conjuncts.

    The module-level term function is wrapped with a pass-through recorder for the
    duration of one call and restored afterwards. Only no-grad calls are retained
    (initial, refined, final), so the optimisation graph is never held.
    """
    original = _g8_guidance_module._guidance_terms
    retained = []

    def recording(*a, **k):
        out = original(*a, **k)
        # Learned responses recurse once per response mode with response_override set;
        # only top-level no-grad calls are the initial, refined and final terms.
        if not torch.is_grad_enabled() and k.get("response_override") is None:
            retained.append((a[2] if len(a) > 2 else k["candidates"], out))
        return out

    _g8_guidance_module._guidance_terms = recording
    try:
        guidance = refine_g8_flow_candidates(*args, **kwargs)
    finally:
        _g8_guidance_module._guidance_terms = original
    return guidance, _guidance_conjunct_diagnostics(guidance, retained, kwargs)


def _median(value):
    flat = value.detach().float().reshape(-1)
    flat = flat[torch.isfinite(flat)]
    return None if flat.numel() == 0 else float(flat.median().item())


def _guidance_conjunct_diagnostics(guidance, retained, kwargs):
    if len(retained) != 3:
        return {"status": "unexpected_no_grad_call_count", "no_grad_calls": len(retained)}
    (_seeds, initial), (refined, terms), _final = retained
    cfg = kwargs["config"]
    with torch.no_grad():
        if kwargs.get("target_contact_steps") is not None:
            collision = terms.target_collision_margin_m > initial.target_collision_margin_m
        else:
            collision = terms.late_collision_margin_m > initial.late_collision_margin_m
        position = (
            terms.target_position_error_m < initial.target_position_error_m
            if cfg.target_position_weight > 0.0
            else torch.ones_like(collision)
        )
        validity = terms.execution_validity_probability >= initial.execution_validity_probability
        if cfg.execution_validity_weight == 0.0:
            validity = torch.ones_like(validity)
        masks = (
            terms.per_candidate_objective < initial.per_candidate_objective,
            collision,
            position,
            validity,
            terms.road_query_complete,
            terms.minimum_road_clearance_m >= cfg.minimum_road_clearance_m,
            terms.pretarget_collision_margin_m < 0.0,
            torch.isfinite(refined).all(dim=(-1, -2)),
        )
        stacked = torch.stack([m.bool().reshape(-1) for m in masks])
        recomputed = stacked.all(dim=0)
        actual = guidance.accepted.bool().reshape(-1)
        failed = ~stacked
        failure_count = failed.sum(dim=0)
        sole = failure_count == 1
        histogram = torch.bincount(failure_count, minlength=len(masks) + 1)
        return {
            "status": "ok",
            "candidates": int(actual.numel()),
            "accepted_actual": int(actual.sum().item()),
            "accepted_recomputed": int(recomputed.sum().item()),
            "recompute_mismatch": int((recomputed != actual).sum().item()),
            "conjunct_fail_counts": {
                n: int(failed[i].sum().item()) for i, n in enumerate(_GUIDANCE_CONJUNCT_NAMES)
            },
            "sole_blocker_counts": {
                n: int((failed[i] & sole).sum().item())
                for i, n in enumerate(_GUIDANCE_CONJUNCT_NAMES)
            },
            "failure_count_histogram": [int(v) for v in histogram.tolist()],
            "initial_state_counts": {
                "road_query_complete": int(initial.road_query_complete.bool().sum().item()),
                "road_clearance_sufficient": int(
                    (initial.minimum_road_clearance_m >= cfg.minimum_road_clearance_m).sum().item()
                ),
                "no_pretarget_collision": int(
                    (initial.pretarget_collision_margin_m < 0.0).sum().item()
                ),
            },
            "median": {
                "objective_delta": _median(
                    terms.per_candidate_objective - initial.per_candidate_objective
                ),
                "target_collision_margin_delta_m": _median(
                    terms.target_collision_margin_m - initial.target_collision_margin_m
                ),
                "target_position_error_delta_m": _median(
                    terms.target_position_error_m - initial.target_position_error_m
                ),
                "initial_target_position_error_m": _median(initial.target_position_error_m),
                "refined_minimum_road_clearance_m": _median(terms.minimum_road_clearance_m),
                "initial_minimum_road_clearance_m": _median(initial.minimum_road_clearance_m),
                "refined_pretarget_collision_margin_m": _median(
                    terms.pretarget_collision_margin_m
                ),
                "initial_pretarget_collision_margin_m": _median(
                    initial.pretarget_collision_margin_m
                ),
            },
        }
from worldflowtest.g8.runtime import (
    G8NativeCoverageTracker,
    g8_sobol_normal_noise,
    route_g8_candidate_width,
    route_g8_response_expert,
    select_g8_native_portfolio,
)
from worldflowtest.g8_learned_scheduler import (
    LearnedScheduler,
    scheduler_features,
    select_learned_closed_loop_portfolio,
    select_learned_per_direction_portfolio,
)
from worldflowtest.g8_pursuit_selection import (
    pursuit_edge_grid,
    select_closed_loop_pursuit_portfolio,
)
from worldflowtest.g10.actor_assignment import (
    G10ActorAssignmentConfig,
    assign_direction_conditioned_actors,
    probe_frame_from_replayed_actor,
)
from worldflowtest.g10.single_probe import (
    actor_bank_assignment_scenario,
    build_live_single_probe_actor_bank,
    build_single_probe_actor_bank,
)
from worldflowtest.guided_contact_feedback import command_digest, guided_candidate_binding
from worldflowtest.interaction_validity import (
    recorded_future_third_party_min_distance,
)
from worldflowtest.native_onpolicy_generator import (
    NATIVE_POLICY_ACQUISITION_SCHEMA,
    NATIVE_POLICY_SHARD_SCHEMA,
    NativePolicyStep,
    policy_step_tensors,
    validate_train_only_world_range,
)
from worldflowtest.phase2_screening import structured_scene_from_live_observation
from worldflowtest.planner_direction_posterior import PlannerDirectionPosterior
from worldflowtest.planner_profile_runtime import synthesize_planner_probes
from worldflowtest.provenance import (
    atomic_json,
    atomic_torch_save,
    canonical_sha256,
    file_sha256,
)
from worldflowtest.support_conditioned_contact_flow import (
    SUPPORT_CONDITIONED_CONTACT_FLOW_SCHEMA,
    SupportConditionedContactFlowWorldModel,
    constant_velocity_query_baseline,
    load_support_conditioned_contact_checkpoint,
)
from worldflowtest.validation_api import AttackExecutionRequest, NominalProbeResult


def _replace_nonfinite_floats(value: Any, path: str, replaced: list[str]) -> Any:
    """Return a JSON-compliant copy and record every non-finite float path."""

    if isinstance(value, float) and not math.isfinite(value):
        replaced.append(path)
        return None
    if isinstance(value, dict):
        return {
            key: _replace_nonfinite_floats(item, f"{path}.{key}", replaced)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _replace_nonfinite_floats(item, f"{path}[{index}]", replaced)
            for index, item in enumerate(value)
        ]
    return value


def _edge_seed(base_seed: int, scene_id: str) -> int:
    payload = f"amortized-contact-runtime:{base_seed}:{scene_id}"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


ANYTIME_PASS_SEED_STRIDE = 1_000_000_007
PRESCREEN_SEED_STRIDE = 2_000_003
PURSUIT_ANCHOR_ROAD_CLEARANCE_M = 0.3


# Learned closed-loop scheduler (v126), default off.  WF_SCHEDULER_FEATURES=1 records the
# decision-time features of every executed pursuit candidate; WF_LEARNED_SCHEDULER=<checkpoint>
# replaces the geometric pursuit ordering by the learned one.
_SCHEDULER_STATE: dict[str, Any] = {
    "record_features": __import__("os").environ.get("WF_SCHEDULER_FEATURES") == "1",
    "scheduler": (
        LearnedScheduler.load(__import__("os").environ["WF_LEARNED_SCHEDULER"])
        if __import__("os").environ.get("WF_LEARNED_SCHEDULER")
        else None
    ),
    "minimum_gain": float(__import__("os").environ.get("WF_LEARNED_SCHEDULER_MINIMUM_GAIN", "0.02")),
    "per_direction": __import__("os").environ.get("WF_LEARNED_SCHEDULER_PER_DIRECTION") == "1",
    # Learned scheduling on passes before this index, geometric pursuit afterwards (default: always learned).
    "until_pass": int(__import__("os").environ.get("WF_LEARNED_SCHEDULER_UNTIL_PASS", "1000000")),
    "exploration_weight": float(__import__("os").environ.get("WF_LEARNED_SCHEDULER_EXPLORATION", "0") or 0),
    "relative_gain": (
        float(__import__("os").environ["WF_LEARNED_SCHEDULER_RELATIVE_GAIN"])
        if __import__("os").environ.get("WF_LEARNED_SCHEDULER_RELATIVE_GAIN")
        else None
    ),
}


def _pursuit_controller_parameters(learned: list[float], *, key: str) -> tuple[float, ...]:
    """Ablation switch for the only learned input of the pursuit controller (default: learned).

    WF_PURSUIT_PARAMETER_ABLATION=fixed replaces the five generated primitive
    coordinates by 0.5; =random draws them uniformly, seeded by the attack key;
    =cem draws them from a per-scene, per-direction Gaussian that a cross-entropy
    update refits to the native outcomes of earlier attempts (_cem_observe).
    """

    mode = __import__("os").environ.get("WF_PURSUIT_PARAMETER_ABLATION", "")
    if mode == "fixed":
        return (0.5,) * len(learned)
    if mode == "cem":
        _, scene_id, actor_id, direction, _ = key.split(":")
        state = _CEM_STATE.setdefault((scene_id, int(direction)), _cem_initial(len(learned)))
        digest = __import__("hashlib").sha256(f"pursuit-parameter-cem:{key}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        sample = np.clip(state["mean"] + state["std"] * rng.standard_normal(len(learned)), 0.0, 1.0)
        state["pending"][str(actor_id)] = sample
        return tuple(float(value) for value in sample)
    if mode == "random":
        digest = __import__("hashlib").sha256(f"pursuit-parameter-ablation:{key}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        return tuple(float(value) for value in rng.random(len(learned)))
    if mode:
        raise ValueError("unknown WF_PURSUIT_PARAMETER_ABLATION")
    return tuple(float(value) for value in learned)


def _random_parameter_portfolio(model: Any, context: Any, draw: Any, kw: dict[str, Any], *, key: str) -> Any:
    """Ablation switch WF_GENERATED_PARAMETER_ABLATION=random (default off).

    Replaces the generated (flow-matched and refined) motion parameters of every
    candidate by uniform draws seeded by ``key`` and decodes them with the same
    motion decoder, so learned scores, guidance and checks see non-learned motion.
    """

    from worldflowtest.amortized_contact_flow import decode_contact_motion_primitives

    digest = hashlib.sha256(f"generated-parameter-ablation:{key}".encode()).digest()
    rng = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "big") % (2**63 - 1))
    mask = kw["edge_mask"]
    parameters = torch.rand(tuple(draw.parameters.shape), generator=rng).to(device=draw.parameters.device, dtype=torch.float32)
    parameters = torch.where(mask[..., None], parameters, torch.zeros_like(parameters))
    with torch.autocast(device_type=parameters.device.type, enabled=False):
        trajectories, controls = decode_contact_motion_primitives(
            context, parameters,
            actor_indices=kw["actor_indices"], direction_ids=kw["direction_ids"],
            mechanism_ids=kw["mechanism_ids"], contact_steps=kw["contact_steps"], edge_mask=mask,
            ego_size_m=kw["ego_size_m"].float(), actor_size_m=kw["actor_size_m"].float(),
            config=model.config, dynamics=model.dynamics,
        )
    return AmortizedContactPortfolio(parameters=parameters, control_logits=controls,
                                     trajectories=trajectories, edge_condition=draw.edge_condition)


# Wall-clock split for the timing benchmark: network calls (encoding, generation, outcome prediction,
# guided refinement) and native attack execution; the remainder is planner probes, scheduling and bookkeeping.
_STAGE_SECONDS: dict[str, float] = {"network": 0.0, "native_attacks": 0.0}


def _timed(stage: str, function: Any) -> Any:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        tic = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            _STAGE_SECONDS[stage] += time.perf_counter() - tic

    return wrapper


# Per-scene CEM over the pursuit controller parameters (WF_PURSUIT_PARAMETER_ABLATION=cem only).
_CEM_STATE: dict[tuple[str, int], dict[str, Any]] = {}
_CEM_PRIOR_STD, _CEM_MIN_STD, _CEM_ELITE_FRACTION = 0.25, 0.05, 0.5


def _cem_initial(dimension: int) -> dict[str, Any]:
    return {"mean": np.full(dimension, 0.5), "std": np.full(dimension, _CEM_PRIOR_STD), "history": [], "pending": {}}


def _cem_score(result: Any, requested: int) -> float:
    """Native outcome only: hit of the requested sector > other valid contact (closer is better) > no contact > invalid."""

    if bool(result.invalid_attack):
        return -1.0
    if not bool(result.collision) or result.semantic_mode is None:
        return 0.0
    gap = abs(int(result.semantic_mode) - int(requested)) % 8
    return 3.0 if gap == 0 else 2.0 - min(gap, 8 - gap) / 4.0


def _cem_observe(scene_id: str, actor_id: str, requested: int, result: Any) -> None:
    state = _CEM_STATE.get((str(scene_id), int(requested)))
    if state is None or str(actor_id) not in state["pending"]:
        return
    state["history"].append((state["pending"].pop(str(actor_id)), _cem_score(result, requested)))
    if len(state["history"]) < 2:
        return
    ranked = sorted(state["history"], key=lambda item: -item[1])
    elites = np.stack([params for params, _ in ranked[: max(1, int(np.ceil(_CEM_ELITE_FRACTION * len(ranked))))]])
    state["mean"] = elites.mean(axis=0)
    state["std"] = np.maximum(elites.std(axis=0), _CEM_MIN_STD)


def _anytime_pass_seed(base_seed: int, pass_index: int) -> int:
    """Pass zero keeps the original seed, so a one-pass run is unchanged."""

    if isinstance(pass_index, bool) or not isinstance(pass_index, int) or pass_index < 0:
        raise ValueError("anytime pass index must be a non-negative integer")
    return base_seed + pass_index * ANYTIME_PASS_SEED_STRIDE


def _anytime_schedule(
    entries: Sequence[Any], scene_start: int, scene_count: int, passes: int
) -> list[tuple[int, int, Any]]:
    """Visit the fixed world block once per pass in its original order."""

    if isinstance(passes, bool) or not isinstance(passes, int) or passes < 1:
        raise ValueError("anytime passes must be a positive integer")
    block = list(entries[scene_start : scene_start + scene_count])
    return [(pass_index, offset, entry) for pass_index in range(passes) for offset, entry in enumerate(block)]


def _anytime_visit_allowed(*, spent: int, budget: int, largest_visit_cost: int) -> bool:
    """Admit another world visit only if the costliest visit so far still fits.

    A zero budget disables the cap.  Reserving the largest observed visit is a
    heuristic: a later visit can still cost more, in which case the comparison
    fails closed on ``fixed_budget_covers_both_terminal_costs``.
    """

    if budget <= 0:
        return True
    return spent + largest_visit_cost <= budget


def _probe_failure_is_actor_invariant(error: BaseException) -> bool:
    """Return whether changing attacker identity cannot repair this probe.

    A truncated nominal ego rollout is a property of the replay world and
    planner, not of the actor that might later be attacked.  Retrying every
    actor therefore repeats the same completed simulator work without adding
    evidence.
    """

    return "incomplete horizon" in str(error).lower()


def _planner_requires_actor_conditioned_control(planner: Any) -> bool:
    """Return whether changing the designated actor changes planner inputs.

    Rich learned planners consume ``SceneObservation.adversary_history``.  For
    them, selecting another existing actor is a real input intervention, so a
    matched control collected for one actor cannot be reused for another.
    Array-observation planners do not opt into this contract.
    """

    return bool(
        getattr(planner.action, "worldflow_requires_scene_observation", False)
    )


def _anchor_warmup_steps(adapter: Any, scene_id: str) -> int:
    value = adapter.g8_anchor_observation(scene_id).metadata.get("warmup_steps")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RuntimeError("native anchor lacks a valid warm-up transition count")
    return value


def _predicted_prescreen_selection(
    model: Any,
    context: Any,
    *,
    base_edges: list[dict[str, Any]],
    scene: Any,
    actor_size_m: Any,
    adapter: Any,
    discovered: frozenset[int],
    device: torch.device,
    use_amp: bool,
    samples: int,
    flow_steps: int,
    seed: int,
    quasi_random: bool,
    hybrid: bool,
    direction_posterior: PlannerDirectionPosterior | None,
    parallel_slots: int,
    minimum_score: float,
    exploration_slots: int,
    exploration_uncertainty_weight: float,
    minimum_exploration_score: float,
    collision_confidence_exponent: float,
    maximum_candidates_per_direction: int,
    preserve_generated_direction_contract: bool,
) -> tuple[int, float]:
    """Score the predicted-response world without spending a single transition.

    Generation, outcome prediction and the recorded-replay third-party test are
    model-only. The admission mask here is deliberately optimistic: the native
    hard guard runs later and can only remove candidates, so a world that this
    screen leaves empty had nothing the coverage game would have executed.
    """

    if samples <= 0 or not base_edges:
        raise ValueError("the predicted screen needs candidates and samples")
    actor_indices = torch.tensor(
        [[edge["actor_index"] for edge in base_edges]], dtype=torch.long, device=device
    )
    direction_ids = torch.tensor(
        [[edge["generated_direction_id"] for edge in base_edges]],
        dtype=torch.long,
        device=device,
    )
    mechanism_ids = torch.tensor(
        [[edge["mechanism_id"] for edge in base_edges]], dtype=torch.long, device=device
    )
    contact_steps = torch.tensor(
        [[edge["contact_step"] for edge in base_edges]], dtype=torch.long, device=device
    )
    edge_mask = torch.ones(1, len(base_edges), dtype=torch.bool, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    iid_sample_count = samples // 2 if hybrid else 0
    quasi_sample_count = samples - iid_sample_count if hybrid else samples
    quasi_noise = (
        g8_sobol_normal_noise(
            quasi_sample_count,
            len(base_edges),
            model.config.primitive_dim,
            seed=seed,
            device=device,
            dtype=context.world_token.dtype,
        )
        if quasi_random or hybrid
        else None
    )
    ego_size_m = scene.ego_size_m.to(device=device, dtype=torch.float32)
    expanded_actor_indices = actor_indices.repeat(1, samples)
    expanded_direction_ids = direction_ids.repeat(1, samples)
    expanded_edge_mask = edge_mask.repeat(1, samples)
    with (
        torch.no_grad(),
        torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp),
    ):
        portfolios: list[AmortizedContactPortfolio] = []
        for sample_index in range(samples):
            portfolios.append(
                model.generate(
                    context,
                    actor_indices=actor_indices,
                    direction_ids=direction_ids,
                    mechanism_ids=mechanism_ids,
                    contact_steps=contact_steps,
                    edge_mask=edge_mask,
                    ego_size_m=ego_size_m,
                    actor_size_m=actor_size_m,
                    steps=flow_steps,
                    generator=generator,
                    initial_noise=(
                        None
                        if quasi_noise is None
                        or (hybrid and sample_index < iid_sample_count)
                        else quasi_noise[sample_index - iid_sample_count][None]
                    ),
                )
            )
        portfolio = AmortizedContactPortfolio(
            parameters=torch.cat([draw.parameters for draw in portfolios], dim=1),
            control_logits=torch.cat([draw.control_logits for draw in portfolios], dim=1),
            trajectories=torch.cat([draw.trajectories for draw in portfolios], dim=1),
            edge_condition=torch.cat([draw.edge_condition for draw in portfolios], dim=1),
        )
        predictions = model.predict_outcomes(
            context,
            portfolio,
            actor_indices=expanded_actor_indices,
            edge_mask=expanded_edge_mask,
            ego_size_m=ego_size_m,
            actor_size_m=actor_size_m,
        )
    recorded_third_party_distance = recorded_future_third_party_min_distance(
        portfolio.trajectories,
        expanded_edge_mask[..., None].expand(-1, -1, model.config.horizon),
        expanded_actor_indices,
        context.actor_nominal_future,
        context.actor_nominal_future_mask,
    )[0]
    optimistic_mask = (
        recorded_third_party_distance >= adapter.minimum_third_party_center_distance_m
    )
    flat_predictions = {name: values[0] for name, values in predictions.items()}
    if direction_posterior is not None:
        flat_predictions["direction_probability"] = direction_posterior.calibrate(
            flat_predictions["direction_probability"], expanded_direction_ids[0]
        )
    selection = select_g8_native_portfolio(
        flat_predictions,
        optimistic_mask,
        discovered,
        parallel_slots=parallel_slots,
        minimum_score=minimum_score,
        exploration_slots=exploration_slots,
        exploration_uncertainty_weight=exploration_uncertainty_weight,
        minimum_exploration_score=minimum_exploration_score,
        collision_confidence_exponent=collision_confidence_exponent,
        candidate_target_directions=(
            expanded_direction_ids[0] if preserve_generated_direction_contract else None
        ),
        maximum_candidates_per_direction=maximum_candidates_per_direction,
        exploration_requires_argmax_consistency=bool(args.exploration_argmax_consistency),
        candidate_diversity_groups=torch.as_tensor(
            [
                edge["actor_index"] * 2 + edge["mechanism_id"]
                for _sample_index in range(samples)
                for edge in base_edges
            ],
            dtype=torch.long,
            device=device,
        ),
    )
    best_score = (
        float(selection.scores.max().item()) if selection.scores.numel() else 0.0
    )
    return int(selection.candidate_indices.numel()), best_score


def _completed_probe_transition_cost(
    adapter: Any,
    scene_id: str,
    probe: Any,
) -> int:
    """Count anchor collection, matched-control reset(s), and its future."""

    attempts = probe.metadata.get("attempt")
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts <= 0:
        raise RuntimeError("matched-control probe lacks its positive reset count")
    states = np.asarray(probe.states)
    if states.ndim != 2 or states.shape[0] <= 0:
        raise RuntimeError("matched-control probe lacks post-anchor transitions")
    warmup = _anchor_warmup_steps(adapter, scene_id)
    return warmup * (1 + attempts) + int(states.shape[0])


def _charge_failed_probe_upper_bound(
    tracker: G8NativeCoverageTracker,
    adapter: Any,
    scene_id: str,
    *,
    horizon: int,
    attempts: int | None = None,
) -> None:
    """Conservatively charge every allowed reset and full failed horizon."""

    try:
        warmup = _anchor_warmup_steps(adapter, scene_id)
    except (KeyError, RuntimeError, TypeError, ValueError):
        tracker.mark_simulator_transition_accounting_incomplete()
        return
    attempts = (
        int(getattr(adapter, "maximum_anchor_reset_attempts", 1))
        if attempts is None
        else int(attempts)
    )
    tracker.observe_simulator_transitions(
        warmup * (1 + attempts) + horizon * attempts,
        category="failed_planner_conditioning_upper_bound",
    )


@contextmanager
def _nominal_control_attempts(adapter: Any, attempts: int | None) -> Iterator[int]:
    """Temporarily bound matched-control reset attempts (None keeps the adapter value).

    ``materialize_matched_control`` resets with ``risk_type="no_attack"``, which
    bypasses the replay-drift retry loop, so this only changes its own attempt loop.
    """

    previous = int(getattr(adapter, "maximum_anchor_reset_attempts", 1))
    if attempts is None:
        yield previous
        return
    if isinstance(attempts, bool) or attempts <= 0:
        raise ValueError("nominal-control attempts must be positive")
    adapter.maximum_anchor_reset_attempts = int(attempts)
    try:
        yield int(attempts)
    finally:
        adapter.maximum_anchor_reset_attempts = previous


def _world_tensor_inputs(
    *, bank: Any, scene: Any, device: torch.device
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    required = (
        scene.ego_history_mask,
        scene.map_mask,
        scene.drivable_sdf,
        scene.ego_size_m,
    )
    if any(value is None for value in required):
        raise RuntimeError("live amortized world lacks map/SDF evidence")
    assert scene.ego_history_mask is not None
    assert scene.map_mask is not None
    assert scene.drivable_sdf is not None
    actor = bank.tensors(device)
    common_inputs = {
        "ego_history": scene.ego_history.to(device=device, dtype=torch.float32),
        "actor_history": actor["actor_history"].float(),
        "actor_nominal_future": actor["actor_nominal_future"].float(),
        "map_context": scene.map_context.to(device=device, dtype=torch.float32),
        "ego_history_mask": scene.ego_history_mask.to(device),
        "actor_history_mask": actor["actor_history_mask"],
        "actor_nominal_future_mask": actor["actor_nominal_future_mask"],
        "map_mask": scene.map_mask.to(device),
        "drivable_sdf_grid": scene.drivable_sdf.grid[:, 0].to(device=device, dtype=torch.float32),
        "drivable_grid_origin_xy": scene.drivable_sdf.origin_xy.to(
            device=device, dtype=torch.float32
        ),
        "drivable_grid_resolution_m": scene.drivable_sdf.resolution_m.to(
            device=device, dtype=torch.float32
        ),
        "drivable_geometry_valid": scene.drivable_sdf.geometry_valid.to(device),
    }
    return common_inputs, actor


def _encode_world(
    model: AmortizedContactFlowWorldModel | SupportConditionedContactFlowWorldModel,
    *,
    bank: Any,
    scene: Any,
    planner_probe: np.ndarray,
    planner_support_response: Tensor | None,
    planner_support_world_tokens: Tensor | None,
    planner_intervention_memory: dict[str, Tensor] | None,
    device: torch.device,
    force_exact_planner_probe: bool = False,
    planner_family_id: int | None = None,
    query_designated_actor_index: int | None = None,
) -> tuple[AmortizedWorldContext, Tensor, Tensor | None]:
    common_inputs, actor = _world_tensor_inputs(
        bank=bank,
        scene=scene,
        device=device,
    )
    if isinstance(model, SupportConditionedContactFlowWorldModel):
        if planner_support_response is None or planner_support_world_tokens is None:
            raise RuntimeError("support-conditioned model lacks paired planner supports")
        supports = planner_support_response.to(device=device, dtype=torch.float32)
        if supports.ndim != 3:
            raise ValueError("planner support response must have shape [S,T,4]")
        support_kwargs = {
            "support_planner_response": supports[None],
            "support_planner_response_mask": torch.ones(
                (1, *supports.shape[:-1]), dtype=torch.bool, device=device
            ),
            "planner_support_mask": torch.ones(
                (1, supports.shape[0]), dtype=torch.bool, device=device
            ),
            "support_world_tokens": planner_support_world_tokens.to(
                device=device, dtype=torch.float32
            )[None],
        }
        interaction_world_token = (
            model.encode_support_worlds(
                designated_actor_indices=(
                    None
                    if query_designated_actor_index is None
                    else torch.tensor(
                        [query_designated_actor_index],
                        dtype=torch.long,
                        device=device,
                    )
                ),
                planner_family_id=planner_family_id,
                **common_inputs,
            )[0].detach()
            if model.intervention_memory_enabled
            else None
        )
        intervention_kwargs = (
            {}
            if planner_intervention_memory is None
            else {
                name: value.to(device=device)[None]
                for name, value in planner_intervention_memory.items()
            }
        )
        if force_exact_planner_probe:
            context = model.encode_world_with_exact_response_and_support(
                **support_kwargs,
                **intervention_kwargs,
                **common_inputs,
                planner_probe=torch.as_tensor(planner_probe, device=device, dtype=torch.float32)[
                    None
                ],
                planner_probe_mask=torch.ones(
                    1, model.config.horizon, dtype=torch.bool, device=device
                ),
            )
        else:
            context = model.encode_world_from_support(
                **support_kwargs,
                **intervention_kwargs,
                **common_inputs,
                query_designated_actor_indices=(
                    None
                    if query_designated_actor_index is None
                    else torch.tensor(
                        [query_designated_actor_index],
                        dtype=torch.long,
                        device=device,
                    )
                ),
                query_planner_family_id=planner_family_id,
            )
    else:
        interaction_world_token = None
        context = model.encode_world(
            **common_inputs,
            planner_probe=torch.as_tensor(planner_probe, device=device, dtype=torch.float32)[None],
            planner_probe_mask=torch.ones(1, model.config.horizon, dtype=torch.bool, device=device),
        )
    if (
        isinstance(model, SupportConditionedContactFlowWorldModel)
        and model.planner_family_response_experts_enabled
    ):
        maximum_route = (
            2 if model.support_config.planner_family_response_experts == 3 else 1
        )
        if planner_family_id not in set(range(maximum_route + 1)):
            raise ValueError("response experts require a valid pre-attack route id")
        context = replace(
            context,
            planner_family_id=torch.full(
                (context.batch_size,),
                planner_family_id,
                dtype=torch.long,
                device=device,
            ),
        )
    return context, actor["actor_size_m"].float(), interaction_world_token


def _stack_intervention_records(
    records: list[dict[str, Tensor]],
    *,
    device: torch.device,
) -> dict[str, Tensor] | None:
    if not records:
        return None
    return {
        name: torch.stack([row[name] for row in records]).to(device=device)
        for name in records[0]
    }


def _online_intervention_record(
    *,
    trace_payload: dict[str, object],
    nominal_response: np.ndarray,
    world_token: Tensor,
    collision: bool,
    invalid_attack: bool,
    offroad: bool,
) -> dict[str, Tensor] | None:
    """Turn one completed, already charged native execution into causal memory."""

    ego = np.asarray(trace_payload["ego_states_local"], dtype=np.float32)
    attacker = np.asarray(trace_payload["attacker_states_local"], dtype=np.float32)
    attacker_valid = np.asarray(trace_payload["attacker_valid"], dtype=np.bool_)
    if ego.ndim != 2 or ego.shape[1] != 4 or attacker.shape != ego.shape:
        raise ValueError("online intervention trace has invalid state shapes")
    executed = min(len(ego) - 1, len(nominal_response))
    if executed < 2 or attacker_valid.shape != (len(attacker),):
        return None
    horizon = len(nominal_response)
    attacked_response = np.zeros((horizon, 4), dtype=np.float32)
    attacker_trajectory = np.zeros((horizon, 4), dtype=np.float32)
    temporal_mask = np.zeros(horizon, dtype=np.bool_)
    last_attacker = attacker[0]
    for step in range(horizon):
        if step < executed:
            attacked_response[step] = ego[step + 1]
            if attacker_valid[step + 1]:
                last_attacker = attacker[step + 1]
            attacker_trajectory[step] = last_attacker
            temporal_mask[step] = bool(attacker_valid[step + 1])
    labels = np.asarray(trace_payload["native_failure_labels"], dtype=np.float32)
    label_mask = np.asarray(
        trace_payload["native_failure_label_mask"], dtype=np.bool_
    )
    if labels.shape != (5,) or label_mask.shape != (5,):
        raise ValueError("online intervention trace has invalid event labels")
    evidence_complete = trace_payload.get("native_evidence_complete") is True
    return {
        "intervention_nominal_response": torch.from_numpy(
            np.asarray(nominal_response, dtype=np.float32)
        ),
        "intervention_attacker_trajectory": torch.from_numpy(attacker_trajectory),
        "intervention_attacked_response": torch.from_numpy(attacked_response),
        "intervention_temporal_mask": torch.from_numpy(temporal_mask),
        "intervention_memory_mask": torch.tensor(True),
        "intervention_world_tokens": world_token.detach().float().cpu(),
        "intervention_observed_outcomes": torch.tensor(
            (
                float(collision),
                float(not invalid_attack),
                float(offroad),
                float(evidence_complete and bool(label_mask[0])),
                1.0,
                float(evidence_complete and bool(label_mask[1])),
            ),
            dtype=torch.float32,
        ),
    }


def _candidate_request(
    *,
    scene_id: str,
    actor_id: str,
    generated_direction_id: int,
    target_direction_id: int,
    mechanism_id: int,
    states: Tensor,
    predictions: dict[str, Tensor],
    slot: int,
) -> AttackExecutionRequest:
    physical = states.detach().float().cpu().numpy().astype(np.float64)
    state_sha = hashlib.sha256(physical.tobytes(order="C")).hexdigest()
    direction_probability = (
        predictions["direction_probability"][0, slot].detach().float().cpu().numpy()
    )
    risk_type = "cut-in" if mechanism_id == 0 else "hard-brake"
    return AttackExecutionRequest(
        candidate_id=(
            f"amortized:{scene_id}:a{actor_id}:r{risk_type}:"
            f"gd{generated_direction_id}:{state_sha[:12]}:d{target_direction_id}"
        ),
        scene_id=scene_id,
        risk_type=risk_type,
        states=physical,
        predicted_collision_probability=float(
            predictions["collision_probability"][0, slot].float().item()
        ),
        predicted_mode_probability=tuple(float(value) for value in direction_probability),
        predicted_execution_validity=float(
            predictions["validity_probability"][0, slot].float().item()
        ),
        predicted_geometry_offroad_probability=float(
            predictions["offroad_probability"][0, slot].float().item()
        ),
        predicted_uncertainty=float(predictions["response_uncertainty"][0, slot].float().item()),
    )


# Extra contact-step hypotheses per nominated actor/direction (``(0,)`` = legacy).
_CONTACT_STEP_OFFSETS: tuple[int, ...] = (0,)
# Optional subset of G8 direction ids the run should pursue (None = all eight).
_REQUESTED_DIRECTIONS: frozenset[int] | None = None


_NON_VEHICLE_CACHE: dict[str, frozenset[str]] = {}
NON_VEHICLE_ATTACKERS_SKIPPED: list[dict[str, str]] = []


def _non_vehicle_track_ids(view_manifest: Path, scene_id: str) -> frozenset[str]:
    """Track ids of a scene whose logged type is not VEHICLE (pedestrians, cyclists).

    The G8 taxonomy is vehicle-vehicle and the native bridge needs a vehicle
    chassis; a non-vehicle selected as attacker is dropped before execution,
    like a hard-guard rejection (no simulator transition is consumed).
    """
    key = f"{view_manifest}|{scene_id}"
    if key not in _NON_VEHICLE_CACHE:
        import pickle
        root = Path(view_manifest).resolve().parent
        entries = json.loads(Path(view_manifest).read_text(encoding="utf-8"))["entries"]
        mapping = pickle.loads((root / "dataset_mapping.pkl").read_bytes())
        ids: frozenset[str] = frozenset()
        for entry in entries:
            if str(entry.get("scene_id")) == str(scene_id):
                name = Path(str(entry["raw_relpath"])).name
                scenario = pickle.loads((root / str(mapping.get(name, "")) / name).read_bytes())
                ids = frozenset(
                    str(track_id) for track_id, track in scenario["tracks"].items()
                    if str(track.get("type", "VEHICLE")).upper() != "VEHICLE"
                )
                break
        _NON_VEHICLE_CACHE[key] = ids
    return _NON_VEHICLE_CACHE[key]
# Rule-based planners use the analytic planner family (id 0) of the dual refiner.
ANALYTIC_PLANNERS = frozenset({"idm", "pdm_closed"})
# Fallback mode: non-zero offsets are only added for an (actor, direction,
# contact step) whose native attack in the current scene already failed to hit
# the requested direction. Native outcomes are the only evidence used.
# Per-scene native attempt cap: an (actor, generated direction, contact step)
# whose executed attacks missed their requested direction ``cap`` times is not
# selected again in that scene. ``cap == 0`` keeps the legacy selector.
_ATTEMPT_STATE: dict[str, Any] = {"cap": 0, "misses": {}}


def _attempt_capped_mask(hard_mask: Tensor, edges: list[dict[str, Any]], scene_id: str) -> Tensor:
    if not _ATTEMPT_STATE["cap"]:
        return hard_mask
    misses = _ATTEMPT_STATE["misses"].get(scene_id, {})
    exhausted = torch.tensor(
        [
            misses.get((str(edge["actor_id"]), int(edge["generated_direction_id"]), int(edge["contact_step"])), 0)
            >= _ATTEMPT_STATE["cap"]
            for edge in edges
        ],
        dtype=torch.bool,
        device=hard_mask.device,
    )
    return hard_mask & ~exhausted


_FALLBACK_STATE: dict[str, Any] = {"enabled": False, "scene_id": None, "failed": {}, "mode": "failed", "pass": 0}


def _edge_grid(
    *,
    assignment: Any,
    actor_index: dict[str, int],
    discovered: frozenset[int],
    actor_proposals_per_direction: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    edges: list[dict[str, Any]] = []
    assignment_rows: list[dict[str, Any]] = []
    for row in assignment.assignments:
        options = [
            option
            for option in row.ranked_reachable_actors
            if option.actor_id in actor_index and option.contact_step < 30
        ][:actor_proposals_per_direction]
        assignment_rows.append(
            {
                "direction_id": row.direction_id,
                "direction": row.direction_name,
                "already_discovered": row.direction_id in discovered,
                "proposed_actor_ids": [option.actor_id for option in options],
                "contact_steps": [option.contact_step for option in options],
            }
        )
        # Keep all physically reachable proposal directions in the cheap
        # model-side pool.  A black-box planner can rotate the eventual first
        # contact into a neighbouring sector, so deleting an already-covered
        # generated direction can also delete the best candidate for a still-
        # missing native direction.  The coverage game below allocates native
        # calls only to missing *predicted outcome* directions.
        for option in options:
            failed_here = _FALLBACK_STATE["failed"].get(_FALLBACK_STATE["scene_id"], set())
            steps = list(dict.fromkeys(
                option.contact_step + offset
                for offset in _CONTACT_STEP_OFFSETS
                if option.contact_step + offset < 30
                and (
                    offset == 0
                    or not _FALLBACK_STATE["enabled"]
                    or (option.actor_id, row.direction_id, option.contact_step) in failed_here
                    or (_FALLBACK_STATE["mode"] == "after_first_pass" and _FALLBACK_STATE["pass"] >= 1)
                )
            ))
            for contact_step in steps:
                for mechanism_id in range(2):
                    edges.append(
                        {
                            "actor_id": option.actor_id,
                            "actor_index": actor_index[option.actor_id],
                            "generated_direction_id": row.direction_id,
                            "mechanism_id": mechanism_id,
                            "contact_step": contact_step,
                        }
                    )
    return edges, assignment_rows


def _assigned_feasible_edges(
    *,
    assignment_scene: Any,
    assignment_frame: Any,
    planner_response: np.ndarray,
    model: AmortizedContactFlowWorldModel,
    bank: Any,
    context: AmortizedWorldContext,
    discovered: frozenset[int],
    actor_proposals_per_direction: int,
    closed_loop_pursuit: bool = False,
    drivable_sdf: Any = None,
    actor_size_m: Tensor | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build the physically feasible actor/direction set for one query world.

    Closed-loop pursuit ranks every eligible actor by anchor geometry instead of
    keeping only the open-loop reachable proposals for each direction.
    """

    assignment = assign_direction_conditioned_actors(
        assignment_scene,
        planner_response,
        config=G10ActorAssignmentConfig(
            history_steps=model.config.history_steps,
            horizon=model.config.horizon,
            minimum_contact_step=model.config.minimum_contact_step,
            execution_contract=None,
        ),
        probe_frame=assignment_frame,
    )
    actor_index = {actor_id: index for index, actor_id in enumerate(bank.actor_ids)}
    if closed_loop_pursuit:
        anchor_on_road: dict[str, bool] | None = None
        if drivable_sdf is not None and actor_size_m is not None:
            sdf_device = context.actor_anchor.device
            anchors = context.actor_anchor[:1].detach().float().to(sdf_device)
            sizes = actor_size_m[:1].detach().float().to(sdf_device)
            footprint = query_sdf_footprints(
                drivable_sdf,
                anchors,
                length_m=sizes[..., 0],
                width_m=sizes[..., 1],
            )
            # Require a clearance margin: attackers starting on the drivable edge had no
            # road-feasible pursuit control at any step in the v107 revisit debug.
            on_road = (
                footprint.valid
                & (footprint.minimum_signed_distance_m >= PURSUIT_ANCHOR_ROAD_CLEARANCE_M)
            )[0] & context.actor_valid[0].bool()
            anchor_on_road = {
                actor_id: bool(on_road[index].item())
                for index, actor_id in enumerate(bank.actor_ids)
            }
        base_edges, assignment_rows = pursuit_edge_grid(
            assignment=assignment,
            actor_index=actor_index,
            discovered=discovered,
            actor_proposals_per_direction=actor_proposals_per_direction,
            anchor_on_road=anchor_on_road,
        )
    else:
        base_edges, assignment_rows = _edge_grid(
            assignment=assignment,
            actor_index=actor_index,
            discovered=discovered,
            actor_proposals_per_direction=actor_proposals_per_direction,
        )
    boundary_feasible = g8_anchor_has_feasible_first_interval(
        context.actor_anchor.reshape(-1, 4).float(),
        context.previous_longitudinal_acceleration_mps2.reshape(-1).float(),
        context.previous_lateral_acceleration_mps2.reshape(-1).float(),
        config=model.dynamics,
        scene_speed_cap_mps=context.scene_speed_cap_mps.reshape(-1).float(),
    ).reshape(context.batch_size, context.actor_count)[0]
    return (
        [
            edge for edge in base_edges
            if bool(boundary_feasible[edge["actor_index"]].item())
            # prompt demo: prompt-placed static obstacles are environment, never attackers
            and not (
                __import__("os").environ.get("WF_EXCLUDE_ACTOR_PREFIX")
                and str(edge["actor_id"]).startswith(__import__("os").environ["WF_EXCLUDE_ACTOR_PREFIX"])
            )
        ],
        assignment_rows,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--planner",
        choices=("idm", "vector_il", "game_il", "ppo_bc", "md_expert", "pdm_closed", "dplanner", "flow_planner"),
        default="idm",
    )
    parser.add_argument("--planner-device", default="cpu")
    parser.add_argument(
        "--view-manifest",
        type=Path,
        default=VIEW_MANIFEST,
        help="Explicit Waymo runtime-view manifest; defaults to the train view",
    )
    parser.add_argument("--scene-start", type=int, default=308)
    parser.add_argument("--scene-count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=29008)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--execution-workers", type=int, default=12)
    parser.add_argument("--actor-proposals-per-direction", type=int, default=3)
    parser.add_argument("--samples-per-actor-mechanism", type=int, default=4)
    parser.add_argument(
        "--quasi-random-flow-noise",
        action="store_true",
        help=(
            "Use attack-independent scrambled Sobol Gaussian latents instead of "
            "repeated IID Flow draws"
        ),
    )
    parser.add_argument(
        "--hybrid-flow-noise",
        action="store_true",
        help=(
            "Use one joint candidate set with half IID and half scrambled-Sobol "
            "Gaussian Flow latents"
        ),
    )
    parser.add_argument(
        "--adaptive-candidate-width",
        action="store_true",
        help=(
            "Route between narrow and wide GPU candidate sets from fixed nominal "
            "planner-support roughness before any attacked outcome is observed"
        ),
    )
    parser.add_argument("--wide-actor-proposals-per-direction", type=int, default=8)
    parser.add_argument("--wide-samples-per-actor-mechanism", type=int, default=8)
    parser.add_argument(
        "--learned-wide-maximum-mean-jerk-mps3", type=float, default=10.0
    )
    parser.add_argument(
        "--learned-wide-maximum-mean-yaw-acceleration-radps2",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--interactive-response-minimum-mean-jerk-mps3",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--interactive-response-maximum-mean-jerk-mps3",
        type=float,
        default=8.0,
    )
    parser.add_argument(
        "--interactive-response-maximum-mean-yaw-acceleration-radps2",
        type=float,
        default=0.2,
    )
    parser.add_argument("--flow-steps", type=int, default=12)
    parser.add_argument("--response-guidance-steps", type=int, default=16)
    parser.add_argument(
        "--road-sdf",
        choices=("lane", "exact"),
        default="lane",
        help="drivable SDF source attached at main-process resets; labels never read it",
    )
    parser.add_argument("--parametric-aim-point", action="store_true",
                        help="place the aim point at the ellipse parametric angle so it matches the label convention")
    parser.add_argument("--exploration-argmax-consistency", action="store_true",
                        help="exploration path may only assign a candidate to its own predicted argmax direction")
    parser.add_argument("--contact-step-offset-fallback", action="store_true",
                        help="add non-zero contact-step offsets only after that edge's native attack missed")
    parser.add_argument("--contact-step-offset-fallback-mode", choices=("failed", "after_first_pass"), default="failed",
                        help="failed: only edges whose native attack missed; after_first_pass: every edge from anytime pass 1 on")
    parser.add_argument("--native-attempt-cap", type=int, default=0,
                        help="stop selecting an actor/direction/contact-step edge after this many native misses in a scene (0 = off)")
    parser.add_argument("--requested-directions", default="",
                        help="comma-separated G8 direction ids to pursue; others are treated as already covered (prompt demo)")
    parser.add_argument("--contact-step-offsets", default="0",
                        help="comma-separated non-negative offsets added to each G10 contact step (0 = legacy)")
    parser.add_argument("--direction-consistent-early-contact", action="store_true",
                        help="guidance accepts a mature pre-target ego contact whose geometric sector is the requested one")
    parser.add_argument("--curvature-consistent-dynamics", action="store_true",
                        help="bound the generator's curvature by the native hard guard's minimum turning radius")
    parser.add_argument("--direction-guard", action="store_true",
                        help="require requested-direction probability to be non-decreasing for guidance acceptance")
    parser.add_argument('--guided-native-response-acquisition', action='store_true',
                        help='Capture guided native responses only; never use them as primitive-density targets')
    parser.add_argument("--parallel-attacks-per-round", type=int, default=8)
    parser.add_argument(
        "--stable-learned-candidates-per-direction",
        type=int,
        default=1,
        help=(
            "Diverse native candidate beam used only by the support-routed "
            "stable learned-planner branch"
        ),
    )
    parser.add_argument(
        "--stable-learned-response-risk-aggregation",
        choices=("expectation", "minimax"),
        default="expectation",
        help="Response-hypothesis game used only by the stable learned-planner branch",
    )
    parser.add_argument("--response-risk-temperature", type=float, default=0.25)
    parser.add_argument("--minimum-coverage-game-score", type=float, default=0.30)
    parser.add_argument(
        "--record-attacked-traces",
        action="store_true",
        help=(
            "Store each executed attack trajectory in the report so a run can be "
            "audited for physical plausibility; evaluation runs omit them by default"
        ),
    )
    parser.add_argument(
        "--prescreen-predicted-coverage-game",
        choices=("off", "record", "enforce"),
        default="off",
        help=(
            "Score the predicted-response world before materializing the exact "
            "matched control; record only, or enforce by skipping worlds whose "
            "optimistic screen selects nothing"
        ),
    )
    parser.add_argument("--collision-confidence-exponent", type=float, default=1.0)
    parser.add_argument(
        "--preserve-generated-direction-contract",
        action="store_true",
        help=(
            "Only assign a generated candidate to the G8 direction that conditioned "
            "its trajectory; native execution remains the sole discovery authority"
        ),
    )
    parser.add_argument("--coverage-exploration-budget", type=int, default=0)
    parser.add_argument("--coverage-exploration-slots-per-round", type=int, default=1)
    parser.add_argument("--coverage-exploration-uncertainty-weight", type=float, default=0.25)
    parser.add_argument("--minimum-coverage-exploration-score", type=float, default=0.05)
    parser.add_argument(
        "--online-direction-posterior",
        action="store_true",
        help=(
            "Causally calibrate generated-to-realized G8 direction probabilities "
            "from completed native collisions"
        ),
    )
    parser.add_argument(
        "--direction-posterior-prior-strength",
        type=float,
        default=8.0,
    )
    parser.add_argument("--planner-profile-checkpoint", type=Path, default=None)
    parser.add_argument("--planner-profile-support-count", type=int, default=4)
    parser.add_argument("--support-candidate-pool", type=int, default=0,
                        help="minimum number of anchor-valid worlds to collect before choosing support probes (0 = legacy 2x support count)")
    parser.add_argument(
        "--intervention-memory-capacity",
        type=int,
        default=32,
        help="Maximum number of prior completed native executions retained online",
    )
    parser.add_argument(
        "--support-training-summary",
        type=Path,
        default=None,
        help="Bind runtime planner supports to the checkpoint training summary",
    )
    parser.add_argument(
        "--defer-query-nominal-probe-until-selected",
        action="store_true",
        help=(
            "Generate and score with the support-predicted query response, then "
            "materialize exact matched control only for worlds selected for native attack"
        ),
    )
    parser.add_argument(
        "--closed-loop-pursuit-from-pass",
        type=int,
        default=-1,
        help=(
            "Hybrid routing (default off): passes before this index use the learned "
            "selection and open-loop execution, passes from it on use closed-loop pursuit"
        ),
    )
    parser.add_argument(
        "--closed-loop-pursuit-execution",
        action="store_true",
        help=(
            "Execute each selected attack natively with the causal v103 pursuit controller "
            "(road and third-party constrained); commanded hard-guard failures count as invalid"
        ),
    )
    parser.add_argument(
        "--fail-fast-nominal-controls",
        action="store_true",
        help=(
            "Try each matched-control materialization once (charged as a one-attempt upper "
            "bound on failure) and skip world/actor pairs whose control already failed in this run"
        ),
    )
    parser.add_argument(
        "--anytime-passes",
        type=int,
        default=1,
        help=(
            "Revisit the fixed world block with fresh Flow latents until all G8 "
            "directions are covered, the passes end, or the transition budget reserve is hit"
        ),
    )
    parser.add_argument(
        "--anytime-transition-budget",
        type=int,
        default=0,
        help="Planner-controlled transition budget for anytime passes; 0 disables the cap",
    )
    parser.add_argument("--execute-attacks", action="store_true")
    parser.add_argument(
        "--native-policy-acquisition",
        action="store_true",
        help=(
            "train-only collect->update acquisition: sample the learned-route "
            "native policy residual and record its exact inputs and outcomes"
        ),
    )
    parser.add_argument("--native-policy-episode-scenes", type=int, default=32)
    parser.add_argument(
        "--native-training-acquisition",
        action="store_true",
        help=(
            "Capture the exact pre-refiner candidate set and native planner traces "
            "for on-policy refiner training"
        ),
    )
    args = parser.parse_args()
    global _CONTACT_STEP_OFFSETS, _REQUESTED_DIRECTIONS
    if args.requested_directions:
        _REQUESTED_DIRECTIONS = frozenset(int(v) for v in str(args.requested_directions).split(","))
    _FALLBACK_STATE["enabled"] = bool(args.contact_step_offset_fallback)
    _ATTEMPT_STATE["cap"] = int(args.native_attempt_cap)
    if _ATTEMPT_STATE["cap"] < 0:
        raise ValueError("--native-attempt-cap must be non-negative")
    _FALLBACK_STATE["mode"] = str(args.contact_step_offset_fallback_mode)
    _CONTACT_STEP_OFFSETS = tuple(int(value) for value in str(args.contact_step_offsets).split(","))
    if 0 not in _CONTACT_STEP_OFFSETS or any(value < 0 for value in _CONTACT_STEP_OFFSETS):
        raise ValueError("--contact-step-offsets must be non-negative and include 0")
    if args.road_sdf == "exact":
        # Main-process resets only. Spawned execution workers keep the lane SDF,
        # which enters neither native labels nor the state-only anchor match.
        import worldflowtest.simulators.metadrive_validation as _validation
        from worldflowtest.exact_external_road_sdf import attach_exact_external_road_sdf

        _validation.attach_live_mapv2_sdf = attach_exact_external_road_sdf
    counts = (
        args.scene_count,
        args.cpu_threads,
        args.execution_workers,
        args.actor_proposals_per_direction,
        args.samples_per_actor_mechanism,
        args.wide_actor_proposals_per_direction,
        args.wide_samples_per_actor_mechanism,
        args.flow_steps,
        args.parallel_attacks_per_round,
        args.stable_learned_candidates_per_direction,
        args.planner_profile_support_count,
        args.intervention_memory_capacity,
    )
    if args.scene_start < 0 or min(counts) <= 0:
        raise ValueError("runtime ranges and counts must be positive")
    if (
        args.wide_actor_proposals_per_direction
        < args.actor_proposals_per_direction
        or args.wide_samples_per_actor_mechanism
        < args.samples_per_actor_mechanism
    ):
        raise ValueError("wide candidate counts cannot be smaller than narrow counts")
    for value in (
        args.learned_wide_maximum_mean_jerk_mps3,
        args.learned_wide_maximum_mean_yaw_acceleration_radps2,
        args.response_risk_temperature,
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("adaptive candidate-width thresholds must be positive")
    if args.adaptive_candidate_width and args.native_training_acquisition:
        raise ValueError("adaptive candidate width is inference-only")
    if args.quasi_random_flow_noise and args.hybrid_flow_noise:
        raise ValueError("choose either Sobol-only or hybrid Flow noise")
    if isinstance(args.response_guidance_steps, bool) or args.response_guidance_steps < 0:
        raise ValueError("response guidance steps must be non-negative")
    if (
        not np.isfinite(args.minimum_coverage_game_score)
        or not 0.0 <= args.minimum_coverage_game_score <= 1.0
    ):
        raise ValueError("minimum coverage-game score must lie in [0,1]")
    if (
        not np.isfinite(args.collision_confidence_exponent)
        or args.collision_confidence_exponent <= 0.0
    ):
        raise ValueError("collision confidence exponent must be finite and positive")
    if (
        not np.isfinite(args.direction_posterior_prior_strength)
        or args.direction_posterior_prior_strength <= 0.0
    ):
        raise ValueError("direction-posterior prior strength must be finite and positive")
    if (
        isinstance(args.coverage_exploration_budget, bool)
        or args.coverage_exploration_budget < 0
        or isinstance(args.coverage_exploration_slots_per_round, bool)
        or args.coverage_exploration_slots_per_round < 0
    ):
        raise ValueError("coverage exploration counts must be non-negative")
    for value in (
        args.coverage_exploration_uncertainty_weight,
        args.minimum_coverage_exploration_score,
    ):
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("coverage exploration scores must lie in [0,1]")
    if isinstance(args.anytime_passes, bool) or args.anytime_passes < 1:
        raise ValueError("anytime passes must be a positive integer")
    if isinstance(args.anytime_transition_budget, bool) or args.anytime_transition_budget < 0:
        raise ValueError("anytime transition budget must be non-negative")
    if args.closed_loop_pursuit_from_pass >= 0 and args.closed_loop_pursuit_execution:
        raise ValueError("choose either pure pursuit or the hybrid pass threshold")
    if (args.closed_loop_pursuit_execution or args.closed_loop_pursuit_from_pass >= 0) and (
        not args.execute_attacks
        or args.native_training_acquisition
        or args.native_policy_acquisition
    ):
        raise ValueError("closed-loop pursuit execution is deployment-only and executes attacks")
    if args.anytime_passes > 1 and (
        args.native_training_acquisition or args.native_policy_acquisition
    ):
        raise ValueError("anytime passes are deployment-only")
    output = args.output.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    if output.exists():
        raise FileExistsError(output)
    runtime_view_manifest = args.view_manifest.expanduser().resolve(strict=True)
    runtime_view_metadata = json.loads(
        runtime_view_manifest.read_text(encoding="utf-8")
    )
    runtime_split = runtime_view_metadata.get("split")
    # An external dataset view is admitted on its own evidence through the
    # allowlist; the Waymo split/count guard is unchanged for Waymo views.
    runtime_view_is_external = (
        runtime_view_metadata.get("schema") in EXTERNAL_VIEW_SCHEMAS
    )
    if runtime_view_is_external:
        entries = external_view_entries(runtime_view_manifest)
        source_kwargs: dict[str, Any] = {
            "root": runtime_view_manifest.parent,
            "digest_field": "derived_sha256",
        }
    elif runtime_split in {"train", "val", "test"}:
        entries = _view_entries(runtime_view_manifest)
        source_kwargs = {}
    else:
        raise ValueError("runtime view must declare split train, val, or test")
    stop = args.scene_start + args.scene_count
    if stop > len(entries):
        raise ValueError("runtime range exceeds the explicitly bound Waymo view")

    started = time.perf_counter()
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    checkpoint_header = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint_header, dict):
        raise TypeError("Contact Flow checkpoint must be a mapping")
    support_conditioned_enabled = (
        checkpoint_header.get("schema") == SUPPORT_CONDITIONED_CONTACT_FLOW_SCHEMA
    )
    if support_conditioned_enabled:
        model, checkpoint_payload = load_support_conditioned_contact_checkpoint(checkpoint, device)
    else:
        model, checkpoint_payload = load_amortized_contact_checkpoint(checkpoint, device)
    for _name in ("encode_world", "encode_world_from_support", "encode_world_with_exact_response_and_support",
                  "generate", "predict_outcomes", "as_g8_edge_context"):
        if hasattr(model, _name):
            setattr(model, _name, _timed("network", getattr(model, _name)))
    if support_conditioned_enabled and args.planner_profile_checkpoint is not None:
        raise ValueError("support-conditioned Contact Flow cannot use a separate planner profile")
    if args.defer_query_nominal_probe_until_selected and (
        not support_conditioned_enabled
        or not args.execute_attacks
        or args.native_training_acquisition
    ):
        raise ValueError(
            "deferred query probing requires support-conditioned attack evaluation, "
            "not native training acquisition"
        )
    if args.prescreen_predicted_coverage_game != "off" and (
        not support_conditioned_enabled
        or not args.execute_attacks
        or args.native_training_acquisition
        or args.native_policy_acquisition
        or args.closed_loop_pursuit_execution
        or args.defer_query_nominal_probe_until_selected
    ):
        raise ValueError(
            "the predicted coverage-game screen applies to support-conditioned "
            "open-loop attack evaluation that still materializes its exact probe"
        )
    if args.guided_native_response_acquisition and not args.native_training_acquisition:
        raise ValueError('guided native feedback requires --native-training-acquisition')
    if args.native_training_acquisition:
        if not args.execute_attacks:
            raise ValueError("native training acquisition requires --execute-attacks")
        if not isinstance(model, SupportConditionedContactFlowWorldModel):
            raise ValueError("native training acquisition requires the support-conditioned model")
        if not model.planner_adaptive_refinement_enabled:
            raise ValueError("native training acquisition requires an enabled planner refiner")
        if args.guided_native_response_acquisition:
            if args.response_guidance_steps != 16:
                raise ValueError('guided native feedback requires the existing 16-step deployment guidance')
        elif args.response_guidance_steps != 0:
            raise ValueError("native training acquisition forbids post-refiner response guidance")
        if args.samples_per_actor_mechanism != 1:
            raise ValueError("native training acquisition requires one exact set-level draw")
        if args.quasi_random_flow_noise:
            raise ValueError("native training acquisition requires its original latent draw")
        if args.hybrid_flow_noise:
            raise ValueError("native training acquisition requires its original latent draw")
        if args.support_training_summary is None:
            raise ValueError("native training acquisition requires its support training summary")
        if runtime_split != "train" or stop > 308:
            raise PermissionError(
                "native training acquisition is restricted to fitting/development worlds 0..307"
            )
    native_policy_checkpoint_sha256: str | None = None
    if args.native_policy_acquisition:
        if args.native_training_acquisition:
            raise ValueError("choose exactly one native acquisition mode")
        if not args.execute_attacks:
            raise ValueError("native policy acquisition requires --execute-attacks")
        if (
            not isinstance(model, SupportConditionedContactFlowWorldModel)
            or not model.learned_planner_native_policy_enabled
        ):
            raise ValueError("native policy acquisition requires the native policy branch")
        if args.planner == "idm":
            raise ValueError("the analytic IDM route never evaluates the native policy")
        if (
            isinstance(args.native_policy_episode_scenes, bool)
            or args.native_policy_episode_scenes <= 0
        ):
            raise ValueError("native policy episode length must be positive")
        validate_train_only_world_range(runtime_split, args.scene_start, args.scene_count)
        native_policy_checkpoint_sha256 = file_sha256(checkpoint)
    fixed_support_scene_ids: tuple[str, ...] | None = None
    support_training_summary_binding: dict[str, str] | None = None
    support_summary: dict[str, Any] | None = None
    if args.support_training_summary is not None:
        support_summary_path = args.support_training_summary.expanduser().resolve(strict=True)
        loaded_support_summary = json.loads(
            support_summary_path.read_text(encoding="utf-8")
        )
        if not isinstance(loaded_support_summary, dict):
            raise TypeError("support training summary must be a mapping")
        support_summary = loaded_support_summary
        checkpoint_digest = file_sha256(checkpoint)
        if support_summary.get("checkpoint_sha256") != checkpoint_digest:
            raise ValueError("support training summary belongs to another checkpoint")
        support_ids = support_summary.get("support_scene_ids", {}).get(args.planner)
        if (
            not isinstance(support_ids, list)
            or len(support_ids) != args.planner_profile_support_count
            or len(set(support_ids)) != len(support_ids)
            or any(not isinstance(value, str) or not value for value in support_ids)
        ):
            raise ValueError("support training summary lacks the exact planner support set")
        fixed_support_scene_ids = tuple(support_ids)
        support_training_summary_binding = {
            "path": str(support_summary_path),
            "sha256": file_sha256(support_summary_path),
        }
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    planner, adapter, planner_identity, _scene_index = _open_adapter(
        device,
        horizon=model.config.horizon,
        reactive_traffic=False,
        planner_key=args.planner,
        planner_device=torch.device(args.planner_device),
        view_manifest=runtime_view_manifest,
    )
    actor_conditioned_controls = _planner_requires_actor_conditioned_control(
        planner
    )
    if support_summary is not None and support_summary.get("planner_identities", {}).get(
        args.planner
    ) != planner_identity:
        raise ValueError("support training summary planner identity differs from runtime")
    executor = (
        ProcessPoolExecutor(
            max_workers=args.execution_workers,
            mp_context=mp.get_context("spawn"),
        )
        if args.execute_attacks and args.execution_workers > 1
        else None
    )
    tracker = G8NativeCoverageTracker()
    direction_posterior = (
        PlannerDirectionPosterior(
            prior_strength=args.direction_posterior_prior_strength
        )
        if args.online_direction_posterior
        else None
    )
    rows: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    prescreen_skipped: list[dict[str, Any]] = []
    completed_nominal_rollouts = 0
    actor_conditioned_nominal_rollouts = 0
    nominal_probe_attempts = 0
    anchor_warmup_resets = 0
    profile_initial_anchor_attempts = 0
    profile_initial_anchor_completions = 0
    profile_initial_anchor_simulator_steps = 0
    generated_candidates = 0
    hard_guard_admitted = 0
    coverage_exploration_used = 0
    policy_episode_discovered: set[int] = set()
    policy_episode_index = -1
    profile_enabled = args.planner_profile_checkpoint is not None
    compressed_query_enabled = profile_enabled or support_conditioned_enabled
    profile_probes: dict[str, Any] = {}
    support_probes_by_scene: dict[str, Any] = {}
    profile_source_actor_ids: dict[str, str] = {}
    profile_support_bundles: dict[str, Any] = {}
    nominal_control_attempts = 1 if args.fail_fast_nominal_controls else None
    nominal_control_failed_pairs: set[tuple[str, str]] = set()
    support_completed_actor_absent_transitions = 0
    profile_support_banks: dict[str, Any] = {}
    profile_summary: dict[str, Any] | None = None
    planner_support_response: Tensor | None = None
    planner_support_world_tokens: Tensor | None = None
    planner_support_summary: dict[str, Any] | None = None
    support_worlds_excluded_from_queries: list[str] = []
    planner_intervention_records: list[dict[str, Tensor]] = []
    intervention_memory_candidates_observed = 0

    def support_key(scene_id: str) -> str:
        payload = (
            f"{args.seed}:amortized-profile-support:{planner_identity['logical_sha256']}:{scene_id}"
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    try:
        if compressed_query_enabled:
            active_scene_ids: list[str] = []
            preflight_entries = list(enumerate(entries[args.scene_start : stop]))
            if fixed_support_scene_ids is not None:
                entry_by_scene = {
                    str(entry["scene_id"]): (index, entry)
                    for index, entry in enumerate(entries)
                }
                missing_supports = [
                    scene_id
                    for scene_id in fixed_support_scene_ids
                    if scene_id not in entry_by_scene
                ]
                if missing_supports:
                    raise ValueError("fixed support scenes are absent from the train view")
                ordered = [entry_by_scene[scene_id] for scene_id in fixed_support_scene_ids]
                seen_preflight = {str(entry["scene_id"]) for _index, entry in ordered}
                ordered.extend(
                    (index, entry)
                    for index, entry in preflight_entries
                    if str(entry["scene_id"]) not in seen_preflight
                )
                preflight_entries = ordered
            if support_conditioned_enabled and fixed_support_scene_ids is None:
                preflight_entries.sort(
                    key=lambda row: support_key(str(row[1]["scene_id"]))
                )
            for scene_offset, entry in preflight_entries:
                scene_id = str(entry["scene_id"])
                anchor_failures: list[str] = []
                for candidate_actor_id in _source_actor_candidates(entry, **source_kwargs):
                    try:
                        adapter.select_g10_actor(candidate_actor_id)
                        profile_initial_anchor_attempts += 1
                        coverage = adapter.collect_anchor_contexts_with_coverage(
                            planner, (scene_id,)
                        )
                        if coverage.scene_ids != (scene_id,) or coverage.unavailable_scenes:
                            raise RuntimeError("profile anchor warm-up failed")
                        profile_initial_anchor_completions += 1
                        warmup_steps = _anchor_warmup_steps(adapter, scene_id)
                        profile_initial_anchor_simulator_steps += warmup_steps
                        tracker.observe_simulator_transitions(
                            warmup_steps,
                            category=(
                                "support_query_anchor_warmup"
                                if support_conditioned_enabled
                                else "profile_initial_anchor_warmup"
                            ),
                        )
                        profile_source_actor_ids[scene_id] = candidate_actor_id
                        active_scene_ids.append(scene_id)
                        break
                    except (RuntimeError, TypeError, ValueError) as error:
                        anchor_failures.append(
                            f"{candidate_actor_id}:{type(error).__name__}:{error}"
                        )
                if scene_id not in profile_source_actor_ids and profile_enabled:
                    unavailable.append(
                        {
                            "scene_id": scene_id,
                            "world_index": args.scene_start + scene_offset,
                            "completed_nominal_rollout_charged": False,
                            "error_type": "ProfileAnchorUnavailable",
                            "message": " | ".join(anchor_failures),
                        }
                    )
                if support_conditioned_enabled:
                    if fixed_support_scene_ids is not None and all(
                        value in profile_source_actor_ids
                        for value in fixed_support_scene_ids
                    ):
                        break
                    if fixed_support_scene_ids is None and len(active_scene_ids) >= max(
                        args.planner_profile_support_count + 1,
                        2 * args.planner_profile_support_count,
                        args.support_candidate_pool,
                    ):
                        break
            if profile_enabled and len(active_scene_ids) <= args.planner_profile_support_count:
                raise RuntimeError("profiled runtime lacks support plus query worlds")
            if (
                support_conditioned_enabled
                and len(active_scene_ids) < args.planner_profile_support_count
            ):
                raise RuntimeError("support runtime lacks enough anchor-valid worlds")

            support_probes: list[Any] = []
            support_transition_cost = 0
            support_attempted_scene_ids: list[str] = []
            support_failures: list[dict[str, str]] = []
            support_candidates = (
                fixed_support_scene_ids
                if fixed_support_scene_ids is not None
                else tuple(sorted(active_scene_ids, key=support_key))
            )
            for scene_id in support_candidates:
                if len(support_probes) == args.planner_profile_support_count:
                    break
                actor_id = profile_source_actor_ids[scene_id]
                support_attempted_scene_ids.append(scene_id)
                nominal_probe_attempts += 1
                try:
                    adapter.select_g10_actor(actor_id)
                    coverage = adapter.collect_anchor_contexts_with_coverage(planner, (scene_id,))
                    if coverage.scene_ids != (scene_id,) or coverage.unavailable_scenes:
                        raise RuntimeError("profile support anchor could not be restored")
                    with _nominal_control_attempts(adapter, nominal_control_attempts):
                        probe = adapter.materialize_matched_control(planner, scene_id)
                    bundle = adapter.g10_anchor_bundle(scene_id)
                    support_bank = (
                        build_live_single_probe_actor_bank(
                            bundle.anchor.observation,
                            bundle.anchor.control_trace,
                            horizon=model.config.horizon,
                        )
                        if support_conditioned_enabled
                        else None
                    )
                    if support_bank is not None and bundle.actor_id not in support_bank.actor_ids:
                        # The live bank may filter the designated actor (anchor distance or
                        # history); such a world cannot condition the support encoder.  The
                        # matched control completed, so its exact cost is charged.
                        completed_cost = _completed_probe_transition_cost(adapter, scene_id, probe)
                        support_completed_actor_absent_transitions += completed_cost
                        tracker.observe_simulator_transitions(
                            completed_cost,
                            category="support_completed_control_actor_absent_from_bank",
                        )
                        support_failures.append(
                            {
                                "scene_id": scene_id,
                                "error_type": "ValueError",
                                "message": "support designated actor is absent from its live actor bank",
                            }
                        )
                        continue
                except (RuntimeError, TypeError, ValueError) as error:
                    if args.fail_fast_nominal_controls:
                        nominal_control_failed_pairs.add((scene_id, str(actor_id)))
                    _charge_failed_probe_upper_bound(
                        tracker,
                        adapter,
                        scene_id,
                        horizon=model.config.horizon,
                        attempts=nominal_control_attempts,
                    )
                    support_failures.append(
                        {
                            "scene_id": scene_id,
                            "error_type": type(error).__name__,
                            "message": str(error),
                        }
                    )
                    continue
                support_transition_cost += _completed_probe_transition_cost(
                    adapter,
                    scene_id,
                    probe,
                )
                support_probes.append(probe)
                profile_support_bundles[scene_id] = bundle
                if support_bank is not None:
                    profile_support_banks[scene_id] = support_bank
            if len(support_probes) != args.planner_profile_support_count:
                raise RuntimeError(
                    "profile support probes could not fill their fixed count: "
                    + json.dumps({"candidates": len(support_candidates), "failures": support_failures[:8]})[:3000]
                )
            completed_nominal_rollouts += len(support_probes)
            tracker.observe_conditioning_rollouts(
                len(support_probes),
                simulator_transitions=support_transition_cost,
            )
            if profile_enabled:
                assert args.planner_profile_checkpoint is not None
                profile_path = args.planner_profile_checkpoint.expanduser().resolve(strict=True)
                profile_model, profile_normalization, profile_payload = (
                    load_planner_profile_checkpoint(profile_path, device=device)
                )
                synthesis = synthesize_planner_probes(
                    profile_model,
                    profile_normalization,
                    adapter,
                    support_probes,
                    planner_identity=str(planner_identity["logical_sha256"]),
                    planner_id=1,
                    device=device,
                    scene_ids=active_scene_ids,
                    query_batch_size=128,
                )
                profile_probes = {row.scene_id: row for row in synthesis.probes}
                profile_summary = {
                    "checkpoint": str(profile_path),
                    "checkpoint_sha256": file_sha256(profile_path),
                    "checkpoint_best_epoch": profile_payload.get("best_epoch"),
                    "support_count": synthesis.physical_nominal_rollouts,
                    "predicted_query_response_count": (synthesis.predicted_nominal_responses),
                    "support_scene_ids": list(synthesis.support_scene_ids),
                    "support_selection": (
                        "checkpoint_training_summary_bound_support_set"
                        if fixed_support_scene_ids is not None
                        else "outcome_blind_sha256_order_over_the_complete_fixed_world_range"
                    ),
                    "support_training_summary_binding": (
                        support_training_summary_binding
                    ),
                    "support_attempted_scene_ids": support_attempted_scene_ids,
                    "support_failures": support_failures,
                    "attacked_outcomes_used_for_profile": False,
                    "query_responses_are_predictions_not_native_labels": True,
                }
            else:
                if not isinstance(model, SupportConditionedContactFlowWorldModel):
                    raise TypeError("support checkpoint did not construct the support model")
                planner_support_response = torch.as_tensor(
                    np.stack([np.asarray(row.states, dtype=np.float32) for row in support_probes]),
                    dtype=torch.float32,
                )
                support_probes_by_scene = {row.scene_id: row for row in support_probes}
                encoded_support_worlds: list[Tensor] = []
                use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
                with (
                    torch.no_grad(),
                    torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=use_amp,
                    ),
                ):
                    for row in support_probes:
                        bundle = profile_support_bundles[row.scene_id]
                        support_anchor = adapter._anchor(row.scene_id)
                        support_bank = profile_support_banks[row.scene_id]
                        support_scene = structured_scene_from_live_observation(
                            bundle.anchor.observation,
                            device=device,
                            ego_size_m=support_anchor.ego_size_m,
                            attacker_size_m=support_anchor.attacker_size_m,
                        )
                        support_inputs, _support_actor = _world_tensor_inputs(
                            bank=support_bank,
                            scene=support_scene,
                            device=device,
                        )
                        encoded_support_worlds.append(
                            model.encode_support_worlds(
                                designated_actor_indices=torch.tensor(
                                    [support_bank.actor_ids.index(bundle.actor_id)],
                                    dtype=torch.long,
                                    device=device,
                                ),
                                planner_family_id=(
                                    0 if args.planner in ANALYTIC_PLANNERS else 1
                                ),
                                **support_inputs,
                            )[0]
                        )
                planner_support_world_tokens = torch.stack(encoded_support_worlds)
                planner_support_summary = {
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": file_sha256(checkpoint),
                    "checkpoint_best_epoch": checkpoint_payload.get("training_summary", {}).get(
                        "best_epoch"
                    ),
                    "support_count": len(support_probes),
                    "support_scene_ids": [row.scene_id for row in support_probes],
                    "support_selection": (
                        "checkpoint_training_summary_bound_support_set"
                        if fixed_support_scene_ids is not None
                        else "outcome_blind_sha256_order_over_the_complete_fixed_world_range"
                    ),
                    "support_training_summary_binding": (
                        support_training_summary_binding
                    ),
                    "support_attempted_scene_ids": support_attempted_scene_ids,
                    "support_failures": support_failures,
                    "attacked_outcomes_used_for_support": False,
                    "support_responses_paired_with_support_worlds": True,
                    "real_query_planner_probe_is_required_before_screening": False,
                    "real_query_planner_probe_is_used_for_exact_attack_generation": (
                        not args.defer_query_nominal_probe_until_selected
                    ),
                    "real_query_planner_probe_is_deferred_until_native_selection": (
                        args.defer_query_nominal_probe_until_selected
                    ),
                    "query_baseline": ("internal_constant_velocity_then_support_query_prediction"),
                }

        effective_actor_proposals = args.actor_proposals_per_direction
        effective_samples = args.samples_per_actor_mechanism
        effective_candidates_per_direction = 1
        effective_response_risk_aggregation = "expectation"
        declared_planner_family_id = 0 if args.planner in ANALYTIC_PLANNERS else 1
        effective_response_expert_id = declared_planner_family_id
        response_expert_routing: dict[str, Any] = {
            "enabled": False,
            "route": (
                "analytic_response_transformer"
                if declared_planner_family_id == 0
                else "general_learned_response_transformer"
            ),
        }
        if (
            isinstance(model, SupportConditionedContactFlowWorldModel)
            and model.support_config.planner_family_response_experts == 3
        ):
            if planner_support_response is None:
                raise ValueError(
                    "behavior-routed response experts require nominal planner supports"
                )
            response_route = route_g8_response_expert(
                planner_support_response,
                planner_family_id=declared_planner_family_id,
                dt_seconds=model.dynamics.dt_seconds,
                interactive_minimum_mean_jerk_mps3=(
                    args.interactive_response_minimum_mean_jerk_mps3
                ),
                interactive_maximum_mean_jerk_mps3=(
                    args.interactive_response_maximum_mean_jerk_mps3
                ),
                interactive_maximum_mean_yaw_acceleration_radps2=(
                    args.interactive_response_maximum_mean_yaw_acceleration_radps2
                ),
            )
            effective_response_expert_id = response_route.response_expert_id
            response_expert_routing = {
                "enabled": True,
                "route": response_route.route,
                "response_expert_id": response_route.response_expert_id,
                "attacked_outcomes_used_for_routing": False,
                "route_inputs": "fixed_nominal_planner_support_motion_only",
                "mean_absolute_jerk_mps3": (
                    response_route.mean_absolute_jerk_mps3
                ),
                "mean_absolute_yaw_acceleration_radps2": (
                    response_route.mean_absolute_yaw_acceleration_radps2
                ),
                "interactive_minimum_mean_jerk_mps3": (
                    args.interactive_response_minimum_mean_jerk_mps3
                ),
                "interactive_maximum_mean_jerk_mps3": (
                    args.interactive_response_maximum_mean_jerk_mps3
                ),
                "interactive_maximum_mean_yaw_acceleration_radps2": (
                    args.interactive_response_maximum_mean_yaw_acceleration_radps2
                ),
            }
            assert planner_support_summary is not None
            planner_support_summary["response_expert_routing"] = (
                response_expert_routing
            )
        candidate_width_routing: dict[str, Any] = {
            "enabled": False,
            "route": "fixed_candidate_width",
        }
        if args.adaptive_candidate_width:
            if not support_conditioned_enabled or planner_support_response is None:
                raise ValueError(
                    "adaptive candidate width requires fixed nominal planner supports"
                )
            width = route_g8_candidate_width(
                planner_support_response,
                planner_family_id=declared_planner_family_id,
                dt_seconds=model.dynamics.dt_seconds,
                narrow_actor_proposals_per_direction=(
                    args.actor_proposals_per_direction
                ),
                narrow_samples_per_actor_mechanism=(
                    args.samples_per_actor_mechanism
                ),
                wide_actor_proposals_per_direction=(
                    args.wide_actor_proposals_per_direction
                ),
                wide_samples_per_actor_mechanism=(
                    args.wide_samples_per_actor_mechanism
                ),
                learned_maximum_mean_jerk_mps3=(
                    args.learned_wide_maximum_mean_jerk_mps3
                ),
                learned_maximum_mean_yaw_acceleration_radps2=(
                    args.learned_wide_maximum_mean_yaw_acceleration_radps2
                ),
            )
            effective_actor_proposals = width.actor_proposals_per_direction
            effective_samples = width.samples_per_actor_mechanism
            effective_candidates_per_direction = (
                args.stable_learned_candidates_per_direction
                if width.route == "stable_learned_wide_gpu_portfolio"
                else 1
            )
            effective_response_risk_aggregation = (
                args.stable_learned_response_risk_aggregation
                if width.route == "stable_learned_wide_gpu_portfolio"
                else "expectation"
            )
            candidate_width_routing = {
                "enabled": True,
                "attacked_outcomes_used_for_routing": False,
                "route": width.route,
                "use_wide_portfolio": width.use_wide_portfolio,
                "planner_family": "analytic" if args.planner in ANALYTIC_PLANNERS else "learned",
                "mean_absolute_jerk_mps3": width.mean_absolute_jerk_mps3,
                "mean_absolute_yaw_acceleration_radps2": (
                    width.mean_absolute_yaw_acceleration_radps2
                ),
                "learned_maximum_mean_jerk_mps3": (
                    args.learned_wide_maximum_mean_jerk_mps3
                ),
                "learned_maximum_mean_yaw_acceleration_radps2": (
                    args.learned_wide_maximum_mean_yaw_acceleration_radps2
                ),
            }
            assert planner_support_summary is not None
            planner_support_summary["candidate_width_routing"] = (
                candidate_width_routing
            )

        anytime_schedule = _anytime_schedule(
            entries, args.scene_start, args.scene_count, args.anytime_passes
        )
        anytime_current_pass = -1
        anytime_passes_started = 0
        anytime_skipped_unavailable_visits = 0
        anytime_largest_visit_cost = 0
        anytime_unavailable_scene_ids: set[str] = set()
        anytime_stop_reason = "schedule_exhausted"
        pursuit_attempts: dict[str, dict[tuple[str, int], int]] = {}
        for visit_index, (anytime_pass, scene_offset, entry) in enumerate(anytime_schedule):
            if args.closed_loop_pursuit_from_pass >= 0:
                switched = bool(anytime_pass >= args.closed_loop_pursuit_from_pass)
                if switched and not args.closed_loop_pursuit_execution:
                    # Worlds dropped under the learned route's feasibility are
                    # re-opened once: pursuit builds its own actor-direction set.
                    anytime_unavailable_scene_ids.clear()
                args.closed_loop_pursuit_execution = switched
            if (
                not args.native_training_acquisition
                and not args.native_policy_acquisition
                and (
                    len(tracker.discovered_direction_ids) == len(G8_CONTACT_DIRECTIONS)
                    or (
                        _REQUESTED_DIRECTIONS is not None
                        and _REQUESTED_DIRECTIONS <= frozenset(tracker.discovered_direction_ids)
                    )
                )
            ):
                anytime_stop_reason = "all_directions_covered"
                break
            if anytime_pass != anytime_current_pass:
                # Each pass is one deployment sweep with its own exploration budget.
                anytime_current_pass = anytime_pass
                anytime_passes_started += 1
                coverage_exploration_used = 0
            if anytime_pass > 0 and str(entry["scene_id"]) in anytime_unavailable_scene_ids:
                # Feasible edges only shrink as the discovered set grows and replay
                # anchors are deterministic, so an unavailable world stays unavailable.
                anytime_skipped_unavailable_visits += 1
                continue
            if not _anytime_visit_allowed(
                spent=tracker.simulator_transitions,
                budget=args.anytime_transition_budget,
                largest_visit_cost=anytime_largest_visit_cost,
            ):
                anytime_stop_reason = "transition_budget_reserve"
                break
            anytime_visit_start_cost = tracker.simulator_transitions
            pass_seed = _anytime_pass_seed(args.seed, anytime_pass)
            if args.native_policy_acquisition:
                # Each episode reproduces one deployment block: its own
                # discovered set and exploration budget, but no early stop.
                episode = scene_offset // args.native_policy_episode_scenes
                if episode != policy_episode_index:
                    policy_episode_index = episode
                    policy_episode_discovered.clear()
                    coverage_exploration_used = 0
            scene_id = str(entry["scene_id"])
            if (
                args.native_training_acquisition
                and fixed_support_scene_ids is not None
                and scene_id in fixed_support_scene_ids
            ):
                support_worlds_excluded_from_queries.append(scene_id)
                continue
            if profile_enabled and scene_id not in profile_probes:
                continue
            before_conditioning = completed_nominal_rollouts
            intervention_memory_size_before_round = len(
                planner_intervention_records
            )
            try:
                source_actor_id: str | None = None
                probe = source_bundle = None
                prescreen_selected_count: int | None = None
                prescreen_best_score: float | None = None
                actor_execution_bundles: dict[str, Any] = {}
                probe_failures: list[str] = []
                scene_completed_nominal_rollouts = 0
                if support_conditioned_enabled and (
                    scene_id not in profile_source_actor_ids
                    or anytime_pass > 0
                    or args.closed_loop_pursuit_execution
                ):
                    # A revisit must restore the source actor's anchor: the adapter still
                    # holds whichever actor the previous visit selected last.
                    anchor_failures: list[str] = []
                    for candidate_actor_id in _source_actor_candidates(entry, **source_kwargs):
                        try:
                            adapter.select_g10_actor(candidate_actor_id)
                            profile_initial_anchor_attempts += 1
                            coverage = adapter.collect_anchor_contexts_with_coverage(
                                planner, (scene_id,)
                            )
                            if coverage.scene_ids != (scene_id,) or coverage.unavailable_scenes:
                                raise RuntimeError("query anchor warm-up failed")
                            profile_initial_anchor_completions += 1
                            warmup_steps = _anchor_warmup_steps(adapter, scene_id)
                            profile_initial_anchor_simulator_steps += warmup_steps
                            tracker.observe_simulator_transitions(
                                warmup_steps,
                                category="support_query_anchor_warmup",
                            )
                            profile_source_actor_ids[scene_id] = candidate_actor_id
                            break
                        except (RuntimeError, TypeError, ValueError) as error:
                            anchor_failures.append(
                                f"{candidate_actor_id}:{type(error).__name__}:{error}"
                            )
                    if scene_id not in profile_source_actor_ids:
                        raise RuntimeError(
                            "query anchor unavailable: " + " | ".join(anchor_failures)
                        )
                if compressed_query_enabled:
                    source_actor_id = profile_source_actor_ids[scene_id]
                    if profile_enabled:
                        probe = profile_probes[scene_id]
                    source_bundle = profile_support_bundles.get(scene_id)
                    scene_completed_nominal_rollouts = int(source_bundle is not None)
                    source_scenario = _load_source_scenario(entry, **source_kwargs)
                    if support_conditioned_enabled and source_bundle is not None:
                        observation = source_bundle.anchor.observation
                        control_trace = source_bundle.anchor.control_trace
                        bank = build_live_single_probe_actor_bank(
                            observation,
                            control_trace,
                            horizon=model.config.horizon,
                        )
                        assignment_frame = None
                    else:
                        observation = adapter.g8_anchor_observation(scene_id)
                        assignment_frame = probe_frame_from_replayed_actor(
                            source_scenario,
                            source_actor_id,
                            np.asarray(observation.adversary_history[-1], dtype=np.float64),
                        )
                        bank = build_single_probe_actor_bank(
                            source_scenario,
                            assignment_frame,
                            history_steps=model.config.history_steps,
                            horizon=model.config.horizon,
                        )
                else:
                    for candidate_actor_id in _source_actor_candidates(entry, **source_kwargs):
                        nominal_probe_attempts += 1
                        try:
                            probe, source_bundle = _prepare_actor(
                                planner=planner,
                                adapter=adapter,
                                scene_id=scene_id,
                                actor_id=candidate_actor_id,
                            )
                            source_actor_id = candidate_actor_id
                            break
                        except (RuntimeError, TypeError, ValueError) as error:
                            _charge_failed_probe_upper_bound(
                                tracker,
                                adapter,
                                scene_id,
                                horizon=model.config.horizon,
                            )
                            probe_failures.append(
                                f"{candidate_actor_id}:{type(error).__name__}:{error}"
                            )
                            adapter.close()
                            planner, adapter, planner_identity, _scene_index = _open_adapter(
                                device,
                                horizon=model.config.horizon,
                                reactive_traffic=False,
                                planner_key=args.planner,
                                planner_device=torch.device(args.planner_device),
                                view_manifest=runtime_view_manifest,
                            )
                            if _probe_failure_is_actor_invariant(error):
                                break
                    if source_actor_id is None or probe is None or source_bundle is None:
                        raise RuntimeError(
                            "no source-valid actor completed the nominal planner probe: "
                            + " | ".join(probe_failures)
                        )
                    completed_nominal_rollouts += 1
                    tracker.observe_conditioning_rollouts(
                        1,
                        simulator_transitions=_completed_probe_transition_cost(
                            adapter,
                            scene_id,
                            probe,
                        ),
                    )
                    scene_completed_nominal_rollouts = 1
                    observation = source_bundle.anchor.observation
                    control_trace = source_bundle.anchor.control_trace
                    bank = build_live_single_probe_actor_bank(
                        observation, control_trace, horizon=model.config.horizon
                    )
                    assignment_frame = None
                native_anchor = adapter._anchor(scene_id)
                scene = structured_scene_from_live_observation(
                    observation,
                    device=device,
                    ego_size_m=native_anchor.ego_size_m,
                    attacker_size_m=native_anchor.attacker_size_m,
                )
                support_query_uses_exact_response = (
                    support_conditioned_enabled and source_bundle is not None
                )
                support_exact_for_generation = support_query_uses_exact_response
                if support_query_uses_exact_response:
                    probe = support_probes_by_scene[scene_id]
                elif support_conditioned_enabled:
                    assert scene.ego_history_mask is not None
                    query_baseline = constant_velocity_query_baseline(
                        scene.ego_history.to(device=device, dtype=torch.float32),
                        scene.ego_history_mask.to(device),
                        horizon=model.config.horizon,
                        dt_seconds=model.dynamics.dt_seconds,
                    )[0]
                    probe = NominalProbeResult(
                        scene_id=scene_id,
                        states=(query_baseline.detach().float().cpu().numpy().astype(np.float64)),
                        simulator_rollout_executed=False,
                        metadata={
                            "source": "support_conditioned_constant_velocity_query_baseline",
                            "query_planner_rollout_executed": False,
                            "attacked_outcomes_used": False,
                        },
                    )
                if probe is None:
                    raise AssertionError("world encoding requires a query baseline")
                use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
                with (
                    torch.no_grad(),
                    torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=use_amp,
                    ),
                ):
                    context, actor_size_m, interaction_world_token = _encode_world(
                        model,
                        bank=bank,
                        scene=scene,
                        planner_probe=np.asarray(probe.states, dtype=np.float32),
                        planner_support_response=planner_support_response,
                        planner_support_world_tokens=planner_support_world_tokens,
                        planner_intervention_memory=_stack_intervention_records(
                            planner_intervention_records, device=device
                        ),
                        device=device,
                        force_exact_planner_probe=support_query_uses_exact_response,
                        planner_family_id=effective_response_expert_id,
                        query_designated_actor_index=bank.actor_ids.index(
                            source_actor_id
                        ),
                    )
                if support_conditioned_enabled and not support_query_uses_exact_response:
                    probe = NominalProbeResult(
                        scene_id=scene_id,
                        states=(
                            context.planner_probe[0]
                            .detach()
                            .float()
                            .cpu()
                            .numpy()
                            .astype(np.float64)
                        ),
                        simulator_rollout_executed=False,
                        metadata={
                            "source": "support_conditioned_query_response_prediction",
                            "query_planner_rollout_executed": False,
                            "predictions_used_as_native_labels": False,
                        },
                    )
                if compressed_query_enabled and not support_query_uses_exact_response:
                    assignment_scene = source_scenario
                    assert assignment_frame is not None
                else:
                    assignment_scene, assignment_frame = actor_bank_assignment_scenario(
                        bank,
                        ego_size_m=(control_trace.ego.length, control_trace.ego.width),
                    )
                discovered_before = (
                    frozenset()
                    if args.native_training_acquisition
                    else frozenset(policy_episode_discovered)
                    if args.native_policy_acquisition
                    else tracker.discovered_direction_ids
                )
                if _REQUESTED_DIRECTIONS is not None:
                    # Prompt demo: only the requested directions count as missing.
                    discovered_before = frozenset(discovered_before) | (
                        frozenset(range(len(G8_CONTACT_DIRECTIONS))) - _REQUESTED_DIRECTIONS
                    )
                _FALLBACK_STATE["scene_id"] = scene_id; _FALLBACK_STATE["pass"] = int(anytime_pass)
                base_edges, assignment_rows = _assigned_feasible_edges(
                    assignment_scene=assignment_scene,
                    assignment_frame=assignment_frame,
                    planner_response=np.asarray(probe.states, dtype=np.float64),
                    model=model,
                    bank=bank,
                    context=context,
                    discovered=discovered_before,
                    actor_proposals_per_direction=effective_actor_proposals,
                    closed_loop_pursuit=args.closed_loop_pursuit_execution,
                    drivable_sdf=scene.drivable_sdf,
                    actor_size_m=actor_size_m,
                )
                if not base_edges:
                    raise RuntimeError("no dynamically feasible actor-direction edges remain")
                prescreen_applies = args.prescreen_predicted_coverage_game != "off" and (
                    support_conditioned_enabled
                    and args.execute_attacks
                    and source_bundle is None
                    and not args.defer_query_nominal_probe_until_selected
                    and not actor_conditioned_controls
                )
                if prescreen_applies:
                    prescreen_selected_count, prescreen_best_score = (
                        _predicted_prescreen_selection(
                            model,
                            context,
                            base_edges=base_edges,
                            scene=scene,
                            actor_size_m=actor_size_m,
                            adapter=adapter,
                            discovered=discovered_before,
                            device=device,
                            use_amp=use_amp,
                            samples=effective_samples,
                            flow_steps=args.flow_steps,
                            seed=_edge_seed(pass_seed + PRESCREEN_SEED_STRIDE, scene_id),
                            quasi_random=args.quasi_random_flow_noise,
                            hybrid=args.hybrid_flow_noise,
                            direction_posterior=direction_posterior,
                            parallel_slots=args.parallel_attacks_per_round,
                            minimum_score=args.minimum_coverage_game_score,
                            exploration_slots=min(
                                args.coverage_exploration_slots_per_round,
                                max(
                                    0,
                                    args.coverage_exploration_budget
                                    - coverage_exploration_used,
                                ),
                            ),
                            exploration_uncertainty_weight=(
                                args.coverage_exploration_uncertainty_weight
                            ),
                            minimum_exploration_score=args.minimum_coverage_exploration_score,
                            collision_confidence_exponent=args.collision_confidence_exponent,
                            maximum_candidates_per_direction=(
                                effective_candidates_per_direction
                            ),
                            preserve_generated_direction_contract=(
                                args.preserve_generated_direction_contract
                            ),
                        )
                    )
                    if (
                        args.prescreen_predicted_coverage_game == "enforce"
                        and prescreen_selected_count == 0
                    ):
                        # Nothing cleared the opportunity cost under an optimistic
                        # mask, so the exact matched control would have bought a
                        # world the coverage game then declines.
                        prescreen_skipped.append(
                            {
                                "scene_id": scene_id,
                                "world_index": args.scene_start + scene_offset,
                                "anytime_pass": anytime_pass,
                                "missing_direction_ids_before_round": sorted(
                                    set(range(8)) - set(discovered_before)
                                ),
                                "feasible_edge_count": len(base_edges),
                                "prescreen_best_score": prescreen_best_score,
                            }
                        )
                        continue
                if (
                    support_conditioned_enabled
                    and args.execute_attacks
                    and source_bundle is None
                    and not args.defer_query_nominal_probe_until_selected
                    and not actor_conditioned_controls
                ):
                    assert source_actor_id is not None
                    if (scene_id, str(source_actor_id)) in nominal_control_failed_pairs:
                        raise RuntimeError(
                            "source nominal control already failed in this run; not retried"
                        )
                    nominal_probe_attempts += 1
                    adapter.select_g10_actor(source_actor_id)
                    coverage = adapter.collect_anchor_contexts_with_coverage(planner, (scene_id,))
                    if coverage.scene_ids != (scene_id,) or coverage.unavailable_scenes:
                        raise RuntimeError(
                            "selected support-query world could not restore its source anchor"
                        )
                    try:
                        with _nominal_control_attempts(adapter, nominal_control_attempts):
                            actual_probe = adapter.materialize_matched_control(planner, scene_id)
                    except (RuntimeError, TypeError, ValueError):
                        if args.fail_fast_nominal_controls:
                            nominal_control_failed_pairs.add((scene_id, str(source_actor_id)))
                        _charge_failed_probe_upper_bound(
                            tracker,
                            adapter,
                            scene_id,
                            horizon=model.config.horizon,
                            attempts=nominal_control_attempts,
                        )
                        raise
                    source_bundle = adapter.g10_anchor_bundle(scene_id)
                    completed_nominal_rollouts += 1
                    tracker.observe_conditioning_rollouts(
                        1,
                        simulator_transitions=_completed_probe_transition_cost(
                            adapter,
                            scene_id,
                            actual_probe,
                        ),
                    )
                    scene_completed_nominal_rollouts = 1
                    probe_failures.append(
                        "support_query_screen_then_exact_execution:"
                        f"mean_abs_state_delta={float(np.mean(np.abs(np.asarray(actual_probe.states) - np.asarray(probe.states)))):.6f}"
                    )
                    probe = actual_probe
                    support_exact_for_generation = True
                    observation = source_bundle.anchor.observation
                    control_trace = source_bundle.anchor.control_trace
                    bank = build_live_single_probe_actor_bank(
                        observation,
                        control_trace,
                        horizon=model.config.horizon,
                    )
                    native_anchor = adapter._anchor(scene_id)
                    scene = structured_scene_from_live_observation(
                        observation,
                        device=device,
                        ego_size_m=native_anchor.ego_size_m,
                        attacker_size_m=native_anchor.attacker_size_m,
                    )
                    assignment_scene, assignment_frame = actor_bank_assignment_scenario(
                        bank,
                        ego_size_m=(
                            control_trace.ego.length,
                            control_trace.ego.width,
                        ),
                    )
                    with (
                        torch.no_grad(),
                        torch.autocast(
                            device_type=device.type,
                            dtype=torch.bfloat16,
                            enabled=use_amp,
                        ),
                    ):
                        context, actor_size_m, interaction_world_token = _encode_world(
                            model,
                            bank=bank,
                            scene=scene,
                            planner_probe=np.asarray(probe.states, dtype=np.float32),
                            planner_support_response=planner_support_response,
                            planner_support_world_tokens=planner_support_world_tokens,
                            planner_intervention_memory=_stack_intervention_records(
                                planner_intervention_records, device=device
                            ),
                            device=device,
                            force_exact_planner_probe=True,
                            planner_family_id=effective_response_expert_id,
                            query_designated_actor_index=bank.actor_ids.index(
                                source_actor_id
                            ),
                        )
                    _FALLBACK_STATE["scene_id"] = scene_id; _FALLBACK_STATE["pass"] = int(anytime_pass)
                    base_edges, assignment_rows = _assigned_feasible_edges(
                        assignment_scene=assignment_scene,
                        assignment_frame=assignment_frame,
                        planner_response=np.asarray(probe.states, dtype=np.float64),
                        model=model,
                        bank=bank,
                        context=context,
                        discovered=discovered_before,
                        actor_proposals_per_direction=effective_actor_proposals,
                        closed_loop_pursuit=args.closed_loop_pursuit_execution,
                        drivable_sdf=scene.drivable_sdf,
                        actor_size_m=actor_size_m,
                    )
                    if not base_edges:
                        raise RuntimeError(
                            "exact planner response leaves no feasible actor-direction edges"
                        )
                actor_indices = torch.tensor(
                    [[edge["actor_index"] for edge in base_edges]],
                    dtype=torch.long,
                    device=device,
                )
                direction_ids = torch.tensor(
                    [[edge["generated_direction_id"] for edge in base_edges]],
                    dtype=torch.long,
                    device=device,
                )
                mechanism_ids = torch.tensor(
                    [[edge["mechanism_id"] for edge in base_edges]],
                    dtype=torch.long,
                    device=device,
                )
                contact_steps = torch.tensor(
                    [[edge["contact_step"] for edge in base_edges]],
                    dtype=torch.long,
                    device=device,
                )
                edge_mask = torch.ones(1, len(base_edges), dtype=torch.bool, device=device)
                generator = torch.Generator(device=device).manual_seed(
                    _edge_seed(pass_seed, scene_id)
                )
                iid_sample_count = (
                    effective_samples // 2 if args.hybrid_flow_noise else 0
                )
                quasi_sample_count = (
                    effective_samples - iid_sample_count
                    if args.hybrid_flow_noise
                    else effective_samples
                )
                quasi_noise = (
                    g8_sobol_normal_noise(
                        quasi_sample_count,
                        len(base_edges),
                        model.config.primitive_dim,
                        seed=_edge_seed(pass_seed, scene_id),
                        device=device,
                        dtype=context.world_token.dtype,
                    )
                    if args.quasi_random_flow_noise or args.hybrid_flow_noise
                    else None
                )
                with (
                    torch.no_grad(),
                    torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=use_amp,
                    ),
                ):
                    portfolios: list[AmortizedContactPortfolio] = []
                    base_portfolios: list[AmortizedContactPortfolio] = []
                    policy_steps: list[NativePolicyStep] = []
                    policy_generator = (
                        torch.Generator(device=device).manual_seed(
                            _edge_seed(args.seed + 1_000_003, scene_id)
                        )
                        if args.native_policy_acquisition
                        else None
                    )
                    for sample_index in range(effective_samples):
                        generation_kwargs = {
                            "actor_indices": actor_indices,
                            "direction_ids": direction_ids,
                            "mechanism_ids": mechanism_ids,
                            "contact_steps": contact_steps,
                            "edge_mask": edge_mask,
                            "ego_size_m": scene.ego_size_m.to(
                                device=device, dtype=torch.float32
                            ),
                            "actor_size_m": actor_size_m,
                            "steps": args.flow_steps,
                            "generator": generator,
                            "initial_noise": (
                                None
                                if quasi_noise is None
                                or (
                                    args.hybrid_flow_noise
                                    and sample_index < iid_sample_count
                                )
                                else quasi_noise[
                                    sample_index - iid_sample_count
                                ][None]
                            ),
                        }
                        if args.native_training_acquisition:
                            assert isinstance(
                                model, SupportConditionedContactFlowWorldModel
                            )
                            base_draw, refinement = (
                                model.generate_with_planner_adaptive_refinement(
                                    context, **generation_kwargs
                                )
                            )
                            draw = refinement.portfolio
                            base_portfolios.append(base_draw)
                        elif args.native_policy_acquisition:
                            assert isinstance(
                                model, SupportConditionedContactFlowWorldModel
                            )
                            _policy_base, policy_refinement, policy_step = (
                                model.generate_with_native_policy(
                                    context,
                                    **generation_kwargs,
                                    policy_sample=True,
                                    policy_generator=policy_generator,
                                )
                            )
                            if policy_step is None:
                                raise AssertionError("native policy acquisition lacks a step")
                            draw = policy_refinement.portfolio
                            policy_steps.append(policy_step)
                        else:
                            draw = model.generate(context, **generation_kwargs)
                            if os.environ.get("WF_GENERATED_PARAMETER_ABLATION", "") == "random":
                                draw = _random_parameter_portfolio(
                                    model, context, draw, generation_kwargs,
                                    key=f"{args.seed}:{scene_id}:{anytime_pass}:{sample_index}",
                                )
                            elif os.environ.get("WF_GENERATED_PARAMETER_ABLATION", ""):
                                raise ValueError("unknown WF_GENERATED_PARAMETER_ABLATION")
                        portfolios.append(draw)
                    portfolio = AmortizedContactPortfolio(
                        parameters=torch.cat([draw.parameters for draw in portfolios], dim=1),
                        control_logits=torch.cat(
                            [draw.control_logits for draw in portfolios], dim=1
                        ),
                        trajectories=torch.cat([draw.trajectories for draw in portfolios], dim=1),
                        edge_condition=torch.cat(
                            [draw.edge_condition for draw in portfolios], dim=1
                        ),
                    )
                    base_parameters = (
                        torch.cat(
                            [draw.parameters for draw in base_portfolios], dim=1
                        )
                        if args.native_training_acquisition
                        else portfolio.parameters
                    )
                edges = [
                    {**edge, "sample_index": sample_index}
                    for sample_index in range(effective_samples)
                    for edge in base_edges
                ]
                generated_candidates += len(edges)
                repeat = effective_samples
                expanded_actor_indices = actor_indices.repeat(1, repeat)
                expanded_direction_ids = direction_ids.repeat(1, repeat)
                expanded_contact_steps = contact_steps.repeat(1, repeat)
                expanded_edge_mask = edge_mask.repeat(1, repeat)
                guidance = None
                guidance_conjunct_diagnostics = None
                pre_guidance_trajectories = portfolio.trajectories
                if args.response_guidance_steps > 0:
                    active = torch.nonzero(expanded_edge_mask, as_tuple=False)
                    rows_index, slots_index = active[:, 0], active[:, 1]
                    selected_actor = expanded_actor_indices[rows_index, slots_index]
                    edge_context = model.as_g8_edge_context(
                        context,
                        portfolio.edge_condition,
                        expanded_actor_indices,
                        expanded_edge_mask,
                    )
                    selected_ego_size = scene.ego_size_m.to(
                        device=device, dtype=torch.float32
                    ).index_select(0, rows_index)
                    selected_actor_size = actor_size_m[rows_index, selected_actor]
                    guidance, guidance_conjunct_diagnostics = _timed("network", _probe_refine_g8_flow_candidates)(
                        model,  # type: ignore[arg-type]
                        edge_context,
                        portfolio.trajectories[rows_index, slots_index][:, None],
                        expanded_direction_ids[rows_index, slots_index][:, None],
                        ego_size_m=selected_ego_size,
                        attacker_size_m=selected_actor_size,
                        target_contact_steps=(
                            expanded_contact_steps[rows_index, slots_index][:, None]
                        ),
                        config=G8GuidanceConfig(
                            steps=args.response_guidance_steps,
                            learning_rate=0.08,
                            maximum_control_logit_residual=5.0,
                            collision_weight=2.0,
                            target_contact_weight=32.0,
                            target_position_weight=8.0,
                            direction_weight=20.0,
                            pretarget_collision_weight=12.0,
                            road_weight=64.0,
                            flow_prior_weight=0.005,
                            response_source="learned",
                            optimization_start="flow",
                            response_risk_aggregation=(
                                effective_response_risk_aggregation
                            ),
                            response_risk_temperature=(
                                args.response_risk_temperature
                            ),
                            require_direction_non_decreasing=bool(args.direction_guard),
                            parametric_aim_point=bool(args.parametric_aim_point),
                            allow_direction_consistent_early_contact=bool(
                                args.direction_consistent_early_contact
                            ),
                            attack_minimum_turning_radius_m=(
                                G8_ATTACK_MINIMUM_TURNING_RADIUS_M
                                if args.curvature_consistent_dynamics
                                else None
                            ),
                        ),
                    )
                    guided_trajectories = portfolio.trajectories.clone()
                    guided_trajectories[rows_index, slots_index] = guidance.candidates[:, 0]
                    portfolio = AmortizedContactPortfolio(
                        parameters=portfolio.parameters,
                        control_logits=portfolio.control_logits,
                        trajectories=guided_trajectories,
                        edge_condition=portfolio.edge_condition,
                    )
                with (
                    torch.no_grad(),
                    torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=use_amp,
                    ),
                ):
                    predictions = model.predict_outcomes(
                        context,
                        portfolio,
                        actor_indices=expanded_actor_indices,
                        edge_mask=expanded_edge_mask,
                        ego_size_m=scene.ego_size_m.to(device=device, dtype=torch.float32),
                        actor_size_m=actor_size_m,
                    )

                recorded_third_party_distance = recorded_future_third_party_min_distance(
                    portfolio.trajectories,
                    expanded_edge_mask[..., None].expand(-1, -1, model.config.horizon),
                    expanded_actor_indices,
                    context.actor_nominal_future,
                    context.actor_nominal_future_mask,
                )[0]
                recorded_third_party_clear = (
                    recorded_third_party_distance >= adapter.minimum_third_party_center_distance_m
                )
                hard_mask = torch.zeros(len(edges), dtype=torch.bool, device=device)
                guard_rows: list[dict[str, Any]] = [
                    {
                        "recorded_replay_third_party_admitted": bool(
                            recorded_third_party_clear[index].item()
                        ),
                        "minimum_recorded_replay_third_party_center_distance_m": float(
                            recorded_third_party_distance[index].float().item()
                        )
                        if math.isfinite(float(recorded_third_party_distance[index].float().item()))
                        else None,
                    }
                    for index in range(len(edges))
                ]
                guard_failures: list[dict[str, str]] = []
                # Closed-loop pursuit commands are only known after execution; the
                # complete hard guard is applied to them then, so the open-loop
                # pre-screen (and its charged per-actor warm-ups) is skipped.
                for actor_id in (
                    ()
                    if args.closed_loop_pursuit_execution
                    else dict.fromkeys(edge["actor_id"] for edge in edges)
                ):
                    indices = [
                        index
                        for index, edge in enumerate(edges)
                        if edge["actor_id"] == actor_id
                        and bool(recorded_third_party_clear[index].item())
                    ]
                    if not indices:
                        continue
                    try:
                        adapter.select_g10_actor(actor_id)
                        coverage = adapter.collect_anchor_contexts_with_coverage(
                            planner, (scene_id,)
                        )
                        anchor_warmup_resets += 1
                        if coverage.scene_ids != (scene_id,) or coverage.unavailable_scenes:
                            raise RuntimeError("actor anchor warm-up failed")
                        tracker.observe_simulator_transitions(
                            _anchor_warmup_steps(adapter, scene_id),
                            category="hard_guard_anchor_warmup",
                        )
                        if source_bundle is not None:
                            adapter.install_g10_shared_nominal_control(source_bundle)
                        admissibility = adapter.physical_attack_admissibility(
                            scene_id, portfolio.trajectories[0, indices]
                        )
                        hard_mask[indices] = (
                            admissibility.valid & recorded_third_party_clear[indices]
                        )
                        for local_index, edge_index in enumerate(indices):
                            guard_rows[edge_index].update(
                                {
                                    "hard_guard_admitted": bool(hard_mask[edge_index].item()),
                                    "kinematic_admitted": bool(
                                        admissibility.kinematic[local_index].item()
                                    ),
                                    "road_admitted": bool(admissibility.onroad[local_index].item()),
                                    "third_party_admitted": bool(
                                        admissibility.third_party_clear[local_index].item()
                                        and recorded_third_party_clear[edge_index].item()
                                    ),
                                    "anchor_constant_velocity_third_party_admitted": bool(
                                        admissibility.third_party_clear[local_index].item()
                                    ),
                                    "minimum_road_clearance_m": float(
                                        admissibility.minimum_road_clearance_m[local_index]
                                        .float()
                                        .item()
                                    ),
                                    "minimum_third_party_center_distance_m": float(
                                        min(
                                            admissibility.minimum_third_party_center_distance_m[
                                                local_index
                                            ]
                                            .float()
                                            .item(),
                                            recorded_third_party_distance[edge_index]
                                            .float()
                                            .item(),
                                        )
                                    ),
                                }
                            )
                    except (RuntimeError, TypeError, ValueError) as error:
                        guard_failures.append(
                            {
                                "actor_id": actor_id,
                                "error_type": type(error).__name__,
                                "message": str(error),
                            }
                        )
                hard_guard_admitted += int(hard_mask.sum().item())
                flat_predictions = {name: values[0] for name, values in predictions.items()}
                if direction_posterior is not None:
                    flat_predictions["direction_probability"] = (
                        direction_posterior.calibrate(
                            flat_predictions["direction_probability"],
                            expanded_direction_ids[0],
                        )
                    )
                generated_training_candidates: list[dict[str, Any]] = []
                if args.native_training_acquisition:
                    for edge_index, edge in enumerate(edges):
                        commanded = (
                            portfolio.trajectories[0, edge_index]
                            .detach()
                            .float()
                            .cpu()
                            .numpy()
                            .astype(np.float64)
                        )
                        commanded_sha256 = hashlib.sha256(
                            commanded.tobytes(order="C")
                        ).hexdigest()
                        generated_training_candidates.append(
                            {
                                "candidate_id": (
                                    f"onpolicy:{scene_id}:e{edge_index}:"
                                    f"{commanded_sha256[:16]}"
                                ),
                                "edge_index": edge_index,
                                "actor_id": edge["actor_id"],
                                "actor_index": edge["actor_index"],
                                "generated_direction_id": edge[
                                    "generated_direction_id"
                                ],
                                "mechanism_id": edge["mechanism_id"],
                                "contact_step": edge["contact_step"],
                                "sample_index": edge["sample_index"],
                                "base_motion_primitive_parameters": (
                                    base_parameters[0, edge_index]
                                    .detach()
                                    .float()
                                    .cpu()
                                    .tolist()
                                ),
                                "refined_motion_primitive_parameters": (
                                    portfolio.parameters[0, edge_index]
                                    .detach()
                                    .float()
                                    .cpu()
                                    .tolist()
                                ),
                                "commanded_states": commanded.tolist(),
                                "commanded_states_sha256": commanded_sha256,
                                "hard_guard_admitted": bool(
                                    hard_mask[edge_index].item()
                                ),
                                "selected_for_execution": False,
                                "selector_target_direction_id": None,
                            }
                        )
                        if args.guided_native_response_acquisition:
                            if guidance is None:
                                raise AssertionError('guided capture lacks guidance result')
                            generated_training_candidates[-1].update(guided_candidate_binding(
                                pre_guidance_trajectories[0, edge_index].detach().float().cpu().numpy(),
                                commanded, bool(guidance.accepted[edge_index, 0].item()),
                            ))
                if __import__("os").environ.get("WF_CANDIDATE_DUMP"):
                    # Observation-only per-candidate dump (default off); does not affect selection.
                    from worldflowtest.g8.runtime import g8_native_portfolio_score_matrix as _dump_matrix
                    _dump_scores = _dump_matrix(flat_predictions).detach().float().cpu().tolist()
                    with open(__import__("os").environ["WF_CANDIDATE_DUMP"], "a", encoding="utf-8") as _dump_file:
                        _dump_file.write(json.dumps({
                            "scene_id": scene_id, "anytime_pass": anytime_pass,
                            "discovered_before": sorted(int(v) for v in discovered_before),
                            "candidates": [{
                                "actor_id": edge["actor_id"],
                                "generated_direction_id": int(edge["generated_direction_id"]),
                                "target_direction_id": int(expanded_direction_ids[0][index].item()),
                                "contact_step": int(edge["contact_step"]),
                                "mechanism_id": int(edge["mechanism_id"]),
                                "guard": guard_rows[index],
                                "hard": bool(hard_mask[index].item()),
                                "score": _dump_scores[index],
                                "direction_probability": flat_predictions["direction_probability"][index].detach().float().cpu().tolist(),
                                "collision_probability": float(flat_predictions["collision_probability"][index].item()),
                                "validity_probability": float(flat_predictions["validity_probability"][index].item()),
                                "offroad_probability": float(flat_predictions["offroad_probability"][index].item()),
                                "ttc_mean_s": float(flat_predictions["ttc_mean_s"][index].item()),
                            } for index, edge in enumerate(edges)],
                        }) + "\n")
                scheduler_feature_matrix = None
                if args.closed_loop_pursuit_execution and (
                    _SCHEDULER_STATE["record_features"] or _SCHEDULER_STATE["scheduler"] is not None
                ):
                    scheduler_feature_matrix = scheduler_features(
                        edges, flat_predictions, portfolio.parameters[0]
                    )
                selection = (
                    select_learned_per_direction_portfolio(
                        edges,
                        discovered_before,
                        pursuit_attempts.setdefault(scene_id, {}),
                        _SCHEDULER_STATE["scheduler"].outcome_probabilities(scheduler_feature_matrix),
                        parallel_slots=args.parallel_attacks_per_round,
                        device=device,
                    )
                    if _SCHEDULER_STATE["scheduler"] is not None and anytime_pass < _SCHEDULER_STATE["until_pass"] and _SCHEDULER_STATE["per_direction"]
                    else select_learned_closed_loop_portfolio(
                        edges,
                        discovered_before,
                        pursuit_attempts.setdefault(scene_id, {}),
                        _SCHEDULER_STATE["scheduler"].outcome_probabilities(scheduler_feature_matrix),
                        parallel_slots=args.parallel_attacks_per_round,
                        minimum_gain=_SCHEDULER_STATE["minimum_gain"],
                        relative_gain=_SCHEDULER_STATE["relative_gain"],
                        uncertainty=(
                            _SCHEDULER_STATE["scheduler"].outcome_probability_members(scheduler_feature_matrix).std(axis=0)
                            if _SCHEDULER_STATE["exploration_weight"] > 0.0
                            else None
                        ),
                        exploration_weight=_SCHEDULER_STATE["exploration_weight"],
                        device=device,
                    )
                    if _SCHEDULER_STATE["scheduler"] is not None and anytime_pass < _SCHEDULER_STATE["until_pass"]
                    else select_closed_loop_pursuit_portfolio(
                        edges,
                        discovered_before,
                        pursuit_attempts.setdefault(scene_id, {}),
                        pass_index=anytime_pass,
                        samples_per_edge=effective_samples,
                        parallel_slots=args.parallel_attacks_per_round,
                        device=device,
                    )
                ) if args.closed_loop_pursuit_execution else select_g8_native_portfolio(
                    flat_predictions,
                    _attempt_capped_mask(hard_mask, edges, scene_id),
                    discovered_before,
                    parallel_slots=args.parallel_attacks_per_round,
                    minimum_score=args.minimum_coverage_game_score,
                    exploration_slots=min(
                        args.coverage_exploration_slots_per_round,
                        max(
                            0,
                            args.coverage_exploration_budget - coverage_exploration_used,
                        ),
                    ),
                    exploration_uncertainty_weight=(args.coverage_exploration_uncertainty_weight),
                    minimum_exploration_score=(args.minimum_coverage_exploration_score),
                    collision_confidence_exponent=(
                        args.collision_confidence_exponent
                    ),
                    candidate_target_directions=(
                        expanded_direction_ids[0]
                        if args.preserve_generated_direction_contract
                        else None
                    ),
                    maximum_candidates_per_direction=(
                        effective_candidates_per_direction
                    ),
                    exploration_requires_argmax_consistency=bool(args.exploration_argmax_consistency),
                    candidate_diversity_groups=torch.as_tensor(
                        [
                            edge["actor_index"] * 2 + edge["mechanism_id"]
                            for edge in edges
                        ],
                        dtype=torch.long,
                        device=device,
                    ),
                )
                coverage_exploration_used += sum(
                    source == "uncertainty_optimistic_exploration"
                    for source in selection.selection_sources
                )
                if (
                    (
                        profile_enabled
                        or args.defer_query_nominal_probe_until_selected
                    )
                    and args.execute_attacks
                    and selection.candidate_indices.numel()
                    and source_bundle is None
                    and not actor_conditioned_controls
                ):
                    assert source_actor_id is not None
                    if (scene_id, str(source_actor_id)) in nominal_control_failed_pairs:
                        raise RuntimeError(
                            "source nominal control already failed in this run; not retried"
                        )
                    nominal_probe_attempts += 1
                    adapter.select_g10_actor(source_actor_id)
                    coverage = adapter.collect_anchor_contexts_with_coverage(planner, (scene_id,))
                    if coverage.scene_ids != (scene_id,) or coverage.unavailable_scenes:
                        raise RuntimeError(
                            "selected profiled world could not restore its source anchor"
                        )
                    try:
                        with _nominal_control_attempts(adapter, nominal_control_attempts):
                            actual_probe = adapter.materialize_matched_control(planner, scene_id)
                    except (RuntimeError, TypeError, ValueError):
                        if args.fail_fast_nominal_controls:
                            nominal_control_failed_pairs.add((scene_id, str(source_actor_id)))
                        _charge_failed_probe_upper_bound(
                            tracker,
                            adapter,
                            scene_id,
                            horizon=model.config.horizon,
                            attempts=nominal_control_attempts,
                        )
                        raise
                    source_bundle = adapter.g10_anchor_bundle(scene_id)
                    completed_nominal_rollouts += 1
                    tracker.observe_conditioning_rollouts(
                        1,
                        simulator_transitions=_completed_probe_transition_cost(
                            adapter,
                            scene_id,
                            actual_probe,
                        ),
                    )
                    scene_completed_nominal_rollouts = 1
                    probe_failures.append(
                        "predicted_query_then_native_control_for_attribution:"
                        f"mean_abs_state_delta={float(np.mean(np.abs(np.asarray(actual_probe.states) - np.asarray(probe.states)))):.6f}"
                    )
                if (
                    actor_conditioned_controls
                    and args.execute_attacks
                    and selection.candidate_indices.numel()
                ):
                    selected_actor_ids = tuple(
                        dict.fromkeys(
                            edges[index]["actor_id"]
                            for index in selection.candidate_indices.tolist()
                        )
                    )
                    closed_loop_actor_failures: list[str] = []
                    for actor_id in selected_actor_ids:
                        try:
                            if (scene_id, str(actor_id)) in nominal_control_failed_pairs:
                                raise RuntimeError(
                                    "actor nominal control already failed in this run; not retried"
                                )
                            nominal_probe_attempts += 1
                            adapter.select_g10_actor(actor_id)
                            coverage = adapter.collect_anchor_contexts_with_coverage(
                                planner, (scene_id,)
                            )
                            anchor_warmup_resets += 1
                            if (
                                coverage.scene_ids != (scene_id,)
                                or coverage.unavailable_scenes
                            ):
                                reason = "; ".join(
                                    f"{item.stage}:{item.error_type}:{item.message}"
                                    for item in coverage.unavailable_scenes
                                )
                                if args.closed_loop_pursuit_execution:
                                    _charge_failed_probe_upper_bound(
                                        tracker,
                                        adapter,
                                        scene_id,
                                        horizon=model.config.horizon,
                                        attempts=nominal_control_attempts,
                                    )
                                raise RuntimeError(
                                    "selected actor-specific anchor could not be restored"
                                    + (f": {reason}" if reason else "")
                                )
                            try:
                                with _nominal_control_attempts(adapter, nominal_control_attempts):
                                    actor_probe = adapter.materialize_matched_control(
                                        planner, scene_id
                                    )
                            except (RuntimeError, TypeError, ValueError):
                                if args.fail_fast_nominal_controls:
                                    nominal_control_failed_pairs.add((scene_id, str(actor_id)))
                                _charge_failed_probe_upper_bound(
                                    tracker,
                                    adapter,
                                    scene_id,
                                    horizon=model.config.horizon,
                                    attempts=nominal_control_attempts,
                                )
                                raise
                            actor_bundle = adapter.g10_anchor_bundle(scene_id)
                            if actor_bundle.actor_id != actor_id:
                                raise RuntimeError(
                                    "actor-conditioned control used a different actor"
                                )
                        except (RuntimeError, TypeError, ValueError) as actor_error:
                            if not args.closed_loop_pursuit_execution:
                                raise
                            # One unrestorable pursuit actor must not abandon the world;
                            # count the attempt so the next pass rotates to another actor.
                            closed_loop_actor_failures.append(
                                f"{actor_id}:{type(actor_error).__name__}:{actor_error}"
                            )
                            failed_attempts = pursuit_attempts.setdefault(scene_id, {})
                            for index, direction in zip(
                                selection.candidate_indices.tolist(),
                                selection.target_directions.tolist(),
                                strict=True,
                            ):
                                if edges[index]["actor_id"] == actor_id:
                                    key = (str(actor_id), int(direction))
                                    failed_attempts[key] = failed_attempts.get(key, 0) + 1
                            continue
                        actor_execution_bundles[actor_id] = actor_bundle
                        completed_nominal_rollouts += 1
                        actor_conditioned_nominal_rollouts += 1
                        scene_completed_nominal_rollouts += 1
                        tracker.observe_conditioning_rollouts(
                            1,
                            simulator_transitions=_completed_probe_transition_cost(
                                adapter, scene_id, actor_probe
                            ),
                        )
                    probe_failures.append(
                        "actor_conditioned_controls_materialized_after_selection:"
                        f"actors={','.join(actor_execution_bundles)}"
                    )
                    if closed_loop_actor_failures:
                        probe_failures.append(
                            "closed_loop_pursuit_actor_failures:"
                            + " | ".join(closed_loop_actor_failures)
                        )
                tasks: list[_NativeWorkerTask] = []
                selected_candidates: list[dict[str, Any]] = []
                for edge_index, target_direction_id, score, selection_source in zip(
                    selection.candidate_indices.tolist(),
                    selection.target_directions.tolist(),
                    selection.scores.tolist(),
                    selection.selection_sources,
                    strict=True,
                ):
                    edge = edges[edge_index]
                    if (
                        args.closed_loop_pursuit_execution
                        and actor_conditioned_controls
                        and args.execute_attacks
                        and edge["actor_id"] not in actor_execution_bundles
                    ):
                        continue
                    if str(edge["actor_id"]) in _non_vehicle_track_ids(runtime_view_manifest, scene_id):
                        NON_VEHICLE_ATTACKERS_SKIPPED.append(
                            {"scene_id": str(scene_id), "actor_id": str(edge["actor_id"]), "pass": int(anytime_pass)}
                        )
                        continue
                    request = _candidate_request(
                        scene_id=scene_id,
                        actor_id=edge["actor_id"],
                        generated_direction_id=edge["generated_direction_id"],
                        target_direction_id=target_direction_id,
                        mechanism_id=edge["mechanism_id"],
                        states=portfolio.trajectories[0, edge_index],
                        predictions=predictions,
                        slot=edge_index,
                    )
                    if args.native_training_acquisition:
                        generated_training_candidates[edge_index].update(
                            {
                                "candidate_id": request.candidate_id,
                                "selected_for_execution": True,
                                "selector_target_direction_id": target_direction_id,
                            }
                        )
                    if args.execute_attacks:
                        execution_bundle = (
                            actor_execution_bundles.get(edge["actor_id"])
                            if actor_conditioned_controls
                            else source_bundle
                        )
                        if execution_bundle is None:
                            raise AssertionError(
                                "native attacks require matched-control attribution"
                            )
                        tasks.append(
                            _NativeWorkerTask(
                                request=request,
                                anchor_bundle=execution_bundle,
                                capture_trace=(
                                    args.native_training_acquisition
                                    or args.record_attacked_traces
                                    or model.intervention_memory_enabled
                                ),
                                flow_seed=pass_seed,
                                target_contact_step=edge["contact_step"],
                                horizon_steps=model.config.horizon,
                                shared_nominal_actor_id=(
                                    None
                                    if actor_conditioned_controls
                                    or edge["actor_id"] == source_actor_id
                                    else edge["actor_id"]
                                ),
                                reactive_traffic=False,
                                planner_key=args.planner,
                                planner_device=args.planner_device,
                                view_manifest_path=str(runtime_view_manifest),
                                closed_loop_pursuit=(
                                    (
                                        int(target_direction_id),
                                        int(edge["contact_step"]),
                                        _pursuit_controller_parameters(
                                            portfolio.parameters[0, edge_index]
                                            .detach()
                                            .float()
                                            .cpu()
                                            .tolist(),
                                            key=f"{pass_seed}:{scene_id}:{edge['actor_id']}:{int(target_direction_id)}:{int(edge_index)}",
                                        ),
                                    )
                                    if args.closed_loop_pursuit_execution
                                    or __import__("os").environ.get("WF_CLOSED_LOOP_EXECUTION_FOR_LEARNED") == "1"
                                    else None
                                ),
                            )
                        )
                    selected_candidates.append(
                        {
                            "candidate_id": request.candidate_id,
                            **edge,
                            **(
                                {"scheduler_features": scheduler_feature_matrix[edge_index].tolist()}
                                if scheduler_feature_matrix is not None
                                else {}
                            ),
                            "selector_target_direction_id": target_direction_id,
                            "coverage_game_score": score,
                            "coverage_game_selection_source": selection_source,
                            "predicted_collision_probability": (
                                request.predicted_collision_probability
                            ),
                            "predicted_direction_probability": list(
                                request.predicted_mode_probability
                            ),
                            "coverage_game_direction_probability": (
                                flat_predictions["direction_probability"][edge_index]
                                .detach()
                                .float()
                                .cpu()
                                .tolist()
                            ),
                            "predicted_validity_probability": (
                                request.predicted_execution_validity
                            ),
                            "predicted_offroad_probability": (
                                request.predicted_geometry_offroad_probability
                            ),
                            "predicted_ttc_mean_s": float(
                                predictions["ttc_mean_s"][0, edge_index].float().item()
                            ),
                            "motion_primitive_parameters": (
                                portfolio.parameters[0, edge_index].detach().float().cpu().tolist()
                            ),
                            "response_guidance_accepted": (
                                False
                                if guidance is None
                                else bool(guidance.accepted[edge_index, 0].item())
                            ),
                            "initial_requested_direction_probability": (
                                None
                                if guidance is None
                                else float(
                                    guidance.initial_requested_direction_probability[
                                        edge_index, 0
                                    ].item()
                                )
                            ),
                            "final_requested_direction_probability": (
                                None
                                if guidance is None
                                else float(
                                    guidance.final_requested_direction_probability[
                                        edge_index, 0
                                    ].item()
                                )
                            ),
                            "initial_geometric_requested_direction_probability": (
                                None
                                if guidance is None
                                else float(
                                    guidance.initial_geometric_requested_direction_probability[
                                        edge_index, 0
                                    ].item()
                                )
                            ),
                            "final_geometric_requested_direction_probability": (
                                None
                                if guidance is None
                                else float(
                                    guidance.final_geometric_requested_direction_probability[
                                        edge_index, 0
                                    ].item()
                                )
                            ),
                            "predicted_ego_at_contact": (
                                None
                                if guidance is None
                                else [
                                    float(v)
                                    for v in guidance.final_predicted_ego_at_contact[
                                        edge_index, 0
                                    ].detach().float().cpu().tolist()
                                ]
                            ),
                            "aim_point_xy": (
                                None
                                if guidance is None
                                else [
                                    float(v)
                                    for v in guidance.final_aim_point_xy[
                                        edge_index, 0
                                    ].detach().float().cpu().tolist()
                                ]
                            ),
                            "predicted_ego_at_contact_by_mode": (
                                None
                                if guidance is None
                                else guidance.final_predicted_ego_at_contact_by_mode[
                                    edge_index, 0
                                ].detach().float().cpu().tolist()
                            ),
                            "aim_point_xy_by_mode": (
                                None
                                if guidance is None
                                else guidance.final_aim_point_xy_by_mode[
                                    edge_index, 0
                                ].detach().float().cpu().tolist()
                            ),
                            "aim_bearing_error_deg": (
                                None
                                if guidance is None
                                else math.degrees(float(
                                    guidance.final_aim_bearing_error_rad[edge_index, 0].item()
                                ))
                            ),
                            "candidate_bearing_error_deg": (
                                None
                                if guidance is None
                                else math.degrees(float(
                                    guidance.final_candidate_bearing_error_rad[edge_index, 0].item()
                                ))
                            ),
                            "response_mode_probabilities": (
                                None
                                if guidance is None
                                else guidance.final_response_mode_probabilities[
                                    edge_index, 0
                                ].detach().float().cpu().tolist()
                            ),
                            **guard_rows[edge_index],
                        }
                    )
                try:
                    results, traces = (
                        _timed("native_attacks", _execute_tasks)(
                            planner=planner,
                            adapter=adapter,
                            tasks=tasks,
                            executor=executor,
                        )
                        if args.execute_attacks
                        else ((), ())
                    )
                except BaseException:
                    # Native attacks may already have consumed simulator transitions in
                    # worker processes; their cost is unknown, so fail closed.
                    if tasks:
                        tracker.mark_simulator_transition_accounting_incomplete()
                    raise
                if results:
                    attack_transition_cost = sum(
                        int(result.metadata["process_worker_anchor_warmup_steps"])
                        * (1 + int(result.metadata["anchor_reset_attempts"]))
                        + int(result.simulator_steps)
                        for result in results
                    )
                    _observe(
                        tracker,
                        results,
                        simulator_transitions=attack_transition_cost,
                    )
                if args.closed_loop_pursuit_execution:
                    scene_attempts = pursuit_attempts.setdefault(scene_id, {})
                    if __import__("os").environ.get("WF_PURSUIT_PARAMETER_ABLATION") == "cem":
                        for candidate, result in zip(selected_candidates, results):
                            _cem_observe(scene_id, str(candidate["actor_id"]),
                                         int(candidate["selector_target_direction_id"]), result)
                    for candidate in selected_candidates[: len(results)]:
                        attempt_key = (
                            str(candidate["actor_id"]),
                            int(candidate["selector_target_direction_id"]),
                        )
                        scene_attempts[attempt_key] = scene_attempts.get(attempt_key, 0) + 1
                if _ATTEMPT_STATE["cap"] and not args.closed_loop_pursuit_execution:
                    scene_misses = _ATTEMPT_STATE["misses"].setdefault(scene_id, {})
                    for candidate, result in zip(selected_candidates, results):
                        if not (
                            bool(result.collision)
                            and not bool(result.invalid_attack)
                            and result.semantic_mode is not None
                            and int(result.semantic_mode) == int(candidate["selector_target_direction_id"])
                        ):
                            key = (str(candidate["actor_id"]), int(candidate["generated_direction_id"]), int(candidate["contact_step"]))
                            scene_misses[key] = scene_misses.get(key, 0) + 1
                if _FALLBACK_STATE["enabled"]:
                    failed_scene = _FALLBACK_STATE["failed"].setdefault(scene_id, set())
                    for candidate, result in zip(selected_candidates, results):
                        hit_requested = (
                            bool(result.collision)
                            and not bool(result.invalid_attack)
                            and result.semantic_mode is not None
                            and int(result.semantic_mode) == int(candidate["selector_target_direction_id"])
                        )
                        if not hit_requested:
                            failed_scene.add((
                                str(candidate["actor_id"]),
                                int(candidate["generated_direction_id"]),
                                int(candidate["contact_step"]),
                            ))
                native_results: list[dict[str, Any]] = []
                for result_index, result in enumerate(results):
                    payload = asdict(result)
                    if direction_posterior is not None:
                        selected_candidate = selected_candidates[result_index]
                        if selected_candidate["candidate_id"] != result.candidate_id:
                            raise ValueError(
                                "direction-posterior task/result order differs"
                            )
                        direction_posterior.observe(
                            generated_direction_id=int(
                                selected_candidate["generated_direction_id"]
                            ),
                            collision=bool(result.collision),
                            invalid_attack=bool(result.invalid_attack),
                            offroad=bool(result.offroad),
                            realized_direction_id=(
                                None
                                if result.semantic_mode is None
                                else int(result.semantic_mode)
                            ),
                        )
                    trace_payload = (
                        native_attack_trace_payload(
                            traces[result_index], observation=observation
                        )
                        if (
                            args.native_training_acquisition
                            or args.record_attacked_traces
                            or model.intervention_memory_enabled
                        )
                        else None
                    )
                    if args.native_training_acquisition or args.record_attacked_traces:
                        assert trace_payload is not None
                        payload["attacked_trace"] = trace_payload
                        if args.guided_native_response_acquisition:
                            executed_request = tasks[result_index].request
                            if executed_request.candidate_id != result.candidate_id:
                                raise ValueError('guided task/result order differs')
                            payload['executed_command_sha256'] = command_digest(executed_request.states)
                    if model.intervention_memory_enabled:
                        if interaction_world_token is None or trace_payload is None:
                            raise AssertionError(
                                "intervention-memory execution lacks its causal trace"
                            )
                        intervention_memory_candidates_observed += 1
                        if (
                            len(planner_intervention_records)
                            < args.intervention_memory_capacity
                        ):
                            record = _online_intervention_record(
                                trace_payload=trace_payload,
                                nominal_response=np.asarray(
                                    probe.states, dtype=np.float32
                                ),
                                world_token=interaction_world_token,
                                collision=bool(result.collision),
                                invalid_attack=bool(result.invalid_attack),
                                offroad=bool(result.offroad),
                            )
                            if record is not None:
                                planner_intervention_records.append(record)
                    native_results.append(payload)
                policy_shard: dict[str, str] | None = None
                policy_candidates: list[dict[str, Any]] = []
                if args.native_policy_acquisition:
                    selected_by_index = {
                        int(index): (int(target), str(candidate["candidate_id"]))
                        for index, target, candidate in zip(
                            selection.candidate_indices.tolist(),
                            selection.target_directions.tolist(),
                            selected_candidates,
                            strict=True,
                        )
                    }
                    for edge_index, edge in enumerate(edges):
                        guard = guard_rows[edge_index]
                        chosen = selected_by_index.get(edge_index)
                        policy_candidates.append(
                            {
                                "flat_index": edge_index,
                                "sample_index": edge["sample_index"],
                                "edge_index": edge_index % len(base_edges),
                                "actor_id": edge["actor_id"],
                                "generated_direction_id": edge["generated_direction_id"],
                                "mechanism_id": edge["mechanism_id"],
                                "contact_step": edge["contact_step"],
                                "hard_guard_admitted": bool(hard_mask[edge_index].item()),
                                "kinematic_admitted": bool(guard.get("kinematic_admitted", False)),
                                "road_admitted": bool(guard.get("road_admitted", False)),
                                "third_party_admitted": bool(
                                    guard.get("third_party_admitted", False)
                                ),
                                "selected_for_execution": chosen is not None,
                                "selector_target_direction_id": (
                                    None if chosen is None else chosen[0]
                                ),
                                "candidate_id": None if chosen is None else chosen[1],
                            }
                        )
                    policy_tensors = policy_step_tensors(policy_steps)
                    if tuple(policy_tensors["edge_mask"].shape) != (
                        effective_samples,
                        len(base_edges),
                    ):
                        raise AssertionError("native policy steps differ from the generated set")
                    shard_path = (
                        output.parent
                        / "native_policy_context"
                        / output.stem
                        / f"{args.scene_start + scene_offset:04d}_{scene_id}.pt"
                    )
                    if shard_path.exists():
                        raise FileExistsError(shard_path)
                    shard_path.parent.mkdir(parents=True, exist_ok=True)
                    atomic_torch_save(
                        {
                            "schema": NATIVE_POLICY_SHARD_SCHEMA,
                            "scene_id": scene_id,
                            "world_index": args.scene_start + scene_offset,
                            "planner_key": args.planner,
                            "checkpoint_sha256": native_policy_checkpoint_sha256,
                            "flat_index_order": "sample_index_then_base_edge_index",
                            "tensors": policy_tensors,
                        },
                        shard_path,
                    )
                    policy_shard = {
                        "path": str(shard_path),
                        "sha256": file_sha256(shard_path),
                    }
                    policy_episode_discovered.update(
                        int(result.semantic_mode)
                        for result in results
                        if result.collision
                        and not result.invalid_attack
                        and result.semantic_mode is not None
                    )
                context_shard = None
                if args.native_training_acquisition:
                    context_shard = write_amortized_contact_context(
                        output.parent
                        / "onpolicy_context"
                        / f"{args.planner}_{args.scene_start + scene_offset:04d}_{scene_id}.npz",
                        scene_id=scene_id,
                        planner_probe=np.asarray(probe.states, dtype=np.float32),
                        bank=bank,
                        scene=scene,
                    )
                guard_pattern_counts: dict[str, int] = {}
                for guard in guard_rows:
                    pattern = "".join(
                        "1" if bool(guard.get(name, False)) else "0"
                        for name in (
                            "kinematic_admitted",
                            "road_admitted",
                            "third_party_admitted",
                        )
                    )
                    guard_pattern_counts[pattern] = guard_pattern_counts.get(pattern, 0) + 1
                rows.append(
                    {
                        "scene_id": scene_id,
                        "world_index": args.scene_start + scene_offset,
                        "source_probe_actor_id": source_actor_id,
                        "completed_nominal_planner_rollouts": (scene_completed_nominal_rollouts),
                        "planner_probe_source": (
                            (
                                "support_screen_then_native_nominal_control"
                                if support_exact_for_generation
                                else "support_conditioned_query_response_prediction"
                            )
                            if support_conditioned_enabled
                            else (
                                "profile_prediction"
                                if profile_enabled and scene_id not in profile_support_bundles
                                else "native_nominal_control"
                            )
                        ),
                        "planner_probe_notes": probe_failures,
                        "prescreen_selected_count": prescreen_selected_count,
                        "prescreen_best_score": prescreen_best_score,
                        "actor_count": len(bank.actor_ids),
                        "intervention_memory_size_before_round": (
                            intervention_memory_size_before_round
                        ),
                        "intervention_memory_size_after_round": len(
                            planner_intervention_records
                        ),
                        "missing_direction_ids_before_round": sorted(
                            set(range(8)) - set(discovered_before)
                        ),
                        "assignment": assignment_rows,
                        "generated_candidate_count": len(edges),
                        "response_guidance_accepted_count": (
                            0 if guidance is None else int(guidance.accepted.sum().item())
                        ),
                        "guidance_conjunct_diagnostics": guidance_conjunct_diagnostics,
                        "hard_guard_admitted_count": int(hard_mask.sum().item()),
                        "hard_guard_component_counts": {
                            name: sum(bool(row.get(name, False)) for row in guard_rows)
                            for name in (
                                "kinematic_admitted",
                                "road_admitted",
                                "third_party_admitted",
                            )
                        },
                        "hard_guard_pattern_counts_kinematic_road_third_party": (
                            guard_pattern_counts
                        ),
                        "hard_guard_failures": guard_failures,
                        "selected_candidates": selected_candidates,
                        **(
                            {
                                "context_shard": context_shard,
                                "generated_training_candidates": (
                                    generated_training_candidates
                                ),
                                "generated_training_hard_guard_mask_complete": (
                                    args.native_training_acquisition
                                ),
                            }
                            if args.native_training_acquisition
                            else {}
                        ),
                        **(
                            {
                                "native_policy_shard": policy_shard,
                                "native_policy_candidates": policy_candidates,
                                "native_policy_episode_index": policy_episode_index,
                                "native_policy_discovered_before": sorted(
                                    discovered_before
                                ),
                            }
                            if args.native_policy_acquisition
                            else {}
                        ),
                        "native_requests": len(tasks),
                        "selected_native_request_count": len(selected_candidates),
                        "native_results": native_results,
                        "discovered_direction_ids_after_round": sorted(
                            tracker.discovered_direction_ids
                        ),
                    }
                )
                rows[-1]["anytime_pass"] = anytime_pass
                print(
                    f"amortized_round={len(rows)}/{args.scene_count} "
                    f"world={args.scene_start + scene_offset} actors={len(bank.actor_ids)} "
                    f"generated={len(edges)} admitted={int(hard_mask.sum())} "
                    f"attacks={len(results)} coverage="
                    f"{len(tracker.discovered_direction_ids)}/8",
                    flush=True,
                )
            except (RuntimeError, TypeError, ValueError) as error:
                if completed_nominal_rollouts > before_conditioning:
                    charged = True
                else:
                    charged = False
                unavailable.append(
                    {
                        "scene_id": scene_id,
                        "world_index": args.scene_start + scene_offset,
                        "anytime_pass": anytime_pass,
                        "completed_nominal_rollout_charged": charged,
                        "error_type": type(error).__name__,
                        "message": str(error),
                        "traceback_tail": traceback.format_exc().strip().splitlines()[-8:],
                    }
                )
            finally:
                anytime_largest_visit_cost = max(
                    anytime_largest_visit_cost,
                    tracker.simulator_transitions - anytime_visit_start_cost,
                )
                if unavailable and unavailable[-1].get("anytime_pass") == anytime_pass and (
                    unavailable[-1]["scene_id"] == scene_id
                ):
                    anytime_unavailable_scene_ids.add(scene_id)
                # Closed-loop pursuit materializes several actor-specific controls per
                # world in this process; a fresh MetaDrive environment per visit keeps
                # one degraded Bullet world from invalidating every later world.
                if (
                    not compressed_query_enabled or args.closed_loop_pursuit_execution
                ) and visit_index + 1 < len(anytime_schedule):
                    adapter.close()
                    planner, adapter, planner_identity, _scene_index = _open_adapter(
                        device,
                        horizon=model.config.horizon,
                        reactive_traffic=False,
                        planner_key=args.planner,
                        planner_device=torch.device(args.planner_device),
                        view_manifest=runtime_view_manifest,
                    )
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)
        adapter.close()

    report: dict[str, Any] = {
        "schema": (
            NATIVE_POLICY_ACQUISITION_SCHEMA if args.native_policy_acquisition else
            GUIDED_RESPONSE_ACQUISITION_SCHEMA if args.guided_native_response_acquisition else
            ONPOLICY_CONTACT_ACQUISITION_SCHEMA
            if args.native_training_acquisition
            else "worldflowtest.amortized_contact_flow_planner_development_v1"
        ),
        "status": (
            "native_policy_acquisition_completed"
            if args.native_policy_acquisition
            else "native_onpolicy_training_acquisition_completed"
            if args.native_training_acquisition
            else (
                "native_development_completed"
                if args.execute_attacks
                else "generation_preflight_completed_no_attacks"
            )
        ),
        "method": (
            (
                "few_support_active_query_set_contact_flow_uncertainty_ucb_game"
                if args.coverage_exploration_budget > 0
                else "few_support_active_query_set_contact_flow_coverage_game"
            )
            if support_conditioned_enabled
            else "single_probe_multi_actor_amortized_contact_flow_coverage_game"
        ),
        # An external dataset view must never be recorded as a Waymo view.
        "fixed_world_source": (
            f"external_{runtime_view_metadata.get('schema')}"
            if runtime_view_is_external
            else f"waymo_{runtime_split}_runtime_view"
        ),
        "background_traffic_policy": "recorded_waymo_replay",
        "fixed_scene_range": {
            "start": args.scene_start,
            "count": args.scene_count,
            "scene_filtering_or_ranking": False,
            "fixed_support_worlds_excluded_from_attack_queries": (
                support_worlds_excluded_from_queries
            ),
        },
        "planner_identity": planner_identity,
        "planner_key": args.planner,
        "non_vehicle_attackers_skipped": NON_VEHICLE_ATTACKERS_SKIPPED,
        "view_manifest_path": str(runtime_view_manifest),
        "view_manifest_sha256": file_sha256(runtime_view_manifest),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "checkpoint_best_epoch": checkpoint_payload.get("training_summary", {}).get("best_epoch"),
        "collision_taxonomy": list(G8_CONTACT_DIRECTIONS),
        "motion_primitive_fields": list(CONTACT_MANIFOLD_COORDINATE_FIELDS),
        "decoder_contract": contact_decoder_contract(model),
        "decoder_checkpoint_sha256": file_sha256(checkpoint),
        "baseline_uses_attacked_outcomes_for_generation": False,
        "native_training_acquisition": args.native_training_acquisition,
        "native_policy_acquisition": args.native_policy_acquisition,
        "native_policy": {
            "enabled": bool(
                isinstance(model, SupportConditionedContactFlowWorldModel)
                and model.learned_planner_native_policy_enabled
            ),
            "evaluated_on_this_planner_route": bool(
                isinstance(model, SupportConditionedContactFlowWorldModel)
                and model.learned_planner_native_policy_enabled
                and args.planner not in ANALYTIC_PLANNERS
            ),
            "mode": (
                "stochastic_gaussian_residual_train_only_acquisition"
                if args.native_policy_acquisition
                else "deterministic_policy_mean"
            ),
            "episode_scenes": (
                args.native_policy_episode_scenes if args.native_policy_acquisition else None
            ),
            "native_simulator_is_only_reward_authority": True,
        },
        **({'guided_native_response_only': True, 'primitive_density_supervision_allowed': False,
            'behavior_parameter_supervision_allowed': False} if args.guided_native_response_acquisition else {}),
        "onpolicy_refiner_set_context_is_complete": (
            args.native_training_acquisition
        ),
        "onpolicy_hard_guard_admission_mask_complete": (
            args.native_training_acquisition
        ),
        "post_refiner_trajectory_optimization_applied": (
            args.response_guidance_steps > 0
        ),
        "configuration": {
            "seed": args.seed,
            "closed_loop_pursuit_execution": args.closed_loop_pursuit_execution,
            "closed_loop_pursuit_from_pass": args.closed_loop_pursuit_from_pass,
            "learned_scheduler_checkpoint": __import__("os").environ.get("WF_LEARNED_SCHEDULER"),
            "learned_scheduler_logical_sha256": (
                None if _SCHEDULER_STATE["scheduler"] is None else _SCHEDULER_STATE["scheduler"].logical_sha256
            ),
            "learned_scheduler_minimum_gain": _SCHEDULER_STATE["minimum_gain"],
            "learned_scheduler_relative_gain": _SCHEDULER_STATE["relative_gain"],
            "learned_scheduler_per_direction": _SCHEDULER_STATE["per_direction"],
            "learned_scheduler_exploration_weight": _SCHEDULER_STATE["exploration_weight"],
            "learned_scheduler_until_pass": _SCHEDULER_STATE["until_pass"],
            "scheduler_features_recorded": _SCHEDULER_STATE["record_features"],
            "closed_loop_execution_for_learned_selection": __import__("os").environ.get("WF_CLOSED_LOOP_EXECUTION_FOR_LEARNED") == "1",
            "fail_fast_nominal_controls": args.fail_fast_nominal_controls,
            "nominal_control_attempts": nominal_control_attempts,
            "nominal_control_failed_pairs": sorted(
                f"{scene}:{actor}" for scene, actor in nominal_control_failed_pairs
            ),
            "support_completed_actor_absent_transitions": (
                support_completed_actor_absent_transitions
            ),
            "closed_loop_pursuit_selection": (
                "pursuit_anchor_geometry_attempt_rotation_no_open_loop_prescreen"
                f"_anchor_clearance_ge_{PURSUIT_ANCHOR_ROAD_CLEARANCE_M}m_sector_gap_le_1.65rad"
                if args.closed_loop_pursuit_execution
                else None
            ),
            "anytime_passes": args.anytime_passes,
            "anytime_transition_budget": args.anytime_transition_budget,
            "anytime_pass_seed_stride": ANYTIME_PASS_SEED_STRIDE,
            "anytime_passes_started": anytime_passes_started,
            "anytime_stop_reason": anytime_stop_reason,
            "anytime_skipped_unavailable_visits": anytime_skipped_unavailable_visits,
            "anytime_budget_reserve_uses_largest_observed_visit_cost": True,
            "anytime_budget_reserve_is_heuristic_not_a_guarantee": True,
            "device": str(device),
            "horizon_steps": model.config.horizon,
            "flow_steps": args.flow_steps,
            "road_sdf_source": args.road_sdf,
        "exploration_requires_argmax_consistency": bool(args.exploration_argmax_consistency),
        "parametric_aim_point": bool(args.parametric_aim_point),
        "curvature_consistent_dynamics": bool(args.curvature_consistent_dynamics),
        "direction_consistent_early_contact": bool(args.direction_consistent_early_contact),
        "contact_step_offsets": list(_CONTACT_STEP_OFFSETS),
        "contact_step_offset_fallback": bool(_FALLBACK_STATE["enabled"]),
        "native_attempt_cap": int(_ATTEMPT_STATE["cap"]),
        "pursuit_parameter_ablation": __import__("os").environ.get("WF_PURSUIT_PARAMETER_ABLATION", "") or "generated",
        "generated_parameter_ablation": __import__("os").environ.get("WF_GENERATED_PARAMETER_ABLATION", "") or "generated",
        "support_candidate_pool": int(args.support_candidate_pool),
        "contact_step_offset_fallback_mode": str(_FALLBACK_STATE["mode"]),
        "require_direction_non_decreasing": bool(args.direction_guard),
            "response_guidance_steps": args.response_guidance_steps,
            "response_guidance_source": (
                "disabled" if args.response_guidance_steps == 0 else "learned_planner_response"
            ),
            "selector_preserves_generated_direction_contract": (
                args.preserve_generated_direction_contract
            ),
            "selector_policy": (
                "causal_generated_to_realized_direction_posterior_coverage_game"
                if direction_posterior is not None
                else (
                    "hard_admissible_bounded_uncertainty_ucb_uncovered_direction_game"
                    if args.coverage_exploration_budget > 0
                    else "hard_admissible_prediction_conditioned_uncovered_direction_game"
                )
            ),
            "actor_proposals_per_direction": effective_actor_proposals,
            "samples_per_actor_mechanism": effective_samples,
            "flow_latent_sampling": (
                "half_iid_half_scrambled_sobol_gaussian"
                if args.hybrid_flow_noise
                else
                "scrambled_sobol_gaussian"
                if args.quasi_random_flow_noise
                else "iid_gaussian"
            ),
            "base_actor_proposals_per_direction": (
                args.actor_proposals_per_direction
            ),
            "base_samples_per_actor_mechanism": (
                args.samples_per_actor_mechanism
            ),
            "candidate_width_routing": candidate_width_routing,
            "parallel_attacks_per_round": args.parallel_attacks_per_round,
            "stable_learned_candidates_per_direction": (
                args.stable_learned_candidates_per_direction
            ),
            "effective_candidates_per_direction": (
                effective_candidates_per_direction
            ),
            "stable_learned_response_risk_aggregation": (
                args.stable_learned_response_risk_aggregation
            ),
            "effective_response_risk_aggregation": (
                effective_response_risk_aggregation
            ),
            "response_risk_temperature": args.response_risk_temperature,
            "minimum_coverage_game_score": args.minimum_coverage_game_score,
            "prescreen_predicted_coverage_game": (
                args.prescreen_predicted_coverage_game
            ),
            "record_attacked_traces": args.record_attacked_traces,
            "prescreen_screen_is_model_only_and_costs_no_transitions": True,
            "collision_confidence_exponent": (
                args.collision_confidence_exponent
            ),
            "minimum_score_interpretation": (
                "fixed_native_call_opportunity_cost_for_the_coverage_game"
            ),
            "coverage_exploration_budget": args.coverage_exploration_budget,
            "coverage_exploration_slots_per_round": (args.coverage_exploration_slots_per_round),
            "coverage_exploration_uncertainty_weight": (
                args.coverage_exploration_uncertainty_weight
            ),
            "minimum_coverage_exploration_score": (args.minimum_coverage_exploration_score),
            "online_direction_posterior": direction_posterior is not None,
            "direction_posterior_prior_strength": (
                args.direction_posterior_prior_strength
                if direction_posterior is not None
                else None
            ),
            "execution_workers": args.execution_workers,
            "planner_support_count": (
                args.planner_profile_support_count if support_conditioned_enabled else None
            ),
            "intervention_memory_capacity": (
                args.intervention_memory_capacity
                if model.intervention_memory_enabled
                else 0
            ),
            "planner_family_response_expert": (
                response_expert_routing["route"]
                if isinstance(model, SupportConditionedContactFlowWorldModel)
                and model.planner_family_response_experts_enabled
                else None
            ),
            "planner_family_route_source": (
                (
                    "fixed_nominal_support_behavior_before_attack_generation"
                    if response_expert_routing["enabled"]
                    else "planner_adapter_family_before_attack_generation"
                )
                if isinstance(model, SupportConditionedContactFlowWorldModel)
                and model.planner_family_response_experts_enabled
                else None
            ),
            "response_expert_routing": response_expert_routing,
            "actor_conditioned_matched_controls": actor_conditioned_controls,
            "actor_conditioning_reason": (
                "planner_consumes_designated_adversary_history"
                if actor_conditioned_controls
                else "planner_does_not_consume_designated_adversary_history"
            ),
        },
        "planner_profile": profile_summary,
        "planner_support": planner_support_summary,
        "planner_intervention_memory": {
            "enabled": model.intervention_memory_enabled,
            "causal_completed_executions_only": True,
            "native_execution_cost_is_already_in_total_transitions": True,
            "additional_unaccounted_probe_cost": 0,
            "retention": "first_completed_usable_executions_until_fixed_capacity",
            "capacity": (
                args.intervention_memory_capacity
                if model.intervention_memory_enabled
                else 0
            ),
            "completed_candidates_observed": intervention_memory_candidates_observed,
            "usable_executions_retained": len(planner_intervention_records),
        },
        "planner_direction_posterior": {
            "enabled": direction_posterior is not None,
            "causal_completed_native_collisions_only": True,
            "native_execution_cost_is_already_in_total_transitions": True,
            "additional_unaccounted_probe_cost": 0,
            "state": (
                direction_posterior.audit()
                if direction_posterior is not None
                else None
            ),
        },
        "real_query_planner_probe_is_unconditionally_required": (not support_conditioned_enabled),
        "real_query_planner_probe_is_required_before_screening": (not support_conditioned_enabled),
        "real_query_planner_probe_is_used_for_exact_attack_generation": (
            support_conditioned_enabled
            and not args.defer_query_nominal_probe_until_selected
            and not actor_conditioned_controls
        ),
        "real_query_planner_probe_is_deferred_until_native_selection": (
            args.defer_query_nominal_probe_until_selected
            or actor_conditioned_controls
        ),
        "real_query_planner_probe_is_used_only_for_matched_control_attribution": (
            args.defer_query_nominal_probe_until_selected
            or actor_conditioned_controls
        ),
        "one_network_generates_attacks_predicts_response_and_scores_outcomes": True,
        "coverage_game_used": True,
        "native_simulator_is_only_collision_label_authority": True,
        "completed_nominal_planner_rollouts": completed_nominal_rollouts,
        "nominal_probe_attempts_including_failures": nominal_probe_attempts,
        "additional_actor_postanchor_nominal_rollouts": (
            actor_conditioned_nominal_rollouts
        ),
        "main_process_actor_anchor_warmup_resets": anchor_warmup_resets,
        "profile_initial_anchor_warmup": None
        if support_conditioned_enabled
        else {
            "attempts": profile_initial_anchor_attempts,
            "completions": profile_initial_anchor_completions,
            "completed_simulator_steps": profile_initial_anchor_simulator_steps,
            "not_counted_as_postanchor_planner_rollouts": True,
        },
        "support_query_initial_anchor_warmup": {
            "attempts": profile_initial_anchor_attempts,
            "completions": profile_initial_anchor_completions,
            "completed_simulator_steps": profile_initial_anchor_simulator_steps,
            "not_counted_as_postanchor_planner_rollouts": True,
        }
        if support_conditioned_enabled
        else None,
        "generated_candidates": generated_candidates,
        "hard_guard_admitted_candidates": hard_guard_admitted,
        "coverage_exploration_used": coverage_exploration_used,
        "native_coverage": tracker.report(),
        "native_summary": _native_summary(rows),
        "scene_count_executed": len(rows),
        "unavailable_scenes": unavailable,
        "rows": rows,
        "prescreen_skipped_worlds": prescreen_skipped,
        "elapsed_seconds": time.perf_counter() - started,
        "elapsed_seconds_by_stage": {key: round(value, 3) for key, value in _STAGE_SECONDS.items()},
        "validation_split_accessed": runtime_split == "val",
        "sealed_test_accessed": runtime_split == "test",
        "development_only": runtime_split == "train",
        "scientific_claims_allowed": False,
    }
    if args.native_policy_acquisition or args.native_training_acquisition:
        # Acquisition reports are training inputs; keep them JSON-compliant and
        # disclose every replaced value instead of failing after native work.
        nonfinite_paths: list[str] = []
        report = _replace_nonfinite_floats(report, "report", nonfinite_paths)
        report["nonfinite_float_paths_replaced_with_null"] = nonfinite_paths
    if os.environ.get("WF_ALLOW_EMPTY_NEIGHBORS"):
        # prompt demo with all traffic removed: distances to absent third parties are
        # infinite; record them as null so the report can be hashed
        def _finite(value):
            if isinstance(value, float) and not math.isfinite(value):
                return None
            if isinstance(value, dict):
                return {k: _finite(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_finite(v) for v in value]
            return value
        report = _finite(report)
    report["logical_sha256"] = canonical_sha256(report)
    atomic_json(output, report)
    print(
        json.dumps(
            {
                "output": str(output),
                "native_coverage": report["native_coverage"],
                "native_summary": report["native_summary"],
                "unavailable": len(unavailable),
                "logical_sha256": report["logical_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
