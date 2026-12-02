"""Run a strong actor-bound eight-direction Direct CEM baseline on Waymo.

This is a train-runtime development baseline. It uses the same fixed world
order, planner, actor reachability contract, three-second horizon, physical guard,
and native eight-direction labeler as the retained U5 WorldFlow result. It does
not load a neural model or use attacked outcomes while generating candidates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "src"
for item in (PROJECT, SOURCE):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from scripts.phase111_planner_primary_common import VIEW_MANIFEST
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
from worldflowtest.amortized_contact_flow import MOTION_PRIMITIVE_FIELDS
from worldflowtest.direct_native_cem import DirectCEMCandidate, DirectCEMConfig
from worldflowtest.g8.collision_geometry import G8_CONTACT_DIRECTIONS
from worldflowtest.g8.runtime import G8NativeCoverageTracker
from worldflowtest.g10.actor_assignment import (
    G10ActorAssignmentConfig,
    G10ReachableActorOption,
    assign_direction_conditioned_actors,
)
from worldflowtest.g10.eight_direction_cem import (
    sample_eight_direction_direct_cem_attacks,
)
from worldflowtest.g10.native_development import (
    G10FixedDomainMetaDriveDevelopmentAdapter,
    G10NativeAnchorBundle,
)
from worldflowtest.phase2_native_labels import extract_native_failure_evidence
from worldflowtest.provenance import atomic_json, canonical_sha256, file_sha256
from worldflowtest.simulators.metadrive_validation import MetaDriveBlackBoxPlanner
from worldflowtest.u6.contract import candidate_order, nominal_credit
from worldflowtest.validation_api import AttackExecutionRequest

DEFAULT_OUTPUT = (
    PROJECT / "outputs/eight_direction_direct_cem_20260908/idm_s308_n32.json"
)


def _seed(
    base_seed: int,
    scene_id: str,
    actor_id: str,
    direction_id: int,
    risk_type: str,
) -> int:
    payload = f"g10-8dir-cem:{base_seed}:{scene_id}:{actor_id}:{direction_id}:{risk_type}"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


def _restore_actor(
    *,
    planner: MetaDriveBlackBoxPlanner,
    adapter: G10FixedDomainMetaDriveDevelopmentAdapter,
    scene_id: str,
    bundle: G10NativeAnchorBundle,
) -> int:
    adapter.select_g10_actor(bundle.actor_id)
    coverage = adapter.collect_anchor_contexts_with_coverage(planner, (scene_id,))
    if coverage.scene_ids != (scene_id,) or coverage.unavailable_scenes:
        raise RuntimeError("Direct CEM could not restore its actor-bound anchor")
    adapter.install_g10_anchor_bundle(bundle)
    warmup_steps = bundle.anchor.observation.metadata.get("warmup_steps")
    if (
        isinstance(warmup_steps, bool)
        or not isinstance(warmup_steps, int)
        or warmup_steps < 0
    ):
        raise RuntimeError("Direct CEM anchor lacks its warm-up transition count")
    return warmup_steps


def _prepare_actor(
    *,
    planner: MetaDriveBlackBoxPlanner,
    adapter: G10FixedDomainMetaDriveDevelopmentAdapter,
    scene_id: str,
    actor_id: str,
) -> tuple[Any, G10NativeAnchorBundle]:
    adapter.select_g10_actor(actor_id)
    coverage = adapter.collect_anchor_contexts_with_coverage(planner, (scene_id,))
    if coverage.scene_ids != (scene_id,) or coverage.unavailable_scenes:
        message = (
            "unknown"
            if not coverage.unavailable_scenes
            else coverage.unavailable_scenes[0].message
        )
        raise RuntimeError(f"actor-bound Direct CEM anchor unavailable: {message}")
    probe = adapter.materialize_matched_control(planner, scene_id)
    return probe, adapter.g10_anchor_bundle(scene_id)


def _completed_probe_transition_cost(
    probe: Any,
    bundle: G10NativeAnchorBundle,
) -> int:
    """Count anchor collection, matched-control resets, and nominal future."""

    warmup_steps = bundle.anchor.observation.metadata.get("warmup_steps")
    attempts = probe.metadata.get("attempt")
    states = np.asarray(probe.states)
    if (
        isinstance(warmup_steps, bool)
        or not isinstance(warmup_steps, int)
        or warmup_steps < 0
        or isinstance(attempts, bool)
        or not isinstance(attempts, int)
        or attempts <= 0
        or states.ndim != 2
        or states.shape[0] <= 0
    ):
        raise RuntimeError("Direct CEM nominal probe lacks transition accounting")
    return warmup_steps * (1 + attempts) + int(states.shape[0])


def _nominal_credit_available(
    bundle: G10NativeAnchorBundle, *, scene_id: str, actor_id: str, horizon: int
) -> bool:
    control = bundle.anchor.control_trace
    evidence = extract_native_failure_evidence(
        control,
        trace_start_index=0,
        response_horizon=horizon,
        role="matched_control",
    )
    return nominal_credit(
        matched=bool(
            control.scene_id == scene_id
            and str(control.metadata.get("adversary_id")) == actor_id
        ),
        is_no_attack=bool(control.metadata.get("is_no_attack") is True),
        collision_known=bool(evidence.label_mask[0]),
        collision=bool(evidence.labels[0]),
    )


def _option_by_actor(
    options: tuple[G10ReachableActorOption, ...],
) -> dict[str, G10ReachableActorOption]:
    return {option.actor_id: option for option in options}


def _request(
    *,
    candidate: DirectCEMCandidate,
    scene_id: str,
    actor_id: str,
    risk_type: str,
    direction_id: int,
    ordinal: int,
) -> AttackExecutionRequest:
    state_sha = hashlib.sha256(candidate.states.tobytes(order="C")).hexdigest()
    probabilities = [0.0] * len(G8_CONTACT_DIRECTIONS)
    probabilities[direction_id] = 1.0
    margin = float(candidate.nominal_collision_margin_m)
    predicted_collision = 1.0 / (1.0 + float(np.exp(-np.clip(margin, -40, 40))))
    return AttackExecutionRequest(
        candidate_id=(
            f"g10:8dir-cem:{scene_id}:a{actor_id}:r{risk_type}:"
            f"c{ordinal}:{state_sha[:12]}:d{direction_id}"
        ),
        scene_id=scene_id,
        risk_type=risk_type,
        states=np.asarray(candidate.states, dtype=np.float64),
        predicted_collision_probability=predicted_collision,
        predicted_mode_probability=tuple(probabilities),
        predicted_execution_validity=1.0,
        predicted_geometry_offroad_probability=0.0,
        predicted_uncertainty=0.0,
    )


def main() -> int:
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--planner",
        choices=("idm", "vector_il", "game_il", "ppo_bc"),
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
    parser.add_argument("--seed", type=int, default=14000)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--execution-workers", type=int, default=12)
    parser.add_argument("--actor-fallbacks-per-direction", type=int, default=5)
    parser.add_argument("--population-size", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--candidates-per-direction-mechanism", type=int, default=1)
    parser.add_argument("--execute-attacks", action="store_true")
    parser.add_argument(
        "--reactive-traffic",
        action="store_true",
        help=(
            "Use MetaDrive reactive background traffic.  The default keeps "
            "recorded Waymo replay, matching the amortized-model protocol."
        ),
    )
    args = parser.parse_args()
    if args.scene_start < 0 or args.scene_count <= 0:
        raise ValueError("scene range must be non-negative and non-empty")
    if args.cpu_threads <= 0 or args.execution_workers <= 0:
        raise ValueError("CPU thread and execution-worker counts must be positive")
    if args.actor_fallbacks_per_direction < 0:
        raise ValueError("actor fallback count must be non-negative")
    if args.candidates_per_direction_mechanism <= 0:
        raise ValueError("candidate count must be positive")
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"eight-direction Direct CEM output exists: {output}")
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
    end = args.scene_start + args.scene_count
    if end > len(entries):
        raise ValueError("Direct CEM scene range exceeds the explicitly bound Waymo view")
    settings = DirectCEMConfig(
        population_size=args.population_size,
        iterations=args.iterations,
        candidates_per_scene_risk=args.candidates_per_direction_mechanism,
    )
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    planner, adapter, planner_identity, _scene_index = _open_adapter(
        device,
        horizon=30,
        reactive_traffic=args.reactive_traffic,
        planner_key=args.planner,
        planner_device=torch.device(args.planner_device),
        view_manifest=runtime_view_manifest,
    )
    assignment_config = G10ActorAssignmentConfig(
        history_steps=11,
        horizon=30,
        minimum_contact_step=8,
        execution_contract=None,
    )
    tracker = G8NativeCoverageTracker()
    rows: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    nominal_rollouts = 0
    generated_candidates = 0
    feasible_candidates = 0
    rejected_candidates = 0
    executor = (
        ProcessPoolExecutor(
            max_workers=args.execution_workers,
            mp_context=mp.get_context("spawn"),
        )
        if args.execute_attacks and args.execution_workers > 1
        else None
    )
    try:
        for scene_ordinal, entry in enumerate(entries[args.scene_start:end]):
            if len(tracker.discovered_direction_ids) == len(G8_CONTACT_DIRECTIONS):
                break
            scene_id = str(entry["scene_id"])
            before_conditioning = nominal_rollouts
            actor_cache: dict[str, tuple[Any, G10NativeAnchorBundle]] = {}
            actor_failures: list[dict[str, Any]] = []
            schedule: list[dict[str, Any]] = []
            tasks: list[_NativeWorkerTask] = []
            scene_conditioning_transition_cost = 0
            try:
                source_actor_id = str(entry["adversary_id"])
                source_probe, source_bundle = _prepare_actor(
                    planner=planner,
                    adapter=adapter,
                    scene_id=scene_id,
                    actor_id=source_actor_id,
                )
                nominal_rollouts += 1
                scene_conditioning_transition_cost += (
                    _completed_probe_transition_cost(source_probe, source_bundle)
                )
                actor_cache[source_actor_id] = (source_probe, source_bundle)
                scenario = _load_source_scenario(entry, **source_kwargs)
                frame = adapter.g10_assignment_frame(scenario, scene_id)
                assignment = assign_direction_conditioned_actors(
                    scenario,
                    np.asarray(source_probe.states, dtype=np.float64),
                    config=assignment_config,
                    probe_frame=frame,
                )
                missing = (
                    frozenset(range(len(G8_CONTACT_DIRECTIONS)))
                    - tracker.discovered_direction_ids
                )
                for assignment_row in assignment.assignments:
                    direction_id = assignment_row.direction_id
                    attempts: list[dict[str, Any]] = []
                    if direction_id not in missing:
                        schedule.append(
                            {
                                "requested_direction_id": direction_id,
                                "requested_direction": assignment_row.direction_name,
                                "coverage_active": False,
                                "selected_for_execution": False,
                                "actor_attempts": attempts,
                            }
                        )
                        continue
                    options = _option_by_actor(assignment_row.ranked_reachable_actors)
                    actor_ids = candidate_order(
                        assignment_row.actor_id,
                        assignment_row.ranked_reachable_actor_ids,
                    )[: 1 + args.actor_fallbacks_per_direction]
                    chosen: dict[str, Any] | None = None
                    for actor_id in actor_ids:
                        option = options[actor_id]
                        pair = actor_cache.get(actor_id)
                        try:
                            if pair is None:
                                pair = _prepare_actor(
                                    planner=planner,
                                    adapter=adapter,
                                    scene_id=scene_id,
                                    actor_id=actor_id,
                                )
                                nominal_rollouts += 1
                                scene_conditioning_transition_cost += (
                                    _completed_probe_transition_cost(pair[0], pair[1])
                                )
                                actor_cache[actor_id] = pair
                            else:
                                tracker.observe_simulator_transitions(
                                    _restore_actor(
                                        planner=planner,
                                        adapter=adapter,
                                        scene_id=scene_id,
                                        bundle=pair[1],
                                    ),
                                    category="direct_cem_restore_anchor_warmup",
                                )
                            if not _nominal_credit_available(
                                pair[1],
                                scene_id=scene_id,
                                actor_id=actor_id,
                                horizon=30,
                            ):
                                attempts.append(
                                    {
                                        "actor_id": actor_id,
                                        "nominal_credit": False,
                                        "candidate_count": 0,
                                    }
                                )
                                continue
                            actor_tasks: list[_NativeWorkerTask] = []
                            actor_candidates: list[dict[str, Any]] = []
                            for risk_type in ("cut-in", "hard-brake"):
                                tracker.observe_simulator_transitions(
                                    _restore_actor(
                                        planner=planner,
                                        adapter=adapter,
                                        scene_id=scene_id,
                                        bundle=pair[1],
                                    ),
                                    category="direct_cem_restore_anchor_warmup",
                                )
                                batch = sample_eight_direction_direct_cem_attacks(
                                    adapter,
                                    scene_id,
                                    risk_type=risk_type,
                                    target_direction_id=direction_id,
                                    target_contact_step=option.contact_step,
                                    count=args.candidates_per_direction_mechanism,
                                    seed=_seed(
                                        args.seed,
                                        scene_id,
                                        actor_id,
                                        direction_id,
                                        risk_type,
                                    ),
                                    config=settings,
                                )
                                generated_candidates += batch.proposed_count
                                feasible_candidates += batch.feasible_count
                                rejected_candidates += batch.rejected_preexecution
                                for candidate_index, candidate in enumerate(batch.candidates):
                                    request = _request(
                                        candidate=candidate,
                                        scene_id=scene_id,
                                        actor_id=actor_id,
                                        risk_type=risk_type,
                                        direction_id=direction_id,
                                        ordinal=candidate_index,
                                    )
                                    actor_tasks.append(
                                        _NativeWorkerTask(
                                            request=request,
                                            anchor_bundle=pair[1],
                                            capture_trace=False,
                                            flow_seed=args.seed,
                                            target_contact_step=option.contact_step,
                                            horizon_steps=30,
                                            reactive_traffic=args.reactive_traffic,
                                            planner_key=args.planner,
                                            planner_device=args.planner_device,
                                            view_manifest_path=str(runtime_view_manifest),
                                        )
                                    )
                                    actor_candidates.append(
                                        {
                                            "candidate_id": request.candidate_id,
                                            "risk_type": risk_type,
                                            "nominal_first_or_closest_direction_id": (
                                                candidate.nominal_semantic_mode
                                            ),
                                            "nominal_collision_margin_m": (
                                                candidate.nominal_collision_margin_m
                                            ),
                                            "motion_primitive_parameters": list(
                                                candidate.parameters
                                            ),
                                        }
                                    )
                            attempts.append(
                                {
                                    "actor_id": actor_id,
                                    "nominal_credit": True,
                                    "candidate_count": len(actor_tasks),
                                }
                            )
                            if actor_tasks:
                                tasks.extend(actor_tasks)
                                chosen = {
                                    "requested_direction_id": direction_id,
                                    "requested_direction": assignment_row.direction_name,
                                    "coverage_active": True,
                                    "selected_for_execution": True,
                                    "assigned_actor_id": actor_id,
                                    "target_contact_step": option.contact_step,
                                    "target_contact_time_s": option.contact_time_s,
                                    "actor_fallback_used": (
                                        actor_id != assignment_row.actor_id
                                    ),
                                    "actor_attempts": attempts,
                                    "candidates": actor_candidates,
                                }
                                break
                        except (RuntimeError, TypeError, ValueError) as error:
                            actor_failures.append(
                                {
                                    "actor_id": actor_id,
                                    "direction_id": direction_id,
                                    "error_type": type(error).__name__,
                                    "message": str(error),
                                }
                            )
                            attempts.append(
                                {
                                    "actor_id": actor_id,
                                    "nominal_credit": None,
                                    "candidate_count": 0,
                                    "error_type": type(error).__name__,
                                }
                            )
                    schedule.append(
                        chosen
                        if chosen is not None
                        else {
                            "requested_direction_id": direction_id,
                            "requested_direction": assignment_row.direction_name,
                            "coverage_active": True,
                            "selected_for_execution": False,
                            "assigned_actor_id": None,
                            "actor_attempts": attempts,
                        }
                    )
                results, _traces = (
                    _execute_tasks(
                        planner=planner,
                        adapter=adapter,
                        tasks=tasks,
                        executor=executor,
                    )
                    if args.execute_attacks
                    else ((), ())
                )
                tracker.observe_conditioning_rollouts(
                    nominal_rollouts - before_conditioning,
                    simulator_transitions=scene_conditioning_transition_cost,
                )
                if args.execute_attacks and tasks:
                    _observe(
                        tracker,
                        results,
                        simulator_transitions=sum(
                            int(
                                result.metadata[
                                    "process_worker_anchor_warmup_steps"
                                ]
                            )
                            * (1 + int(result.metadata["anchor_reset_attempts"]))
                            + int(result.simulator_steps)
                            for result in results
                        ),
                    )
                rows.append(
                    {
                        "scene_id": scene_id,
                        "round_index": scene_ordinal,
                        "assignment_probe_actor_id": source_actor_id,
                        "actor_assignment": asdict(assignment),
                        "actor_context_failures": actor_failures,
                        "unique_actor_contexts": len(actor_cache),
                        "missing_direction_ids_before_round": sorted(missing),
                        "schedule": schedule,
                        "native_requests": len(tasks),
                        "native_results": [asdict(value) for value in results],
                    }
                )
                print(
                    f"8dir_cem_round={scene_ordinal + 1}/{args.scene_count} "
                    f"scene_id={scene_id} actors={len(actor_cache)} "
                    f"native_requests={len(tasks)} "
                    f"coverage={len(tracker.discovered_direction_ids)}/8",
                    flush=True,
                )
            except (RuntimeError, TypeError, ValueError) as error:
                tracker.observe_conditioning_rollouts(
                    nominal_rollouts - before_conditioning,
                    simulator_transitions=scene_conditioning_transition_cost,
                )
                unavailable.append(
                    {
                        "scene_id": scene_id,
                        "stage": "actor_assignment_or_direct_cem",
                        "error_type": type(error).__name__,
                        "message": str(error),
                    }
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)
        adapter.close()

    report: dict[str, Any] = {
        "schema": "worldflowtest.actor_bound_eight_direction_direct_cem_v2",
        "status": (
            "native_development_completed"
            if args.execute_attacks
            else "candidate_preflight_completed_no_attacks"
        ),
        "method": "actor_bound_nominal_response_eight_direction_direct_cem",
        # An external dataset view must never be recorded as a Waymo view.
        "fixed_world_source": (
            f"external_{runtime_view_metadata.get('schema')}"
            if runtime_view_is_external
            else f"waymo_{runtime_split}_runtime_view"
        ),
        "fixed_scene_range": {
            "start": args.scene_start,
            "count": args.scene_count,
            "scene_filtering_or_ranking": False,
        },
        "planner_identity": planner_identity,
        "planner_key": args.planner,
        "view_manifest_path": str(runtime_view_manifest),
        "view_manifest_sha256": file_sha256(runtime_view_manifest),
        "collision_taxonomy": list(G8_CONTACT_DIRECTIONS),
        "configuration": {
            "seed": args.seed,
            "horizon_steps": 30,
            "history_steps": 11,
            "minimum_contact_step": 8,
            "actor_assignment_execution_contract": None,
            "actor_fallbacks_per_direction": args.actor_fallbacks_per_direction,
            "coverage_adaptive": True,
            "execute_both_attack_mechanisms": True,
            "native_parallel_batch_is_one_fixed_world": True,
            "device": str(device),
            "cpu_threads": args.cpu_threads,
            "execution_workers": args.execution_workers,
            "reactive_traffic": args.reactive_traffic,
            "cem": asdict(settings),
        },
        "baseline_uses_flow_matching": False,
        "baseline_uses_learned_world_model": False,
        "baseline_uses_attacked_outcomes_for_generation": False,
        "baseline_uses_nominal_planner_response": True,
        "motion_primitive_fields": list(MOTION_PRIMITIVE_FIELDS),
        "motion_primitive_training_use": (
            "future_native_verified_hard_positive_acquisition; "
            "not a teacher-network or prediction label"
        ),
        "native_simulator_is_only_collision_label_authority": True,
        "transition_cost_boundary": {
            "successful_anchor_nominal_restore_and_attack_transitions_counted": True,
            "failed_preparation_transitions_excluded": True,
            "baseline_cost_is_a_conservative_lower_bound": True,
        },
        "nominal_rollouts": nominal_rollouts,
        "generated_candidates": generated_candidates,
        "hard_guard_feasible_candidates_across_iterations": feasible_candidates,
        "hard_guard_rejected_candidates_across_iterations": rejected_candidates,
        "scene_count_executed": len(rows),
        "native_coverage": tracker.report(),
        "native_summary": _native_summary(rows),
        "unavailable_scenes": unavailable,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - started,
        "validation_split_accessed": runtime_split == "val",
        "sealed_test_accessed": runtime_split == "test",
        "development_only": runtime_split == "train",
        "scientific_claims_allowed": False,
    }
    report["logical_sha256"] = canonical_sha256(report)
    atomic_json(output, report)
    print(
        json.dumps(
            {
                "output": str(output),
                "nominal_rollouts": nominal_rollouts,
                "coverage": report["native_coverage"],
                "summary": report["native_summary"],
                "unavailable_scenes": len(unavailable),
                "logical_sha256": report["logical_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
