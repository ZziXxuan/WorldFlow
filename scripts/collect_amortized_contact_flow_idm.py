"""Collect train-only single-probe Contact-Flow supervision with a native planner.

Every fixed Waymo world pays exactly one completed nominal planner rollout.
All background traffic follows the recorded Waymo trajectories, so changing
the designated attack actor does not change the no-attack world.  Direct CEM
is only an outcome-blind acquisition policy over the same five-dimensional
motion primitives learned by the amortized Flow model.
"""

from __future__ import annotations

import argparse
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
for item in (PROJECT, PROJECT / "src"):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from scripts.phase111_planner_primary_common import VIEW_MANIFEST
from scripts.run_idm_eight_direction_cem_development import (
    _option_by_actor,
    _prepare_actor,
    _request,
    _seed,
)
from scripts.run_worldflow_g10_idm_development import (
    _execute_tasks,
    _load_source_scenario,
    _native_summary,
    _NativeWorkerTask,
    _observe,
    _open_adapter,
    _view_entries,
)
from worldflowtest.amortized_contact_acquisition import (
    DIRECT_CEM_ACQUISITION_SCHEMA,
)
from worldflowtest.amortized_contact_flow import (
    CONTACT_MANIFOLD_COORDINATE_FIELDS,
    MOTION_PRIMITIVE_FIELDS,
)
from worldflowtest.amortized_contact_native_io import (
    native_attack_trace_payload as _trace_payload,
)
from worldflowtest.amortized_contact_native_io import (
    write_amortized_contact_context as _write_context_shard,
)
from worldflowtest.contact_decoder_acquisition import (
    ContactDecoderAcquisitionAdapter,
    contact_decoder_contract,
)
from worldflowtest.direct_native_cem import DirectCEMConfig
from worldflowtest.g8.collision_geometry import G8_CONTACT_DIRECTIONS
from worldflowtest.g8.runtime import G8NativeCoverageTracker
from worldflowtest.g10.actor_assignment import (
    G10ActorAssignmentConfig,
    assign_direction_conditioned_actors,
)
from worldflowtest.g10.eight_direction_cem import (
    sample_eight_direction_direct_cem_attacks,
)
from worldflowtest.g10.single_probe import (
    actor_bank_assignment_scenario,
    build_live_single_probe_actor_bank,
)
from worldflowtest.phase2_native_labels import extract_native_failure_evidence
from worldflowtest.phase2_screening import structured_scene_from_live_observation
from worldflowtest.provenance import atomic_json, canonical_sha256, file_sha256
from worldflowtest.support_conditioned_contact_flow import (
    load_support_conditioned_contact_checkpoint,
)
from worldflowtest.u6.contract import candidate_order


def _source_actor_candidates(
    entry: dict[str, Any],
    *,
    root: Path | None = None,
    digest_field: str = "raw_sha256",
) -> tuple[str, ...]:
    """Choose a probe identity from source validity only, never outcomes.

    ``root``/``digest_field`` default to the Waymo pool, so existing callers are
    unchanged; an external view supplies its own directory and digest field.
    """

    scenario = (
        _load_source_scenario(entry)
        if root is None
        else _load_source_scenario(entry, root=root, digest_field=digest_field)
    )
    metadata = scenario.get("metadata")
    tracks = scenario.get("tracks")
    if not isinstance(metadata, dict) or not isinstance(tracks, dict):
        raise TypeError("fixed source scenario lacks metadata or tracks")
    anchor = int(metadata.get("current_time_index", -1))
    sdc_id = str(metadata.get("sdc_id", ""))
    ego = next(
        (track for actor_id, track in tracks.items() if str(actor_id) == sdc_id),
        None,
    )
    if not isinstance(ego, dict):
        raise TypeError("fixed source scenario lacks its SDC track")
    ego_position = np.asarray(ego["state"]["position"], dtype=np.float64)
    if anchor < 0 or len(ego_position) <= anchor:
        raise ValueError("fixed source scenario has an invalid attack anchor")
    preferred = str(entry.get("adversary_id", ""))
    eligible: list[tuple[bool, float, str]] = []
    for raw_id, raw_track in tracks.items():
        actor_id = str(raw_id)
        if actor_id == sdc_id or not isinstance(raw_track, dict):
            continue
        if str(raw_track.get("type", "")) != "VEHICLE":
            continue
        state = raw_track.get("state")
        if not isinstance(state, dict):
            continue
        valid = np.asarray(state.get("valid"), dtype=np.bool_)
        position = np.asarray(state.get("position"), dtype=np.float64)
        stop = anchor + 31
        if (
            valid.ndim != 1
            or position.ndim != 2
            or position.shape[1] < 2
            or len(valid) < stop
            or len(position) < stop
            or not valid[anchor:stop].all()
            or not np.isfinite(position[anchor:stop, :2]).all()
        ):
            continue
        distance = float(np.linalg.norm(position[anchor, :2] - ego_position[anchor, :2]))
        eligible.append((actor_id != preferred, distance, actor_id))
    eligible.sort()
    if not eligible:
        raise ValueError("fixed world has no vehicle with a complete future horizon")
    return tuple(value[2] for value in eligible)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--planner",
        choices=("idm", "vector_il", "game_il", "ppo_bc"),
        default="idm",
    )
    parser.add_argument("--planner-device", default="cpu")
    parser.add_argument("--scene-start", type=int, default=0)
    parser.add_argument("--scene-count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=27008)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--execution-workers", type=int, default=12)
    parser.add_argument("--actor-fallbacks-per-direction", type=int, default=5)
    parser.add_argument("--population-size", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--candidates-per-direction-mechanism", type=int, default=1)
    parser.add_argument("--execute-attacks", action="store_true")
    parser.add_argument(
        "--decoder-checkpoint",
        type=Path,
        default=None,
        help="Collect coordinates through this Contact Flow decoder, not the legacy CEM decoder",
    )
    parser.add_argument("--decoder-device", default="cpu")
    parser.add_argument(
        "--nominal-only",
        action="store_true",
        help="Write exact planner/world contexts without generating attack candidates.",
    )
    args = parser.parse_args()
    if args.nominal_only and args.execute_attacks:
        raise ValueError("nominal-only collection cannot execute attacks")
    if args.scene_start < 0 or args.scene_count <= 0:
        raise ValueError("scene range must be non-negative and non-empty")
    if min(args.cpu_threads, args.execution_workers) <= 0:
        raise ValueError("worker counts must be positive")
    if args.actor_fallbacks_per_direction < 0:
        raise ValueError("actor fallback count must be non-negative")
    if args.candidates_per_direction_mechanism <= 0:
        raise ValueError("candidate count must be positive")
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    entries = _view_entries()
    end = args.scene_start + args.scene_count
    if end > len(entries):
        raise ValueError("scene range exceeds the fixed Waymo train view")
    shard_directory = output.parent / f"{output.stem}_context"
    if shard_directory.exists():
        raise FileExistsError(shard_directory)

    started = time.perf_counter()
    torch.set_num_threads(args.cpu_threads)
    decoder_model = None
    if args.decoder_checkpoint is not None:
        decoder_model, _ = load_support_conditioned_contact_checkpoint(
            args.decoder_checkpoint, args.decoder_device
        )
        decoder_model.eval()
    planner, adapter, planner_identity, _scene_index = _open_adapter(
        torch.device("cpu"),
        horizon=30,
        reactive_traffic=False,
        planner_key=args.planner,
        planner_device=torch.device(args.planner_device),
    )
    settings = DirectCEMConfig(
        population_size=args.population_size,
        iterations=args.iterations,
        candidates_per_scene_risk=args.candidates_per_direction_mechanism,
    )
    assignment_config = G10ActorAssignmentConfig(
        history_steps=11,
        horizon=30,
        minimum_contact_step=8,
        execution_contract=None,
    )
    executor = (
        ProcessPoolExecutor(
            max_workers=args.execution_workers,
            mp_context=mp.get_context("spawn"),
        )
        if args.execute_attacks and args.execution_workers > 1
        else None
    )
    tracker = G8NativeCoverageTracker()
    rows: list[dict[str, Any]] = []
    unavailable: list[dict[str, str]] = []
    nominal_rollouts = 0
    anchor_warmup_resets = 0
    generated = feasible = rejected = 0
    try:
        for ordinal, entry in enumerate(entries[args.scene_start : end]):
            scene_id = str(entry["scene_id"])
            try:
                source_actor_id: str | None = None
                probe = source_bundle = None
                probe_failures: list[str] = []
                for candidate_actor_id in _source_actor_candidates(entry):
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
                        probe_failures.append(
                            f"{candidate_actor_id}:{type(error).__name__}:{error}"
                        )
                        from scripts.run_amortized_contact_flow_idm_development import (
                            _probe_failure_is_actor_invariant,
                        )

                        if _probe_failure_is_actor_invariant(error):
                            # No attack has run and all traffic is recorded replay.
                            # A terminal ego nominal trace cannot be extended by
                            # designating a different recorded vehicle as attacker.
                            break
                        adapter.close()
                        planner, adapter, planner_identity, _scene_index = _open_adapter(
                            torch.device("cpu"),
                            horizon=30,
                            reactive_traffic=False,
                            planner_key=args.planner,
                            planner_device=torch.device(args.planner_device),
                        )
                if source_actor_id is None or probe is None or source_bundle is None:
                    raise RuntimeError(
                        "no source-valid actor completed the single nominal probe: "
                        + " | ".join(probe_failures)
                    )
                nominal_rollouts += 1
                observation = source_bundle.anchor.observation
                control_trace = source_bundle.anchor.control_trace
                bank = build_live_single_probe_actor_bank(observation, control_trace, horizon=30)
                native_anchor = adapter._anchor(scene_id)
                scene = structured_scene_from_live_observation(
                    observation,
                    device="cpu",
                    ego_size_m=native_anchor.ego_size_m,
                    attacker_size_m=native_anchor.attacker_size_m,
                )
                context_shard = _write_context_shard(
                    shard_directory / f"{args.scene_start + ordinal:04d}_{scene_id}.npz",
                    scene_id=scene_id,
                    planner_probe=np.asarray(probe.states, dtype=np.float32),
                    bank=bank,
                    scene=scene,
                )
                if args.nominal_only:
                    rows.append(
                        {
                            "scene_id": scene_id,
                            "round_index": ordinal,
                            "source_probe_actor_id": source_actor_id,
                            "context_shard": context_shard,
                            "actor_context_failures": [],
                            "schedule": [],
                            "native_requests": 0,
                            "native_results": [],
                        }
                    )
                    print(
                        f"amortized_nominal={ordinal + 1}/{args.scene_count} "
                        f"scene={scene_id} actors={len(bank.actor_ids)}",
                        flush=True,
                    )
                    continue
                assignment_scene, assignment_frame = actor_bank_assignment_scenario(
                    bank,
                    ego_size_m=(control_trace.ego.length, control_trace.ego.width),
                )
                assignment = assign_direction_conditioned_actors(
                    assignment_scene,
                    np.asarray(probe.states, dtype=np.float64),
                    config=assignment_config,
                    probe_frame=assignment_frame,
                )
                nominal_ego = np.asarray(probe.states, dtype=np.float64)
                decoder_context = None
                decoder_sizes = None
                if decoder_model is not None:
                    from scripts.run_amortized_contact_flow_idm_development import (
                        _world_tensor_inputs,
                    )

                    inputs, _actor_inputs = _world_tensor_inputs(
                        bank=bank, scene=scene, device=torch.device(args.decoder_device)
                    )
                    with torch.no_grad():
                        decoder_context = decoder_model.encode_world(
                            **inputs,
                            planner_probe=torch.as_tensor(
                                nominal_ego, dtype=torch.float32, device=args.decoder_device
                            )[None],
                            planner_probe_mask=torch.ones(
                                (1, 30), dtype=torch.bool, device=args.decoder_device
                            ),
                        )
                    decoder_sizes = (
                        scene.ego_size_m.to(args.decoder_device),
                        torch.as_tensor(
                            bank.size_m, dtype=torch.float32, device=args.decoder_device
                        )[None],
                    )
                bank_index = {actor_id: index for index, actor_id in enumerate(bank.actor_ids)}
                schedule: list[dict[str, Any]] = []
                tasks: list[_NativeWorkerTask] = []
                actor_failures: list[dict[str, object]] = []
                for assignment_row in assignment.assignments:
                    options = _option_by_actor(assignment_row.ranked_reachable_actors)
                    actor_ids = candidate_order(
                        assignment_row.actor_id,
                        assignment_row.ranked_reachable_actor_ids,
                    )[: 1 + args.actor_fallbacks_per_direction]
                    attempts: list[dict[str, object]] = []
                    selected: dict[str, Any] | None = None
                    for actor_id in actor_ids:
                        if actor_id not in bank_index:
                            continue
                        option = options[actor_id]
                        if option.contact_step >= 30:
                            continue
                        try:
                            adapter.select_g10_actor(actor_id)
                            coverage = adapter.collect_anchor_contexts_with_coverage(
                                planner, (scene_id,)
                            )
                            anchor_warmup_resets += 1
                            if coverage.scene_ids != (scene_id,) or coverage.unavailable_scenes:
                                raise RuntimeError("actor anchor warm-up failed")
                            adapter.install_g10_shared_nominal_control(source_bundle)
                            control = extract_native_failure_evidence(
                                control_trace,
                                trace_start_index=0,
                                response_horizon=30,
                                role="matched_control",
                                attribution_actor_id=actor_id,
                            )
                            if (
                                not control.evidence_complete
                                or not control.label_mask[0]
                                or control.labels[0] > 0.5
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
                            candidates: list[dict[str, object]] = []
                            actor_future = bank.nominal_future[bank_index[actor_id]].astype(
                                np.float64
                            )
                            for risk_type in ("cut-in", "hard-brake"):
                                sampling_adapter = adapter
                                if decoder_model is not None:
                                    sampling_adapter = ContactDecoderAcquisitionAdapter(
                                        adapter,
                                        model=decoder_model,
                                        context=decoder_context,
                                        actor_index=bank_index[actor_id],
                                        direction_id=assignment_row.direction_id,
                                        contact_step=option.contact_step,
                                        ego_size_m=decoder_sizes[0],
                                        actor_size_m=decoder_sizes[1],
                                    )
                                batch = sample_eight_direction_direct_cem_attacks(
                                    sampling_adapter,
                                    scene_id,
                                    risk_type=risk_type,
                                    target_direction_id=assignment_row.direction_id,
                                    target_contact_step=option.contact_step
                                    - (1 if decoder_model is not None else 0),
                                    count=args.candidates_per_direction_mechanism,
                                    seed=_seed(
                                        args.seed,
                                        scene_id,
                                        actor_id,
                                        assignment_row.direction_id,
                                        risk_type,
                                    ),
                                    config=settings,
                                    nominal_futures=(nominal_ego, actor_future),
                                )
                                generated += batch.proposed_count
                                feasible += batch.feasible_count
                                rejected += batch.rejected_preexecution
                                for candidate_index, candidate in enumerate(batch.candidates):
                                    request = _request(
                                        candidate=candidate,
                                        scene_id=scene_id,
                                        actor_id=actor_id,
                                        risk_type=risk_type,
                                        direction_id=assignment_row.direction_id,
                                        ordinal=candidate_index,
                                    )
                                    actor_tasks.append(
                                        _NativeWorkerTask(
                                            request=request,
                                            anchor_bundle=source_bundle,
                                            capture_trace=True,
                                            flow_seed=args.seed,
                                            target_contact_step=option.contact_step,
                                            horizon_steps=30,
                                            shared_nominal_actor_id=(
                                                None if actor_id == source_actor_id else actor_id
                                            ),
                                            reactive_traffic=False,
                                            planner_key=args.planner,
                                            planner_device=args.planner_device,
                                        )
                                    )
                                    candidates.append(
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
                                            **(
                                                {
                                                    "commanded_states_local": candidate.states.tolist(),
                                                    "source_recorded_dt_seconds": float(
                                                        adapter._anchor(scene_id).observation.dt
                                                    ),
                                                    "decoder_dt_seconds": decoder_model.dynamics.dt_seconds,
                                                }
                                                if decoder_model is not None
                                                else {}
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
                                selected = {
                                    "requested_direction_id": assignment_row.direction_id,
                                    "requested_direction": assignment_row.direction_name,
                                    "coverage_active": True,
                                    "selected_for_execution": True,
                                    "assigned_actor_id": actor_id,
                                    "target_contact_step": option.contact_step,
                                    "target_contact_time_s": option.contact_time_s,
                                    "actor_fallback_used": (actor_id != assignment_row.actor_id),
                                    "actor_attempts": attempts,
                                    "candidates": candidates,
                                }
                                break
                        except (RuntimeError, TypeError, ValueError) as error:
                            actor_failures.append(
                                {
                                    "actor_id": actor_id,
                                    "direction_id": assignment_row.direction_id,
                                    "error_type": type(error).__name__,
                                    "message": str(error),
                                }
                            )
                    schedule.append(
                        selected
                        if selected is not None
                        else {
                            "requested_direction_id": assignment_row.direction_id,
                            "requested_direction": assignment_row.direction_name,
                            "coverage_active": True,
                            "selected_for_execution": False,
                            "assigned_actor_id": None,
                            "actor_attempts": attempts,
                        }
                    )
                results, traces = (
                    _execute_tasks(
                        planner=planner,
                        adapter=adapter,
                        tasks=tasks,
                        executor=executor,
                    )
                    if args.execute_attacks
                    else ((), ())
                )
                if results:
                    _observe(tracker, results)
                native_results: list[dict[str, object]] = []
                for result, trace in zip(results, traces, strict=True):
                    payload = asdict(result)
                    payload["attacked_trace"] = _trace_payload(trace, observation=observation)
                    native_results.append(payload)
                rows.append(
                    {
                        "scene_id": scene_id,
                        "round_index": ordinal,
                        "source_probe_actor_id": source_actor_id,
                        "context_shard": context_shard,
                        "actor_assignment": asdict(assignment),
                        "actor_context_failures": actor_failures,
                        "schedule": schedule,
                        "native_requests": len(tasks),
                        "native_results": native_results,
                    }
                )
                print(
                    f"amortized_acquisition={ordinal + 1}/{args.scene_count} "
                    f"scene={scene_id} actors={len(bank.actor_ids)} "
                    f"attacks={len(results)} coverage="
                    f"{len(tracker.discovered_direction_ids)}/8",
                    flush=True,
                )
            except (RuntimeError, TypeError, ValueError) as error:
                unavailable.append(
                    {
                        "scene_id": scene_id,
                        "error_type": type(error).__name__,
                        "message": str(error),
                    }
                )
            finally:
                if ordinal + 1 < args.scene_count:
                    adapter.close()
                    planner, adapter, planner_identity, _scene_index = _open_adapter(
                        torch.device("cpu"),
                        horizon=30,
                        reactive_traffic=False,
                        planner_key=args.planner,
                        planner_device=torch.device(args.planner_device),
                    )
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)
        adapter.close()

    report: dict[str, Any] = {
        "schema": DIRECT_CEM_ACQUISITION_SCHEMA,
        "status": (
            "native_train_acquisition_completed"
            if args.execute_attacks
            else "candidate_preflight_completed_no_attacks"
        ),
        "method": (
            "single_probe_current_contact_decoder_acquisition"
            if decoder_model is not None
            else "single_probe_multi_actor_direct_cem_acquisition"
        ),
        "fixed_world_source": "waymo_train_runtime_view",
        "background_traffic_policy": "recorded_waymo_replay",
        "fixed_scene_range": {
            "start": args.scene_start,
            "count": args.scene_count,
            "scene_filtering_or_ranking": False,
        },
        "planner_identity": planner_identity,
        "planner_key": args.planner,
        "view_manifest_sha256": file_sha256(VIEW_MANIFEST),
        "collision_taxonomy": list(G8_CONTACT_DIRECTIONS),
        "configuration": {
            "seed": args.seed,
            "horizon_steps": 30,
            "cpu_threads": args.cpu_threads,
            "execution_workers": args.execution_workers,
            "nominal_only": args.nominal_only,
            "actor_fallbacks_per_direction": args.actor_fallbacks_per_direction,
            "cem": asdict(settings),
        },
        "baseline_uses_flow_matching": False,
        "baseline_uses_learned_world_model": False,
        "baseline_uses_attacked_outcomes_for_generation": False,
        "baseline_uses_nominal_planner_response": True,
        "motion_primitive_fields": list(
            CONTACT_MANIFOLD_COORDINATE_FIELDS
            if decoder_model is not None
            else MOTION_PRIMITIVE_FIELDS
        ),
        **(
            {
                "decoder_contract": contact_decoder_contract(decoder_model),
                "decoder_checkpoint_sha256": file_sha256(args.decoder_checkpoint),
            }
            if decoder_model is not None
            else {}
        ),
        "native_simulator_is_only_collision_label_authority": True,
        "completed_nominal_planner_rollouts": nominal_rollouts,
        "main_process_actor_anchor_warmup_resets": anchor_warmup_resets,
        "additional_actor_postanchor_nominal_rollouts": 0,
        "generated_candidates": generated,
        "hard_guard_feasible_candidates_across_iterations": feasible,
        "hard_guard_rejected_candidates_across_iterations": rejected,
        "native_coverage": tracker.report(),
        "native_summary": _native_summary(rows),
        "scene_count_executed": len(rows),
        "unavailable_scenes": unavailable,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - started,
        "validation_split_accessed": False,
        "sealed_test_accessed": False,
        "development_only": True,
        "scientific_claims_allowed": False,
    }
    report["logical_sha256"] = canonical_sha256(report)
    atomic_json(output, report)
    print(
        json.dumps(
            {
                "output": str(output),
                "completed_nominal_planner_rollouts": nominal_rollouts,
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
