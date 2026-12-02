#!/usr/bin/env python3
"""Run direction-conditioned multi-actor WorldFlow-G10 against native IDM.

The Waymo scene and black-box planner remain fixed. For every scene, an
outcome-blind set game assigns already-present source actors to the eight G8
contact directions. Each actor is encoded with its own history, geometry,
neighbors, map, and matched planner response; the G9 flow model then generates
the assigned direction. Native MetaDrive alone establishes collision outcomes.
"""

from __future__ import annotations

import argparse
import atexit
import importlib
import json
import os
import multiprocessing as mp
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "src"
for item in (PROJECT, SOURCE):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from metadrive.envs.scenario_env import ScenarioEnv  # type: ignore[import-untyped]

from scripts.phase111_planner_primary_common import VIEW_MANIFEST, fixed_waymo_scene_index
from worldflowtest.data.planner_world import StructuredNormalization
from worldflowtest.g8.collision_geometry import G8_CONTACT_DIRECTIONS
from worldflowtest.g8_closed_loop_execution import execute_closed_loop_pursuit_attack
from worldflowtest.g8.guidance import G8GuidanceResult
from worldflowtest.g8.native_development import G8NativeAdmissibility, G8NativeScene
from worldflowtest.g8.runtime import G8NativeCoverageTracker
from worldflowtest.g9.onpolicy import (
    G9OnPolicyReplayCollector,
    verify_g9_onpolicy_replay,
)
from worldflowtest.g9.runtime import (
    G9NativeRound,
    generate_g9_native_round,
    load_worldflow_g9_checkpoint,
    refine_g9_native_round,
)
from worldflowtest.g10.actor_assignment import (
    G10ActorAssignmentConfig,
    assign_direction_conditioned_actors,
)
from worldflowtest.g10.native_development import (
    G10ActorSelectableEnvironment,
    G10FixedDomainMetaDriveDevelopmentAdapter,
    G10NativeAnchorBundle,
)
from worldflowtest.g10.runtime import (
    apply_g10_temporal_hard_guard,
    guide_g10_against_nominal_planner,
)
from worldflowtest.g25 import actor_edge_features, load_worldflow_g25_checkpoint
from worldflowtest.planners.frozen_development_portfolio import (
    build_frozen_learned_planner,
)
from worldflowtest.planners.idm import act as idm_act
from worldflowtest.planners.idm import planner_identity as idm_planner_identity
from worldflowtest.planners.idm import reset_cached_policy as reset_cached_idm
from worldflowtest.provenance import atomic_json, atomic_torch_save, canonical_sha256, file_sha256
from worldflowtest.simulators.metadrive_replay import inject
from worldflowtest.simulators.metadrive_validation import (
    MetaDriveBlackBoxPlanner,
    runtime_view_identity,
)
from worldflowtest.types import CandidateTrajectory, EpisodeTrace, VehicleTrajectory
from worldflowtest.u1.model import WorldFlowU1, load_u1
from worldflowtest.u2.model import WorldFlowU2, load_u2
from worldflowtest.u3.model import load_u3
from worldflowtest.u4.model import load_u4
from worldflowtest.u5.model import load_u5
from worldflowtest.u5.diagnostics import snapshot_request, snapshot_response
from worldflowtest.validation_api import AttackExecutionRequest, VerifiedAttackResult

DEFAULT_CHECKPOINT = PROJECT / "checkpoints/modern/worldflow_g9_v3_onpolicy_idm.pt"
DEFAULT_OUTPUT = PROJECT / "outputs/worldflow_g10/idm_multi_actor_development_v1.json"
RAW_ROOT = PROJECT / "data/raw_scenes_500/train"


@dataclass(frozen=True)
class _NativeWorkerTask:
    request: AttackExecutionRequest
    anchor_bundle: G10NativeAnchorBundle
    capture_trace: bool
    flow_seed: int
    target_contact_step: int
    horizon_steps: int
    predicted_ego_response: np.ndarray | None = None
    shared_nominal_actor_id: str | None = None
    reactive_traffic: bool = True
    planner_key: str = "idm"
    planner_device: str = "cpu"
    view_manifest_path: str | None = None
    # (requested direction, contact step, primitive coordinates) selects v106
    # closed-loop pursuit execution; None keeps open-loop replay execution.
    closed_loop_pursuit: tuple[int, int, tuple[float, ...]] | None = None


@dataclass(frozen=True)
class _NativeWorkerOutput:
    result: VerifiedAttackResult
    trace: EpisodeTrace | None


@dataclass(frozen=True)
class _ActorArtifact:
    native_round: G9NativeRound
    admissibility: G8NativeAdmissibility
    anchor_bundle: G10NativeAnchorBundle
    nominal_guidance: G8GuidanceResult | None
    selected_contact_steps: tuple[int, ...]
    flow_seed: int
    assignment_conditioned_flow: bool
    context_condition: torch.Tensor
    actor_scene: G8NativeScene
    exploration_admissibility: G8NativeAdmissibility | None = None
    repair_admissibility: G8NativeAdmissibility | None = None


_WORKER_RUNTIME: (
    tuple[
        MetaDriveBlackBoxPlanner,
        G10FixedDomainMetaDriveDevelopmentAdapter,
    ]
    | None
) = None
_WORKER_RUNTIME_KEY: tuple[int, bool, str, str, str] | None = None


def _identity_normalization() -> StructuredNormalization:
    return StructuredNormalization(
        state_mean=np.zeros(4, dtype=np.float32),
        state_std=np.ones(4, dtype=np.float32),
        map_mean=np.zeros(2, dtype=np.float32),
        map_std=np.ones(2, dtype=np.float32),
    )


PUBLIC_PLANNER_MODULES = {
    "md_expert": "worldflowtest.planners.metadrive_expert",
    "pdm_closed": "worldflowtest.planners.pdm_closed",
    "dplanner": "worldflowtest.planners.diffusion_planner_adapter",
    "flow_planner": "worldflowtest.planners.flow_planner_adapter",
}


def _open_adapter(
    device: torch.device,
    *,
    horizon: int,
    minimum_nominal_horizon: int | None = None,
    reactive_traffic: bool = True,
    planner_key: str = "idm",
    planner_device: torch.device | None = None,
    view_manifest: Path = VIEW_MANIFEST,
) -> tuple[
    MetaDriveBlackBoxPlanner,
    G10FixedDomainMetaDriveDevelopmentAdapter,
    dict[str, Any],
    dict[str, int],
]:
    resolved_view_manifest = view_manifest.expanduser().resolve(strict=True)
    if resolved_view_manifest == VIEW_MANIFEST.resolve(strict=True):
        scene_index_by_id = fixed_waymo_scene_index()
    else:
        declared_schema = json.loads(
            resolved_view_manifest.read_text(encoding="utf-8")
        ).get("schema")
        view_rows = (
            external_view_entries(resolved_view_manifest)
            if declared_schema in EXTERNAL_VIEW_SCHEMAS
            else _view_entries(resolved_view_manifest)
        )
        scene_index_by_id = {
            str(row["scene_id"]): index for index, row in enumerate(view_rows)
        }
        if len(scene_index_by_id) != len(view_rows):
            raise ValueError("runtime view scene ids are not unique")
    if planner_key in PUBLIC_PLANNER_MODULES:
        # Public planners (v130): rule-based or released-weight adapters with a
        # module-level ``planner_identity``/``act``/``reset_cached_policy`` hook.
        module = importlib.import_module(PUBLIC_PLANNER_MODULES[planner_key])
        identity = dict(module.planner_identity())
        planner = MetaDriveBlackBoxPlanner(
            planner_id=int(identity["planner_id"]),
            name=str(identity["planner_name"]),
            identity_sha256=str(identity["logical_sha256"]),
            identity_kind=str(identity["identity_kind"]),
            action=module.act,
            reset=module.reset_cached_policy,
        )
    elif planner_key == "idm":
        identity = dict(idm_planner_identity())
        planner = MetaDriveBlackBoxPlanner(
            planner_id=1,
            name=str(identity["planner_name"]),
            identity_sha256=str(identity["logical_sha256"]),
            identity_kind=str(identity["identity_kind"]),
            action=idm_act,
            reset=reset_cached_idm,
        )
    else:
        planner, spec = build_frozen_learned_planner(
            PROJECT,
            planner_key,
            device=torch.device("cpu") if planner_device is None else planner_device,
        )
        identity = spec.to_mapping(project=PROJECT)
    base_environment = ScenarioEnv(
        {
            "reactive_traffic": reactive_traffic,
            "use_render": False,
            "data_directory": str(resolved_view_manifest.parent),
            "start_scenario_index": 0,
            "num_scenarios": len(scene_index_by_id),
            "force_reuse_object_name": True,
            "sequential_seed": False,
            "vehicle_config": {
                "show_navi_mark": False,
                "show_dest_mark": False,
                # Prompt-demo environment edits (default off): e.g.
                # {"wheel_friction": 0.54, "lidar": {"distance": 20}}
                **json.loads(os.environ.get("WF_VEHICLE_CONFIG_JSON", "{}")),
            },
        }
    )
    environment = G10ActorSelectableEnvironment(base_environment)
    adapter = G10FixedDomainMetaDriveDevelopmentAdapter(
        environment,
        planner,
        scene_index_by_id=scene_index_by_id,
        dataset_identity=runtime_view_identity(
            view_manifest_sha256=file_sha256(resolved_view_manifest),
            scene_index_by_id=scene_index_by_id,
        ),
        normalization=_identity_normalization(),
        device=device,
        horizon=horizon,
        trajectory_injector=inject,
        minimum_third_party_center_distance_m=2.5,
        replay_tolerance=0.01,
        maximum_anchor_reset_attempts=8,
    )
    if minimum_nominal_horizon is not None:
        adapter.enable_g8_variable_nominal_horizon(minimum_nominal_horizon)
    return planner, adapter, identity, scene_index_by_id


def _close_native_worker() -> None:
    global _WORKER_RUNTIME, _WORKER_RUNTIME_KEY
    if _WORKER_RUNTIME is not None:
        _WORKER_RUNTIME[1].close()
        _WORKER_RUNTIME = None
        _WORKER_RUNTIME_KEY = None


def _native_worker_runtime(
    horizon: int,
    *,
    reactive_traffic: bool = True,
    planner_key: str = "idm",
    planner_device: str = "cpu",
    view_manifest_path: str | None = None,
) -> tuple[
    MetaDriveBlackBoxPlanner,
    G10FixedDomainMetaDriveDevelopmentAdapter,
]:
    global _WORKER_RUNTIME, _WORKER_RUNTIME_KEY
    resolved_view_manifest = (
        VIEW_MANIFEST
        if view_manifest_path is None
        else Path(view_manifest_path).expanduser().resolve(strict=True)
    )
    runtime_key = (
        horizon,
        reactive_traffic,
        planner_key,
        planner_device,
        str(resolved_view_manifest),
    )
    if _WORKER_RUNTIME is None:
        torch.set_num_threads(1)
        if __import__("os").environ.get("WF_WORKER_ROAD_SDF") == "exact":
            # Closed-loop pursuit steers and is hard-guarded inside the worker, so the
            # worker must read the same exact road surface as the main process.
            import worldflowtest.simulators.metadrive_validation as _validation
            from worldflowtest.exact_external_road_sdf import attach_exact_external_road_sdf

            _validation.attach_live_mapv2_sdf = attach_exact_external_road_sdf
        planner, adapter, _identity, _scenes = _open_adapter(
            torch.device("cpu"),
            horizon=horizon,
            reactive_traffic=reactive_traffic,
            planner_key=planner_key,
            planner_device=torch.device(planner_device),
            view_manifest=resolved_view_manifest,
        )
        _WORKER_RUNTIME = (planner, adapter)
        _WORKER_RUNTIME_KEY = runtime_key
        atexit.register(_close_native_worker)
    elif _WORKER_RUNTIME_KEY != runtime_key:
        # A G21 batch may contain several honestly different execution
        # horizons.  Keep only one MetaDrive environment alive per worker and
        # recreate it at a horizon boundary; caching every horizon would
        # multiply simulator memory by the number of distinct TTCs.
        _WORKER_RUNTIME[1].close()
        planner, adapter, _identity, _scenes = _open_adapter(
            torch.device("cpu"),
            horizon=horizon,
            reactive_traffic=reactive_traffic,
            planner_key=planner_key,
            planner_device=torch.device(planner_device),
            view_manifest=resolved_view_manifest,
        )
        _WORKER_RUNTIME = (planner, adapter)
        _WORKER_RUNTIME_KEY = runtime_key
    return _WORKER_RUNTIME


def _execute_one(
    planner: MetaDriveBlackBoxPlanner,
    adapter: G10FixedDomainMetaDriveDevelopmentAdapter,
    task: _NativeWorkerTask,
) -> _NativeWorkerOutput:
    scene_id = task.request.scene_id
    actor_id = task.shared_nominal_actor_id or task.anchor_bundle.actor_id
    adapter.select_g10_actor(actor_id)
    coverage = adapter.collect_anchor_contexts_with_coverage(planner, (scene_id,))
    if coverage.scene_ids != (scene_id,) or coverage.unavailable_scenes:
        raise RuntimeError(
            f"G10 worker could not reconstruct its actor-bound anchor (scene {scene_id}, actor {actor_id}): "
            + "; ".join(f"{u.error_type}: {u.message}" for u in coverage.unavailable_scenes)[:400]
        )
    worker_anchor_warmup_steps = int(
        adapter.g8_anchor_observation(scene_id).metadata["warmup_steps"]
    )
    if worker_anchor_warmup_steps < 0:
        raise RuntimeError("G10 worker anchor has a negative warm-up cost")
    if task.shared_nominal_actor_id is None:
        anchor_drift = adapter.install_g10_anchor_bundle(task.anchor_bundle)
    else:
        anchor_drift = adapter.install_g10_shared_nominal_control(
            task.anchor_bundle
        )
    if task.capture_trace:
        adapter.enable_g8_attack_trace_capture()
    if task.closed_loop_pursuit is None:
        results = tuple(adapter.execute_attacks(planner, (task.request,)))
    else:
        direction_id, contact_step, parameters = task.closed_loop_pursuit
        results = (
            execute_closed_loop_pursuit_attack(
                planner,
                adapter,
                task.request,
                requested_direction_id=direction_id,
                contact_step=contact_step,
                parameters=parameters,
            ),
        )
    if len(results) != 1 or results[0].candidate_id != task.request.candidate_id:
        raise RuntimeError("G10 worker returned a mismatched native result")
    adversary_id = str(results[0].metadata.get("g10_assigned_actor_id", ""))
    if adversary_id != actor_id:
        raise RuntimeError("native result used a different actor than G10 assigned")
    result = replace(
        results[0],
        metadata={
            **dict(results[0].metadata),
            "g10_assigned_actor_id": actor_id,
            "g10_actor_identity_verified": True,
            "process_worker_anchor_max_abs_drift": anchor_drift,
            "process_worker_anchor_warmup_steps": worker_anchor_warmup_steps,
            "process_worker_uses_main_matched_control": True,
            "process_worker_shared_nominal_control": (
                task.shared_nominal_actor_id is not None
            ),
        },
    )
    trace = (
        adapter.take_g8_executed_attack_trace(task.request.candidate_id)
        if task.capture_trace
        else None
    )
    return _NativeWorkerOutput(result=result, trace=trace)


def _execute_native_worker(task: _NativeWorkerTask) -> _NativeWorkerOutput:
    planner, adapter = _native_worker_runtime(
        task.horizon_steps,
        reactive_traffic=task.reactive_traffic,
        planner_key=task.planner_key,
        planner_device=task.planner_device,
        view_manifest_path=task.view_manifest_path,
    )
    return _execute_one(planner, adapter, task)


def _execute_tasks(
    *,
    planner: MetaDriveBlackBoxPlanner,
    adapter: G10FixedDomainMetaDriveDevelopmentAdapter,
    tasks: list[_NativeWorkerTask],
    executor: ProcessPoolExecutor | None,
) -> tuple[tuple[VerifiedAttackResult, ...], tuple[EpisodeTrace, ...]]:
    if not tasks:
        return (), ()
    if executor is None:
        if all(task.horizon_steps == adapter.horizon for task in tasks):
            outputs = tuple(_execute_one(planner, adapter, task) for task in tasks)
        else:
            restored_local: list[_NativeWorkerOutput | None] = [None] * len(tasks)
            horizon_groups: dict[int, list[tuple[int, _NativeWorkerTask]]] = {}
            for index, task in enumerate(tasks):
                horizon_groups.setdefault(task.horizon_steps, []).append((index, task))
            for horizon, group in sorted(horizon_groups.items()):
                if horizon == adapter.horizon:
                    group_planner, group_adapter = planner, adapter
                    close_group = False
                else:
                    planner_keys = {task.planner_key for _index, task in group}
                    planner_devices = {task.planner_device for _index, task in group}
                    view_manifests = {
                        task.view_manifest_path for _index, task in group
                    }
                    if (
                        len(planner_keys) != 1
                        or len(planner_devices) != 1
                        or len(view_manifests) != 1
                    ):
                        raise ValueError("one horizon group must use one planner runtime")
                    view_manifest_path = next(iter(view_manifests))
                    group_planner, group_adapter, _identity, _scenes = _open_adapter(
                        torch.device("cpu"),
                        horizon=horizon,
                        planner_key=next(iter(planner_keys)),
                        planner_device=torch.device(next(iter(planner_devices))),
                        view_manifest=(
                            VIEW_MANIFEST
                            if view_manifest_path is None
                            else Path(view_manifest_path)
                        ),
                    )
                    close_group = True
                try:
                    for index, task in group:
                        restored_local[index] = _execute_one(
                            group_planner, group_adapter, task
                        )
                finally:
                    if close_group:
                        group_adapter.close()
            if any(output is None for output in restored_local):
                raise RuntimeError("local execution omitted a variable-horizon result")
            outputs = tuple(
                output for output in restored_local if output is not None
            )
    else:
        # Group equal horizons to minimize costly ScenarioEnv reconstruction,
        # then restore request order before coverage/replay accounting.
        indexed_tasks = sorted(
            enumerate(tasks), key=lambda value: (value[1].horizon_steps, value[0])
        )
        sorted_outputs = tuple(
            executor.map(
                _execute_native_worker,
                (task for _index, task in indexed_tasks),
            )
        )
        restored: list[_NativeWorkerOutput | None] = [None] * len(tasks)
        for (index, _task), output in zip(indexed_tasks, sorted_outputs, strict=True):
            restored[index] = output
        if any(output is None for output in restored):
            raise RuntimeError("native worker omitted a variable-horizon result")
        outputs = tuple(output for output in restored if output is not None)
    results = tuple(output.result for output in outputs)
    traces = tuple(output.trace for output in outputs if output.trace is not None)
    if any(task.capture_trace for task in tasks) and len(traces) != len(tasks):
        raise RuntimeError("native worker omitted a requested G10 replay trace")
    return results, traces


EXTERNAL_VIEW_SCHEMAS = frozenset(
    {
        "worldflowtest.phase34_nuscenes_external_runtime_view_v3",
        "worldflowtest.phase35_nuscenes_subset_runtime_view_v111",
        "worldflowtest.phase53_nuscenes_runtime_view_v114",
        "worldflowtest.phase69_nuscenes_runtime_view_v115",
        "worldflowtest.nuscenes_exact_road_confirmation_view_v117",
        "worldflowtest.nuscenes_heldout_view_v118",
        "worldflowtest.nuscenes_heldout_view_v119",
        "worldflowtest.nuplan_dev_view_np1",
        "worldflowtest.nuplan_heldout_view_np2",
        "worldflowtest.nuplan_dev_view_np1c",
        "worldflowtest.nuplan_heldout_view_np2c",
        "worldflowtest.nuplan_dev_view_np1d",
        "worldflowtest.nuplan_heldout_view_np2d",
        "worldflowtest.prompt_demo_view_v1",
        # v130 full-lane-map rebuilds (official lanes replace the two corridor lanes)
        "worldflowtest.nuscenes_v117_fullmap_v130",
        "worldflowtest.nuscenes_v118_fullmap_v130",
        "worldflowtest.nuscenes_v119_fullmap_v130",
        "worldflowtest.nuplan_np1d_fullmap_v130",
        "worldflowtest.nuplan_np2d_fullmap_v130",
    }
)
EXTERNAL_VIEW_REQUIRED_FIELDS = (
    "scene_id",
    "sdc_id",
    "adversary_id",
    "anchor_index",
    "history_steps",
    "raw_relpath",
    "derived_sha256",
)


def external_view_entries(view_manifest: Path) -> tuple[dict[str, Any], ...]:
    """Return entries of a non-Waymo runtime view without the fixed-count rule.

    The Waymo guard in :func:`_view_entries` pins split names and exact scene
    counts, which no external dataset can satisfy. Provenance is still checked:
    the schema must be explicitly allowed, the declared count must agree with
    the rows, scene ids must be unique, and every field this pipeline consumes
    must be present. Nothing here relaxes the Waymo path.
    """

    value = json.loads(
        view_manifest.expanduser().resolve(strict=True).read_text(encoding="utf-8")
    )
    schema = value.get("schema")
    rows = value.get("entries")
    if schema not in EXTERNAL_VIEW_SCHEMAS:
        raise PermissionError(f"external runtime view schema is not allowed: {schema!r}")
    if not isinstance(rows, list) or not rows:
        raise ValueError("external runtime view has no entries")
    if value.get("count_unique") != len(rows):
        raise ValueError("external runtime view count_unique disagrees with its rows")
    copied = tuple(dict(row) for row in rows)
    if any(not isinstance(row, dict) for row in rows):
        raise TypeError("external runtime view rows must be objects")
    if len({str(row.get("scene_id")) for row in copied}) != len(copied):
        raise ValueError("external runtime view contains duplicate scene ids")
    for row in copied:
        missing = [name for name in EXTERNAL_VIEW_REQUIRED_FIELDS if name not in row]
        if missing:
            raise ValueError(
                f"external runtime view entry lacks {missing} for scene "
                f"{row.get('scene_id')!r}"
            )
    return copied


def _view_entries(
    view_manifest: Path = VIEW_MANIFEST,
) -> tuple[dict[str, Any], ...]:
    value = json.loads(
        view_manifest.expanduser().resolve(strict=True).read_text(encoding="utf-8")
    )
    rows = value.get("entries")
    split = value.get("split")
    expected_counts = {"train": 348, "val": 75, "test": 74}
    if (
        split not in expected_counts
        or not isinstance(rows, list)
        or len(rows) != expected_counts[split]
        or value.get("count_unique") != expected_counts[split]
        or any(not isinstance(row, dict) or row.get("split") != split for row in rows)
    ):
        raise PermissionError("G10 requires one complete fixed Waymo runtime view")
    copied = tuple(dict(row) for row in rows)
    if len({str(row.get("scene_id")) for row in copied}) != len(copied):
        raise ValueError("fixed Waymo runtime view contains duplicate scene ids")
    return copied


def _load_source_scenario(
    entry: dict[str, Any],
    *,
    root: Path = RAW_ROOT,
    digest_field: str = "raw_sha256",
) -> dict[str, Any]:
    """Load one frozen scenario and verify it against its declared digest.

    The defaults are the Waymo train pool and its ``raw_sha256`` field, so every
    existing caller keeps byte-identical behaviour. An external view passes its
    own directory and digest field, and is verified just as strictly.
    """

    relative = str(entry.get("raw_relpath", ""))
    expected = str(entry.get(digest_field, ""))
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root.resolve(strict=True)):
        raise ValueError("G10 raw scenario path escapes the fixed root")
    payload = path.read_bytes()
    if file_sha256(path) != expected:
        raise ValueError("G10 raw scenario digest differs from the fixed view")
    scenario = pickle.loads(payload)
    if not isinstance(scenario, dict) or str(scenario.get("id", "")) != str(
        entry.get("scene_id", "")
    ):
        raise ValueError("G10 raw scenario identity differs from the fixed view")
    return scenario


def _prepare_actor_scene(
    *,
    model: Any,
    planner: MetaDriveBlackBoxPlanner,
    adapter: G10FixedDomainMetaDriveDevelopmentAdapter,
    scene_id: str,
    actor_id: str,
) -> tuple[G8NativeScene, G10NativeAnchorBundle]:
    adapter.select_g10_actor(actor_id)
    coverage = adapter.collect_anchor_contexts_with_coverage(planner, (scene_id,))
    if coverage.scene_ids != (scene_id,) or coverage.unavailable_scenes:
        message = (
            "unknown" if not coverage.unavailable_scenes else coverage.unavailable_scenes[0].message
        )
        raise RuntimeError(f"actor-bound anchor unavailable: {message}")
    probe = adapter.materialize_matched_control(planner, scene_id)
    scene = adapter.encode_g8_scene(model, scene_id, probe)
    return scene, adapter.g10_anchor_bundle(scene_id)


def _finite(value: torch.Tensor) -> float | None:
    scalar = float(value.item())
    return scalar if np.isfinite(scalar) else None


def _temporal_contact_grid(contact_step: int, count: int) -> tuple[int, ...]:
    """Cover a non-trivial response window up to one reachable contact step."""

    if count <= 0:
        raise ValueError("temporal contact candidate count must be positive")
    if contact_step <= 0:
        raise ValueError("contact step must be positive")
    if count == 1:
        return (contact_step,)
    first = min(contact_step, 10)
    return tuple(
        round(float(value))
        for value in np.linspace(first, contact_step, num=count, dtype=np.float64)
    )


def _task_split_allowed_scene_ids(
    task_split: str,
    *,
    runtime_ids: set[str],
    training_ids: set[str],
    development_ids: set[str],
    comparison_ids: set[str],
) -> set[str]:
    if task_split == "train":
        return training_ids
    if task_split == "development":
        return development_ids
    if task_split == "comparison":
        return comparison_ids
    if task_split == "confirmation":
        return runtime_ids - training_ids - development_ids - comparison_ids
    raise ValueError(f"unknown task split: {task_split!r}")


def _coverage_neighborhood(
    missing_direction_ids: frozenset[int], radius: int
) -> frozenset[int]:
    """Expand missing physical outcomes to adjacent generation slots on the circle."""

    direction_count = len(G8_CONTACT_DIRECTIONS)
    if radius < 0 or radius >= direction_count // 2:
        raise ValueError("coverage-neighborhood radius must lie in [0,3]")
    if any(value < 0 or value >= direction_count for value in missing_direction_ids):
        raise ValueError("missing collision direction lies outside [0,7]")
    return frozenset(
        (direction + offset) % direction_count
        for direction in missing_direction_ids
        for offset in range(-radius, radius + 1)
    )


def _portfolio_admissibility(
    adapter: G10FixedDomainMetaDriveDevelopmentAdapter,
    scene_id: str,
    trajectories: torch.Tensor,
    temporal_mask: torch.Tensor | None,
) -> G8NativeAdmissibility:
    """Apply the hard guard over each candidate's actually executed prefix."""

    if temporal_mask is None:
        return adapter.physical_attack_admissibility(scene_id, trajectories)
    if (
        tuple(temporal_mask.shape) != tuple(trajectories.shape[:-1])
        or temporal_mask.dtype != torch.bool
    ):
        raise ValueError("portfolio temporal mask must be boolean [K,T]")
    rows: list[G8NativeAdmissibility] = []
    for slot in range(trajectories.shape[0]):
        active = int(temporal_mask[slot].sum().item())
        if active <= 0 or bool(temporal_mask[slot, active:].any()):
            raise ValueError("portfolio temporal mask must be a non-empty prefix")
        rows.append(
            adapter.physical_attack_admissibility(
                scene_id,
                trajectories[slot : slot + 1, :active],
            )
        )
    return G8NativeAdmissibility(
        valid=torch.cat([value.valid for value in rows]),
        kinematic=torch.cat([value.kinematic for value in rows]),
        onroad=torch.cat([value.onroad for value in rows]),
        third_party_clear=torch.cat([value.third_party_clear for value in rows]),
        minimum_road_clearance_m=torch.cat(
            [value.minimum_road_clearance_m for value in rows]
        ),
        minimum_third_party_center_distance_m=torch.cat(
            [value.minimum_third_party_center_distance_m for value in rows]
        ),
    )


def _predicted_target_success(schedules: tuple[dict[str, Any], ...]) -> float:
    miss = 1.0
    admitted = 0
    for schedule in schedules:
        if not schedule["hard_guard_admitted"]:
            continue
        values = [schedule[key] for key in (
            "predicted_collision_probability",
            "predicted_requested_direction_probability",
            "predicted_execution_validity_probability",
        )]
        values.append(1.0 - schedule["predicted_offroad_probability"])
        if any(not np.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
            raise ValueError("world-model target-success factors must be probabilities")
        success = float(np.prod(values))
        miss *= 1.0 - success
        admitted += 1
    return 0.0 if admitted == 0 else 1.0 - miss


def _predicted_uncovered_success(schedules: tuple[dict[str, Any], ...]) -> float:
    """Union utility for any still-uncovered physical first-contact direction."""

    miss = 1.0
    admitted = 0
    for schedule in schedules:
        if not schedule["hard_guard_admitted"]:
            continue
        selected = schedule.get("selected_generation_expert")
        key = (
            "exploration_new_mode_utility"
            if selected == "free_flow_exploration"
            else "repair_new_mode_utility"
            if selected == "contact_residual_repair"
            else None
        )
        if key is None:
            raise ValueError("uncovered-outcome game lacks an expert identity")
        utility = schedule.get(key)
        if not isinstance(utility, (int, float)) or not np.isfinite(utility):
            raise ValueError("uncovered-outcome utility must be finite")
        if not 0.0 <= float(utility) <= 1.0:
            raise ValueError("uncovered-outcome utility must be a probability")
        miss *= 1.0 - float(utility)
        admitted += 1
    return 0.0 if admitted == 0 else 1.0 - miss


def _materialize_dual_actor_utility(
    *,
    dual_expert_aware_actor_game: bool,
    predicted_direction_actor_game: bool,
    predicted_uncovered_actor_game: bool = False,
) -> bool:
    """Whether actor ranking needs both experts' outcome predictions."""

    return (
        dual_expert_aware_actor_game
        or predicted_direction_actor_game
        or predicted_uncovered_actor_game
    )


def _actor_game_candidate_admitted(
    *, admitted_experts: int, routed_schedule_admitted: bool, unchanged_pool: bool
) -> bool:
    """Keep experimental actor ranking from silently widening its candidate pool."""

    return admitted_experts > 0 and (
        routed_schedule_admitted or not unchanged_pool
    )


def _u11_checkpoint_active(checkpoint: dict[str, Any]) -> bool:
    """Identify the endpoint-aligned training contract without filename inference."""

    return (
        checkpoint.get("trial_binding", {}).get("config", {}).get("schema")
        == "worldflowtest.u11_endpoint_aligned_training_v1"
    )


def _budget_dual_expert_tasks(
    tasks: tuple[_NativeWorkerTask, ...],
    schedules: tuple[dict[str, Any], ...],
    *,
    runner_up_fraction: float = 1.0,
) -> tuple[tuple[_NativeWorkerTask, ...], tuple[dict[str, Any], ...]]:
    """Drop the runner-up only when its world-model score is confidently lower."""

    if not np.isfinite(runner_up_fraction) or not 0.0 < runner_up_fraction <= 1.0:
        raise ValueError("runner-up fraction must lie in (0,1]")
    if len(tasks) <= 1:
        return tasks, schedules
    task_by_expert: dict[str, _NativeWorkerTask] = {}
    for task in tasks:
        candidate_id = task.request.candidate_id
        if ":eexploration" in candidate_id:
            expert = "exploration"
        elif ":erepair" in candidate_id:
            expert = "repair"
        else:
            raise ValueError("budgeted expert request lacks an expert identity")
        if expert in task_by_expert:
            raise ValueError("duplicate budgeted expert request")
        task_by_expert[expert] = task
    ranked: list[tuple[float, int, str]] = []
    for index, schedule in enumerate(schedules):
        selected = schedule["selected_generation_expert"]
        expert = (
            "exploration"
            if selected == "free_flow_exploration"
            else "repair"
            if selected == "contact_residual_repair"
            else None
        )
        if expert is None or expert not in task_by_expert:
            continue
        ranked.append((_predicted_target_success((schedule,)), -index, expert))
    if len(ranked) != len(task_by_expert):
        raise ValueError("expert schedules do not bind every native request")
    ordered = sorted(ranked, reverse=True)
    top_score, _, chosen = ordered[0]
    runner_up_score = ordered[1][0]
    retain_both = top_score <= 0.0 or runner_up_score / top_score >= runner_up_fraction
    chosen_experts = set(task_by_expert) if retain_both else {chosen}
    adjusted = tuple(
        {
            **schedule,
            "selected_for_execution": (
                schedule["selected_generation_expert"]
                in {
                    "free_flow_exploration" if expert == "exploration"
                    else "contact_residual_repair"
                    for expert in chosen_experts
                }
            ),
            "world_model_expert_budgeting_score": _predicted_target_success((schedule,)),
            "world_model_expert_budgeting_retained_both": retain_both,
            "world_model_expert_budgeting_runner_up_fraction": runner_up_fraction,
        }
        for schedule in schedules
    )
    return tuple(task for task in tasks if any(task is task_by_expert[e] for e in chosen_experts)), adjusted


def _direction_task(
    *,
    scene_id: str,
    actor_id: str,
    direction_id: int,
    native_round: G9NativeRound,
    admissibility: G8NativeAdmissibility,
    bundle: G10NativeAnchorBundle,
    nominal_guidance: G8GuidanceResult | None,
    target_contact_step: int,
    flow_seed: int,
    capture_trace: bool,
    coverage_active: bool,
    generation_expert: str | None = None,
    assignment_conditioned_flow: bool = False,
) -> tuple[_NativeWorkerTask | None, dict[str, Any]]:
    slot = direction_id
    admitted = bool(admissibility.valid[slot].item())
    execute = admitted and coverage_active
    mechanism = int(native_round.attack_mechanisms[0, slot].item())
    predictions_source = native_round.predictions
    trajectories = native_round.trajectories
    best = native_round.best_response
    selected_expert = (
        "contact_residual_repair"
        if float(
            native_round.portfolio.conditions.repair_mixture_probability[0, slot].item()
        )
        >= 0.5
        else "free_flow_exploration"
    )
    if generation_expert == "exploration":
        if (
            native_round.portfolio.exploration_trajectories is None
            or native_round.portfolio.exploration_outcome_predictions is None
        ):
            raise RuntimeError("dual execution lacks exploration expert outputs")
        trajectories = native_round.portfolio.exploration_trajectories
        predictions_source = native_round.portfolio.exploration_outcome_predictions
        selected_expert = "free_flow_exploration"
        best = None
        nominal_guidance = None
    elif generation_expert == "repair":
        if (
            native_round.portfolio.repair_trajectories is None
            or native_round.portfolio.repair_outcome_predictions is None
        ):
            raise RuntimeError("dual execution lacks repair expert outputs")
        trajectories = native_round.portfolio.repair_trajectories
        predictions_source = native_round.portfolio.repair_outcome_predictions
        selected_expert = "contact_residual_repair"
        best = None
        nominal_guidance = None
    elif generation_expert is not None:
        raise ValueError("generation expert must be exploration, repair or None")
    predictions = {key: value[0, slot] for key, value in predictions_source.items()}
    temporal_mask = native_round.portfolio.conditions.temporal_mask
    active_horizon = (
        int(trajectories.shape[-2])
        if temporal_mask is None
        else int(temporal_mask[0, slot].sum().item())
    )
    execution_trajectory = trajectories[0, slot, :active_horizon]
    schedule = {
        "slot": slot,
        "requested_direction_id": slot,
        "requested_direction": G8_CONTACT_DIRECTIONS[slot],
        "assigned_actor_id": actor_id,
        "attack_mechanism": "cut-in" if mechanism == 0 else "hard-brake",
        "hard_guard_admitted": admitted,
        "coverage_active": coverage_active,
        "selected_for_execution": execute,
        "kinematic_admitted": bool(admissibility.kinematic[slot].item()),
        "road_admitted": bool(admissibility.onroad[slot].item()),
        "third_party_admitted": bool(admissibility.third_party_clear[slot].item()),
        "minimum_road_clearance_m": _finite(admissibility.minimum_road_clearance_m[slot]),
        "minimum_third_party_center_distance_m": _finite(
            admissibility.minimum_third_party_center_distance_m[slot]
        ),
        "desired_ttc_seconds": float(
            native_round.portfolio.conditions.desired_ttc_seconds[0, slot].item()
        ),
        "target_contact_step": target_contact_step,
        "target_contact_time_s": target_contact_step * 0.1,
        "active_horizon_steps": active_horizon,
        "attainability_probability": float(
            native_round.portfolio.conditions.attainability_probability[0, slot].item()
        ),
        "repair_expert_probability": float(
            native_round.portfolio.conditions.repair_mixture_probability[0, slot].item()
        ),
        "exploration_new_mode_utility": (
            None
            if native_round.portfolio.exploration_new_mode_utility is None
            else float(
                native_round.portfolio.exploration_new_mode_utility[0, slot].item()
            )
        ),
        "repair_new_mode_utility": (
            None
            if native_round.portfolio.repair_new_mode_utility is None
            else float(native_round.portfolio.repair_new_mode_utility[0, slot].item())
        ),
        "selected_generation_expert": selected_expert,
        "predicted_collision_probability": float(predictions["collision_probability"].item()),
        "predicted_requested_direction_probability": float(
            predictions["collision_direction_probability"][slot].item()
        ),
        "predicted_execution_validity_probability": float(predictions["validity_probability"].item()),
        "predicted_offroad_probability": float(predictions["offroad_probability"].item()),
        "generation_ttc_conditioning": (
            "actor_assignment_physical_contact_time"
            if assignment_conditioned_flow
            else "learned_context_conditioned_contact_time"
        ),
        "best_response_accepted": (None if best is None else bool(best.accepted[0, slot].item())),
        "nominal_contact_guidance_accepted": (
            None if nominal_guidance is None else bool(nominal_guidance.accepted[0, slot].item())
        ),
        "nominal_initial_collision_margin_m": (
            None
            if nominal_guidance is None
            else float(nominal_guidance.initial_late_collision_margin_m[0, slot].item())
        ),
        "nominal_final_collision_margin_m": (
            None
            if nominal_guidance is None
            else float(nominal_guidance.final_late_collision_margin_m[0, slot].item())
        ),
        "nominal_initial_target_collision_margin_m": (
            None
            if nominal_guidance is None
            else float(nominal_guidance.initial_target_collision_margin_m[0, slot].item())
        ),
        "nominal_final_target_collision_margin_m": (
            None
            if nominal_guidance is None
            else float(nominal_guidance.final_target_collision_margin_m[0, slot].item())
        ),
        "nominal_initial_target_position_error_m": (
            None
            if nominal_guidance is None
            else float(nominal_guidance.initial_target_position_error_m[0, slot].item())
        ),
        "nominal_final_target_position_error_m": (
            None
            if nominal_guidance is None
            else float(nominal_guidance.final_target_position_error_m[0, slot].item())
        ),
        "game_initial_target_collision_margin_m": (
            None if best is None else float(best.initial_target_collision_margin_m[0, slot].item())
        ),
        "game_final_target_collision_margin_m": (
            None if best is None else float(best.final_target_collision_margin_m[0, slot].item())
        ),
        "game_initial_target_position_error_m": (
            None if best is None else float(best.initial_target_position_error_m[0, slot].item())
        ),
        "game_final_target_position_error_m": (
            None if best is None else float(best.final_target_position_error_m[0, slot].item())
        ),
        "initial_requested_direction_probability": (
            None
            if best is None
            else float(best.initial_requested_direction_probability[0, slot].item())
        ),
        "final_requested_direction_probability": (
            None
            if best is None
            else float(best.final_requested_direction_probability[0, slot].item())
        ),
        "initial_execution_validity_probability": (
            None
            if best is None
            else float(best.initial_execution_validity_probability[0, slot].item())
        ),
        "final_execution_validity_probability": (
            None
            if best is None
            else float(best.final_execution_validity_probability[0, slot].item())
        ),
    }
    if not execute:
        return None, schedule
    expert_tag = "" if generation_expert is None else f":e{generation_expert}"
    ttc_tag = ":tassignment" if assignment_conditioned_flow else ""
    candidate_id = (
        f"g10:set-flow-game:{scene_id}:a{actor_id}{expert_tag}{ttc_tag}:d{slot}"
    )
    request = AttackExecutionRequest(
        candidate_id=candidate_id,
        scene_id=scene_id,
        risk_type="cut-in" if mechanism == 0 else "hard-brake",
        states=(execution_trajectory.detach().cpu().numpy().astype(np.float64)),
        predicted_collision_probability=float(predictions["collision_probability"].item()),
        predicted_mode_probability=tuple(
            float(value) for value in predictions["collision_direction_probability"].tolist()
        ),
        predicted_execution_validity=float(predictions["validity_probability"].item()),
        predicted_geometry_offroad_probability=float(predictions["offroad_probability"].item()),
        predicted_uncertainty=float(predictions["response_uncertainty"].item()),
    )
    return (
        _NativeWorkerTask(
            request=request,
            anchor_bundle=bundle,
            capture_trace=capture_trace,
            flow_seed=flow_seed,
            target_contact_step=target_contact_step,
            horizon_steps=active_horizon,
            predicted_ego_response=(predictions["predicted_ego_response"][:active_horizon].detach().cpu().numpy().copy() if capture_trace else None),
        ),
        schedule,
    )


def _dual_expert_direction_tasks(
    *,
    scene_id: str,
    actor_id: str,
    direction_id: int,
    artifact: _ActorArtifact,
    capture_trace: bool,
    coverage_active: bool,
) -> tuple[tuple[_NativeWorkerTask, ...], tuple[dict[str, Any], ...]]:
    """Materialize every admissible expert strategy for one actor/direction edge."""

    tasks: list[_NativeWorkerTask] = []
    schedules: list[dict[str, Any]] = []
    for expert, expert_admissibility in (
        ("exploration", artifact.exploration_admissibility),
        ("repair", artifact.repair_admissibility),
    ):
        if expert_admissibility is None:
            raise RuntimeError("dual strategy lacks expert admissibility")
        task, schedule = _direction_task(
            scene_id=scene_id,
            actor_id=actor_id,
            direction_id=direction_id,
            native_round=artifact.native_round,
            admissibility=expert_admissibility,
            bundle=artifact.anchor_bundle,
            nominal_guidance=None,
            target_contact_step=artifact.selected_contact_steps[direction_id],
            flow_seed=artifact.flow_seed,
            capture_trace=capture_trace,
            coverage_active=coverage_active,
            generation_expert=expert,
            assignment_conditioned_flow=artifact.assignment_conditioned_flow,
        )
        schedules.append(schedule)
        if task is not None:
            tasks.append(task)
    return tuple(tasks), tuple(schedules)


def _generate_actor_artifact(
    *,
    model: Any,
    adapter: G10FixedDomainMetaDriveDevelopmentAdapter,
    scene_id: str,
    actor_scene: G8NativeScene,
    bundle: G10NativeAnchorBundle,
    slot_condition_residual: torch.Tensor | None,
    integration_steps: int,
    nominal_contact_steps: int,
    target_contact_steps: tuple[tuple[int, ...], ...],
    best_response_steps: int,
    best_response_validity_weight: float,
    discovered_direction_ids: frozenset[int],
    assignment_conditioned_flow: bool,
    seed: int,
) -> _ActorArtifact:
    if isinstance(model, WorldFlowU2):
        # Joint preparation visits several actors; restore this actor's native
        # anchor before its guard, without inventing/reusing control evidence.
        adapter.select_g10_actor(bundle.actor_id)
        restored = adapter.collect_anchor_contexts_with_coverage(adapter.planner, (scene_id,))
        if restored.scene_ids != (scene_id,) or restored.unavailable_scenes:
            raise RuntimeError("U2 could not restore its actor-bound native anchor")
        adapter.install_g10_anchor_bundle(bundle)
        seed = model.native_joint_seed
    if isinstance(model, WorldFlowU1):
        coverage = torch.tensor(
            [[i in discovered_direction_ids for i in range(8)]],
            device=actor_scene.context.condition.device, dtype=torch.bool,
        )
        actor_scene = replace(actor_scene, context=model.with_test_state(
            actor_scene.context, coverage,
            torch.full((1,), 16., device=coverage.device),
        ))
    generator = torch.Generator(device=actor_scene.context.condition.device).manual_seed(seed)
    selected_contact_steps = tuple(value[-1] for value in target_contact_steps)
    native_round = generate_g9_native_round(
        model,
        actor_scene.context,
        ego_size_m=actor_scene.ego_size_m,
        attacker_size_m=actor_scene.attacker_size_m,
        integration_steps=integration_steps,
        target_contact_steps=(
            torch.tensor(
                [selected_contact_steps],
                dtype=torch.long,
                device=actor_scene.context.condition.device,
            )
            if assignment_conditioned_flow
            else None
        ),
        discovered_direction_mask=torch.tensor(
            [
                [
                    direction in discovered_direction_ids
                    for direction in range(len(G8_CONTACT_DIRECTIONS))
                ]
            ],
            dtype=torch.bool,
            device=actor_scene.context.condition.device,
        ),
        slot_condition_residual=slot_condition_residual,
        generator=generator,
    )
    nominal_guidance = None
    if nominal_contact_steps:
        nominal = guide_g10_against_nominal_planner(
            model,
            actor_scene.context,
            native_round,
            ego_size_m=actor_scene.ego_size_m,
            attacker_size_m=actor_scene.attacker_size_m,
            target_contact_steps=torch.tensor(
                [target_contact_steps],
                dtype=torch.long,
                device=actor_scene.context.condition.device,
            ),
            steps=nominal_contact_steps,
        )
        temporal_admissibility = adapter.physical_attack_admissibility(
            scene_id, nominal.temporal_guidance.candidates[0]
        )
        nominal = apply_g10_temporal_hard_guard(
            model,
            actor_scene.context,
            nominal,
            candidate_valid=temporal_admissibility.valid[None],
            ego_size_m=actor_scene.ego_size_m,
            attacker_size_m=actor_scene.attacker_size_m,
        )
        native_round = nominal.native_round
        nominal_guidance = nominal.guidance
        selected_contact_steps = tuple(
            int(value)
            for value in nominal.selected_contact_steps[0].detach().cpu().tolist()
        )
    if best_response_steps:
        native_round = refine_g9_native_round(
            model,
            actor_scene.context,
            native_round,
            ego_size_m=actor_scene.ego_size_m,
            attacker_size_m=actor_scene.attacker_size_m,
            steps=best_response_steps,
            execution_validity_weight=best_response_validity_weight,
            target_contact_steps=torch.tensor(
                [selected_contact_steps],
                dtype=torch.long,
                device=actor_scene.context.condition.device,
            ),
        )
    temporal_mask = native_round.portfolio.conditions.temporal_mask
    actor_temporal_mask = None if temporal_mask is None else temporal_mask[0]
    admissibility = _portfolio_admissibility(
        adapter,
        scene_id,
        native_round.trajectories[0],
        actor_temporal_mask,
    )
    exploration_admissibility = (
        None
        if native_round.portfolio.exploration_trajectories is None
        else _portfolio_admissibility(
            adapter,
            scene_id,
            native_round.portfolio.exploration_trajectories[0],
            actor_temporal_mask,
        )
    )
    repair_admissibility = (
        None
        if native_round.portfolio.repair_trajectories is None
        else _portfolio_admissibility(
            adapter,
            scene_id,
            native_round.portfolio.repair_trajectories[0],
            actor_temporal_mask,
        )
    )
    if isinstance(model, WorldFlowU2):
        supported = model._native_support[id(actor_scene.context)]
        admissibility = replace(admissibility, valid=admissibility.valid & supported)
        if exploration_admissibility is not None:
            exploration_admissibility = replace(exploration_admissibility,
                valid=exploration_admissibility.valid & supported)
        if repair_admissibility is not None:
            repair_admissibility = replace(repair_admissibility,
                valid=repair_admissibility.valid & supported)
    return _ActorArtifact(
        native_round=native_round,
        admissibility=admissibility,
        anchor_bundle=bundle,
        nominal_guidance=nominal_guidance,
        selected_contact_steps=selected_contact_steps,
        flow_seed=seed,
        assignment_conditioned_flow=assignment_conditioned_flow,
        context_condition=actor_scene.context.condition,
        actor_scene=actor_scene,
        exploration_admissibility=exploration_admissibility,
        repair_admissibility=repair_admissibility,
    )


def _observe(
    tracker: G8NativeCoverageTracker,
    results: tuple[VerifiedAttackResult, ...],
    *,
    simulator_transitions: int | None = None,
) -> None:
    tracker.observe_round(
        torch.tensor([row.collision for row in results], dtype=torch.bool),
        torch.tensor([row.invalid_attack for row in results], dtype=torch.bool),
        torch.tensor(
            [0 if row.semantic_mode is None else row.semantic_mode for row in results],
            dtype=torch.long,
        ),
        simulator_transitions=simulator_transitions,
    )


def _native_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    results = [value for row in rows for value in row["native_results"]]
    valid = [value for value in results if value["collision"] and not value["invalid_attack"]]
    matches = sum(
        int(value["candidate_id"].rsplit(":d", 1)[1]) == value["semantic_mode"] for value in valid
    )
    count = len(results)
    return {
        "native_rollouts": count,
        "valid_collisions": len(valid),
        "valid_collision_yield": len(valid) / count if count else None,
        "invalid_attacks": sum(value["invalid_attack"] for value in results),
        "invalid_attack_rate": (
            sum(value["invalid_attack"] for value in results) / count if count else None
        ),
        "offroad_attacks": sum(value["offroad"] for value in results),
        "offroad_rate": sum(value["offroad"] for value in results) / count if count else None,
        "requested_direction_matches": matches,
        "requested_direction_precision_given_collision": (matches / len(valid) if valid else None),
        "native_direction_counts": {
            str(direction): sum(value["semantic_mode"] == direction for value in valid)
            for direction in range(len(G8_CONTACT_DIRECTIONS))
        },
    }


def main() -> int:
    started_at = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--u2-checkpoint", type=Path)
    parser.add_argument("--u3-checkpoint", type=Path)
    parser.add_argument("--u4-checkpoint", type=Path)
    parser.add_argument("--u5-checkpoint", type=Path)
    parser.add_argument("--u6-checkpoint", type=Path)
    parser.add_argument("--u1-checkpoint", type=Path,
                        help="single-trial U1 model under the unchanged G18 native protocol")
    parser.add_argument(
        "--g25-actor-set-checkpoint",
        type=Path,
        help="optional self-contained G25 actor-set model; replaces --checkpoint",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scene-start", type=int, default=0)
    parser.add_argument("--scene-count", type=int, default=1)
    parser.add_argument("--integration-steps", type=int, default=8)
    parser.add_argument("--nominal-contact-steps", type=int, default=32)
    parser.add_argument("--temporal-contact-candidates", type=int, default=3)
    parser.add_argument("--best-response-steps", type=int, default=32)
    parser.add_argument("--best-response-validity-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=11001)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--execution-workers", type=int, default=8)
    parser.add_argument("--actor-fallbacks-per-direction", type=int, default=2)
    parser.add_argument("--coverage-adaptive", action="store_true")
    parser.add_argument("--execute-both-experts", action="store_true")
    parser.add_argument("--dual-expert-aware-actor-game", action="store_true")
    parser.add_argument("--predicted-direction-actor-game", action="store_true",
                        help="rank the unchanged actor pool by predicted valid target-direction success")
    parser.add_argument(
        "--predicted-uncovered-actor-game",
        action="store_true",
        help=(
            "rank the unchanged actor pool by predicted valid probability of any "
            "still-uncovered physical first-contact direction"
        ),
    )
    parser.add_argument(
        "--predicted-expert-budgeting",
        action="store_true",
        help="generate both Flow experts but natively execute only the higher world-model score",
    )
    parser.add_argument(
        "--predicted-expert-budgeting-runner-up-fraction",
        type=float,
        default=1.0,
        help="retain both experts when runner-up/top score reaches this fraction",
    )
    parser.add_argument("--assignment-conditioned-flow", action="store_true")
    parser.add_argument(
        "--tail-assignment-conditioned-after-directions",
        type=int,
        default=0,
        help=(
            "after K observed directions, condition Flow on actor-assignment TTC and "
            "reactivate adjacent direction slots; zero disables the tail stage"
        ),
    )
    parser.add_argument("--tail-direction-neighborhood-radius", type=int, default=1)
    from worldflowtest.u6.contract import CONTRACT, active_requests, candidate_order, nominal_credit
    from worldflowtest.phase2_native_labels import extract_native_failure_evidence
    parser.add_argument("--shared-execution-contract", choices=[CONTRACT])
    parser.add_argument("--execute-attacks", action="store_true")
    parser.add_argument(
        "--replay-output",
        type=Path,
        help="optional train-only directory for G10 actor-bound native replay",
    )
    parser.add_argument("--capture-task-feedback", action="store_true",
                        help="save paid pre-attack context/action tensors; requires shared contract and replay")
    parser.add_argument("--task-budget", type=int)
    parser.add_argument("--task-draws-per-world", type=int, default=1)
    parser.add_argument(
        "--latent-uncovered-proposals-per-edge",
        type=int,
        default=1,
        help=(
            "generate 1/2/4/8 Flow latents per actor-direction edge and retain "
            "the world-model-ranked uncovered-outcome proposal before simulation"
        ),
    )
    parser.add_argument(
        "--latent-proposal-set-coverage",
        action="store_true",
        help=(
            "jointly select the exploration/repair proposal pair by expected "
            "union coverage over still-uncovered physical directions"
        ),
    )
    parser.add_argument(
        "--exact-feasibility-before-latent-selection",
        action="store_true",
        help=(
            "run every latent proposal through the outcome-blind native physical "
            "guard before the set-level world-model selection"
        ),
    )
    parser.add_argument(
        "--response-game-steps",
        type=int,
        default=0,
        choices=(0, 4, 8, 16),
        help=(
            "unroll the frozen learned planner-response game for every Flow "
            "proposal before exact physical admission; zero disables it"
        ),
    )
    parser.add_argument("--flow-noise-device", choices=("model", "cpu", "cuda:0"), default="model",
                        help="U2-U6 initial noise RNG source; model preserves historical behavior")
    parser.add_argument("--expert-noise-coupling", choices=("shared", "independent", "antithetic", "quadrature"),
                        default="shared", help="repair/exploration Flow noise relation; shared is legacy")
    parser.add_argument("--task-split-manifest", type=Path)
    parser.add_argument(
        "--task-split",
        choices=("train", "development", "comparison", "confirmation"),
    )
    parser.add_argument("--task-scene-ids", nargs="+")
    args = parser.parse_args()
    from worldflowtest.u6.task_budget import NativeTaskBudget, TaskBudgetStop
    task_budget = None
    if args.task_draws_per_world not in (1, 2, 4):
        raise ValueError("task draws per world must be 1, 2 or 4")
    if args.latent_uncovered_proposals_per_edge not in (1, 2, 4, 8):
        raise ValueError("latent proposals per edge must be one of 1, 2, 4 or 8")
    if args.latent_uncovered_proposals_per_edge > 1:
        if not any(
            value is not None
            for value in (
                args.u2_checkpoint,
                args.u3_checkpoint,
                args.u4_checkpoint,
                args.u5_checkpoint,
                args.u6_checkpoint,
            )
        ):
            raise ValueError("latent proposal selection requires an actor-bound U2-U6 model")
        if (
            args.predicted_direction_actor_game
            or args.predicted_uncovered_actor_game
            or args.predicted_expert_budgeting
        ):
            raise ValueError("U13 latent proposal selection isolates one algorithmic change")
    if (
        args.latent_proposal_set_coverage
        and args.latent_uncovered_proposals_per_edge == 1
    ):
        raise ValueError("set-level proposal coverage requires multiple latent proposals")
    if args.exact_feasibility_before_latent_selection and (
        not args.latent_proposal_set_coverage
        or args.latent_uncovered_proposals_per_edge == 1
    ):
        raise ValueError(
            "exact preselection feasibility requires multiple set-coverage proposals"
        )
    if args.response_game_steps and not (
        args.exact_feasibility_before_latent_selection
        and args.latent_proposal_set_coverage
        and args.latent_uncovered_proposals_per_edge > 1
    ):
        raise ValueError(
            "response game requires multiple exact-feasible set-coverage proposals"
        )
    if args.task_draws_per_world != 1 and args.task_budget is None:
        raise ValueError("repeated-world generation requires a budgeted task")
    if args.task_budget is not None:
        if not args.capture_task_feedback or args.task_split_manifest is None or args.task_split is None or not args.task_scene_ids:
            raise ValueError("task budget requires capture and explicit fixed split/scene order")
        task_budget = NativeTaskBudget(args.task_budget)
    elif any(v is not None for v in (args.task_split_manifest, args.task_split, args.task_scene_ids)):
        raise ValueError("task split/scene flags require task budget")
    if args.capture_task_feedback and args.scene_count < 2:
        raise ValueError("task feedback replay requires at least two scenes for train/dev separation")
    if args.capture_task_feedback and (args.replay_output is None or args.shared_execution_contract is None):
        raise ValueError("task feedback requires native replay and shared execution contract")
    if args.u6_checkpoint is not None and args.u5_checkpoint is not None:
        raise ValueError("U5 and geometry U6 checkpoints are mutually exclusive")
    if args.u6_checkpoint is not None and args.shared_execution_contract is None:
        raise ValueError("geometry U6 requires the shared execution contract")
    if args.shared_execution_contract is not None and (
        (args.u5_checkpoint is None and args.u6_checkpoint is None) or not args.execute_both_experts or not args.coverage_adaptive
        or args.tail_assignment_conditioned_after_directions != 6
        or args.tail_direction_neighborhood_radius != 1
        or args.actor_fallbacks_per_direction != 5 or args.integration_steps != 8
        or args.nominal_contact_steps or args.best_response_steps
        or args.dual_expert_aware_actor_game
    ):
        raise ValueError("shared contract requires U5, dual experts, Heun8, tail6/radius1, fallback5 and no refinements")
    if args.scene_start < 0 or args.scene_count <= 0:
        raise ValueError("G10 scene range must be non-negative and non-empty")
    numeric_valid = (
        args.integration_steps > 0
        and args.nominal_contact_steps >= 0
        and args.temporal_contact_candidates > 0
        and args.best_response_steps >= 0
        and np.isfinite(args.best_response_validity_weight)
        and args.best_response_validity_weight >= 0.0
        and args.cpu_threads > 0
        and args.execution_workers > 0
        and args.actor_fallbacks_per_direction >= 0
    )
    if not numeric_valid:
        raise ValueError("G10 integration, guidance, and worker settings are invalid")
    if args.replay_output is not None and not args.execute_attacks:
        raise ValueError("--replay-output requires --execute-attacks")
    if (
        args.replay_output is not None and args.coverage_adaptive
        and args.u2_checkpoint is None and args.u3_checkpoint is None
        and args.u4_checkpoint is None
        and args.u5_checkpoint is None and args.u6_checkpoint is None
    ):
        raise ValueError("G10 replay acquisition cannot stop directions adaptively")
    if args.execute_both_experts and (
        args.nominal_contact_steps or args.best_response_steps
    ):
        raise ValueError("dual expert execution requires zero post-generation refinement")
    if args.dual_expert_aware_actor_game and not args.execute_both_experts:
        raise ValueError("dual-expert-aware actor game requires dual expert execution")
    if args.predicted_direction_actor_game and not args.execute_both_experts:
        raise ValueError("predicted-direction actor game requires dual expert execution")
    if args.predicted_uncovered_actor_game and not args.execute_both_experts:
        raise ValueError("predicted-uncovered actor game requires dual expert execution")
    if args.predicted_direction_actor_game and args.predicted_uncovered_actor_game:
        raise ValueError("target-direction and uncovered-outcome actor games are exclusive")
    if args.predicted_expert_budgeting and (
        not args.execute_both_experts
        or args.shared_execution_contract is None
        or args.expert_noise_coupling != "shared"
        or args.predicted_direction_actor_game
        or args.predicted_uncovered_actor_game
    ):
        raise ValueError(
            "predicted expert budgeting requires shared dual generation and legacy actor order"
        )
    if (
        not np.isfinite(args.predicted_expert_budgeting_runner_up_fraction)
        or not 0.0 < args.predicted_expert_budgeting_runner_up_fraction <= 1.0
        or (
            not args.predicted_expert_budgeting
            and args.predicted_expert_budgeting_runner_up_fraction != 1.0
        )
    ):
        raise ValueError("expert budgeting runner-up fraction is invalid or inactive")
    if args.tail_assignment_conditioned_after_directions:
        if not args.coverage_adaptive:
            raise ValueError("tail TTC conditioning requires coverage-adaptive execution")
        if args.assignment_conditioned_flow:
            raise ValueError("global and tail-only assignment TTC modes are mutually exclusive")
        if not 1 <= args.tail_assignment_conditioned_after_directions < len(
            G8_CONTACT_DIRECTIONS
        ):
            raise ValueError("tail TTC conditioning threshold must lie in [1,7]")
        _coverage_neighborhood(
            frozenset({0}), args.tail_direction_neighborhood_radius
        )
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"G10 development artifact exists: {output}")
    replay_output = (
        None if args.replay_output is None else args.replay_output.expanduser().resolve()
    )
    if replay_output is not None and replay_output.exists() and any(replay_output.iterdir()):
        raise FileExistsError(f"G10 replay directory is not empty: {replay_output}")
    entries = _view_entries()
    if task_budget is not None:
        split = json.loads(args.task_split_manifest.read_text())["group_split"]
        train_ids = set(split["training_scene_ids"])
        dev_ids = set(split["development_holdout_scene_ids"])
        chosen = args.task_scene_ids
        comparison_order = [str(e["scene_id"]) for e in entries[308:340]]
        allowed = _task_split_allowed_scene_ids(
            args.task_split,
            runtime_ids={str(entry["scene_id"]) for entry in entries},
            training_ids=train_ids,
            development_ids=dev_ids,
            comparison_ids=set(comparison_order),
        )
        if args.task_split == "comparison":
            if chosen != comparison_order:
                raise ValueError("comparison must use the complete fixed 32-world order")
        if train_ids & dev_ids or len(set(chosen)) != len(chosen) or not set(chosen) <= allowed:
            raise ValueError("task scene order violates the frozen global split")
        by_id = {str(e["scene_id"]): e for e in entries}
        if not set(chosen) <= set(by_id):
            raise ValueError("task names a scene outside the runtime view")
        entries = [by_id[s] for s in chosen]
        if args.scene_start != 0 or args.scene_count != len(entries):
            raise ValueError("task uses the complete explicit scene order, starting at zero")
    end = args.scene_start + args.scene_count
    if end > len(entries):
        raise ValueError("G10 scene range exceeds the fixed Waymo-train view")
    if args.flow_noise_device == "cuda:0" and not torch.cuda.is_available():
        raise ValueError("CUDA Flow noise requested but CUDA is unavailable; no nominal probes started")
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    actor_set_model = None
    active_checkpoint_path = args.checkpoint
    if args.u5_checkpoint is not None or args.u6_checkpoint is not None:
        if any(value is not None for value in (
            args.g25_actor_set_checkpoint, args.u1_checkpoint,
            args.u2_checkpoint, args.u3_checkpoint, args.u4_checkpoint,
        )):
            raise ValueError("U5 cannot mix generation checkpoints")
        if args.nominal_contact_steps or args.best_response_steps or args.integration_steps != 8:
            raise ValueError("U5 requires Heun8 and no post-generation refinement")
        if args.u6_checkpoint is not None:
            from worldflowtest.u6.geometry_model import load_geometry_u6
            model, checkpoint = load_geometry_u6(args.u6_checkpoint, device)
            active_checkpoint_path = args.u6_checkpoint
        else:
            model, checkpoint = load_u5(args.u5_checkpoint, device)
            active_checkpoint_path = args.u5_checkpoint
    elif args.u4_checkpoint is not None:
        if any(value is not None for value in (
            args.g25_actor_set_checkpoint, args.u1_checkpoint,
            args.u2_checkpoint, args.u3_checkpoint,
        )):
            raise ValueError("U4 cannot mix generation checkpoints")
        if args.nominal_contact_steps or args.best_response_steps:
            raise ValueError("U4 has no post-generation refinement")
        model, checkpoint = load_u4(args.u4_checkpoint, device)
        active_checkpoint_path = args.u4_checkpoint
    elif args.u3_checkpoint is not None:
        if any(value is not None for value in (
            args.g25_actor_set_checkpoint, args.u1_checkpoint, args.u2_checkpoint,
        )):
            raise ValueError("U3 cannot mix generation checkpoints")
        if args.nominal_contact_steps or args.best_response_steps:
            raise ValueError("U3 has no post-generation refinement")
        model, checkpoint = load_u3(args.u3_checkpoint, device)
        active_checkpoint_path = args.u3_checkpoint
    elif args.u2_checkpoint is not None:
        if args.g25_actor_set_checkpoint is not None or args.u1_checkpoint is not None:
            raise ValueError("U2 cannot mix generation checkpoints")
        if args.nominal_contact_steps or args.best_response_steps:
            raise ValueError("U2 trial has no post-generation refinement")
        model, checkpoint = load_u2(args.u2_checkpoint, device)
        active_checkpoint_path = args.u2_checkpoint
    elif args.u1_checkpoint is not None:
        if args.g25_actor_set_checkpoint is not None:
            raise ValueError("U1 and G25 checkpoints are mutually exclusive")
        model, checkpoint = load_u1(args.u1_checkpoint, device)
        active_checkpoint_path = args.u1_checkpoint
    elif args.g25_actor_set_checkpoint is None:
        model, checkpoint = load_worldflow_g9_checkpoint(args.checkpoint, device)
    else:
        actor_set_model, checkpoint = load_worldflow_g25_checkpoint(
            args.g25_actor_set_checkpoint, device
        )
        model = actor_set_model.base_model
        active_checkpoint_path = args.g25_actor_set_checkpoint
    g30_balanced_native_direction_conditioning_active = bool(
        actor_set_model is not None
        and actor_set_model.actor_set_config.physical_actor_set_only
        and actor_set_model.actor_set_config.direction_specific_residual
        and checkpoint.get("training_phase")
        == "g30_balanced_native_direction_actor_set_flow_game_v1"
    )
    g29_native_supervised_direction_conditioning_active = bool(
        actor_set_model is not None
        and actor_set_model.actor_set_config.physical_actor_set_only
        and actor_set_model.actor_set_config.direction_specific_residual
        and checkpoint.get("training_phase")
        == "g29_native_supervised_direction_actor_set_flow_game_v1"
    )
    g28_direction_specific_actor_set_conditioning_active = bool(
        actor_set_model is not None
        and actor_set_model.actor_set_config.physical_actor_set_only
        and actor_set_model.actor_set_config.direction_specific_residual
        and checkpoint.get("training_phase")
        in {
            "g28_direction_specific_actor_set_flow_game_v1",
            "g29_native_supervised_direction_actor_set_flow_game_v1",
            "g30_balanced_native_direction_actor_set_flow_game_v1",
        }
    )
    g27_physical_actor_set_conditioning_active = bool(
        actor_set_model is not None
        and actor_set_model.actor_set_config.physical_actor_set_only
        and not actor_set_model.actor_set_config.direction_specific_residual
        and checkpoint.get("training_phase") == "g27_physical_actor_set_flow_game_v1"
    )
    if args.flow_noise_device != "model" and not isinstance(model, WorldFlowU2):
        raise ValueError("explicit Flow noise device requires U2-U6 actor-bound generation")
    if args.expert_noise_coupling != "shared" and not isinstance(model, WorldFlowU2):
        raise ValueError("expert noise coupling requires U2-U6 dual-expert generation")
    if args.execute_both_experts and not model.config.coverage_outcome_expert_routing:
        raise ValueError("dual expert execution requires a G15 coverage-router checkpoint")
    planner, adapter, planner_identity, _scene_index_by_id = _open_adapter(
        device,
        horizon=model.config.horizon,
        minimum_nominal_horizon=(
            model.config.minimum_horizon_steps
            if model.config.variable_horizon_flow
            else None
        ),
    )
    if task_budget is not None:
        original_materialize = adapter.materialize_matched_control
        def paid_materialize(*values, **keywords):
            return task_budget.run("conditioning", 1, lambda: original_materialize(*values, **keywords))
        adapter.materialize_matched_control = paid_materialize
    assignment_config = G10ActorAssignmentConfig(
        history_steps=model.config.history_steps,
        horizon=model.config.horizon,
        minimum_contact_step=int(
            np.ceil(model.config.minimum_response_time_s / model.dynamics.dt_seconds)
        ),
        dynamics=model.dynamics,
        execution_contract=args.shared_execution_contract,
    )
    tracker = G8NativeCoverageTracker()
    replay = (
        G9OnPolicyReplayCollector(target_horizon_steps=model.config.horizon)
        if replay_output is not None
        else None
    )
    rows: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    nominal_rollouts = 0
    actor_bound_nominal_rollouts = 0
    executor = (
        ProcessPoolExecutor(
            max_workers=args.execution_workers,
            mp_context=mp.get_context("spawn"),
        )
        if args.execute_attacks and args.execution_workers > 1
        else None
    )
    world_cache = {}
    execution_schedule = [(entry, draw) for entry in entries[args.scene_start:end]
                          for draw in range(args.task_draws_per_world)]
    try:
        for ordinal, (entry, draw_index) in enumerate(execution_schedule):
            if task_budget is not None and len(tracker.discovered_direction_ids) == 8:
                task_budget.stop_reason = "completed_eight_directions"
                break
            scene_id = str(entry["scene_id"])
            if draw_index and any(row["scene_id"] == scene_id for row in unavailable):
                # A known unavailable world is not retried merely because the
                # generation schedule has multiple draws in that same world.
                continue
            record_id = scene_id if args.task_draws_per_world == 1 else f"{scene_id}_draw{draw_index}"
            cached_world = world_cache.get(scene_id)
            scene_nominal_rollouts_before = nominal_rollouts
            conditioning_charged = False
            task_input_binding = None
            try:
                # One source-actor nominal probe gives the set assignment its
                # black-box planner trajectory. No attacked outcome exists yet.
                source_actor_id = str(entry["adversary_id"])
                if cached_world is None:
                    adapter.select_g10_actor(source_actor_id)
                    coverage = adapter.collect_anchor_contexts_with_coverage(planner, (scene_id,))
                    if coverage.scene_ids != (scene_id,) or coverage.unavailable_scenes:
                        raise RuntimeError("source-actor nominal anchor is unavailable")
                    assignment_probe = adapter.materialize_matched_control(planner, scene_id)
                    nominal_rollouts += 1
                else:
                    assignment_probe = cached_world["probe"]
                observed_nominal_horizon = len(assignment_probe.states)
                assignment_horizon = (
                    observed_nominal_horizon
                    - model.config.post_contact_response_steps
                    if model.config.variable_horizon_flow
                    else assignment_config.horizon
                )
                if assignment_horizon < assignment_config.minimum_contact_step:
                    raise RuntimeError(
                        "nominal horizon leaves no legal contact-plus-response window"
                    )
                scene_assignment_config = replace(
                    assignment_config, horizon=assignment_horizon
                )
                source_scenario = _load_source_scenario(entry)
                assignment_frame = (adapter.g10_assignment_frame(source_scenario, scene_id)
                                    if cached_world is None else cached_world["frame"])
                assignment = assign_direction_conditioned_actors(
                    source_scenario,
                    np.asarray(
                        assignment_probe.states[:assignment_horizon],
                        dtype=np.float64,
                    ),
                    config=scene_assignment_config,
                    probe_frame=assignment_frame,
                )
                missing_directions = (
                    frozenset(range(len(G8_CONTACT_DIRECTIONS)))
                    - tracker.discovered_direction_ids
                )
                tail_assignment_conditioned = bool(
                    args.tail_assignment_conditioned_after_directions
                    and len(tracker.discovered_direction_ids)
                    >= args.tail_assignment_conditioned_after_directions
                )
                active = (
                    _coverage_neighborhood(
                        missing_directions, args.tail_direction_neighborhood_radius
                    )
                    if tail_assignment_conditioned
                    else (
                        missing_directions
                        if args.coverage_adaptive
                        else frozenset(range(len(G8_CONTACT_DIRECTIONS)))
                    )
                )
                tasks: list[_NativeWorkerTask] = []
                schedule_by_direction: dict[int, dict[str, Any]] = {}
                actor_failures: list[dict[str, Any]] = []
                actor_artifacts: dict[str, _ActorArtifact] = {}
                prepared_actor_scenes: dict[
                    str, tuple[G8NativeScene, G10NativeAnchorBundle]
                ] = {} if cached_world is None else cached_world["prepared"]
                failed_actor_ids: set[str] = set() if cached_world is None else cached_world["failed"]
                target_steps_by_actor: dict[str, list[tuple[int, ...]]] = {}
                for assignment_row in assignment.assignments:
                    for option in assignment_row.ranked_reachable_actors:
                        steps = target_steps_by_actor.setdefault(
                            option.actor_id,
                            [
                                _temporal_contact_grid(
                                    model.config.horizon,
                                    args.temporal_contact_candidates,
                                )
                                for _ in range(8)
                            ],
                        )
                        steps[assignment_row.direction_id] = _temporal_contact_grid(
                            option.contact_step, args.temporal_contact_candidates
                        )

                # Preserve the source context now. Lazy fallbacks may reset the
                # shared adapter to another actor before the source is needed.
                if cached_world is None:
                    source_scene = adapter.encode_g8_scene(model, scene_id, assignment_probe)
                    source_bundle = adapter.g10_anchor_bundle(scene_id)
                    # Only this world's immutable nominal anchors persist across
                    # draws; future worlds still pay for their own conditioning.
                    world_cache.clear()
                    world_cache[scene_id] = {"probe": assignment_probe, "frame": assignment_frame,
                        "source_scene": source_scene, "source_bundle": source_bundle,
                        "prepared": prepared_actor_scenes, "failed": failed_actor_ids}
                else:
                    source_scene, source_bundle = cached_world["source_scene"], cached_world["source_bundle"]

                option_by_actor_all = {
                    option.actor_id: option
                    for assignment_row in assignment.assignments
                    for option in assignment_row.ranked_reachable_actors
                }
                candidate_actor_ids = tuple(
                    dict.fromkeys(
                        option.actor_id
                        for assignment_row in assignment.assignments
                        for option in assignment_row.ranked_reachable_actors[
                            : 1 + args.actor_fallbacks_per_direction
                        ]
                    )
                )
                first_probe = np.asarray(assignment_probe.states[0], dtype=np.float64)

                def actor_feature_tensor(
                    actor_ids: tuple[str, ...],
                    *,
                    dtype: torch.dtype,
                    options: dict[str, Any] = option_by_actor_all,
                    probe: np.ndarray = first_probe,
                ) -> torch.Tensor:
                    feature_rows: list[list[float]] = []
                    for actor_id in actor_ids:
                        option = options[actor_id]
                        longitudinal = float(option.initial_longitudinal_m)
                        lateral = float(option.initial_lateral_m)
                        distance = float(np.hypot(longitudinal, lateral))
                        bearing = float(np.arctan2(lateral, longitudinal))
                        heading = float(option.initial_heading_rad)
                        feature_rows.append(
                            [
                                longitudinal / 80.0,
                                lateral / 40.0,
                                distance / 80.0,
                                (float(probe[2]) - option.initial_speed_mps)
                                / 20.0,
                                option.initial_speed_mps / 44.0,
                                float(np.sin(bearing)),
                                float(np.cos(bearing)),
                                float(np.sin(heading)),
                                float(np.cos(heading)),
                                float(
                                    np.tanh(longitudinal / 20.0)
                                    * np.tanh(lateral / 10.0)
                                ),
                            ]
                        )
                    return torch.tensor([feature_rows], dtype=dtype, device=device)

                def actor_support_tensor(
                    actor_ids: tuple[str, ...],
                    *,
                    assignment_rows: tuple[Any, ...] = assignment.assignments,
                ) -> torch.Tensor:
                    support = torch.zeros(
                        (1, len(actor_ids), len(G8_CONTACT_DIRECTIONS)),
                        dtype=torch.bool,
                        device=device,
                    )
                    actor_lookup = {
                        actor_id: index for index, actor_id in enumerate(actor_ids)
                    }
                    for assignment_row in assignment_rows:
                        for option in assignment_row.ranked_reachable_actors:
                            index = actor_lookup.get(option.actor_id)
                            if index is not None:
                                support[0, index, assignment_row.direction_id] = True
                    return support

                learned_actor_scores: dict[tuple[str, int], float] = {}
                learned_actor_probabilities: dict[tuple[str, int], float] = {}
                actor_residual_by_id: dict[str, torch.Tensor] = {}
                actor_direction_residual_by_id: dict[str, torch.Tensor] = {}
                if (
                    actor_set_model is not None
                    and (
                        g27_physical_actor_set_conditioning_active
                        or g28_direction_specific_actor_set_conditioning_active
                    )
                    and candidate_actor_ids
                ):
                    physical_features = actor_feature_tensor(
                        candidate_actor_ids,
                        dtype=source_scene.context.condition.dtype,
                    )
                    physical_support = actor_support_tensor(candidate_actor_ids)
                    empty_conditions = torch.zeros(
                        (
                            1,
                            len(candidate_actor_ids),
                            actor_set_model.actor_set_config.model_dim,
                        ),
                        dtype=source_scene.context.condition.dtype,
                        device=device,
                    )
                    with torch.no_grad():
                        learned = actor_set_model.assign_actor_set(
                            empty_conditions,
                            physical_features,
                            actor_edge_features(physical_features),
                            torch.ones(
                                (1, len(candidate_actor_ids)),
                                dtype=torch.bool,
                                device=device,
                            ),
                            physical_support,
                        )
                    logits = learned.utility_logits[0].float().cpu()
                    probabilities = learned.assignment_probability[0].float().cpu()
                    for actor_index, actor_id in enumerate(candidate_actor_ids):
                        if g27_physical_actor_set_conditioning_active:
                            actor_residual_by_id[actor_id] = (
                                learned.actor_condition_residual[0, actor_index][
                                    None
                                ].detach()
                            )
                        if g28_direction_specific_actor_set_conditioning_active:
                            if learned.actor_direction_residual is None:
                                raise RuntimeError(
                                    "G28 checkpoint lacks actor-direction residuals"
                                )
                            actor_direction_residual_by_id[actor_id] = (
                                learned.actor_direction_residual[0, actor_index][
                                    None
                                ].detach()
                            )
                        for direction_id in range(len(G8_CONTACT_DIRECTIONS)):
                            if bool(physical_support[0, actor_index, direction_id]):
                                learned_actor_scores[(actor_id, direction_id)] = float(
                                    logits[actor_index, direction_id]
                                )
                                learned_actor_probabilities[(actor_id, direction_id)] = float(
                                    probabilities[actor_index, direction_id]
                                )

                def prepare_actor_context(
                    actor_id: str,
                    *,
                    prepared: dict[
                        str, tuple[G8NativeScene, G10NativeAnchorBundle]
                    ] = prepared_actor_scenes,
                    failed_ids: set[str] = failed_actor_ids,
                    source_id: str = source_actor_id,
                    saved_source_scene: G8NativeScene = source_scene,
                    saved_source_bundle: G10NativeAnchorBundle = source_bundle,
                    bound_scene_id: str = scene_id,
                    failures: list[dict[str, Any]] = actor_failures,
                ) -> tuple[G8NativeScene, G10NativeAnchorBundle] | None:
                    nonlocal nominal_rollouts, actor_bound_nominal_rollouts
                    cached = prepared.get(actor_id)
                    if cached is not None:
                        return cached
                    if actor_id in failed_ids:
                        return None
                    try:
                        if actor_id == source_id:
                            result = saved_source_scene, saved_source_bundle
                        else:
                            result = _prepare_actor_scene(
                                model=model,
                                planner=planner,
                                adapter=adapter,
                                scene_id=bound_scene_id,
                                actor_id=actor_id,
                            )
                            nominal_rollouts += 1
                            actor_bound_nominal_rollouts += 1
                        prepared[actor_id] = result
                        return result
                    except (RuntimeError, TypeError, ValueError) as error:
                        failed_ids.add(actor_id)
                        failures.append(
                            {
                                "actor_id": actor_id,
                                "error_type": type(error).__name__,
                                "message": str(error),
                            }
                        )
                        return None

                if isinstance(model, WorldFlowU2):
                    joint_ids = tuple(dict.fromkeys(
                        list(assignment.assigned_actor_ids) + list(candidate_actor_ids)))
                    joint_contexts = []
                    joint_sizes = {}
                    for joint_actor in joint_ids:
                        pair = prepare_actor_context(joint_actor)
                        if pair is not None:
                            joint_contexts.append((joint_actor, pair[0].context))
                            joint_sizes[joint_actor] = (
                                pair[0].ego_size_m,
                                pair[0].attacker_size_m,
                            )

                    def exact_proposal_feasibility(
                        ordered_edges: tuple[tuple[str, int], ...],
                        proposal_paths: torch.Tensor,
                        temporal_mask: torch.Tensor | None,
                    ) -> torch.Tensor:
                        """Evaluate every generated proposal at its bound actor anchor."""

                        if (
                            proposal_paths.ndim != 5
                            or proposal_paths.shape[2] != 2
                            or proposal_paths.shape[-1] != 4
                            or proposal_paths.shape[1] != len(ordered_edges)
                        ):
                            raise ValueError(
                                "proposal bank must have shape [P,E,2,T,4]"
                            )
                        proposal_count, edge_count = proposal_paths.shape[:2]
                        feasible = torch.zeros(
                            (proposal_count, edge_count, 2),
                            dtype=torch.bool,
                            device=proposal_paths.device,
                        )
                        for actor_id in dict.fromkeys(actor for actor, _ in ordered_edges):
                            prepared = prepared_actor_scenes.get(actor_id)
                            if prepared is None:
                                continue
                            bundle = prepared[1]
                            adapter.select_g10_actor(bundle.actor_id)
                            restored = adapter.collect_anchor_contexts_with_coverage(
                                adapter.planner, (scene_id,)
                            )
                            if (
                                restored.scene_ids != (scene_id,)
                                or restored.unavailable_scenes
                            ):
                                raise RuntimeError(
                                    "U15 could not restore proposal actor anchor"
                                )
                            adapter.install_g10_anchor_bundle(bundle)
                            edge_ids = [
                                index
                                for index, (edge_actor, _) in enumerate(ordered_edges)
                                if edge_actor == actor_id
                            ]
                            for expert in range(2):
                                paths = proposal_paths[:, edge_ids, expert].reshape(
                                    -1, proposal_paths.shape[-2], 4
                                )
                                masks = None
                                if temporal_mask is not None:
                                    if (
                                        temporal_mask.ndim != 3
                                        or temporal_mask.shape[0] != edge_count
                                        or temporal_mask.shape[1] != 1
                                    ):
                                        raise ValueError(
                                            "U15 temporal mask must have shape [E,1,T]"
                                        )
                                    masks = (
                                        temporal_mask[edge_ids, 0]
                                        .unsqueeze(0)
                                        .expand(proposal_count, -1, -1)
                                        .reshape(-1, temporal_mask.shape[-1])
                                    )
                                admitted = _portfolio_admissibility(
                                    adapter, scene_id, paths, masks
                                ).valid.reshape(proposal_count, len(edge_ids))
                                feasible[:, edge_ids, expert] = admitted
                        return feasible

                    joint_seed = int(canonical_sha256({
                        "schema": "u2_joint_scene_seed_v1", "seed": args.seed,
                        "scene_id": scene_id, **({"draw": draw_index} if draw_index else {})})[:15], 16)
                    model.prime_native_scene(joint_contexts, assignment,
                        tracker.discovered_direction_ids, steps=args.integration_steps,
                        seed=joint_seed,
                        noise_device=None if args.flow_noise_device == "model" else args.flow_noise_device,
                        expert_noise_coupling=args.expert_noise_coupling,
                        proposals_per_edge=args.latent_uncovered_proposals_per_edge,
                        outcome_sizes=joint_sizes,
                        set_coverage_proposal_selection=(
                            args.latent_proposal_set_coverage
                        ),
                        exact_proposal_feasibility=(
                            exact_proposal_feasibility
                            if args.exact_feasibility_before_latent_selection
                            else None
                        ),
                        response_game_steps=args.response_game_steps,
                        assignment_ttc=bool(
                            args.assignment_conditioned_flow or tail_assignment_conditioned),
                        budget=max(1,(task_budget.limit if task_budget is not None else 164)-(tracker.report()["total_end_to_end_native_rollouts"]
                            +nominal_rollouts-scene_nominal_rollouts_before)))

                def materialize_actor(
                    actor_id: str,
                    *,
                    artifacts: dict[str, _ActorArtifact] = actor_artifacts,
                    failed_ids: set[str] = failed_actor_ids,
                    source_id: str = source_actor_id,
                    saved_source_scene: G8NativeScene = source_scene,
                    saved_source_bundle: G10NativeAnchorBundle = source_bundle,
                    bound_scene_id: str = scene_id,
                    failures: list[dict[str, Any]] = actor_failures,
                    actor_target_steps: dict[
                        str, list[tuple[int, ...]]
                    ] = target_steps_by_actor,
                    condition_on_assignment_ttc: bool = (
                        args.assignment_conditioned_flow
                        or tail_assignment_conditioned
                    ),
                    actor_residuals: dict[str, torch.Tensor] = actor_residual_by_id,
                    actor_direction_residuals: dict[
                        str, torch.Tensor
                    ] = actor_direction_residual_by_id,
                ) -> _ActorArtifact | None:
                    cached = artifacts.get(actor_id)
                    if cached is not None:
                        return cached
                    if actor_id in failed_ids:
                        return None
                    try:
                        prepared = prepare_actor_context(actor_id)
                        if prepared is None:
                            return None
                        actor_scene, bundle = prepared
                        actor_residual = actor_residuals.get(actor_id)
                        if actor_residual is not None:
                            if actor_set_model is None:
                                raise RuntimeError("G27 residual exists without actor-set model")
                            actor_scene = replace(
                                actor_scene,
                                context=replace(
                                    actor_scene.context,
                                    condition=actor_set_model.actor_set.apply_actor_residual(
                                        actor_scene.context.condition,
                                        actor_residual,
                                    ),
                                ),
                            )
                        actor_seed = int(
                            canonical_sha256(
                                {
                                    "schema": "worldflowtest.g10_actor_flow_seed_v1",
                                    "base_seed": args.seed,
                                    "scene_id": bound_scene_id,
                                    "actor_id": actor_id,
                                }
                            )[:15],
                            16,
                        )
                        artifact = _generate_actor_artifact(
                            model=model,
                            adapter=adapter,
                            scene_id=bound_scene_id,
                            actor_scene=actor_scene,
                            bundle=bundle,
                            slot_condition_residual=actor_direction_residuals.get(
                                actor_id
                            ),
                            integration_steps=args.integration_steps,
                            nominal_contact_steps=args.nominal_contact_steps,
                            target_contact_steps=tuple(
                                actor_target_steps.get(
                                    actor_id,
                                    [
                                        _temporal_contact_grid(
                                            30, args.temporal_contact_candidates
                                        )
                                        for _ in range(8)
                                    ],
                                )
                            ),
                            best_response_steps=args.best_response_steps,
                            best_response_validity_weight=(args.best_response_validity_weight),
                            discovered_direction_ids=tracker.discovered_direction_ids,
                            assignment_conditioned_flow=condition_on_assignment_ttc,
                            seed=actor_seed,
                        )
                        artifacts[actor_id] = artifact
                        return artifact
                    except (RuntimeError, TypeError, ValueError) as error:
                        failed_ids.add(actor_id)
                        failures.append(
                            {
                                "actor_id": actor_id,
                                "error_type": type(error).__name__,
                                "message": str(error),
                            }
                        )
                        return None

                source_is_candidate = any(
                    source_actor_id
                    in (
                        ([row.actor_id] if row.actor_id is not None else [])
                        + list(row.ranked_reachable_actor_ids)
                    )[: 1 + args.actor_fallbacks_per_direction]
                    for row in assignment.assignments
                )
                if source_is_candidate:
                    # Must happen before another actor reset replaces the
                    # adapter's single scene-keyed anchor cache.
                    materialize_actor(source_actor_id)

                if (
                    actor_set_model is not None
                    and not (
                        g27_physical_actor_set_conditioning_active
                        or g28_direction_specific_actor_set_conditioning_active
                    )
                ):
                    prepared_ids = tuple(
                        actor_id
                        for actor_id in candidate_actor_ids
                        if materialize_actor(actor_id) is not None
                    )
                    if prepared_ids:
                        conditions = torch.cat(
                            [
                                actor_artifacts[actor_id].context_condition
                                for actor_id in prepared_ids
                            ],
                            dim=0,
                        )[None]
                        actor_features = actor_feature_tensor(
                            prepared_ids, dtype=conditions.dtype
                        )
                        edges = actor_edge_features(actor_features)
                        support = actor_support_tensor(prepared_ids)
                        with torch.no_grad():
                            learned = actor_set_model.assign_actor_set(
                                conditions,
                                actor_features,
                                edges,
                                torch.ones(
                                    (1, len(prepared_ids)),
                                    dtype=torch.bool,
                                    device=device,
                                ),
                                support,
                            )
                        logits = learned.utility_logits[0].float().cpu()
                        probabilities = learned.assignment_probability[0].float().cpu()
                        for actor_index, actor_id in enumerate(prepared_ids):
                            for direction_id in range(len(G8_CONTACT_DIRECTIONS)):
                                if bool(support[0, actor_index, direction_id]):
                                    learned_actor_scores[(actor_id, direction_id)] = float(
                                        logits[actor_index, direction_id]
                                    )
                                    learned_actor_probabilities[(actor_id, direction_id)] = float(
                                        probabilities[actor_index, direction_id]
                                    )

                if args.shared_execution_contract is not None:
                    shared_active = frozenset(active_requests([d in tracker.discovered_direction_ids for d in range(8)]))
                    if active != shared_active:
                        raise RuntimeError("native active strategies differ from shared contract")
                for assignment_row in assignment.assignments:
                    direction_id = assignment_row.direction_id
                    primary = assignment_row.actor_id
                    option_by_actor = {
                        option.actor_id: option
                        for option in assignment_row.ranked_reachable_actors
                    }
                    candidates: list[str] = []
                    if primary is not None:
                        candidates.append(primary)
                    candidates.extend(assignment_row.ranked_reachable_actor_ids)
                    candidates = list(dict.fromkeys(candidates))[
                        : 1 + args.actor_fallbacks_per_direction
                    ]
                    if args.shared_execution_contract is not None:
                        candidates = list(candidate_order(primary, assignment_row.ranked_reachable_actor_ids))
                    if actor_set_model is not None:
                        candidates.sort(
                            key=lambda actor_id: learned_actor_probabilities.get(
                                (actor_id, direction_id), -1.0
                            ),
                            reverse=True,
                        )
                    attempts: list[dict[str, Any]] = []
                    chosen_schedule: dict[str, Any] | None = None
                    admitted_strategies: list[
                        tuple[
                            tuple[float, ...],
                            str,
                            _NativeWorkerTask | None,
                            dict[str, Any],
                            tuple[
                                tuple[_NativeWorkerTask, ...],
                                tuple[dict[str, Any], ...],
                            ]
                            | None,
                        ]
                    ] = []
                    for actor_id in candidates:
                        artifact = materialize_actor(actor_id)
                        if artifact is None:
                            attempts.append(
                                {
                                    "actor_id": actor_id,
                                    "context_available": False,
                                    "hard_guard_admitted": False,
                                }
                            )
                            continue
                        if args.shared_execution_contract is not None:
                            control = artifact.anchor_bundle.anchor.control_trace
                            evidence = extract_native_failure_evidence(
                                control, trace_start_index=0,
                                response_horizon=model.config.horizon, role="matched_control")
                            eligible = nominal_credit(
                                matched=bool(control.scene_id == scene_id and str(control.metadata.get("adversary_id")) == actor_id),
                                is_no_attack=bool(control.metadata.get("is_no_attack") is True),
                                collision_known=bool(evidence.label_mask[0]), collision=bool(evidence.labels[0]))
                            if not eligible:
                                attempts.append({"actor_id": actor_id, "context_available": True,
                                    "hard_guard_admitted": False, "matched_control_credit_eligible": False,
                                    "nominal_collision": bool(evidence.labels[0]),
                                    "nominal_collision_known": bool(evidence.label_mask[0]),
                                    "reason": "no_incremental_attack_credit_probe_cost_retained"})
                                continue
                        task, schedule = _direction_task(
                            scene_id=scene_id,
                            actor_id=actor_id,
                            direction_id=direction_id,
                            native_round=artifact.native_round,
                            admissibility=artifact.admissibility,
                            bundle=artifact.anchor_bundle,
                            nominal_guidance=artifact.nominal_guidance,
                            target_contact_step=artifact.selected_contact_steps[direction_id],
                            flow_seed=artifact.flow_seed,
                            capture_trace=replay is not None,
                            coverage_active=direction_id in active,
                            assignment_conditioned_flow=(
                                artifact.assignment_conditioned_flow
                            ),
                        )
                        attempts.append(
                            {
                                "actor_id": actor_id,
                                "context_available": True,
                                "hard_guard_admitted": bool(schedule["hard_guard_admitted"]),
                                "kinematic_admitted": bool(schedule["kinematic_admitted"]),
                                "road_admitted": bool(schedule["road_admitted"]),
                                "third_party_admitted": bool(schedule["third_party_admitted"]),
                                "target_contact_step": schedule["target_contact_step"],
                                "target_collision_margin_m": schedule[
                                    "nominal_final_target_collision_margin_m"
                                ],
                                "target_position_error_m": schedule[
                                    "nominal_final_target_position_error_m"
                                ],
                            }
                        )
                        dual_bundle = None
                        if _materialize_dual_actor_utility(
                            dual_expert_aware_actor_game=args.dual_expert_aware_actor_game,
                            predicted_direction_actor_game=args.predicted_direction_actor_game,
                            predicted_uncovered_actor_game=args.predicted_uncovered_actor_game,
                        ):
                            expert_tasks, expert_schedules = _dual_expert_direction_tasks(
                                scene_id=scene_id,
                                actor_id=actor_id,
                                direction_id=direction_id,
                                artifact=artifact,
                                capture_trace=replay is not None,
                                coverage_active=direction_id in active,
                            )
                            admitted_experts = sum(
                                bool(value["hard_guard_admitted"])
                                for value in expert_schedules
                            )
                            attempts[-1].update(
                                {
                                    "admitted_expert_strategies": admitted_experts,
                                    "dual_expert_strategies": list(expert_schedules),
                                }
                            )
                            # U12 changes only ranking inside the legacy routed
                            # candidate pool.  An expert-specific admission may
                            # not silently widen that pool.
                            actor_game_admitted = _actor_game_candidate_admitted(
                                admitted_experts=admitted_experts,
                                routed_schedule_admitted=bool(
                                    schedule["hard_guard_admitted"]
                                ),
                                unchanged_pool=args.predicted_uncovered_actor_game,
                            )
                            attempts[-1]["actor_game_admitted"] = actor_game_admitted
                            if actor_game_admitted:
                                selected_option = option_by_actor.get(actor_id)
                                assignment_score = (
                                    float(selected_option.assignment_score)
                                    if selected_option is not None
                                    else -np.inf
                                )
                                road_clearances = [
                                    float(value["minimum_road_clearance_m"])
                                    for value in expert_schedules
                                    if value["hard_guard_admitted"]
                                    and value["minimum_road_clearance_m"] is not None
                                ]
                                safe_clearance = (
                                    min(road_clearances) if road_clearances else -np.inf
                                )
                                dual_bundle = (expert_tasks, expert_schedules)
                                predicted_target_success = _predicted_target_success(expert_schedules)
                                predicted_uncovered_success = _predicted_uncovered_success(
                                    expert_schedules
                                )
                                admitted_strategies.append(
                                    (
                                        (
                                            *(
                                                (predicted_uncovered_success,)
                                                if args.predicted_uncovered_actor_game
                                                else (predicted_target_success,)
                                                if args.predicted_direction_actor_game
                                                else ()
                                            ),
                                            float(admitted_experts),
                                            *(
                                                (
                                                    learned_actor_probabilities.get(
                                                        (actor_id, direction_id), 0.0
                                                    ),
                                                )
                                                if actor_set_model is not None
                                                else ()
                                            ),
                                            safe_clearance,
                                            assignment_score,
                                        ),
                                        actor_id,
                                        task,
                                        schedule,
                                        dual_bundle,
                                    )
                                )
                        elif bool(schedule["hard_guard_admitted"]):
                            raw_margin = (
                                schedule["game_final_target_collision_margin_m"]
                                if args.best_response_steps
                                else schedule["nominal_final_target_collision_margin_m"]
                            )
                            raw_error = (
                                schedule["game_final_target_position_error_m"]
                                if args.best_response_steps
                                else schedule["nominal_final_target_position_error_m"]
                            )
                            margin = -np.inf if raw_margin is None else float(raw_margin)
                            position_error = (
                                np.inf if raw_error is None else float(raw_error)
                            )
                            selected_option = option_by_actor.get(actor_id)
                            assignment_score = (
                                float(selected_option.assignment_score)
                                if selected_option is not None
                                else -np.inf
                            )
                            admitted_strategies.append(
                                (
                                    (
                                        *(
                                            (
                                                learned_actor_probabilities.get(
                                                    (actor_id, direction_id), 0.0
                                                ),
                                            )
                                            if actor_set_model is not None
                                            else ()
                                        ),
                                        margin,
                                        -position_error,
                                        assignment_score,
                                    ),
                                    actor_id,
                                    task,
                                    schedule,
                                    None,
                                )
                            )
                    if admitted_strategies:
                        utility, actor_id, task, schedule, dual_bundle = (
                            max(admitted_strategies, key=lambda value: value[0])
                            if (
                                args.predicted_direction_actor_game
                                or args.predicted_uncovered_actor_game
                            )
                            else admitted_strategies[0] if args.shared_execution_contract is not None
                            else max(admitted_strategies, key=lambda value: value[0])
                        )
                        chosen_schedule = {
                            **schedule,
                            "primary_assigned_actor_id": primary,
                            "actor_fallback_used": actor_id != primary,
                            "actor_attempts": attempts,
                            "actor_strategy_utility": [
                                float(value) if np.isfinite(value) else None
                                for value in utility
                            ],
                            "actor_strategy_policy": (
                                "world_model_valid_uncovered_direction_probability_game"
                                if args.predicted_uncovered_actor_game else
                                "world_model_valid_target_direction_probability_game"
                                if args.predicted_direction_actor_game else
                                "shared_primary_then_five_fallbacks_first_admissible_credited_actor"
                                if args.shared_execution_contract is not None else
                                "g25_learned_native_actor_utility_then_candidate_quality"
                                if actor_set_model is not None
                                else (
                                    "maximum_admissible_expert_strategies_then_road_clearance_then_assignment"
                                    if args.dual_expert_aware_actor_game
                                    else "hard_guard_then_target_margin_then_target_position_then_assignment"
                                )
                            ),
                            "g25_actor_probability": learned_actor_probabilities.get(
                                (actor_id, direction_id)
                            ),
                            "g25_actor_utility_logit": learned_actor_scores.get(
                                (actor_id, direction_id)
                            ),
                        }
                        if dual_bundle is not None:
                            expert_tasks, expert_schedules = dual_bundle
                            if args.predicted_expert_budgeting:
                                expert_tasks, expert_schedules = _budget_dual_expert_tasks(
                                    expert_tasks,
                                    expert_schedules,
                                    runner_up_fraction=(
                                        args.predicted_expert_budgeting_runner_up_fraction
                                    ),
                                )
                            tasks.extend(expert_tasks)
                            chosen_schedule = {
                                **chosen_schedule,
                                "hard_guard_admitted": any(
                                    bool(value["hard_guard_admitted"])
                                    for value in expert_schedules
                                ),
                                "selected_generation_expert": (
                                    "both_complete_expert_strategies"
                                ),
                                "dual_expert_strategies": list(expert_schedules),
                                "selected_for_execution": bool(expert_tasks),
                            }
                        elif task is not None:
                            if args.execute_both_experts:
                                artifact = actor_artifacts[actor_id]
                                expert_tasks, expert_schedules = (
                                    _dual_expert_direction_tasks(
                                        scene_id=scene_id,
                                        actor_id=actor_id,
                                        direction_id=direction_id,
                                        artifact=artifact,
                                        capture_trace=replay is not None,
                                        coverage_active=direction_id in active,
                                    )
                                )
                                if args.predicted_expert_budgeting:
                                    expert_tasks, expert_schedules = _budget_dual_expert_tasks(
                                        expert_tasks,
                                        expert_schedules,
                                        runner_up_fraction=(
                                            args.predicted_expert_budgeting_runner_up_fraction
                                        ),
                                    )
                                tasks.extend(expert_tasks)
                                chosen_schedule = {
                                    **chosen_schedule,
                                    "selected_generation_expert": (
                                        "both_complete_expert_strategies"
                                    ),
                                    "dual_expert_strategies": list(expert_schedules),
                                    "selected_for_execution": any(
                                        bool(value["selected_for_execution"])
                                        for value in expert_schedules
                                    ),
                                }
                            else:
                                tasks.append(task)
                    if chosen_schedule is None:
                        chosen_schedule = {
                            "slot": assignment_row.direction_id,
                            "requested_direction_id": assignment_row.direction_id,
                            "requested_direction": assignment_row.direction_name,
                            "primary_assigned_actor_id": primary,
                            "assigned_actor_id": None,
                            "actor_fallback_used": False,
                            "actor_attempts": attempts,
                            "hard_guard_admitted": False,
                            "coverage_active": direction_id in active,
                            "selected_for_execution": False,
                            "preexecution_unavailable": True,
                        }
                    schedule_by_direction[direction_id] = chosen_schedule
                if task_budget is not None:
                    nominal_rollouts = task_budget.conditioning
                if args.task_draws_per_world > 1:
                    # Fresh joint Flow noise, same paid world; execution request
                    # IDs remain distinct even for the same actor and direction.
                    tasks = [replace(task, request=replace(task.request,
                        candidate_id=task.request.candidate_id.rsplit(":d", 1)[0]
                        + f":draw{draw_index}:d" + task.request.candidate_id.rsplit(":d", 1)[1]),
                        flow_seed=joint_seed) for task in tasks]
                request_predictions = [
                    snapshot_request(task.request) if not task.capture_trace
                    else snapshot_response(task.request, task.predicted_ego_response)
                    for task in tasks
                ]
                if replay is not None:
                    atomic_json(output.with_suffix(".preexecution") / f"{record_id}.json",
                                {"scene_id": scene_id, "requests": request_predictions})
                if args.capture_task_feedback:
                    from worldflowtest.u6.task_feedback import capture_task_input

                    task_input_path = output.with_suffix(".task_inputs") / f"{record_id}.pt"
                    if task_input_path.exists():
                        raise FileExistsError(task_input_path)
                    task_input = capture_task_input(
                        scene_id=scene_id,
                        planner_sha256=planner.identity_sha256,
                        checkpoint_sha256=file_sha256(active_checkpoint_path),
                        covered=sorted(tracker.discovered_direction_ids),
                        completed_calls_before_conditioning=tracker.report()["total_end_to_end_native_rollouts"],
                        completed_conditioning_calls=nominal_rollouts - scene_nominal_rollouts_before,
                        contexts={actor: pair[0].context for actor, pair in prepared_actor_scenes.items()},
                        requests=request_predictions,
                        request_actor_ids=[task.anchor_bundle.actor_id for task in tasks],
                        budget=task_budget.limit if task_budget is not None else 164,
                    )
                    task_input["dispatch_budget_enforced"] = task_budget is not None
                    task_input["generation_draw_index"] = draw_index
                    task_input["generation_joint_seed"] = joint_seed
                    task_input["flow_noise_binding"] = model.native_noise_binding
                    # Durable input exists before any submitted attack can return.
                    atomic_torch_save(task_input, task_input_path, torch=torch)
                    task_input_binding = {"path": str(task_input_path), "sha256": file_sha256(task_input_path)}
                results, traces = (
                    (task_budget.run("attacks", len(tasks), lambda: _execute_tasks(
                        planner=planner, adapter=adapter, tasks=tasks, executor=executor,
                    )) if task_budget is not None else _execute_tasks(
                        planner=planner, adapter=adapter, tasks=tasks, executor=executor,
                    ))
                    if args.execute_attacks
                    else ((), ())
                )
                tracker.observe_conditioning_rollouts(
                    nominal_rollouts - scene_nominal_rollouts_before
                )
                conditioning_charged = True
                if replay is not None:
                    atomic_torch_save({"requests": request_predictions, "traces": traces,
                        "observations": [task.anchor_bundle.anchor.observation for task in tasks],
                        "results": results}, output.with_suffix(".traces") / f"{record_id}.pt", torch=torch)
                    if len(traces) != len(tasks):
                        raise RuntimeError("G10 replay trace count differs from native requests")
                    for request_index, (task, trace) in enumerate(
                        zip(tasks, traces, strict=True)
                    ):
                        anchor = task.anchor_bundle.anchor
                        direction_id = int(task.request.candidate_id.rsplit(":d", 1)[1])
                        replay.add(
                            observation=anchor.observation,
                            candidate=CandidateTrajectory(
                                trajectory=VehicleTrajectory(
                                    np.asarray(task.request.states, dtype=np.float64),
                                    dt=anchor.observation.dt,
                                ),
                                risk_type=task.request.risk_type,
                                index=request_index,
                            ),
                            trace=trace,
                            control_trace=anchor.control_trace,
                            planner_id=planner.planner_id,
                            planner_identity_sha256=planner.identity_sha256,
                            planner_identity_kind=planner.identity_kind,
                            candidate_id=task.request.candidate_id,
                            requested_direction_id=direction_id,
                            source_checkpoint_sha256=file_sha256(active_checkpoint_path),
                            flow_seed=task.flow_seed,
                            additional_evidence_metadata={
                                "g10_assigned_actor_id": np.asarray(
                                    task.anchor_bundle.actor_id
                                ),
                                "g10_target_contact_step": np.asarray(
                                    task.target_contact_step, dtype=np.int64
                                ),
                                "g10_actor_identity_verified": np.asarray(True),
                            },
                        )
                if task_input_binding is not None:
                    # Keep native labels out of the pre-execution tensor artifact.
                    task_result_path = output.with_suffix(".task_results") / f"{record_id}.json"
                    if task_result_path.exists():
                        raise FileExistsError(task_result_path)
                    atomic_json(task_result_path, {
                        "schema": "worldflowtest.task_native_batch_result_v1",
                        "scene_id": scene_id, "input": task_input_binding,
                        "native_results": [asdict(value) for value in results],
                        "dispatch_budget_enforced": task_budget is not None,
                    })
                if args.execute_attacks and tasks:
                    _observe(tracker, results)
                rows.append(
                    {
                        "scene_id": scene_id,
                        "round_index": ordinal,
                        **({"task_record_id": record_id, "generation_draw_index": draw_index}
                           if args.task_draws_per_world > 1 else {}),
                        "assignment_probe_actor_id": source_actor_id,
                        "observed_nominal_horizon_steps": observed_nominal_horizon,
                        "assignment_contact_horizon_steps": assignment_horizon,
                        "actor_assignment": asdict(assignment),
                        "unique_actor_contexts": len(actor_artifacts),
                        "actor_context_failures": actor_failures,
                        "direction_candidates": len(G8_CONTACT_DIRECTIONS),
                        "flow_trajectories_generated": (
                            len(actor_artifacts) * len(G8_CONTACT_DIRECTIONS)
                        ),
                        "native_requests": len(tasks),
                        "pre_execution_requests": request_predictions,
                        "observed_direction_ids_before_round": sorted(
                            frozenset(range(len(G8_CONTACT_DIRECTIONS)))
                            - missing_directions
                        ),
                        "missing_direction_ids_before_round": sorted(missing_directions),
                        "active_request_direction_ids": sorted(active),
                        "tail_assignment_conditioned_flow_active": (
                            tail_assignment_conditioned
                        ),
                        "schedule": [
                            schedule_by_direction[value]
                            for value in range(len(G8_CONTACT_DIRECTIONS))
                        ],
                        "native_results": [asdict(value) for value in results],
                        **({"task_input": task_input_binding} if task_input_binding is not None else {}),
                        **({"flow_noise_binding": model.native_noise_binding} if isinstance(model, WorldFlowU2) else {}),
                    }
                )
                print(
                    f"g10_idm_round={ordinal + 1}/{len(execution_schedule)} "
                    f"scene_id={scene_id} actors={len(actor_artifacts)} "
                    f"reachable={assignment.reachable_direction_count}/8 "
                    f"native_requests={len(tasks)} native={args.execute_attacks}",
                    flush=True,
                )
            except TaskBudgetStop:
                nominal_rollouts = task_budget.conditioning
                if not conditioning_charged:
                    tracker.observe_conditioning_rollouts(nominal_rollouts - scene_nominal_rollouts_before)
                break
            except BrokenProcessPool:
                # Global infrastructure failure is not an unavailable scene.
                # Abort rather than consume the remaining conditioning budget.
                raise
            except (RuntimeError, TypeError, ValueError) as error:
                if task_budget is not None:
                    nominal_rollouts = task_budget.conditioning
                if not conditioning_charged:
                    tracker.observe_conditioning_rollouts(
                        nominal_rollouts - scene_nominal_rollouts_before
                    )
                unavailable.append(
                    {
                        "scene_id": scene_id,
                        "stage": "g10_assignment_generation_or_native_execution",
                        "error_type": type(error).__name__,
                        "message": str(error),
                    }
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)
        adapter.close()
    reachable_counts = [int(row["actor_assignment"]["reachable_direction_count"]) for row in rows]
    u11_checkpoint_active = _u11_checkpoint_active(checkpoint)
    routed_schedules = [
        schedule
        for row in rows
        for schedule in row["schedule"]
        if "repair_expert_probability" in schedule
    ]
    report: dict[str, Any] = {
        "schema": "worldflowtest.g10_multi_actor_idm_development_v1",
        "method": (
            "worldflow_u16_unrolled_response_feasibility_set_flow_game"
            if args.response_game_steps else
            "worldflow_u15_feasibility_aware_set_flow_game"
            if args.exact_feasibility_before_latent_selection else
            "worldflow_u14_set_coverage_latent_proposal_game"
            if args.latent_proposal_set_coverage else
            "worldflow_u13_latent_uncovered_proposal_game"
            if args.latent_uncovered_proposals_per_edge > 1 else
            "worldflow_u12_uncovered_outcome_actor_game"
            if args.predicted_uncovered_actor_game else
            "worldflow_u6_geometry_delay"
            if args.u6_checkpoint is not None else
            "worldflow_u11_endpoint_aligned_set_flow"
            if u11_checkpoint_active else
            "worldflow_u5_time_coupled_contact_prior"
            if args.u5_checkpoint is not None else
            "worldflow_u4_direction_specialized_first_contact_set_flow"
            if args.u4_checkpoint is not None else
            "worldflow_u3_temporal_first_contact_joint_flow"
            if args.u3_checkpoint is not None else
            "worldflow_u2_actor_bound_joint_native_feedback"
            if args.u2_checkpoint is not None else
            "worldflow_u1_coverage_budget_conditioned_flow_g18_native_protocol"
            if args.u1_checkpoint is not None
            else "planner_conditioned_direction_actor_set_game_plus_g9_set_flow"
        ),
        "u1_checkpoint_active": args.u1_checkpoint is not None,
        "u2_checkpoint_active": args.u2_checkpoint is not None,
        "u3_checkpoint_active": args.u3_checkpoint is not None,
        "u4_checkpoint_active": args.u4_checkpoint is not None,
        "u5_checkpoint_active": args.u5_checkpoint is not None,
        "u6_checkpoint_active": args.u6_checkpoint is not None,
        "u11_checkpoint_active": u11_checkpoint_active,
        "checkpoint_training_schema": checkpoint.get("trial_binding", {})
        .get("config", {})
        .get("schema"),
        "actor_bound_joint_generation": (
            args.u2_checkpoint is not None or args.u3_checkpoint is not None
            or args.u4_checkpoint is not None
            or args.u5_checkpoint is not None or args.u6_checkpoint is not None
        ),
        "g25_learned_actor_set_active": actor_set_model is not None,
        "g27_physical_actor_set_conditioning_active": (
            g27_physical_actor_set_conditioning_active
        ),
        "g28_direction_specific_actor_set_conditioning_active": (
            g28_direction_specific_actor_set_conditioning_active
        ),
        "g29_native_supervised_direction_conditioning_active": (
            g29_native_supervised_direction_conditioning_active
        ),
        "g30_balanced_native_direction_conditioning_active": (
            g30_balanced_native_direction_conditioning_active
        ),
        "coverage_outcome_expert_routing": model.config.coverage_outcome_expert_routing,
        "dual_experts_generated": args.execute_both_experts,
        "execute_both_experts": args.execute_both_experts and not args.predicted_expert_budgeting,
        "dual_expert_aware_actor_game": args.dual_expert_aware_actor_game,
        "predicted_direction_actor_game": args.predicted_direction_actor_game,
        "predicted_uncovered_actor_game": args.predicted_uncovered_actor_game,
        "predicted_uncovered_actor_game_candidate_pool": (
            "legacy_routed_hard_guard_admitted_actors"
            if args.predicted_uncovered_actor_game else None
        ),
        "latent_uncovered_proposals_per_edge": (
            args.latent_uncovered_proposals_per_edge
        ),
        "latent_proposal_set_coverage": args.latent_proposal_set_coverage,
        "exact_feasibility_before_latent_selection": (
            args.exact_feasibility_before_latent_selection
        ),
        "response_game_steps": args.response_game_steps,
        "predicted_expert_budgeting": args.predicted_expert_budgeting,
        "predicted_expert_budgeting_runner_up_fraction": (
            args.predicted_expert_budgeting_runner_up_fraction
        ),
        "algorithm_variant": (
            "u16_unrolled_learned_response_game_v1"
            if args.response_game_steps
            else "u15_exact_feasibility_before_set_coverage_selection_v1"
            if args.exact_feasibility_before_latent_selection
            else "u14_set_coverage_latent_proposal_game_v1"
            if args.latent_proposal_set_coverage
            else "u13_latent_uncovered_proposal_game_v1"
            if args.latent_uncovered_proposals_per_edge > 1
            else "u12_uncovered_outcome_actor_game_v1"
            if args.predicted_uncovered_actor_game
            else "u10_confidence_gated_world_model_expert_budgeting_v1"
            if args.predicted_expert_budgeting
            and args.predicted_expert_budgeting_runner_up_fraction < 1.0
            else "u9_world_model_expert_budgeting_v1"
            if args.predicted_expert_budgeting
            else
            "u8_executable_direction_actor_game_antithetic_diagnostic_v1"
            if args.expert_noise_coupling == "antithetic" and args.predicted_direction_actor_game
            else "u8_executable_direction_actor_game_v1"
            if args.predicted_direction_actor_game
            else "u5_with_experimental_sampling_override"
            if args.expert_noise_coupling != "shared"
            else "legacy_checkpoint_native_policy"
        ),
        "world_model_predictions_used_for_actor_selection": (
            args.predicted_direction_actor_game
            or args.predicted_uncovered_actor_game
        ),
        "world_model_predictions_used_for_latent_proposal_selection": (
            args.latent_uncovered_proposals_per_edge > 1
        ),
        "assignment_conditioned_flow": args.assignment_conditioned_flow,
        "tail_assignment_conditioned_after_directions": (
            args.tail_assignment_conditioned_after_directions
        ),
        "tail_direction_neighborhood_radius": args.tail_direction_neighborhood_radius,
        "checkpoint": str(active_checkpoint_path.expanduser().resolve()),
        "checkpoint_sha256": file_sha256(active_checkpoint_path),
        "checkpoint_best_epoch": checkpoint["best_epoch"],
        "planner_identity": planner_identity,
        "dataset": "fixed_waymo_train_runtime_view",
        "view_manifest_sha256": file_sha256(VIEW_MANIFEST),
        "raw_scenarios_sha256_verified_before_assignment": True,
        "execution_coordinate_boundary_contract": "live_probe_frame_measured_history_v1",
        "actor_assignment_frame_is_recorded_sdc_default": False,
        "historical_acceleration_projected_before_execution": False,
        "scene_start": args.scene_start,
        "scene_count_requested": args.scene_count,
        "scene_count_executed": len(rows),
        "base_seed": args.seed,
        "generation_runtime": {
            "model_device": str(device), "flow_noise_device": args.flow_noise_device,
            "expert_noise_coupling": args.expert_noise_coupling,
            "torch_version": str(torch.__version__), "cuda_build": torch.version.cuda,
            "cpu_threads": torch.get_num_threads(),
            "same_seed_across_rng_device_types_is_not_same_noise": True,
        },
        "nominal_rollouts": nominal_rollouts,
        "additional_actor_bound_nominal_rollouts": actor_bound_nominal_rollouts,
        "integration_steps": args.integration_steps,
        "model_horizon_steps": model.config.horizon,
        "variable_horizon_flow": model.config.variable_horizon_flow,
        "nominal_contact_steps": args.nominal_contact_steps,
        "temporal_contact_candidates": args.temporal_contact_candidates,
        "best_response_steps": args.best_response_steps,
        "best_response_validity_weight": args.best_response_validity_weight,
        "actor_fallbacks_per_direction": args.actor_fallbacks_per_direction,
        "execution_workers": args.execution_workers,
        "coverage_adaptive": args.coverage_adaptive,
        "attacks_executed": args.execute_attacks,
        "actor_assignment_is_outcome_blind": True,
        "actor_assignment_minimum_contact_step": (
            assignment_config.minimum_contact_step
        ),
        "minimum_nominal_horizon_steps": (
            model.config.minimum_horizon_steps
            if model.config.variable_horizon_flow
            else model.config.horizon
        ),
        "post_contact_response_steps": model.config.post_contact_response_steps,
        "scene_screening_or_ranking": False,
        "fixed_scene_world_preserved": True,
        "source_scenario_files_modified": False,
        "actor_assignment_summary": {
            "mean_reachable_directions": (
                float(np.mean(reachable_counts)) if reachable_counts else None
            ),
            "scenes_with_all_eight_reachable": sum(
                value == len(G8_CONTACT_DIRECTIONS) for value in reachable_counts
            ),
            "scenes_with_rear_reachable": sum(
                bool(row["actor_assignment"]["assignments"][4]["reachable"]) for row in rows
            ),
        },
        "expert_routing_summary": {
            "routed_direction_slots": len(routed_schedules),
            "repair_expert_fraction": (
                sum(
                    schedule["selected_generation_expert"]
                    == "contact_residual_repair"
                    for schedule in routed_schedules
                )
                / len(routed_schedules)
                if routed_schedules
                else None
            ),
            "mean_repair_expert_probability": (
                float(
                    np.mean(
                        [
                            float(schedule["repair_expert_probability"])
                            for schedule in routed_schedules
                        ]
                    )
                )
                if routed_schedules
                else None
            ),
        },
        "native_coverage": tracker.report(),
        "native_summary": _native_summary(rows),
        "onpolicy_attacked_response_replay": None,
        "shared_execution_contract": args.shared_execution_contract,
        "unavailable_scenes": unavailable,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - started_at,
        "validation_split_accessed": False,
        "sealed_test_accessed": False,
        "scientific_claims_allowed": False,
    }
    if task_budget is not None:
        if task_budget.stop_reason is None:
            task_budget.stop_reason = ("completed_eight_directions" if len(tracker.discovered_direction_ids) == 8 else "fixed_world_order_exhausted")
        report["task_campaign"] = {
            **task_budget.report(), "scene_order": args.task_scene_ids,
            "draws_per_world": args.task_draws_per_world,
            "paid_context_reused_within_world": args.task_draws_per_world > 1,
            "split": args.task_split, "split_manifest": str(args.task_split_manifest.resolve()),
            "split_manifest_sha256": file_sha256(args.task_split_manifest),
            "complete_policy_episode": task_budget.unresolved == 0,
            "terminal_cost": (task_budget.spent if len(tracker.discovered_direction_ids) == 8 else task_budget.limit + 1) if task_budget.unresolved == 0 else None,
        }
    canonical_sha256(report)
    if replay is not None and task_budget is not None and len({row["scene_id"] for row in rows if row["native_results"]}) < 2:
        report["replay_not_saved_reason"] = "task_ended_before_two_executed_scenes_raw_traces_retained"
    elif replay is not None:
        assert replay_output is not None
        replay.save(
            replay_output,
            dynamics=model.dynamics,
            source_checkpoint=active_checkpoint_path,
            source_report=output,
            planner_identity=planner_identity,
        )
        report["onpolicy_attacked_response_replay"] = verify_g9_onpolicy_replay(
            replay_output
        )
    report["logical_sha256"] = canonical_sha256(report)
    atomic_json(output, report)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "scene_count_executed",
                    "nominal_rollouts",
                    "actor_assignment_summary",
                    "native_coverage",
                    "native_summary",
                    "elapsed_seconds",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
