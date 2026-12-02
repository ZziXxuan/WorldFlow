"""Shared runtime for the Phase-111 unseen-PPO fixed-Waymo experiment."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "src"
for item in (PROJECT, SOURCE):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from metadrive.envs.scenario_env import ScenarioEnv  # type: ignore[import-untyped]

from worldflowtest.planners.ppo_bc_policy import (
    FrozenPPOBCPolicy,
    planner_identity,
)
from worldflowtest.provenance import canonical_sha256, file_sha256
from worldflowtest.simulators.fixed_domain_validation import (
    FixedDomainMetaDrivePlannerValidationAdapter,
)
from worldflowtest.simulators.metadrive_replay import inject
from worldflowtest.simulators.metadrive_validation import (
    MetaDriveBlackBoxPlanner,
    runtime_view_identity,
)
from worldflowtest.v33_model_loading import load_v33_3_model

VIEW_MANIFEST = PROJECT / "data/runtime_views/split_seed0/train/view_manifest.json"
MODEL = PROJECT / "checkpoints/modern/planner_flow_world_v33_8_validity_calibrated.pt"
MODEL_AUDIT = PROJECT / "outputs/v33_8_validity_calibration/PLANNER_STRATIFIED_AUDIT.json"
MODEL_AUDIT_SCHEMA = "worldflowtest.phase107_v33_8_planner_stratified_audit_v1"
TRAINING_MANIFEST = PROJECT / "outputs/v33_5_selfplay_training/TRAINING_MANIFEST.json"
TRAINING_MANIFEST_SCHEMA = "worldflowtest.planner_flow_world_training_manifest_v1"
PLANNER_CHECKPOINT = PROJECT / "checkpoints/vut/ppo_bc_planner_seed0.pt"
PROTOCOL = PROJECT / "orchestration/phase111_planner_primary_protocol.json"
PROTOCOL_SCHEMA = "worldflowtest.phase111_planner_primary_protocol_v1"
PREFLIGHT = PROJECT / "outputs/phase111_planner_primary/PREFLIGHT.json"
PREFLIGHT_SCHEMA = "worldflowtest.phase111_planner_primary_preflight_v1"
RESULT = PROJECT / "outputs/phase111_planner_primary/result.json"
RESULT_SCHEMA = "worldflowtest.phase111_planner_primary_result_v1"


def signed(path: Path, schema: str) -> dict[str, Any]:
    """Load one canonical-SHA signed object."""

    value = json.loads(path.resolve(strict=True).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    unsigned = dict(value)
    declared = unsigned.pop("logical_sha256", None)
    if value.get("schema") != schema or canonical_sha256(unsigned) != declared:
        raise ValueError(f"artifact identity changed: {path}")
    return value


def fixed_waymo_scene_index() -> dict[str, int]:
    """Return every Waymo-train runtime scene in manifest order."""

    view = json.loads(VIEW_MANIFEST.resolve(strict=True).read_text(encoding="utf-8"))
    entries = view.get("entries")
    if (
        view.get("split") != "train"
        or not isinstance(entries, list)
        or len(entries) != 348
    ):
        raise PermissionError("Phase-111 requires the complete 348-scene Waymo view")
    scene_ids = [str(row["scene_id"]) for row in entries]
    if len(set(scene_ids)) != len(scene_ids):
        raise ValueError("Waymo fixed-domain scene ids are not unique")
    return {scene_id: index for index, scene_id in enumerate(scene_ids)}


def verify_unseen_planner_boundary() -> dict[str, Any]:
    """Prove PPO-BC id 7 is absent from every v33.8 training row."""

    manifest = signed(TRAINING_MANIFEST, TRAINING_MANIFEST_SCHEMA)
    counts = manifest.get("planner_row_counts")
    if (
        not isinstance(counts, dict)
        or counts != {"1": 5536, "3": 458, "6": 655}
        or "7" in counts
        or manifest.get("rows") != 6649
        or manifest.get("source_split") != "train"
    ):
        raise PermissionError("v33.8 unseen-PPO training boundary differs")
    return manifest


@dataclass
class Phase111Runtime:
    model: Any
    planner: MetaDriveBlackBoxPlanner
    adapter: FixedDomainMetaDrivePlannerValidationAdapter
    scene_index_by_id: dict[str, int]
    planner_identity: dict[str, Any]
    training_manifest: dict[str, Any]

    def close(self) -> None:
        self.adapter.close()


def open_runtime(
    model_device: torch.device,
    *,
    planner_device: torch.device,
) -> Phase111Runtime:
    """Open v33.8 and unseen PPO-BC on all fixed Waymo-train scenes."""

    audit = signed(MODEL_AUDIT, MODEL_AUDIT_SCHEMA)
    if audit.get("status") != "promote_v33_8_to_locked_phase108_development":
        raise PermissionError("v33.8 promotion audit no longer passes")
    training_manifest = verify_unseen_planner_boundary()
    scene_index_by_id = fixed_waymo_scene_index()
    model, _checkpoint, normalization = load_v33_3_model(MODEL, model_device)
    identity = planner_identity(PLANNER_CHECKPOINT)
    if identity.get("planner_id") != 7:
        raise ValueError("Phase-111 planner is not PPO-BC id 7")
    policy = FrozenPPOBCPolicy(PLANNER_CHECKPOINT, device=planner_device)
    planner = MetaDriveBlackBoxPlanner(
        planner_id=7,
        name=str(identity["planner_name"]),
        identity_sha256=str(identity["logical_sha256"]),
        identity_kind=str(identity["identity_kind"]),
        action=policy.act,
        reset=policy.reset,
    )
    environment = ScenarioEnv(
        {
            "reactive_traffic": True,
            "use_render": False,
            "data_directory": str(VIEW_MANIFEST.parent),
            "start_scenario_index": 0,
            "num_scenarios": len(scene_index_by_id),
            "force_reuse_object_name": True,
            "sequential_seed": False,
            "vehicle_config": {
                "show_navi_mark": False,
                "show_dest_mark": False,
            },
        }
    )
    adapter = FixedDomainMetaDrivePlannerValidationAdapter(
        environment,
        planner,
        scene_index_by_id=scene_index_by_id,
        dataset_identity=runtime_view_identity(
            view_manifest_sha256=file_sha256(VIEW_MANIFEST),
            scene_index_by_id=scene_index_by_id,
        ),
        normalization=normalization,
        device=model_device,
        horizon=30,
        trajectory_injector=inject,
        minimum_third_party_center_distance_m=2.5,
        replay_tolerance=0.01,
        maximum_anchor_reset_attempts=8,
    )
    return Phase111Runtime(
        model=model,
        planner=planner,
        adapter=adapter,
        scene_index_by_id=scene_index_by_id,
        planner_identity=identity,
        training_manifest=training_manifest,
    )


__all__ = [
    "MODEL",
    "MODEL_AUDIT",
    "PLANNER_CHECKPOINT",
    "PREFLIGHT",
    "PREFLIGHT_SCHEMA",
    "PROJECT",
    "PROTOCOL",
    "PROTOCOL_SCHEMA",
    "RESULT",
    "RESULT_SCHEMA",
    "TRAINING_MANIFEST",
    "VIEW_MANIFEST",
    "Phase111Runtime",
    "fixed_waymo_scene_index",
    "open_runtime",
    "signed",
    "verify_unseen_planner_boundary",
]
