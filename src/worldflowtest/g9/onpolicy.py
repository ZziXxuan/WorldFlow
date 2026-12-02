"""Train-only native attacked-response replay for WorldFlow-G9.

The replay stores the executed MetaDrive trajectories through the existing
PlannerResponseBuffer contract.  Predictions are diagnostics only: native
event evidence remains the sole source of collision, TTC, direction and road
labels.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..g8.dynamics import G8DynamicsConfig
from ..phase2_native_labels import add_native_metadrive_response
from ..planner_response_buffer import PlannerResponseBuffer
from ..provenance import atomic_json, canonical_sha256, file_sha256
from ..types import CandidateTrajectory, EpisodeTrace, SceneObservation

ONPOLICY_MANIFEST_SCHEMA = "worldflowtest.planner_flow_world_training_manifest_v1"
ONPOLICY_REPLAY_SCHEMA = "worldflowtest.g9_onpolicy_attacked_response_replay_v1"
ONPOLICY_MERGED_SCHEMA = "worldflowtest.g9_onpolicy_attacked_response_merged_v1"
G21_CURRICULUM_MERGED_SCHEMA = (
    "worldflowtest.g21_variable_horizon_curriculum_replay_v1"
)


class G9OnPolicyReplayCollector:
    """Collect native responses, separated by physical attack mechanism."""

    def __init__(self, *, target_horizon_steps: int | None = None) -> None:
        if target_horizon_steps is not None and (
            isinstance(target_horizon_steps, bool) or target_horizon_steps <= 0
        ):
            raise ValueError("G9 replay target horizon must be positive when set")
        self._target_horizon_steps = target_horizon_steps
        self._buffers: dict[tuple[str, int], PlannerResponseBuffer] = {}
        self._scene_ids: set[str] = set()

    def __len__(self) -> int:
        return sum(len(buffer) for buffer in self._buffers.values())

    def add(
        self,
        *,
        observation: SceneObservation,
        candidate: CandidateTrajectory,
        trace: EpisodeTrace,
        control_trace: EpisodeTrace,
        planner_id: int,
        planner_identity_sha256: str,
        planner_identity_kind: str,
        candidate_id: str,
        requested_direction_id: int,
        source_checkpoint_sha256: str,
        flow_seed: int,
        additional_evidence_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if candidate.risk_type not in {"cut-in", "hard-brake"}:
            raise ValueError("G9 replay attack mechanism is not supported")
        observed_horizon = candidate.trajectory.horizon
        if (
            self._target_horizon_steps is not None
            and observed_horizon > self._target_horizon_steps
        ):
            raise ValueError("G9 replay row exceeds its declared target horizon")
        if not 0 <= requested_direction_id < 8:
            raise ValueError("G9 replay requested direction lies outside [0,7]")
        fixed_metadata = {
            "g9_replay_schema": np.asarray(ONPOLICY_REPLAY_SCHEMA),
            "g9_requested_direction_id": np.asarray(
                requested_direction_id, dtype=np.int64
            ),
            "g9_source_checkpoint_sha256": np.asarray(
                source_checkpoint_sha256
            ),
            "g9_flow_seed": np.asarray(flow_seed, dtype=np.int64),
            "predictions_used_as_labels": np.asarray(False),
            "source_split": np.asarray("train"),
        }
        extra = dict(additional_evidence_metadata or {})
        overlap = fixed_metadata.keys() & extra.keys()
        if overlap:
            raise ValueError(f"G9 replay metadata attempts to replace reserved keys: {sorted(overlap)}")
        buffer = self._buffers.setdefault(
            (candidate.risk_type, observed_horizon), PlannerResponseBuffer()
        )
        add_native_metadrive_response(
            buffer,
            observation=observation,
            candidate=candidate,
            trace=trace,
            trace_start_index=0,
            planner_id=planner_id,
            replan_index=0,
            planner_identity_sha256=planner_identity_sha256,
            planner_identity_kind=planner_identity_kind,
            control_trace=control_trace,
            candidate_id=candidate_id,
            additional_evidence_metadata={**fixed_metadata, **extra},
        )
        self._scene_ids.add(observation.scene_id)

    def save(
        self,
        directory: str | Path,
        *,
        dynamics: G8DynamicsConfig,
        source_checkpoint: str | Path,
        source_report: str | Path,
        planner_identity: Mapping[str, Any],
    ) -> tuple[Path, Path]:
        """Write NPZ parts, a strict train-only manifest and physics binding."""

        if len(self) == 0:
            raise ValueError("cannot save an empty G9 on-policy replay")
        ordered_scenes = sorted(
            self._scene_ids,
            key=lambda value: canonical_sha256(
                {"schema": ONPOLICY_REPLAY_SCHEMA, "scene_id": value}
            ),
        )
        if len(ordered_scenes) < 2:
            raise ValueError("G9 replay requires at least two scenes for train/dev separation")
        destination = Path(directory).expanduser().resolve()
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError(f"G9 replay directory is not empty: {destination}")
        destination.mkdir(parents=True, exist_ok=True)
        source_checkpoint_path = Path(source_checkpoint).expanduser().resolve(strict=True)
        source_report_path = Path(source_report).expanduser().resolve()
        parts: list[dict[str, Any]] = []
        observed_horizons: set[int] = set()
        for (risk_type, horizon), buffer in sorted(self._buffers.items()):
            if len(buffer) == 0:
                continue
            observed_horizons.add(horizon)
            part = buffer.save(
                destination / f"responses_{risk_type}_h{horizon}.npz"
            )
            with np.load(part, allow_pickle=False) as archive:
                rows = len(archive["scene_id"])
                stored_horizon = int(archive["adv_future"].shape[1])
                if stored_horizon != horizon:
                    raise RuntimeError("G9 replay part changed its horizon while saving")
                invalid = int(np.asarray(archive["native_attack_invalid"], dtype=bool).sum())
                collisions = int(
                    (
                        np.asarray(archive["failure_labels"])[:, 0] > 0.5
                    ).sum()
                )
            parts.append(
                {
                    "path": str(part),
                    "sha256": file_sha256(part),
                    "rows": rows,
                    "valid_rows": rows - invalid,
                    "invalid_rows": invalid,
                    "collision_rows": collisions,
                    "selector": "all",
                    "risk_type": risk_type,
                    "role": "g9_onpolicy_native_attacked_response",
                    "source": ONPOLICY_REPLAY_SCHEMA,
                    "observed_horizon_steps": horizon,
                }
            )
        holdout_count = max(1, min(len(ordered_scenes) - 1, round(0.2 * len(ordered_scenes))))
        holdout = sorted(ordered_scenes[:holdout_count])
        training = sorted(ordered_scenes[holdout_count:])
        manifest: dict[str, Any] = {
            "schema": ONPOLICY_MANIFEST_SCHEMA,
            "mode": ONPOLICY_REPLAY_SCHEMA,
            "source_split": "train",
            "development_only": True,
            "scientific_claims_allowed": False,
            "validation_split_accessed": False,
            "sealed_test_accessed": False,
            "excluded_planner_ids": [],
            "rows": len(self),
            "parts": parts,
            "group_split": {
                "unit": "scene_id",
                "policy": "sha256_ranked_80_20_train_only_onpolicy_v1",
                "formal_validation": False,
                "training_scene_count": len(training),
                "development_holdout_scene_count": len(holdout),
                "training_scene_ids": training,
                "development_holdout_scene_ids": holdout,
            },
            "source_checkpoint": str(source_checkpoint_path),
            "source_checkpoint_sha256": file_sha256(source_checkpoint_path),
            "source_report": str(source_report_path),
            "planner_identity": dict(planner_identity),
            "native_rollouts": len(self),
            "predictions_used_as_labels": False,
            "target_horizon_steps": self._target_horizon_steps,
            "observed_horizon_steps": sorted(observed_horizons),
        }
        manifest["logical_sha256"] = canonical_sha256(manifest)
        manifest_path = destination / "TRAINING_MANIFEST.json"
        atomic_json(manifest_path, manifest)

        physics: dict[str, Any] = {
            "schema": "worldflowtest.worldflow_g8_waymo_physics_audit_v1",
            "mode": "g9_onpolicy_dynamics_binding_v1",
            "source_manifest_logical_sha256": manifest["logical_sha256"],
            "g8_initial_hard_envelope": asdict(dynamics),
            "audit_scope": (
                "native replay already passed the outcome-blind G9 physical guard; "
                "this artifact binds fine-tuning to the unchanged audited dynamics"
            ),
            "validation_split_accessed": False,
            "sealed_test_accessed": False,
            "scientific_claims_allowed": False,
        }
        physics["logical_sha256"] = canonical_sha256(physics)
        physics_path = destination / "PHYSICS_BINDING.json"
        atomic_json(physics_path, physics)
        return manifest_path, physics_path


def verify_g9_onpolicy_replay(directory: str | Path) -> dict[str, Any]:
    """Verify the content bindings of a saved train-only replay directory."""

    root = Path(directory).expanduser().resolve(strict=True)
    manifest_path = root / "TRAINING_MANIFEST.json"
    physics_path = root / "PHYSICS_BINDING.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    observed = manifest.pop("logical_sha256", None)
    if observed != canonical_sha256(manifest):
        raise ValueError("G9 on-policy manifest logical SHA-256 is invalid")
    manifest["logical_sha256"] = observed
    if manifest.get("mode") not in {
        ONPOLICY_REPLAY_SCHEMA,
        ONPOLICY_MERGED_SCHEMA,
        G21_CURRICULUM_MERGED_SCHEMA,
    }:
        raise ValueError("G9 on-policy manifest mode is invalid")
    raw_target_horizon = manifest.get("target_horizon_steps")
    if raw_target_horizon is not None and (
        isinstance(raw_target_horizon, bool)
        or not isinstance(raw_target_horizon, int)
        or raw_target_horizon <= 0
    ):
        raise ValueError("G9 on-policy manifest target horizon is invalid")
    rows = 0
    observed_horizons: set[int] = set()
    for part in manifest.get("parts", []):
        path = Path(part["path"]).resolve(strict=True)
        if file_sha256(path) != part["sha256"]:
            raise ValueError("G9 on-policy response part digest changed")
        with np.load(path, allow_pickle=False) as archive:
            stored_horizon = int(np.asarray(archive["adv_future"]).shape[1])
        declared_horizon = part.get("observed_horizon_steps", stored_horizon)
        if (
            isinstance(declared_horizon, bool)
            or not isinstance(declared_horizon, int)
            or declared_horizon != stored_horizon
        ):
            raise ValueError("G9 on-policy part horizon binding is invalid")
        if raw_target_horizon is not None and stored_horizon > raw_target_horizon:
            raise ValueError("G9 on-policy part exceeds the target horizon")
        observed_horizons.add(stored_horizon)
        rows += int(part["rows"])
    if rows != int(manifest.get("rows", -1)):
        raise ValueError("G9 on-policy manifest row count changed")
    declared_observed = manifest.get("observed_horizon_steps")
    if declared_observed is not None and declared_observed != sorted(observed_horizons):
        raise ValueError("G9 on-policy observed horizon summary changed")
    physics = json.loads(physics_path.read_text(encoding="utf-8"))
    physics_observed = physics.pop("logical_sha256", None)
    if physics_observed != canonical_sha256(physics):
        raise ValueError("G9 on-policy physics binding digest is invalid")
    if physics.get("source_manifest_logical_sha256") != observed:
        raise ValueError("G9 on-policy physics binding references another manifest")
    return {
        "manifest": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
        "manifest_logical_sha256": observed,
        "physics_binding": str(physics_path),
        "physics_binding_sha256": file_sha256(physics_path),
        "rows": rows,
        "training_scenes": manifest["group_split"]["training_scene_count"],
        "development_holdout_scenes": manifest["group_split"][
            "development_holdout_scene_count"
        ],
        "target_horizon_steps": raw_target_horizon,
        "observed_horizon_steps": sorted(observed_horizons),
    }


def merge_g9_onpolicy_replays(
    inputs: list[str | Path],
    destination: str | Path,
    *,
    target_horizon_steps: int | None = None,
    allow_mixed_source_checkpoints: bool = False,
) -> tuple[Path, Path]:
    """Merge disjoint acquisition blocks without rewriting native NPZ data."""

    if len(inputs) < 2:
        raise ValueError("G9 replay merge requires at least two source blocks")
    if target_horizon_steps is not None and (
        isinstance(target_horizon_steps, bool) or target_horizon_steps <= 0
    ):
        raise ValueError("merged replay target horizon must be positive when set")
    if not isinstance(allow_mixed_source_checkpoints, bool):
        raise TypeError("allow_mixed_source_checkpoints must be boolean")
    target = Path(destination).expanduser().resolve()
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"G9 replay merge directory is not empty: {target}")
    manifests: list[dict[str, Any]] = []
    physics_bindings: list[dict[str, Any]] = []
    input_receipts: list[dict[str, Any]] = []
    all_scenes: set[str] = set()
    for raw in inputs:
        root = Path(raw).expanduser().resolve(strict=True)
        receipt = verify_g9_onpolicy_replay(root)
        manifest_path = root / "TRAINING_MANIFEST.json"
        physics_path = root / "PHYSICS_BINDING.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        physics = json.loads(physics_path.read_text(encoding="utf-8"))
        source_scenes = set(manifest["group_split"]["training_scene_ids"]) | set(
            manifest["group_split"]["development_holdout_scene_ids"]
        )
        overlap = all_scenes & source_scenes
        if overlap:
            raise ValueError(
                f"G9 replay acquisition blocks overlap scenes: {sorted(overlap)}"
            )
        all_scenes.update(source_scenes)
        manifests.append(manifest)
        physics_bindings.append(physics)
        input_receipts.append(receipt)
    checkpoint_sources: dict[str, str] = {}
    for manifest in manifests:
        nested = manifest.get("source_checkpoints")
        if isinstance(nested, list):
            for source in nested:
                checkpoint_sources[str(source["sha256"])] = str(source["path"])
        else:
            checkpoint_sources[str(manifest["source_checkpoint_sha256"])] = str(
                manifest["source_checkpoint"]
            )
    checkpoint_digests = set(checkpoint_sources)
    for digest, raw_path in checkpoint_sources.items():
        checkpoint_path = Path(raw_path).expanduser().resolve(strict=True)
        if file_sha256(checkpoint_path) != digest:
            raise ValueError("G9 replay source checkpoint digest changed")
    target_horizons = {manifest.get("target_horizon_steps") for manifest in manifests}
    planner_identities = {
        canonical_sha256(manifest["planner_identity"]) for manifest in manifests
    }
    dynamics = {
        canonical_sha256(binding["g8_initial_hard_envelope"])
        for binding in physics_bindings
    }
    if (
        (not allow_mixed_source_checkpoints and len(checkpoint_digests) != 1)
        or len(planner_identities) != 1
        or len(dynamics) != 1
        or (target_horizon_steps is None and len(target_horizons) != 1)
    ):
        raise ValueError(
            "G9 replay blocks must share checkpoint, planner identity, dynamics and target horizon"
        )
    merged_target_horizon = (
        manifests[0].get("target_horizon_steps")
        if target_horizon_steps is None
        else target_horizon_steps
    )
    merged_mode = (
        G21_CURRICULUM_MERGED_SCHEMA
        if allow_mixed_source_checkpoints
        else ONPOLICY_MERGED_SCHEMA
    )
    ordered_scenes = sorted(
        all_scenes,
        key=lambda value: canonical_sha256(
            {"schema": merged_mode, "scene_id": value}
        ),
    )
    holdout_count = max(1, min(len(ordered_scenes) - 1, round(0.2 * len(ordered_scenes))))
    holdout = sorted(ordered_scenes[:holdout_count])
    training = sorted(ordered_scenes[holdout_count:])
    parts = [part for manifest in manifests for part in manifest["parts"]]
    rows = sum(int(part["rows"]) for part in parts)
    observed_horizons: set[int] = set()
    for part in parts:
        declared = part.get("observed_horizon_steps")
        if declared is None:
            with np.load(Path(part["path"]).resolve(strict=True), allow_pickle=False) as archive:
                declared = int(np.asarray(archive["adv_future"]).shape[1])
        observed_horizons.add(int(declared))
    if merged_target_horizon is not None and any(
        horizon > merged_target_horizon for horizon in observed_horizons
    ):
        raise ValueError("a replay part exceeds the merged target horizon")
    target.mkdir(parents=True, exist_ok=True)
    merged: dict[str, Any] = {
        "schema": ONPOLICY_MANIFEST_SCHEMA,
        "mode": merged_mode,
        "source_split": "train",
        "development_only": True,
        "scientific_claims_allowed": False,
        "validation_split_accessed": False,
        "sealed_test_accessed": False,
        "excluded_planner_ids": [],
        "rows": rows,
        "parts": parts,
        "group_split": {
            "unit": "scene_id",
            "policy": (
                "sha256_ranked_80_20_g21_curriculum_merge_v1"
                if allow_mixed_source_checkpoints
                else "sha256_ranked_80_20_parallel_onpolicy_merge_v1"
            ),
            "formal_validation": False,
            "training_scene_count": len(training),
            "development_holdout_scene_count": len(holdout),
            "training_scene_ids": training,
            "development_holdout_scene_ids": holdout,
        },
        "planner_identity": manifests[0]["planner_identity"],
        "native_rollouts": rows,
        "predictions_used_as_labels": False,
        "parallel_acquisition_blocks": input_receipts,
        "target_horizon_steps": merged_target_horizon,
        "observed_horizon_steps": sorted(observed_horizons),
    }
    if len(checkpoint_sources) == 1:
        digest, path = next(iter(checkpoint_sources.items()))
        merged["source_checkpoint"] = path
        merged["source_checkpoint_sha256"] = digest
    else:
        merged["source_checkpoints"] = [
            {"path": checkpoint_sources[digest], "sha256": digest}
            for digest in sorted(checkpoint_sources)
        ]
        merged["curriculum_contract"] = {
            "native_rows_are_not_rewritten": True,
            "short_horizon_tails_are_false_masked": True,
            "source_generator_checkpoint_is_provenance_not_a_training_label": True,
        }
    merged["logical_sha256"] = canonical_sha256(merged)
    manifest_path = target / "TRAINING_MANIFEST.json"
    atomic_json(manifest_path, merged)
    merged_physics: dict[str, Any] = {
        "schema": "worldflowtest.worldflow_g8_waymo_physics_audit_v1",
        "mode": (
            "g21_variable_horizon_curriculum_dynamics_binding_v1"
            if allow_mixed_source_checkpoints
            else "g9_onpolicy_merged_dynamics_binding_v1"
        ),
        "source_manifest_logical_sha256": merged["logical_sha256"],
        "g8_initial_hard_envelope": physics_bindings[0][
            "g8_initial_hard_envelope"
        ],
        "audit_scope": (
            "all source replays passed the same outcome-blind G9 physical guard; "
            "this artifact binds fine-tuning to their common dynamics"
        ),
        "validation_split_accessed": False,
        "sealed_test_accessed": False,
        "scientific_claims_allowed": False,
    }
    merged_physics["logical_sha256"] = canonical_sha256(merged_physics)
    physics_path = target / "PHYSICS_BINDING.json"
    atomic_json(physics_path, merged_physics)
    verify_g9_onpolicy_replay(target)
    return manifest_path, physics_path


def merge_g21_curriculum_replays(
    inputs: list[str | Path],
    destination: str | Path,
    *,
    target_horizon_steps: int,
) -> tuple[Path, Path]:
    """Bind old short and new long native evidence into one G21 train view."""

    return merge_g9_onpolicy_replays(
        inputs,
        destination,
        target_horizon_steps=target_horizon_steps,
        allow_mixed_source_checkpoints=True,
    )


__all__ = [
    "G21_CURRICULUM_MERGED_SCHEMA",
    "ONPOLICY_MERGED_SCHEMA",
    "ONPOLICY_REPLAY_SCHEMA",
    "G9OnPolicyReplayCollector",
    "merge_g9_onpolicy_replays",
    "merge_g21_curriculum_replays",
    "verify_g9_onpolicy_replay",
]
