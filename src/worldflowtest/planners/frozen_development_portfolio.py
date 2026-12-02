"""Auditable online runtimes for the qualified learned-planner portfolio.

The historical module-level adapters rebuild their checkpoint-backed policy
whenever MetaDrive starts an episode.  That is safe but unnecessarily slow for
matched-budget validation.  This module loads each frozen policy once and
resets only its episode-local trajectory cache.  The planner identity binds the
checkpoint, the exact policy/architecture/loader sources and the frozen
portfolio entry.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import yaml  # type: ignore[import-untyped]

from ..provenance import canonical_sha256, file_sha256
from ..simulators.metadrive_validation import MetaDriveBlackBoxPlanner
from ..types import SceneObservation
from .game_il_policy import FrozenInteractiveGamePolicy
from .ppo_bc_policy import FrozenPPOBCPolicy
from .vector_il_policy import FrozenVectorILPolicy


@dataclass(frozen=True)
class FrozenLearnedPlannerSpec:
    """Portable identity and loader information for one qualified planner."""

    key: str
    planner_id: int
    planner_name: str
    family: str
    checkpoint: Path
    checkpoint_sha256: str
    policy_class: str
    source_bindings: Mapping[str, str]
    portfolio_entry: Mapping[str, Any]
    logical_sha256: str

    def to_mapping(self, *, project: Path) -> dict[str, Any]:
        return {
            "schema": "worldflowtest.frozen_learned_planner_identity_v1",
            "key": self.key,
            "planner_id": self.planner_id,
            "planner_name": self.planner_name,
            "family": self.family,
            "identity_kind": "checkpoint_runtime_and_config_sha256",
            "checkpoint": {
                "path": self.checkpoint.relative_to(project).as_posix(),
                "file_sha256": self.checkpoint_sha256,
            },
            "policy_class": self.policy_class,
            "source_bindings": dict(self.source_bindings),
            "portfolio_entry": dict(self.portfolio_entry),
            "logical_sha256": self.logical_sha256,
        }


_PLANNERS: dict[str, dict[str, Any]] = {
    "vector_il": {
        "planner_id": 3,
        "policy_class": "FrozenVectorILPolicy",
        "source_files": (
            "src/worldflowtest/planners/vector_il_policy.py",
            "src/worldflowtest/planners/vector_il_checkpoint.py",
            "src/worldflowtest/planners/vector_transformer.py",
        ),
    },
    "game_il": {
        "planner_id": 6,
        "policy_class": "FrozenInteractiveGamePolicy",
        "source_files": (
            "src/worldflowtest/planners/game_il_policy.py",
            "src/worldflowtest/planners/game_il_checkpoint.py",
            "src/worldflowtest/planners/interactive_game_transformer.py",
        ),
    },
    "ppo_bc": {
        "planner_id": 7,
        "policy_class": "FrozenPPOBCPolicy",
        "source_files": (
            "src/worldflowtest/planners/ppo_bc_policy.py",
            "src/worldflowtest/rl/normalization.py",
        ),
    },
}


def _portable_entry(value: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the frozen YAML entry in strict portable-JSON form."""

    entry: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, (str, int, float, bool)) or item is None:
            entry[str(key)] = item
        else:
            raise TypeError(f"planner portfolio field {key!r} is not scalar")
    return entry


def load_frozen_learned_planner_spec(
    project: Path,
    key: str,
    *,
    portfolio_path: Path | None = None,
) -> FrozenLearnedPlannerSpec:
    """Load and fully bind one eligible learned planner without executing it."""

    root = project.expanduser().resolve(strict=True)
    if key not in _PLANNERS:
        raise ValueError(f"unsupported learned planner {key!r}")
    definition = _PLANNERS[key]
    portfolio = (
        root / "configs/planner_portfolio_development.yaml"
        if portfolio_path is None
        else portfolio_path.expanduser().resolve(strict=True)
    )
    raw = yaml.safe_load(portfolio.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or not isinstance(
        raw.get("planner_registry"), list
    ):
        raise TypeError("planner portfolio must contain a planner_registry list")
    rows = [
        row
        for row in raw["planner_registry"]
        if isinstance(row, Mapping)
        and row.get("planner_id") == definition["planner_id"]
    ]
    if len(rows) != 1:
        raise ValueError(f"planner {key!r} does not have one portfolio entry")
    entry = _portable_entry(rows[0])
    if (
        entry.get("status")
        not in {
            "postanchor_gate_passed_train_collection_complete",
            "postanchor_gate_passed_train_collection_complete_native_labels_repaired",
            "postanchor_gate_passed_independent_worldflow_validation_ready",
        }
        or entry.get("identity_kind") != "checkpoint_sha256"
    ):
        raise PermissionError(f"planner {key!r} is not qualified and frozen")
    checkpoint_value = entry.get("checkpoint")
    expected = entry.get("checkpoint_sha256")
    if not isinstance(checkpoint_value, str) or not isinstance(expected, str):
        raise TypeError("learned planner requires a checkpoint binding")
    checkpoint = (root / checkpoint_value).resolve(strict=True)
    observed = file_sha256(checkpoint)
    if observed != expected:
        raise ValueError(f"planner {key!r} checkpoint changed")
    source_bindings = {
        path: file_sha256((root / path).resolve(strict=True))
        for path in definition["source_files"]
    }
    unsigned: dict[str, Any] = {
        "schema": "worldflowtest.frozen_learned_planner_identity_v1",
        "key": key,
        "planner_id": int(entry["planner_id"]),
        "planner_name": str(entry["name"]),
        "family": str(entry["family"]),
        "identity_kind": "checkpoint_runtime_and_config_sha256",
        "checkpoint": {
            "path": checkpoint.relative_to(root).as_posix(),
            "file_sha256": observed,
        },
        "policy_class": str(definition["policy_class"]),
        "source_bindings": source_bindings,
        "portfolio_entry": entry,
    }
    logical_sha256 = canonical_sha256(unsigned)
    return FrozenLearnedPlannerSpec(
        key=key,
        planner_id=int(entry["planner_id"]),
        planner_name=str(entry["name"]),
        family=str(entry["family"]),
        checkpoint=checkpoint,
        checkpoint_sha256=observed,
        policy_class=str(definition["policy_class"]),
        source_bindings=source_bindings,
        portfolio_entry=entry,
        logical_sha256=logical_sha256,
    )


class _SingleLoadPolicyAdapter:
    """One checkpoint load with an explicit episode-local cache reset."""

    def __init__(
        self,
        spec: FrozenLearnedPlannerSpec,
        *,
        device: str | torch.device,
    ) -> None:
        self.spec = spec
        if spec.key == "vector_il":
            self.policy: (
                FrozenVectorILPolicy
                | FrozenInteractiveGamePolicy
                | FrozenPPOBCPolicy
            ) = (
                FrozenVectorILPolicy(
                    spec.checkpoint,
                    device=device,
                    expected_sha256=spec.checkpoint_sha256,
                )
            )
        elif spec.key == "game_il":
            self.policy = FrozenInteractiveGamePolicy(
                spec.checkpoint,
                device=device,
                expected_sha256=spec.checkpoint_sha256,
            )
        elif spec.key == "ppo_bc":
            self.policy = FrozenPPOBCPolicy(
                spec.checkpoint,
                device=device,
                expected_sha256=spec.checkpoint_sha256,
            )
        else:  # pragma: no cover - constructor is only reached from validated specs.
            raise ValueError(f"unsupported learned planner {spec.key!r}")

    def reset_episode(self) -> None:
        if isinstance(self.policy, FrozenPPOBCPolicy):
            self.policy.reset()
        elif isinstance(self.policy, FrozenVectorILPolicy):
            self.policy._latest_key = None
            self.policy._latest_trajectory = None
        else:
            self.policy._latest_key = None
            self.policy._latest_joint = None

    def act(
        self, observation: Any, environment: Any
    ) -> npt.NDArray[np.float32]:
        if isinstance(self.policy, FrozenPPOBCPolicy):
            return self.policy.act(observation, environment)
        del environment
        if not isinstance(observation, SceneObservation):
            raise TypeError("learned portfolio planner requires SceneObservation")
        return self.policy.act(observation)


class _PlannerAction:
    """Callable marker that requests the public rich-observation interface."""

    worldflow_requires_scene_observation = True

    def __init__(self, runtime: _SingleLoadPolicyAdapter) -> None:
        self._worldflow_runtime = runtime

    def __call__(
        self, observation: SceneObservation, environment: Any
    ) -> npt.NDArray[np.float32]:
        return self._worldflow_runtime.act(observation, environment)


class _NativeObservationPlannerAction:
    """Callable without the marker used by rich-observation planners."""

    def __init__(self, runtime: _SingleLoadPolicyAdapter) -> None:
        self._worldflow_runtime = runtime

    def __call__(self, observation: Any, environment: Any) -> npt.NDArray[np.float32]:
        return self._worldflow_runtime.act(observation, environment)


def build_frozen_learned_planner(
    project: Path,
    key: str,
    *,
    device: str | torch.device,
) -> tuple[MetaDriveBlackBoxPlanner, FrozenLearnedPlannerSpec]:
    """Construct one exact black-box planner and its immutable identity."""

    spec = load_frozen_learned_planner_spec(project, key)
    runtime = _SingleLoadPolicyAdapter(spec, device=device)
    action = (
        _NativeObservationPlannerAction(runtime)
        if spec.key == "ppo_bc"
        else _PlannerAction(runtime)
    )
    planner = MetaDriveBlackBoxPlanner(
        planner_id=spec.planner_id,
        name=spec.planner_name,
        identity_sha256=spec.logical_sha256,
        identity_kind="checkpoint_runtime_and_config_sha256",
        action=action,
        reset=runtime.reset_episode,
    )
    return planner, spec


__all__ = [
    "FrozenLearnedPlannerSpec",
    "build_frozen_learned_planner",
    "load_frozen_learned_planner_spec",
]
