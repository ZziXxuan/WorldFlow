"""Thin, optional bridge to the archived modified CAT/MetaDrive runtime.

Importing this module never imports MetaDrive.  The actual environment object is
accepted by duck typing at injection time, which keeps the modern Python
environment independent from the legacy Python 3.9/TensorFlow/Gym stack.

The archived ``densetnt.bin`` is detected only because it may be needed by the
legacy CAT attack baseline.  DenseTNT is not a VUT and is not required by the
modern Flow-Matching testing pipeline.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


class LegacyCatError(RuntimeError):
    """Raised when the archived modified CAT runtime is unavailable/incompatible."""


@dataclass(frozen=True)
class LegacyCatAssets:
    """Read-only inventory of reusable files in an extracted CAT repository."""

    root: str
    root_exists: bool
    densetnt_checkpoint: str | None
    scenario_directories: tuple[str, ...]
    traffic_manager_source: str | None
    has_set_adv_info: bool
    cython_extensions: tuple[str, ...]

    @property
    def ready_for_candidate_injection(self) -> bool:
        return self.root_exists and self.has_set_adv_info and bool(self.scenario_directories)

    @property
    def ready_for_dense_tnt(self) -> bool:
        """Whether the optional legacy CAT attack-side checkpoint is present."""

        return self.ready_for_candidate_injection and self.densetnt_checkpoint is not None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["ready_for_candidate_injection"] = self.ready_for_candidate_injection
        result["ready_for_dense_tnt"] = self.ready_for_dense_tnt
        return result


def resolve_legacy_root(root: str | Path | None = None) -> Path:
    """Resolve a legacy tree from an argument or ``WORLDFLOWTEST_LEGACY_CAT_ROOT``."""

    value = root if root is not None else os.environ.get("WORLDFLOWTEST_LEGACY_CAT_ROOT")
    if value is None or not str(value).strip():
        raise LegacyCatError(
            "legacy CAT root was not supplied; pass root=... or set "
            "WORLDFLOWTEST_LEGACY_CAT_ROOT"
        )
    return Path(value).expanduser().resolve()


def scan_legacy_cat_assets(root: str | Path | None = None) -> LegacyCatAssets:
    """Inspect, without importing it, whether the archived CAT assets are present."""

    legacy_root = resolve_legacy_root(root)
    if not legacy_root.is_dir():
        return LegacyCatAssets(
            root=str(legacy_root),
            root_exists=False,
            densetnt_checkpoint=None,
            scenario_directories=(),
            traffic_manager_source=None,
            has_set_adv_info=False,
            cython_extensions=(),
        )

    checkpoint = legacy_root / "advgen" / "pretrained" / "densetnt.bin"
    scenario_candidates = (
        legacy_root / "raw_scenes_50",
        legacy_root / "raw_scenes_500",
        legacy_root / "raw_scenes",
        legacy_root / "processed_data",
    )
    scenario_directories = tuple(
        str(path)
        for path in scenario_candidates
        if path.is_dir() and next(path.rglob("*.pkl"), None) is not None
    )
    manager = legacy_root / "metadrive" / "manager" / "scenario_traffic_manager.py"
    has_method = False
    if manager.is_file():
        try:
            has_method = "def set_adv_info" in manager.read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError:
            has_method = False
    cython_extensions = tuple(
        str(path)
        for pattern in ("utils_cython*.so", "utils_cython*.pyd")
        for path in sorted((legacy_root / "advgen").glob(pattern))
    )
    return LegacyCatAssets(
        root=str(legacy_root),
        root_exists=True,
        densetnt_checkpoint=str(checkpoint) if checkpoint.is_file() else None,
        scenario_directories=scenario_directories,
        traffic_manager_source=str(manager) if manager.is_file() else None,
        has_set_adv_info=has_method,
        cython_extensions=cython_extensions,
    )


def _candidate_states(candidate: ArrayLike) -> NDArray[np.float64]:
    states = np.asarray(candidate, dtype=np.float64)
    if states.ndim != 2 or states.shape[0] < 1 or states.shape[1] != 4:
        raise ValueError(f"candidate must have shape [T, 4] as [x,y,speed,yaw], got {states.shape}")
    if not np.all(np.isfinite(states)):
        raise ValueError("candidate contains NaN or infinity")
    if np.any(states[:, 2] < 0):
        raise ValueError("candidate speed must be non-negative")
    return states


def ego_to_world_candidate(
    candidate: ArrayLike,
    frame_origin: ArrayLike,
    frame_yaw: float,
) -> NDArray[np.float64]:
    """Transform ego-centric ``[x,y,speed,yaw]`` states to the simulator frame."""

    states = _candidate_states(candidate).copy()
    origin = np.asarray(frame_origin, dtype=np.float64)
    if origin.shape != (2,) or not np.all(np.isfinite(origin)):
        raise ValueError("frame_origin must be a finite [2] vector")
    if not math.isfinite(frame_yaw):
        raise ValueError("frame_yaw must be finite")
    cosine, sine = math.cos(frame_yaw), math.sin(frame_yaw)
    ego_to_world = np.array([[cosine, sine], [-sine, cosine]], dtype=np.float64)
    states[:, :2] = states[:, :2] @ ego_to_world + origin
    states[:, 3] = np.arctan2(
        np.sin(states[:, 3] + frame_yaw), np.cos(states[:, 3] + frame_yaw)
    )
    return states


def candidate_to_legacy(
    candidate: ArrayLike,
    *,
    frame_origin: ArrayLike | None = None,
    frame_yaw: float = 0.0,
) -> NDArray[np.float64]:
    """Convert ``[x,y,speed,yaw]`` to CAT's ``[x,y,vx,vy,yaw]`` queue.

    If ``frame_origin`` is supplied, the candidate is first transformed from
    the WorldFlowTest ego frame into world coordinates.  If it is omitted, the
    input positions/yaws are assumed to already use simulator coordinates.
    """

    if frame_origin is None:
        states = _candidate_states(candidate)
    else:
        states = ego_to_world_candidate(candidate, frame_origin, frame_yaw)
    speed, yaw = states[:, 2], states[:, 3]
    velocity_x = speed * np.cos(yaw)
    velocity_y = speed * np.sin(yaw)
    return np.column_stack((states[:, :2], velocity_x, velocity_y, yaw))


def get_legacy_traffic_manager(env: Any) -> Any:
    """Return a trajectory-injection-capable traffic manager.

    The function name is kept for compatibility. It checks an interface, not a
    CAT installation: FLO or any MetaDrive integration that implements
    ``set_adv_info`` satisfies the same contract.
    """

    if env is None:
        raise LegacyCatError("env is None; create and reset the legacy MetaDrive environment first")
    engine = getattr(env, "engine", None)
    if engine is None:
        raise LegacyCatError(
            "environment has no initialized engine; call env.reset() before injecting a candidate"
        )
    manager = getattr(engine, "traffic_manager", None)
    if manager is None:
        raise LegacyCatError(
            "environment has no traffic_manager; ensure no_traffic=False and use the archived modified MetaDrive"
        )
    if not callable(getattr(manager, "set_adv_info", None)):
        raise LegacyCatError(
            "traffic_manager does not implement set_adv_info(); use the FLO "
            "trajectory-injection adapter or provide an equivalent MetaDrive manager"
        )
    return manager


def _validate_injection_target(env: Any, manager: Any, adversary_id: str) -> None:
    """Reject legacy configurations in which ``set_adv_info`` is silently ignored."""

    config = getattr(env, "config", None)
    get_config = getattr(config, "get", None)
    if callable(get_config) and get_config("force_reuse_object_name", True) is False:
        raise LegacyCatError(
            "force_reuse_object_name=False changes simulator object ids, while the archived "
            "set_adv_info() compares against the ScenarioNet track id; enable it before reset"
        )

    identifier_map = getattr(manager, "_scenario_id_to_obj_id", None)
    if not isinstance(identifier_map, dict):
        return
    object_id = identifier_map.get(adversary_id)
    if object_id is None:
        for scenario_id, candidate_id in identifier_map.items():
            if str(scenario_id) == adversary_id:
                object_id = candidate_id
                break
    if object_id is None:
        raise LegacyCatError(
            f"adversary track {adversary_id!r} is not spawned; verify objects_of_interest "
            "and call env.reset() before injection"
        )
    get_policy = getattr(env.engine, "get_policy", None)
    if not callable(get_policy):
        return
    policy = get_policy(object_id)
    policy_name = type(policy).__name__
    if "ReplayTrafficParticipantPolicy" not in policy_name:
        raise LegacyCatError(
            f"adversary {adversary_id!r} uses {policy_name}, but the archived trajectory "
            "override is executed only for ReplayTrafficParticipantPolicy. Keep the tester "
            "agent on replay control and apply IDM/MOBIL only to other neighbors."
        )


def inject_candidate(
    env: Any,
    adversary_id: str,
    candidate: ArrayLike,
    *,
    frame_origin: ArrayLike | None = None,
    frame_yaw: float = 0.0,
) -> NDArray[np.float64]:
    """Queue a candidate in the archived manager and return the converted copy.

    The modified traffic manager consumes the queue during subsequent simulator
    steps.  Calling this function proposes tester motion; it does not evaluate
    risk or declare a VUT failure.
    """

    if not isinstance(adversary_id, str) or not adversary_id.strip():
        raise ValueError("adversary_id must be a non-empty string")
    manager = get_legacy_traffic_manager(env)
    _validate_injection_target(env, manager, adversary_id)
    legacy = candidate_to_legacy(
        candidate, frame_origin=frame_origin, frame_yaw=frame_yaw
    )
    # The archived manager destructively pops its queue, so provide an owned list.
    manager.set_adv_info(adversary_id, legacy.tolist())
    return legacy


@dataclass(frozen=True)
class LegacyCatAdapter:
    """Configured thin adapter for repeated receding-horizon injections."""

    adversary_id: str

    def inject(
        self,
        env: Any,
        candidate: ArrayLike,
        *,
        frame_origin: ArrayLike | None = None,
        frame_yaw: float = 0.0,
    ) -> NDArray[np.float64]:
        return inject_candidate(
            env,
            self.adversary_id,
            candidate,
            frame_origin=frame_origin,
            frame_yaw=frame_yaw,
        )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scan an archived CAT tree without importing MetaDrive")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Legacy root (defaults to WORLDFLOWTEST_LEGACY_CAT_ROOT)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    try:
        report = scan_legacy_cat_assets(args.root)
    except LegacyCatError as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.ready_for_candidate_injection else 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "LegacyCatError",
    "LegacyCatAssets",
    "LegacyCatAdapter",
    "resolve_legacy_root",
    "scan_legacy_cat_assets",
    "ego_to_world_candidate",
    "candidate_to_legacy",
    "get_legacy_traffic_manager",
    "inject_candidate",
    "build_argument_parser",
    "main",
]
