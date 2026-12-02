"""Deterministic MetaDrive IDM adapter for PCWM planner id 1.

The ego vehicle is controlled by IDM while the designated neighboring tester
continues to execute WorldFlow candidate trajectories.  ``act`` follows the
same ``observation, env -> action`` hook as the frozen PPO adapter, so planner
timing is measured around the actual IDM computation rather than around a
dummy environment action.

IDM has no learned checkpoint.  :func:`planner_identity` therefore binds the
repository adapter source, the installed MetaDrive IDM source, the MetaDrive
version, and every experiment-facing parameter into one canonical SHA-256.
That digest is the rule-based planner artifact identity used by Phase 2.
"""

from __future__ import annotations

import inspect
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from metadrive.policy.idm_policy import IDMPolicy
from ..provenance import canonical_sha256, file_sha256

IDM_PLANNER_ID = 1
IDM_IDENTITY_SCHEMA = "worldflowtest.pcwm_planner_identity_v1"
METADRIVE_VERSION = version("metadrive-simulator")


class WorldFlowIDMPolicy(IDMPolicy):
    """Frozen IDM parameterization used as the rule-based PCWM planner."""

    NORMAL_SPEED = 30  # km/h
    MAX_SPEED = 100  # km/h
    DISTANCE_WANTED = 10.0  # m
    TIME_WANTED = 1.5  # s
    DELTA = 10.0
    LANE_CHANGE_FREQ = 50  # simulation steps
    LANE_CHANGE_SPEED_INCREASE = 10
    SAFE_LANE_CHANGE_DISTANCE = 15  # m
    MAX_LONG_DIST = 30  # m
    ACC_FACTOR = 1.0
    DEACC_FACTOR = -5.0


def _parameters() -> dict[str, float | int | bool]:
    return {
        "normal_speed_kmh": WorldFlowIDMPolicy.NORMAL_SPEED,
        "max_speed_kmh": WorldFlowIDMPolicy.MAX_SPEED,
        "distance_wanted_m": WorldFlowIDMPolicy.DISTANCE_WANTED,
        "time_wanted_s": WorldFlowIDMPolicy.TIME_WANTED,
        "acceleration_exponent": WorldFlowIDMPolicy.DELTA,
        "lane_change_frequency_steps": WorldFlowIDMPolicy.LANE_CHANGE_FREQ,
        "lane_change_speed_increase_kmh": (
            WorldFlowIDMPolicy.LANE_CHANGE_SPEED_INCREASE
        ),
        "safe_lane_change_distance_m": (
            WorldFlowIDMPolicy.SAFE_LANE_CHANGE_DISTANCE
        ),
        "maximum_longitudinal_search_m": WorldFlowIDMPolicy.MAX_LONG_DIST,
        "acceleration_factor": WorldFlowIDMPolicy.ACC_FACTOR,
        "deceleration_factor": WorldFlowIDMPolicy.DEACC_FACTOR,
        "lane_change_enabled": True,
        "deceleration_enabled": True,
    }


def planner_identity() -> dict[str, object]:
    """Return a path-independent, source-and-configuration planner identity."""

    adapter_source = Path(__file__).resolve(strict=True)
    dependency_source = Path(inspect.getfile(IDMPolicy)).resolve(strict=True)
    payload: dict[str, object] = {
        "schema": IDM_IDENTITY_SCHEMA,
        "planner_id": IDM_PLANNER_ID,
        "planner_name": "metadrive_idm",
        "identity_kind": "source_and_config",
        "runtime_action_symbol": "worldflowtest.planners.idm:act",
        "policy_symbol": (
            "worldflowtest.planners.idm:WorldFlowIDMPolicy"
        ),
        "metadrive_version": str(METADRIVE_VERSION),
        "adapter_source_sha256": file_sha256(adapter_source),
        "metadrive_idm_source_sha256": file_sha256(dependency_source),
        "parameters": _parameters(),
    }
    return {**payload, "logical_sha256": canonical_sha256(payload)}


_CACHED_POLICY: WorldFlowIDMPolicy | None = None
_CACHED_KEY: tuple[int, int, int] | None = None


def _scenario_seed(env: Any) -> int:
    for owner in (env, getattr(env, "engine", None)):
        if owner is None:
            continue
        for name in ("current_seed", "global_seed", "seed"):
            value = getattr(owner, name, None)
            if callable(value):
                continue
            if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
                return max(int(value), 0)
    config = getattr(env, "config", None)
    if hasattr(config, "get"):
        value = config.get("start_scenario_index", 0)
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return max(int(value), 0)
    return 0


def _controlled_vehicle(env: Any) -> Any:
    vehicle = getattr(env, "agent", None)
    if vehicle is None:
        vehicle = getattr(env, "vehicle", None)
    if vehicle is None:
        raise RuntimeError("MetaDrive IDM adapter cannot resolve the ego vehicle")
    return vehicle


def _configured_policy(env: Any) -> WorldFlowIDMPolicy:
    global _CACHED_KEY, _CACHED_POLICY
    vehicle = _controlled_vehicle(env)
    engine = getattr(env, "engine", None)
    seed = _scenario_seed(env)
    key = (id(engine), id(vehicle), seed)
    if _CACHED_POLICY is None or _CACHED_KEY != key:
        _CACHED_POLICY = WorldFlowIDMPolicy(vehicle, random_seed=seed)
        _CACHED_KEY = key
    return _CACHED_POLICY


def act(observation: Any, env: Any) -> np.ndarray:
    """Return IDM steering/throttle for the current native MetaDrive state."""

    del observation
    raw_action = _configured_policy(env).act()
    action = np.asarray(raw_action, dtype=np.float32)
    if action.shape != (2,) or not np.all(np.isfinite(action)):
        raise RuntimeError(
            f"MetaDrive IDM returned invalid action shape/value: {action!r}"
        )
    return np.clip(action, -1.0, 1.0)


def reset_cached_policy() -> None:
    """Clear process-local runtime state between independent worker episodes."""

    global _CACHED_KEY, _CACHED_POLICY
    _CACHED_POLICY = None
    _CACHED_KEY = None


__all__ = [
    "IDM_IDENTITY_SCHEMA",
    "IDM_PLANNER_ID",
    "WorldFlowIDMPolicy",
    "act",
    "planner_identity",
    "reset_cached_policy",
]
