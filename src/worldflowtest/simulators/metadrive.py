"""Generic MetaDrive/FLO integration for the closed-loop simulator bridge.

The implementation accepts an already-created, trajectory-injection-capable
MetaDrive environment by duck typing. Importing this module does not import CAT,
TensorFlow, Gym, or MetaDrive itself. The ``Legacy*`` class names remain only as
backward-compatible implementation names; new code should use the aliases in
this module.

Official MetaDrive 0.4.3 exposes per-vehicle policies that return normalized
steering/throttle actions, but it does not define a verified API for executing
an arbitrary future trajectory. WorldFlowTest therefore does not silently
teleport vehicles or invent an unvalidated tracking controller. The canonical
contract requires a FLO plugin hook named ``worldflowtest_inject_trajectory``
on either the environment or its traffic manager. A caller may instead pass an
explicit ``trajectory_injector`` callable. Stock MetaDrive without either path
fails during reset, before the VUT episode is charged to the budget.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .legacy_cat import LegacyCatError, ego_to_world_candidate, inject_candidate
from .legacy_metadrive import LegacyMetaDriveClosedLoop


PLUGIN_HOOK = "worldflowtest_inject_trajectory"


class MetaDriveIntegrationError(LegacyCatError):
    """Raised when the FLO trajectory-execution capability is unavailable."""


def get_metadrive_traffic_manager(env: Any) -> Any:
    """Return the standard traffic manager without requiring CAT extensions."""

    engine = getattr(env, "engine", None)
    manager = getattr(engine, "traffic_manager", None) if engine is not None else None
    if manager is None:
        raise MetaDriveIntegrationError(
            "environment has no initialized traffic_manager; call env.reset() first"
        )
    return manager


def _plugin_hook(env: Any) -> Any | None:
    manager = get_metadrive_traffic_manager(env)
    for owner in (env, manager):
        hook = getattr(owner, PLUGIN_HOOK, None)
        if callable(hook):
            return hook
    return None


def ensure_metadrive_injection_capability(env: Any) -> None:
    """Fail before budget charging when no truthful trajectory executor exists."""

    manager = get_metadrive_traffic_manager(env)
    if _plugin_hook(env) is not None or callable(getattr(manager, "set_adv_info", None)):
        return
    raise MetaDriveIntegrationError(
        "official MetaDrive does not provide arbitrary tester-trajectory execution; "
        f"the FLO environment must expose {PLUGIN_HOOK}(adversary_id=..., "
        "trajectory=...), or MetaDriveClosedLoop must receive an explicit "
        "trajectory_injector callable"
    )


def inject_metadrive_candidate(
    env: Any,
    adversary_id: str,
    candidate: ArrayLike,
    *,
    frame_origin: ArrayLike | None = None,
    frame_yaw: float = 0.0,
) -> NDArray[np.float64]:
    """Execute a candidate through the explicit FLO plugin contract.

    The plugin receives an owned world-frame ``[x, y, speed, yaw]`` array. The
    old ``set_adv_info`` path remains a compatibility fallback, but is never
    required by the canonical FLO runtime.
    """

    hook = _plugin_hook(env)
    if hook is not None:
        origin = np.zeros(2, dtype=np.float64) if frame_origin is None else frame_origin
        world = ego_to_world_candidate(candidate, origin, frame_yaw)
        hook(adversary_id=adversary_id, trajectory=world.copy())
        return world

    manager = get_metadrive_traffic_manager(env)
    if callable(getattr(manager, "set_adv_info", None)):
        return inject_candidate(
            env,
            adversary_id,
            candidate,
            frame_origin=frame_origin,
            frame_yaw=frame_yaw,
        )
    ensure_metadrive_injection_capability(env)
    raise AssertionError("unreachable after capability validation")


class MetaDriveClosedLoop(LegacyMetaDriveClosedLoop):
    """Canonical FLO adapter with explicit trajectory-execution capability."""

    def __init__(
        self,
        env: Any,
        ego_action: Any,
        *,
        trajectory_injector: Any | None = None,
        **kwargs: Any,
    ) -> None:
        if trajectory_injector is None:
            injector = inject_metadrive_candidate
            capability_check = ensure_metadrive_injection_capability
        else:
            injector = trajectory_injector
            capability_check = None
        super().__init__(
            env,
            ego_action,
            traffic_manager_getter=get_metadrive_traffic_manager,
            trajectory_injector=injector,
            injection_capability_check=capability_check,
            **kwargs,
        )


__all__ = [
    "MetaDriveClosedLoop",
    "MetaDriveIntegrationError",
    "PLUGIN_HOOK",
    "ensure_metadrive_injection_capability",
    "get_metadrive_traffic_manager",
    "inject_metadrive_candidate",
]
