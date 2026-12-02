"""PyTorch model implementations for WorldFlowTest.

This module deliberately avoids importing PyTorch eagerly.  Consequently,
``import worldflowtest.models`` remains usable for package inspection on a
machine where the optional training dependencies have not been installed.
Accessing one of the model classes performs the corresponding lazy import.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "ConditionalFlowMatchingTransformer",
    "ConditionalTrajectoryDDPM",
    "DeepEnsembleEgoResponseWorldModel",
    "EgoResponseWorldModel",
    "PlannerBehaviorEncoder",
    "PlannerConditionedFlowWorldModelV33",
    "PlannerConditionedWorldModel",
    "PlannerFlowWorldConfig",
    "PlannerFlowWorldContext",
    "RiskTemperatureScaler",
    "build_versioned_checkpoint",
    "validate_checkpoint_metadata",
]

_LAZY_IMPORTS = {
    "ConditionalFlowMatchingTransformer": (
        ".flow_matching",
        "ConditionalFlowMatchingTransformer",
    ),
    "ConditionalTrajectoryDDPM": (".diffusion", "ConditionalTrajectoryDDPM"),
    "DeepEnsembleEgoResponseWorldModel": (
        ".world_model",
        "DeepEnsembleEgoResponseWorldModel",
    ),
    "EgoResponseWorldModel": (".world_model", "EgoResponseWorldModel"),
    "PlannerBehaviorEncoder": (".planner_behavior", "PlannerBehaviorEncoder"),
    "PlannerConditionedWorldModel": (
        ".planner_world_model",
        "PlannerConditionedWorldModel",
    ),
    "PlannerConditionedFlowWorldModelV33": (
        ".planner_conditioned_flow_world_model",
        "PlannerConditionedFlowWorldModelV33",
    ),
    "PlannerFlowWorldConfig": (
        ".planner_conditioned_flow_world_model",
        "PlannerFlowWorldConfig",
    ),
    "PlannerFlowWorldContext": (
        ".planner_conditioned_flow_world_model",
        "PlannerFlowWorldContext",
    ),
    "RiskTemperatureScaler": (".calibration", "RiskTemperatureScaler"),
    "build_versioned_checkpoint": (".checkpointing", "build_versioned_checkpoint"),
    "validate_checkpoint_metadata": (
        ".checkpointing",
        "validate_checkpoint_metadata",
    ),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _LAZY_IMPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
