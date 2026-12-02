"""WorldFlowTest: budgeted falsification components for autonomous driving."""

from typing import Any

from .budget import BudgetExhausted, BudgetLedger, ControlKey, MatchedControlBank
from .failures import FailureDeduplicator, FailureDetector, FailureThresholds
from .scheduler import RoundRobinScheduler, UCBScheduler
from .types import EpisodeTrace, SceneObservation, VehicleTrajectory


def validate(*args: Any, **kwargs: Any) -> Any:
    """Lazily run the unified planner-validation API without eager PyTorch import."""

    from .validation_api import validate as _validate

    return _validate(*args, **kwargs)


def compare(*args: Any, **kwargs: Any) -> Any:
    """Lazily turn per-block selector results into speedups against baselines."""

    from .validation_compare import compare as _compare

    return _compare(*args, **kwargs)


def summarize_block(*args: Any, **kwargs: Any) -> Any:
    """Lazily reduce one block's per-method reports to comparable endpoints."""

    from .validation_compare import summarize_block as _summarize_block

    return _summarize_block(*args, **kwargs)


def load_frozen_gate(*args: Any, **kwargs: Any) -> Any:
    """Lazily read a frozen protocol's gate together with its live binding.

    This is the only construction path that can end in an acceleration claim: a
    :class:`ConfirmationGate` built by hand carries no evidence that its margins
    predate the outcomes.
    """

    from .validation_compare import load_frozen_gate as _load_frozen_gate

    return _load_frozen_gate(*args, **kwargs)


_LAZY_COMPARISON_TYPES = {
    "AcceleratedValidationReport",
    "ConfirmationGate",
    "FrozenProtocolBinding",
}


def __getattr__(name: str) -> Any:
    """Expose the comparison types without importing them at package import."""

    if name in _LAZY_COMPARISON_TYPES:
        from . import validation_compare

        return getattr(validation_compare, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AcceleratedValidationReport",
    "BudgetExhausted",
    "BudgetLedger",
    "ConfirmationGate",
    "ControlKey",
    "EpisodeTrace",
    "FailureDeduplicator",
    "FailureDetector",
    "FailureThresholds",
    "FrozenProtocolBinding",
    "MatchedControlBank",
    "RoundRobinScheduler",
    "SceneObservation",
    "UCBScheduler",
    "VehicleTrajectory",
    "compare",
    "load_frozen_gate",
    "summarize_block",
    "validate",
]

__version__ = "0.3.0"
