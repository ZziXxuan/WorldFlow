"""Minimal boundary between the testing algorithm and a closed-loop simulator.

Keeping the pipeline behind this protocol lets the same candidate-selection
logic run in the toy smoke environment and a real FLO/MetaDrive bridge.
Scientific claims must use a declared VUT adapter; implementing this interface
alone does not make a simulator publication-valid.
"""

from __future__ import annotations

from typing import Protocol

from ..types import CandidateTrajectory, EpisodeTrace, SceneObservation


class ClosedLoopSimulator(Protocol):
    """Operations required by :class:`~worldflowtest.pipeline.BudgetedFalsifier`."""

    # Start a reproducible scene and return only information observable by the
    # black-box tester (no privileged planner internals).
    def reset(self, *, seed: int, risk_type: str) -> SceneObservation: ...

    # Apply a short tester prefix, let the VUT react, and return the next
    # observation plus an episode-termination flag.
    def execute(
        self, candidate: CandidateTrajectory, *, steps: int
    ) -> tuple[SceneObservation, bool]: ...

    # ``trace`` must contain what actually happened in the simulator.  World
    # model predictions never pass through this interface as verified evidence.
    def trace(self) -> EpisodeTrace: ...

    # Run the matched scene/VUT/seed with no adversarial replacement so failure
    # attribution can separate tester effects from pre-existing scenario faults.
    def run_control_episode(
        self, *, seed: int, matched_risk_type: str
    ) -> EpisodeTrace: ...

    def close(self) -> None: ...
