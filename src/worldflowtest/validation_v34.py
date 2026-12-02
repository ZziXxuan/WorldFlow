"""Joint-outcome candidate mass for planner validation.

The model's ``collision_mode_probability`` is already joint mass: it is the
collision-class slice of a softmax that also contains class zero (no
collision), and consequently sums to ``collision_probability``.  Earlier v34
code multiplied that mass by collision probability a second time.  The
validator now preserves the correctly factorized mass produced by the base
validator and checks its semantics explicitly.
"""

from __future__ import annotations

from collections.abc import Sequence

from .validation_api import (
    NominalProbeResult,
    ValidationDatasetAdapter,
    WorldFlowValidator,
    _Candidate,
)

V34_ALGORITHM_VERSION = "34.1.0-joint-outcome-mass-semantic-repair"


class JointOutcomeWorldFlowValidatorV34(WorldFlowValidator):
    """Use joint valid/on-road collision-mode probability exactly once."""

    algorithm_version = V34_ALGORITHM_VERSION

    def _candidate_pool(
        self,
        dataset: ValidationDatasetAdapter,
        scene_ids: Sequence[str],
        probes: Sequence[NominalProbeResult],
    ) -> tuple[list[_Candidate], int, int, str]:
        pool, screened, rejected, digest = super()._candidate_pool(
            dataset, scene_ids, probes
        )
        joint_pool: list[_Candidate] = []
        for row in pool:
            collision_probability = row.request.predicted_collision_probability
            if not 0.0 <= collision_probability <= 1.0:
                raise ValueError("predicted collision probability lies outside [0,1]")
            observed = float(sum(row.request.predicted_mode_probability))
            if abs(observed - collision_probability) > 1e-6:
                raise ValueError(
                    "collision-mode joint mass does not reproduce collision probability"
                )
            joint_pool.append(
                _Candidate(
                    request=row.request,
                    mode_mass=row.mode_mass.copy(),
                )
            )
        return joint_pool, screened, rejected, digest


__all__ = ["V34_ALGORITHM_VERSION", "JointOutcomeWorldFlowValidatorV34"]
