"""Coverage-preserving MetaDrive adapter for fixed-domain planner tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..planner_testing import (
    NominalProbeCoverageResult,
    UnavailableScene,
)
from ..validation_api import (
    AttackExecutionRequest,
    AttackPreexecutionUnavailable,
    VerifiedAttackResult,
)
from .cem_metadrive_validation import (
    CEMReplayStableMetaDrivePlannerValidationAdapter,
)


@dataclass(frozen=True)
class AnchorContextCoverageResult:
    """Successful warmup-only anchors plus retained fixed-domain failures."""

    scene_ids: tuple[str, ...]
    unavailable_scenes: tuple[UnavailableScene, ...]


class FixedDomainMetaDrivePlannerValidationAdapter(
    CEMReplayStableMetaDrivePlannerValidationAdapter
):
    """Retain successful anchors while accounting for every requested scene.

    The legacy MetaDrive adapter clears its anchor dictionary at the beginning
    of every nominal call.  This wrapper calls that trusted implementation for
    one scene at a time but explicitly restores earlier successful anchors.
    Failed scenes remain in the fixed-domain denominator as coverage failures.
    """

    def collect_nominal_probes_with_coverage(
        self,
        planner: Any,
        scene_ids: Sequence[str],
    ) -> NominalProbeCoverageResult:
        self._require_planner(planner)
        requested = tuple(map(str, scene_ids))
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("fixed-domain nominal scenes must be unique and non-empty")
        if any(scene_id not in set(self.scene_ids()) for scene_id in requested):
            raise ValueError("fixed-domain nominal request contains an unknown scene")
        probes = []
        unavailable: list[UnavailableScene] = []
        retained_anchors = {}
        for scene_id in requested:
            self._anchors.clear()
            try:
                rows = tuple(super().collect_nominal_probes(planner, (scene_id,)))
                if len(rows) != 1 or rows[0].scene_id != scene_id:
                    raise ValueError("MetaDrive returned a mismatched nominal probe")
                anchor = self._anchors.get(scene_id)
                if anchor is None:
                    raise RuntimeError("MetaDrive nominal probe produced no attack anchor")
            except (KeyError, RuntimeError, TypeError, ValueError) as error:
                try:
                    self.simulator.discard_unexecuted_evaluation_trace()
                except RuntimeError:
                    pass
                unavailable.append(
                    UnavailableScene(
                        scene_id=scene_id,
                        stage="nominal_probe",
                        error_type=type(error).__name__,
                        message=str(error),
                    )
                )
            else:
                probes.append(rows[0])
                retained_anchors[scene_id] = anchor
        self._anchors.clear()
        self._anchors.update(retained_anchors)
        if len(probes) + len(unavailable) != len(requested):
            raise AssertionError("fixed-domain nominal accounting did not close")
        return NominalProbeCoverageResult(tuple(probes), tuple(unavailable))

    @property
    def lazy_matched_control_scene_ids(self) -> tuple[str, ...]:
        return tuple(getattr(self, "_lazy_matched_control_scene_ids", ()))

    @property
    def lazy_matched_control_replay_drift(self) -> dict[str, float]:
        return dict(getattr(self, "_lazy_matched_control_replay_drift", {}))

    @property
    def lazy_matched_control_attempts(self) -> dict[str, int]:
        """Reset attempts spent by each successful lazy control."""

        return dict(getattr(self, "_lazy_matched_control_attempts", {}))

    @property
    def failed_lazy_matched_control_attempts(self) -> dict[str, int]:
        """Warm-up attempts spent before declaring a control unavailable."""

        return dict(getattr(self, "_failed_lazy_matched_control_attempts", {}))

    def execute_attacks(
        self, planner: Any, requests: Sequence[AttackExecutionRequest]
    ) -> Sequence[VerifiedAttackResult]:
        """Materialize controls only for selected query scenes, then attack."""

        materialized = list(getattr(self, "_lazy_matched_control_scene_ids", ()))
        materialized_set = set(materialized)
        for request in requests:
            scene_id = str(request.scene_id)
            anchor = self._anchor(scene_id)
            if anchor.control_trace is None:
                try:
                    probe = self.materialize_matched_control(planner, scene_id)
                except RuntimeError as error:
                    failed_attempts = dict(
                        getattr(self, "_failed_lazy_matched_control_attempts", {})
                    )
                    failed_attempts[scene_id] = int(
                        getattr(self, "maximum_anchor_reset_attempts", 1)
                    )
                    self._failed_lazy_matched_control_attempts = failed_attempts
                    raise AttackPreexecutionUnavailable(
                        scene_id,
                        f"matched control unavailable before batch execution: {error}",
                    ) from error
                attempts = int(probe.metadata["attempt"])
                if attempts <= 0:
                    raise RuntimeError("lazy matched-control attempts must be positive")
                attempts_by_scene = dict(
                    getattr(self, "_lazy_matched_control_attempts", {})
                )
                attempts_by_scene[scene_id] = attempts
                self._lazy_matched_control_attempts = attempts_by_scene
                drift = float(probe.metadata["anchor_replay_max_abs_drift"])
                replay_drift = dict(
                    getattr(self, "_lazy_matched_control_replay_drift", {})
                )
                replay_drift[scene_id] = drift
                self._lazy_matched_control_replay_drift = replay_drift
                if scene_id not in materialized_set:
                    materialized.append(scene_id)
                    materialized_set.add(scene_id)
                    # Commit the cost immediately. A later row in this same
                    # pre-execution batch may fail; the control already ran
                    # and must remain visible to the accounting layer.
                    self._lazy_matched_control_scene_ids = list(materialized)
        self._lazy_matched_control_scene_ids = materialized
        return super().execute_attacks(planner, requests)

    def collect_anchor_contexts_with_coverage(
        self,
        planner: Any,
        scene_ids: Sequence[str],
    ) -> AnchorContextCoverageResult:
        """Cache exact anchors while executing no post-anchor nominal future."""

        self._require_planner(planner)
        requested = tuple(map(str, scene_ids))
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("anchor-context scenes must be unique and non-empty")
        if any(scene_id not in set(self.scene_ids()) for scene_id in requested):
            raise ValueError("anchor-context request contains an unknown scene")
        successful: list[str] = []
        unavailable: list[UnavailableScene] = []
        retained_anchors = dict(self._anchors)
        for scene_id in requested:
            self._anchors.clear()
            try:
                rows = tuple(super().collect_attack_anchor_contexts(planner, (scene_id,)))
                if rows != (scene_id,):
                    raise ValueError("MetaDrive returned a mismatched anchor context")
                anchor = self._anchors.get(scene_id)
                if anchor is None or anchor.control_trace is not None:
                    raise RuntimeError("MetaDrive anchor-only context has wrong evidence")
            except (KeyError, RuntimeError, TypeError, ValueError) as error:
                try:
                    self.simulator.discard_unexecuted_evaluation_trace()
                except RuntimeError:
                    pass
                unavailable.append(
                    UnavailableScene(
                        scene_id=scene_id,
                        stage="anchor_context",
                        error_type=type(error).__name__,
                        message=str(error),
                    )
                )
            else:
                successful.append(scene_id)
                retained_anchors[scene_id] = anchor
                # Warmup-only collection intentionally stops before a matched
                # control future exists.  Close that native-event lifecycle
                # explicitly before resetting the next scene; the immutable
                # anchor tensors above do not depend on the bridge remaining
                # open.
                self.simulator.discard_unexecuted_evaluation_trace()
        self._anchors.clear()
        self._anchors.update(retained_anchors)
        if len(successful) + len(unavailable) != len(requested):
            raise AssertionError("fixed-domain anchor accounting did not close")
        return AnchorContextCoverageResult(tuple(successful), tuple(unavailable))


__all__ = [
    "AnchorContextCoverageResult",
    "FixedDomainMetaDrivePlannerValidationAdapter",
]
