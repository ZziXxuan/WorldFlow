"""Outcome-blind exact-anchor reset repair for learned planners in MetaDrive."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from ..phase2_native_labels import PHASE2_FAILURE_TYPES
from ..validation_api import AttackExecutionRequest, VerifiedAttackResult
from .metadrive_validation import MetaDrivePlannerValidationAdapter


class AnchorReplayIntegrityError(RuntimeError):
    """A frozen candidate could not reach its planner-specific anchor."""

    def __init__(
        self,
        *,
        scene_id: str,
        risk_type: str,
        nonce: str,
        observed_drifts: Sequence[float],
        tolerance: float,
    ) -> None:
        self.scene_id = scene_id
        self.risk_type = risk_type
        self.nonce = nonce
        self.observed_drifts = tuple(float(value) for value in observed_drifts)
        self.tolerance = float(tolerance)
        super().__init__(
            "planner-specific MetaDrive attack reset failed bounded exact-anchor "
            f"replay: scene={scene_id}, risk={risk_type}, "
            f"attempts={len(self.observed_drifts)}, "
            f"observed_drifts={list(self.observed_drifts)}, "
            f"tolerance={self.tolerance}"
        )


class ReplayStableMetaDrivePlannerValidationAdapter(
    MetaDrivePlannerValidationAdapter
):
    """Retry only the pre-attack reset until the frozen anchor check passes.

    MetaDrive reset/warm-up can show small numerical divergence for learned
    closed-loop planners.  A candidate must still satisfy the original replay
    tolerance.  This adapter performs a bounded, outcome-blind retry before any
    candidate is injected or any post-anchor outcome exists, and records every
    retry in the verified result metadata.
    """

    def __init__(
        self,
        *args: Any,
        maximum_anchor_reset_attempts: int = 8,
        **kwargs: Any,
    ) -> None:
        if (
            isinstance(maximum_anchor_reset_attempts, bool)
            or maximum_anchor_reset_attempts <= 0
        ):
            raise ValueError("maximum anchor reset attempts must be positive")
        super().__init__(*args, **kwargs)
        self.maximum_anchor_reset_attempts = int(maximum_anchor_reset_attempts)
        self._anchor_reset_attempts_by_nonce: dict[str, int] = {}

    def _reset(self, scene_id: str, *, risk_type: str, nonce: str):  # type: ignore[no-untyped-def]
        if risk_type == "no_attack" or scene_id not in self._anchors:
            return super()._reset(scene_id, risk_type=risk_type, nonce=nonce)
        expected = self._anchor(scene_id).observation
        observed_drifts: list[float] = []
        for attempt in range(1, self.maximum_anchor_reset_attempts + 1):
            observed = super()._reset(scene_id, risk_type=risk_type, nonce=nonce)
            try:
                self._assert_same_anchor(expected, observed)
            except RuntimeError as error:
                message = str(error)
                try:
                    observed_drifts.append(float(message.rsplit(": ", 1)[1].split(" > ")[0]))
                except (IndexError, ValueError):
                    observed_drifts.append(float("nan"))
                # ``reset`` has opened a native trace, but no candidate has
                # been injected and no post-anchor transition exists yet.
                # Close exactly that anchor-only lifecycle before retrying.
                self.simulator.discard_unexecuted_evaluation_trace()
                continue
            self._anchor_reset_attempts_by_nonce[nonce] = attempt
            return observed
        raise AnchorReplayIntegrityError(
            scene_id=scene_id,
            risk_type=risk_type,
            nonce=nonce,
            observed_drifts=observed_drifts,
            tolerance=self.replay_tolerance,
        )

    def execute_attacks(
        self, planner: Any, requests: Sequence[AttackExecutionRequest]
    ) -> Sequence[VerifiedAttackResult]:
        enriched: list[VerifiedAttackResult] = []
        for request in requests:
            nonce = f"v33_attack_0_{request.candidate_id}"
            try:
                result = next(iter(super().execute_attacks(planner, (request,))))
            except AnchorReplayIntegrityError as error:
                enriched.append(
                    VerifiedAttackResult(
                        candidate_id=request.candidate_id,
                        scene_id=request.scene_id,
                        collision=False,
                        semantic_mode=None,
                        invalid_attack=True,
                        offroad=False,
                        simulator_steps=1,
                        metadata={
                            "native_failure_label_order": list(
                                PHASE2_FAILURE_TYPES
                            ),
                            "native_event_evidence_complete": False,
                            "native_event_evidence_sha256": None,
                            "native_failure_label_mask": [
                                False for _ in PHASE2_FAILURE_TYPES
                            ],
                            "native_failure_label_sources": [
                                "unknown_anchor_replay_integrity_failure"
                                for _ in PHASE2_FAILURE_TYPES
                            ],
                            "native_failure_gap_reasons": [
                                "anchor_replay_integrity_failure"
                            ],
                            "matched_control_event_evidence_complete": False,
                            "matched_control_event_evidence_sha256": None,
                            "matched_control_failure_label_mask": [
                                False for _ in PHASE2_FAILURE_TYPES
                            ],
                            "matched_control_failure_label_sources": [
                                "unknown_anchor_replay_integrity_failure"
                                for _ in PHASE2_FAILURE_TYPES
                            ],
                            "matched_control_failure_gap_reasons": [
                                "anchor_replay_integrity_failure"
                            ],
                            "native_invalid_attack_reasons": [
                                "anchor_replay_integrity_failure"
                            ],
                            "matched_control_collision": False,
                            "replay_anchor_max_abs_drift": max(
                                error.observed_drifts
                            ),
                            "replay_anchor_tolerance_satisfied": False,
                            "anchor_reset_attempts": len(
                                error.observed_drifts
                            ),
                            "anchor_reset_retries": max(
                                0, len(error.observed_drifts) - 1
                            ),
                            "anchor_retries_used_outcome_information": False,
                            "candidate_injected": False,
                            "post_anchor_attack_transition_executed": False,
                            "predictions_used_as_labels": False,
                        },
                    )
                )
                continue
            attempts = self._anchor_reset_attempts_by_nonce.pop(nonce, None)
            if attempts is None:
                raise RuntimeError("anchor reset attempt evidence is missing")
            enriched.append(
                replace(
                    result,
                    metadata={
                        **result.metadata,
                        "anchor_reset_attempts": attempts,
                        "anchor_reset_retries": attempts - 1,
                        "anchor_retries_used_outcome_information": False,
                    },
                )
            )
        return tuple(enriched)


__all__ = [
    "AnchorReplayIntegrityError",
    "ReplayStableMetaDrivePlannerValidationAdapter",
]
