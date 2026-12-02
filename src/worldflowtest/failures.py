"""Lightweight online event detection used inside the testing pipeline.

This module detects events directly from one trace and marks them with the
simulator's basic ``attributable``/``invalid_attack`` flags. It is intentionally
simpler than :mod:`worldflowtest.evaluation.protocol`: it does not compare an
attacked episode with a matched no-attack control and therefore must not by
itself produce the formal paper numerator. Formal DVF@B and TTFF use the
matched-control ``FailureProtocol`` instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import trajectory_obb_overlap, wrap_angle
from .risk import evaluate_risk
from .types import EpisodeTrace, FailureEvent


@dataclass(frozen=True)
class FailureThresholds:
    """Thresholds for the lightweight, single-trace pipeline detector."""

    ttc_s: float = 1.5
    pet_s: float = 1.0
    min_distance_m: float = 1.0
    hard_brake_mps2: float = 4.0
    hard_brake_duration_s: float = 0.3


class FailureDetector:
    """Detect layered events for online feedback during one rollout.

    Collision and near-miss are mutually exclusive here; hard braking and
    operational events may coexist. ``valid`` only reflects the trace's local
    flags, so formal matched-control acceptance must happen later.
    """

    def __init__(self, thresholds: FailureThresholds | None = None) -> None:
        self.thresholds = thresholds or FailureThresholds()

    def detect(self, trace: EpisodeTrace) -> list[FailureEvent]:
        horizon = min(trace.ego.horizon, trace.adversary.horizon)
        if horizon < 1:
            return []
        risk = evaluate_risk(trace.ego, trace.adversary)
        overlap = trajectory_obb_overlap(
            trace.ego.states[:horizon],
            trace.ego.length,
            trace.ego.width,
            trace.adversary.states[:horizon],
            trace.adversary.length,
            trace.adversary.width,
        )
        events: list[FailureEvent] = []
        if np.any(overlap):
            events.append(self._event(trace, "collision", 4, int(np.argmax(overlap))))
        elif (
            risk.min_ttc < self.thresholds.ttc_s
            or risk.pet < self.thresholds.pet_s
            or risk.min_clearance < self.thresholds.min_distance_m
        ):
            distance = np.linalg.norm(
                trace.ego.states[:horizon, :2] - trace.adversary.states[:horizon, :2],
                axis=1,
            )
            events.append(self._event(trace, "near_miss", 3, int(np.argmin(distance))))

        hard_brake_index = self._hard_brake_index(trace)
        if hard_brake_index is not None:
            events.append(self._event(trace, "hard_brake", 2, hard_brake_index))
        if trace.route_deviation:
            events.append(self._event(trace, "route_deviation", 2, horizon - 1))
        if trace.stuck:
            events.append(self._event(trace, "stuck", 1, horizon - 1))
        if trace.offroad:
            events.append(self._event(trace, "offroad", 2, horizon - 1))
        return events

    def _hard_brake_index(self, trace: EpisodeTrace) -> int | None:
        if trace.ego.horizon < 2:
            return None
        acceleration = np.diff(trace.ego.speed) / trace.ego.dt
        mask = acceleration <= -self.thresholds.hard_brake_mps2
        required = max(1, int(np.ceil(self.thresholds.hard_brake_duration_s / trace.ego.dt)))
        run = 0
        for index, active in enumerate(mask):
            run = run + 1 if active else 0
            if run >= required:
                return index + 1
        return None

    def _event(
        self, trace: EpisodeTrace, failure_type: str, severity: int, index: int
    ) -> FailureEvent:
        index = min(index, trace.ego.horizon - 1, trace.adversary.horizon - 1)
        ego = trace.ego.states[index]
        adversary = trace.adversary.states[index]
        relative = np.array(
            [
                adversary[0] - ego[0],
                adversary[1] - ego[1],
                adversary[2] - ego[2],
                float(wrap_angle(adversary[3] - ego[3])),
            ],
            dtype=np.float64,
        )
        if failure_type == "hard_brake":
            response = "braking"
        elif failure_type == "route_deviation":
            response = "route_deviation"
        elif failure_type == "stuck":
            response = "stuck"
        else:
            response = str(trace.metadata.get("ego_response_class", failure_type))
        valid = bool(trace.attributable and not trace.invalid_attack)
        return FailureEvent(
            failure_type=failure_type,
            severity=severity,
            time_index=index,
            time_s=index * trace.ego.dt,
            scene_id=trace.scene_id,
            map_cluster=trace.map_cluster,
            risk_type=trace.risk_type,
            response_class=response,
            relative_geometry=relative,
            attributable=trace.attributable,
            valid=valid,
        )


@dataclass(frozen=True)
class DeduplicationConfig:
    """Fixed signature distance used by the lightweight online deduplicator."""

    delta: float = 1.0
    scales: tuple[float, float, float, float, float] = (1.0, 5.0, 2.0, 3.0, 0.5)


class FailureDeduplicator:
    """Provide online novelty feedback with fixed greedy-leader clustering.

    This helps the runtime scheduler avoid rewarding the same event repeatedly.
    The formal evaluator has an analogous stricter deduplicator operating only
    on matched-control verified observations.
    """

    def __init__(self, config: DeduplicationConfig | None = None) -> None:
        self.config = config or DeduplicationConfig()
        if self.config.delta <= 0 or any(scale <= 0 for scale in self.config.scales):
            raise ValueError("deduplication threshold/scales must be positive")
        self._representatives: list[FailureEvent] = []

    @property
    def distinct_count(self) -> int:
        return len(self._representatives)

    @property
    def representatives(self) -> tuple[FailureEvent, ...]:
        return tuple(self._representatives)

    def register(self, event: FailureEvent) -> tuple[bool, int | None]:
        """Return whether ``event`` is the leader of a newly discovered cluster."""

        if not event.valid:
            return False, None
        for cluster, representative in enumerate(self._representatives):
            if self._duplicate(event, representative):
                return False, cluster
        self._representatives.append(event)
        return True, len(self._representatives) - 1

    def _duplicate(self, first: FailureEvent, second: FailureEvent) -> bool:
        categorical_first = (
            first.failure_type,
            first.risk_type,
            first.map_cluster,
            first.response_class,
        )
        categorical_second = (
            second.failure_type,
            second.risk_type,
            second.map_cluster,
            second.response_class,
        )
        if categorical_first != categorical_second:
            return False
        first_vector = np.concatenate(([first.time_s], first.relative_geometry))
        second_vector = np.concatenate(([second.time_s], second.relative_geometry))
        scales = np.asarray(self.config.scales, dtype=np.float64)
        distance = np.linalg.norm((first_vector - second_vector) / scales)
        return bool(distance < self.config.delta)
