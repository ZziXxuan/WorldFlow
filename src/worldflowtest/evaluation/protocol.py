"""Formal paper protocol for deciding which simulator events count as failures.

There are three deliberately separate steps:

1. detect a layered event (for example collision, near-miss, or hard braking);
2. compare the attacked rollout with the *matched no-attack control* that starts
   from the same scene, seed, VUT, and initial state;
3. deduplicate valid events with a signature fixed before viewing results.

Only simulator-produced :class:`~worldflowtest.types.EpisodeTrace` objects enter
this module. A world-model prediction may rank a candidate, but it can never
become a paper failure label by itself. A detected event becomes a primary
``verified valid failure`` only when it is attributable to the tester, the
attack is valid, and the same event type is absent from the matched control.
Thresholds and signature scales are fixed before evaluation and are never fit
to method outputs.

The smaller detector in :mod:`worldflowtest.failures` is useful inside the
online pipeline. This module is the stricter, matched-control protocol used for
DVF@B and TTFF in formal evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from ..geometry import trajectory_obb_overlap, wrap_angle
from ..risk import evaluate_risk
from ..types import (
    AMENDMENT6_TRACE_SUPPORT_CONTRACT,
    EpisodeTrace,
    VehicleTrajectory,
    validate_amendment6_trace_support,
)
from ..simulators.amendment6_events import EpisodeEvent, EpisodeEventSummary


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class LayeredFailureThresholds:
    """Preregistered physical thresholds for the formal failure layers.

    Keeping collision, near-miss, and hard-brake as separate layers avoids
    flattening qualitatively different failures into one arbitrary risk score.
    All inequalities are strict unless stated by the corresponding detector.
    """

    ttc_s: float = 1.5
    pet_s: float = 1.0
    min_clearance_m: float = 0.5
    hard_brake_mps2: float = 4.0
    hard_brake_duration_s: float = 0.3

    def __post_init__(self) -> None:
        values = (
            self.ttc_s,
            self.pet_s,
            self.min_clearance_m,
            self.hard_brake_mps2,
            self.hard_brake_duration_s,
        )
        if any(not np.isfinite(value) or value <= 0 for value in values):
            raise ValueError("all failure thresholds must be finite and positive")


@dataclass(frozen=True)
class FailureProtocolConfig:
    thresholds: LayeredFailureThresholds = field(default_factory=LayeredFailureThresholds)
    require_matched_control: bool = True
    require_no_attack_label: bool = True
    initial_state_tolerance: float = 1e-6
    match_metadata_keys: tuple[str, ...] = ("initial_state_id", "scenario_seed")
    no_attack_labels: tuple[str, ...] = ("no_attack", "no-attack", "control", "none")

    def __post_init__(self) -> None:
        if self.initial_state_tolerance < 0 or not np.isfinite(self.initial_state_tolerance):
            raise ValueError("initial_state_tolerance must be finite and non-negative")


@dataclass(frozen=True)
class FailureObservation:
    """One detected event together with its later attribution decision.

    ``valid`` is false at raw detection time. It becomes true only after
    :meth:`FailureProtocol.evaluate` has checked the matched control and the
    simulator's attack-validity/attribution flags.

    For collision/near-miss, ``relative_geometry`` is ego-to-counterpart
    geometry.  Ego-only hard-brake/offroad/stuck events use the canonical
    ``counterpart_role='ego'``, ``counterpart_id='ego:self'`` and a zero vector;
    no absent or unrelated traffic actor is thereby asserted as causal.
    """

    failure_type: str
    severity: int
    time_index: int
    time_s: float
    scene_id: str
    map_cluster: str
    risk_type: str
    response_class: str
    relative_geometry: FloatArray
    counterpart_role: str = "unknown"
    counterpart_id: str = "unknown"
    evidence: Mapping[str, float | bool | str] = field(default_factory=dict)
    attributable: bool = False
    valid: bool = False
    attribution_reason: str = "not_evaluated"

    def __post_init__(self) -> None:
        geometry = np.asarray(self.relative_geometry, dtype=np.float64)
        if geometry.shape != (4,) or not np.all(np.isfinite(geometry)):
            raise ValueError("relative_geometry must be finite [dx,dy,dv,dyaw]")
        if self.time_index < 0 or self.time_s < 0:
            raise ValueError("failure time must be non-negative")
        if self.severity < 1:
            raise ValueError("severity must be positive")
        counterpart_role = str(self.counterpart_role).strip()
        counterpart_id = str(self.counterpart_id).strip()
        if not counterpart_role or not counterpart_id:
            raise ValueError("counterpart role and identifier must be non-empty")
        evidence: dict[str, float | bool | str] = {}
        for key, value in self.evidence.items():
            if isinstance(value, (bool, np.bool_)):
                normalized: float | bool | str = bool(value)
            elif isinstance(value, str):
                normalized = value
            else:
                normalized = float(value)
                # Historical near-miss evidence deliberately preserves
                # ``inf`` TTC/PET when no finite crossing time exists.  A6
                # adds string-valued event identifiers, but must not change
                # that established diagnostic representation.
            evidence[str(key)] = normalized
        object.__setattr__(self, "relative_geometry", geometry)
        object.__setattr__(self, "evidence", MappingProxyType(evidence))
        object.__setattr__(self, "counterpart_role", counterpart_role)
        object.__setattr__(self, "counterpart_id", counterpart_id)


@dataclass(frozen=True)
class EpisodeEvaluation:
    """Formal protocol result for one budget-consuming attacked episode.

    The control is evidence for counterfactual attribution: it answers whether
    the VUT would have produced the same failure without the tester action.
    """

    seed: int
    budget_index: int
    attacked: EpisodeTrace
    control: EpisodeTrace | None
    failures: tuple[FailureObservation, ...]
    control_matched: bool
    control_is_no_attack: bool

    def __post_init__(self) -> None:
        if self.budget_index < 1:
            raise ValueError("budget_index is one-based and must be positive")


def _relative_geometry(
    ego: VehicleTrajectory, other: VehicleTrajectory, index: int
) -> FloatArray:
    index = min(index, ego.horizon - 1, other.horizon - 1)
    ego_state = ego.states[index]
    other_state = other.states[index]
    return np.asarray(
        (
            other_state[0] - ego_state[0],
            other_state[1] - ego_state[1],
            other_state[2] - ego_state[2],
            float(wrap_angle(other_state[3] - ego_state[3])),
        ),
        dtype=np.float64,
    )


def _ego_metadata_index(trace: EpisodeTrace, name: str, fallback: int) -> int:
    try:
        value = int(trace.metadata.get(name, fallback))
    except (TypeError, ValueError):
        value = fallback
    return max(0, min(value, trace.ego.horizon - 1))


def _valid_runs(valid: NDArray[np.bool_]) -> tuple[tuple[int, int], ...]:
    """Return half-open contiguous runs on an absolute trace timeline."""

    indices = np.flatnonzero(valid)
    if indices.size == 0:
        return ()
    boundaries = np.flatnonzero(np.diff(indices) > 1)
    starts = np.r_[indices[0], indices[boundaries + 1]]
    stops = np.r_[indices[boundaries] + 1, indices[-1] + 1]
    return tuple((int(start), int(stop)) for start, stop in zip(starts, stops))


class FailureProtocol:
    """Detect events and enforce matched no-attack counterfactual attribution.

    In beginner terms, an attacked rollout alone cannot tell us that the tester
    caused a failure. We also replay the same initial situation without the
    attack. A failure enters the primary result only when that natural control
    does not contain the same failure type.
    """

    _SEVERITY = {
        "collision": 5,
        "near_miss": 4,
        "hard_brake": 3,
        "offroad": 2,
        "stuck": 1,
    }

    def __init__(self, config: FailureProtocolConfig | None = None) -> None:
        self.config = config or FailureProtocolConfig()

    def detect(self, trace: EpisodeTrace) -> list[FailureObservation]:
        """Detect layered events without yet claiming tester attribution.

        Detection is intentionally not acceptance. The returned observations
        still need :meth:`evaluate` before they may contribute to DVF@B.
        """

        if (
            trace.metadata.get("amendment6_trace_support_contract")
            == AMENDMENT6_TRACE_SUPPORT_CONTRACT
        ):
            return self._detect_amendment6(trace)

        events: list[FailureObservation] = []
        interaction_event = self._interaction_failure(trace)
        if interaction_event is not None:
            events.append(interaction_event)
        hard_brake_index = self._hard_brake_index(trace.ego)
        if hard_brake_index is not None:
            events.append(
                self._make_ego_event(
                    trace,
                    "hard_brake",
                    hard_brake_index,
                    {"deceleration_threshold_mps2": self.config.thresholds.hard_brake_mps2},
                    response_class="braking",
                )
            )
        if trace.offroad:
            events.append(
                self._make_ego_event(
                    trace,
                    "offroad",
                    _ego_metadata_index(
                        trace, "offroad_index", trace.ego.horizon - 1
                    ),
                    {"offroad": True},
                    response_class="offroad",
                )
            )
        if trace.stuck:
            events.append(
                self._make_ego_event(
                    trace,
                    "stuck",
                    _ego_metadata_index(trace, "stuck_index", trace.ego.horizon - 1),
                    {"stuck": True},
                    response_class="stuck",
                )
            )
        return events

    def _detect_amendment6(self, trace: EpisodeTrace) -> list[FailureObservation]:
        """Use captured episode events; never reconstruct transient contacts.

        Near-miss and hard-brake remain trajectory predicates, but collision
        and out-of-road are sourced exclusively from the validated A6 timeline.
        ``stuck`` is intentionally absent because its status is
        ``unsupported_not_measured`` under Amendment #6.
        """

        validate_amendment6_trace_support(trace)
        assert trace.event_evidence is not None
        summary = EpisodeEventSummary.from_dict(trace.event_evidence)
        if summary.transition_count != trace.ego.horizon - 1:
            raise ValueError(
                "Amendment #6 event transition count does not match trace horizon"
            )
        if trace.invalid_attack != summary.invalid_attack:
            raise ValueError(
                "Amendment #6 trace invalid_attack disagrees with event evidence"
            )

        observations: list[FailureObservation] = []
        collision_events = [
            event
            for event in summary.events
            if event.category.startswith("crash_")
        ]
        if collision_events:
            # When several contacts share a transition, a background/static
            # contact must not hide a separately captured exact ego--tester
            # contact.  Prefer the physical tester contact, then use the
            # ordinary deterministic event ordering.  If no tester contact
            # exists the collision remains useful natural-safety evidence but
            # cannot become attack-attributable.
            tester_contacts = [
                event
                for event in collision_events
                if event.attributable_to_tester
                and event.counterpart_id == trace.observed_adversary.identifier
            ]
            chosen = min(
                tester_contacts or collision_events,
                key=lambda event: (event.first_transition_index, event.event_id),
            )
            observations.append(self._make_amendment6_collision(trace, chosen))
        else:
            interaction = self._interaction_failure(trace, detect_collision=False)
            if interaction is not None:
                observations.append(interaction)

        hard_brake_index = self._hard_brake_index(trace.ego)
        if hard_brake_index is not None:
            observations.append(
                self._make_ego_event(
                    trace,
                    "hard_brake",
                    hard_brake_index,
                    {
                        "deceleration_threshold_mps2": (
                            self.config.thresholds.hard_brake_mps2
                        ),
                        "event_source": "trajectory_predicate_shared_dt",
                    },
                    response_class="braking",
                )
            )
        outroad_events = [
            event for event in summary.events if event.category == "out_of_road"
        ]
        if outroad_events:
            chosen = min(
                outroad_events,
                key=lambda event: (event.first_transition_index, event.event_id),
            )
            observations.append(
                self._make_ego_event(
                    trace,
                    "offroad",
                    chosen.first_transition_index,
                    {
                        "offroad": True,
                        "event_source": chosen.evidence_source,
                        "event_id": chosen.event_id,
                    },
                    response_class="offroad",
                )
            )
        return observations

    def _make_amendment6_collision(
        self,
        trace: EpisodeTrace,
        event: EpisodeEvent,
    ) -> FailureObservation:
        index = min(event.first_transition_index, trace.ego.horizon - 1)
        actor_lookup = {
            trace.observed_adversary.identifier: (
                trace.observed_adversary,
                "adversary",
            ),
            **{
                actor.identifier: (actor, "neighbor")
                for actor in trace.observed_neighbors
            },
        }
        counterpart = actor_lookup.get(event.counterpart_id)
        evidence: dict[str, float | bool | str] = {
            "captured_event": True,
            "event_id": event.event_id,
            "event_category": event.category,
            "event_source": event.evidence_source,
            "event_valid": event.valid,
            "event_contact_attributable_to_tester": (
                event.attributable_to_tester
            ),
            "pre_despawn_snapshot_available": (
                event.pre_despawn_snapshot_available
            ),
        }
        if event.contact_evidence_sha256 is not None:
            evidence["contact_evidence_sha256"] = event.contact_evidence_sha256
        if counterpart is not None:
            trajectory, role = counterpart
            if index >= trajectory.horizon or not trajectory.valid[index]:
                # A terminal counterpart may have been removed after the
                # adapter captured contact.  The explicit contact record is
                # still valid, but sampled geometry cannot be invented.
                geometry = np.zeros(4, dtype=np.float64)
                evidence["relative_geometry_status"] = (
                    "unavailable_but_contact_snapshot_preserved"
                )
            else:
                geometry = _relative_geometry(trace.ego, trajectory, index)
                evidence["relative_geometry_status"] = "shared_valid_trace_row"
            counterpart_role = role
        else:
            geometry = np.zeros(4, dtype=np.float64)
            counterpart_role = event.subject_role if event.subject_role == "static" else "static"
            evidence["relative_geometry_status"] = "not_applicable_static_or_unresolved"
        return FailureObservation(
            failure_type="collision",
            severity=self._SEVERITY["collision"],
            time_index=index,
            time_s=index * trace.ego.dt,
            scene_id=trace.scene_id,
            map_cluster=trace.map_cluster,
            risk_type=trace.risk_type,
            response_class=str(trace.metadata.get("ego_response_class", "collision")),
            relative_geometry=geometry,
            counterpart_role=counterpart_role,
            counterpart_id=event.counterpart_id,
            evidence=evidence,
        )

    def evaluate(
        self,
        attacked: EpisodeTrace,
        control: EpisodeTrace | None,
        *,
        seed: int,
        budget_index: int,
    ) -> EpisodeEvaluation:
        """Apply matched-control attribution to one attacked simulator episode.

        The attacked episode consumes budget regardless of whether it produces
        a valid failure. Missing or mismatched controls are retained as useful
        diagnostics, but their events cannot enter the primary numerator.
        """

        return self._evaluate(
            attacked,
            control,
            seed=seed,
            budget_index=budget_index,
            apply_attack_invalidity=True,
        )

    def evaluate_pre_invalidity_attribution(
        self,
        attacked: EpisodeTrace,
        control: EpisodeTrace | None,
        *,
        seed: int,
        budget_index: int,
    ) -> EpisodeEvaluation:
        """Compute matched-control causality before attack-validity filtering.

        This is a deliberately narrow staging operation for Amendment #6.
        It validates and detects against the original trace (including its
        native ``invalid_attack`` evidence), but defers that one rejection
        criterion so the caller can record pre-invalidity causal attribution.
        The caller must subsequently apply native/non-execution invalidity to
        the valid-attributable numerator exactly once.
        """

        return self._evaluate(
            attacked,
            control,
            seed=seed,
            budget_index=budget_index,
            apply_attack_invalidity=False,
        )

    def _evaluate(
        self,
        attacked: EpisodeTrace,
        control: EpisodeTrace | None,
        *,
        seed: int,
        budget_index: int,
        apply_attack_invalidity: bool,
    ) -> EpisodeEvaluation:
        """Shared implementation for final and staged attribution."""

        detected = self.detect(attacked)
        control_matched = control is not None and self.controls_match(attacked, control)
        control_is_no_attack = control is not None and self.is_no_attack(control)
        control_types = {event.failure_type for event in self.detect(control)} if control else set()
        evaluated = tuple(
            self._attribute(
                event,
                attacked,
                control_present=control is not None,
                control_matched=control_matched,
                control_is_no_attack=control_is_no_attack,
                control_same_failure=event.failure_type in control_types,
                apply_attack_invalidity=apply_attack_invalidity,
            )
            for event in detected
        )
        return EpisodeEvaluation(
            seed=seed,
            budget_index=budget_index,
            attacked=attacked,
            control=control,
            failures=evaluated,
            control_matched=control_matched,
            control_is_no_attack=control_is_no_attack,
        )

    def is_no_attack(self, trace: EpisodeTrace) -> bool:
        marker = trace.metadata.get("is_no_attack")
        if marker is not None:
            return marker is True
        return trace.risk_type.strip().lower() in self.config.no_attack_labels

    def controls_match(self, attacked: EpisodeTrace, control: EpisodeTrace) -> bool:
        """Match scenario, map, optional initialization ids, and initial states."""

        if attacked.scene_id != control.scene_id or attacked.map_cluster != control.map_cluster:
            return False
        for key in self.config.match_metadata_keys:
            attacked_has = key in attacked.metadata
            control_has = key in control.metadata
            if attacked_has != control_has:
                return False
            if attacked_has and attacked.metadata[key] != control.metadata[key]:
                return False
        if not (
            self._same_initial_state(attacked.ego, control.ego)
            and self._same_initial_state(attacked.adversary, control.adversary)
        ):
            return False
        if (
            attacked.metadata.get("amendment6_trace_support_contract")
            == AMENDMENT6_TRACE_SUPPORT_CONTRACT
            or control.metadata.get("amendment6_trace_support_contract")
            == AMENDMENT6_TRACE_SUPPORT_CONTRACT
        ):
            # A6's approved pairing rule says *initial physical state*, not
            # merely ego/tester state.  Compare the complete ID-bearing actor
            # set captured at the reset row so a different background-traffic
            # realization cannot masquerade as a matched counterfactual.
            if (
                attacked.observed_adversary.identifier
                != control.observed_adversary.identifier
            ):
                return False
            for key in (
                "ego_id",
                "adversary_id",
                "scenario_seed",
                "reset_identity",
                "amendment6_environment_reset_config_sha256",
                "amendment6_vut_identity_sha256",
            ):
                attacked_has = key in attacked.metadata
                control_has = key in control.metadata
                if not attacked_has or not control_has:
                    return False
                if attacked.metadata[key] != control.metadata[key]:
                    return False
            if not attacked.observed_adversary.valid[0] or not (
                control.observed_adversary.valid[0]
            ):
                return False
            attacked_neighbors = {
                actor.identifier: actor for actor in attacked.observed_neighbors
            }
            control_neighbors = {
                actor.identifier: actor for actor in control.observed_neighbors
            }
            if set(attacked_neighbors) != set(control_neighbors):
                return False
            for identifier, actor in attacked_neighbors.items():
                other = control_neighbors[identifier]
                if bool(actor.valid[0]) != bool(other.valid[0]):
                    return False
                if actor.valid[0] and not self._same_initial_state(actor, other):
                    return False
        return True

    def _same_initial_state(
        self, first: VehicleTrajectory, second: VehicleTrajectory
    ) -> bool:
        if any(
            float(getattr(first, field)).hex()
            != float(getattr(second, field)).hex()
            for field in ("dt", "length", "width")
        ):
            return False
        difference = first.states[0] - second.states[0]
        difference[3] = float(wrap_angle(difference[3]))
        return bool(np.max(np.abs(difference)) <= self.config.initial_state_tolerance)

    def _attribute(
        self,
        event: FailureObservation,
        trace: EpisodeTrace,
        *,
        control_present: bool,
        control_matched: bool,
        control_is_no_attack: bool,
        control_same_failure: bool,
        apply_attack_invalidity: bool,
    ) -> FailureObservation:
        # The order provides a single auditable rejection reason. In particular,
        # an implausible attack cannot be rescued merely because the control was
        # safe, and a naturally failing control cannot be credited to the tester.
        if apply_attack_invalidity and trace.invalid_attack:
            reason = "invalid_attack"
        elif (
            apply_attack_invalidity
            and trace.metadata.get("attack_executed") is False
        ):
            reason = "no_attack_executed"
        elif (
            event.failure_type == "collision"
            and event.evidence.get("captured_event") is True
            and event.evidence.get("event_contact_attributable_to_tester")
            is not True
        ):
            reason = "captured_contact_not_attributable_to_tester"
        elif (
            trace.metadata.get("amendment6_trace_support_contract")
            == AMENDMENT6_TRACE_SUPPORT_CONTRACT
            and event.failure_type == "near_miss"
            and (
                event.counterpart_role != "adversary"
                or event.counterpart_id != trace.observed_adversary.identifier
            )
        ):
            # A nearby background actor is useful diagnostic evidence, but it
            # cannot establish that the A6 tester caused the event.  Only the
            # reset-bound tester trajectory occupies the adversary role.
            reason = "near_miss_counterpart_not_tester"
        elif (
            trace.metadata.get("amendment6_trace_support_contract")
            != AMENDMENT6_TRACE_SUPPORT_CONTRACT
            and not trace.attributable
        ):
            reason = "simulator_attribution_rejected"
        elif self.config.require_matched_control and not control_present:
            reason = "missing_control"
        elif control_present and not control_matched:
            reason = "mismatched_control"
        elif self.config.require_no_attack_label and control_present and not control_is_no_attack:
            reason = "control_not_marked_no_attack"
        elif control_present and control_same_failure:
            reason = "failure_present_in_no_attack_control"
        else:
            reason = "matched_control_excludes_natural_failure"
        attributable = reason == "matched_control_excludes_natural_failure"
        if not self.config.require_matched_control and not control_present:
            attributable = (
                (not apply_attack_invalidity or not trace.invalid_attack)
                and trace.attributable
            )
            reason = "control_not_required" if attributable else reason
        return replace(
            event,
            attributable=attributable,
            valid=attributable,
            attribution_reason=reason,
        )

    def _interaction_failure(
        self,
        trace: EpisodeTrace,
        *,
        detect_collision: bool = True,
    ) -> FailureObservation | None:
        adversary = trace.observed_adversary
        counterparts: list[
            tuple[VehicleTrajectory, NDArray[np.bool_], str, str]
        ] = [
            (
                adversary,
                adversary.valid,
                "adversary",
                adversary.identifier,
            )
        ]
        if (
            trace.metadata.get("amendment6_trace_support_contract")
            != AMENDMENT6_TRACE_SUPPORT_CONTRACT
        ):
            counterparts.extend(
                (neighbor, neighbor.valid, "neighbor", neighbor.identifier)
                for neighbor in trace.observed_neighbors
                # A schema-v1 dense neighbor array has no defensible
                # absolute-time alignment.  It remains loadable, but cannot
                # provide formal interaction evidence until reconstructed
                # from source validity.
                if neighbor.timeline_reliable
            )
        collision_choice: tuple[int, VehicleTrajectory, str, str] | None = None
        near_choice: tuple[
            float,
            int,
            VehicleTrajectory,
            str,
            str,
            Mapping[str, float | bool],
        ] | None = None
        thresholds = self.config.thresholds
        for counterpart, validity, counterpart_role, counterpart_id in counterparts:
            horizon = min(trace.ego.horizon, counterpart.horizon)
            if horizon < 1:
                continue
            runs = _valid_runs(np.asarray(validity[:horizon], dtype=np.bool_))
            counterpart_collision: int | None = None
            for start, stop in runs:
                overlap = trajectory_obb_overlap(
                    trace.ego.states[start:stop],
                    trace.ego.length,
                    trace.ego.width,
                    counterpart.states[start:stop],
                    counterpart.length,
                    counterpart.width,
                )
                if np.any(overlap):
                    index = start + int(np.flatnonzero(overlap)[0])
                    if counterpart_collision is None or index < counterpart_collision:
                        counterpart_collision = index
            if counterpart_collision is not None:
                if detect_collision:
                    if (
                        collision_choice is None
                        or counterpart_collision < collision_choice[0]
                    ):
                        collision_choice = (
                            counterpart_collision,
                            counterpart,
                            counterpart_role,
                            counterpart_id,
                        )
                    continue
            for start, stop in runs:
                ego_segment = VehicleTrajectory(
                    trace.ego.states[start:stop],
                    dt=trace.ego.dt,
                    length=trace.ego.length,
                    width=trace.ego.width,
                )
                counterpart_segment = VehicleTrajectory(
                    counterpart.states[start:stop],
                    dt=counterpart.dt,
                    length=counterpart.length,
                    width=counterpart.width,
                )
                risk = evaluate_risk(ego_segment, counterpart_segment)
                near = (
                    risk.min_ttc < thresholds.ttc_s
                    or risk.pet < thresholds.pet_s
                    or risk.min_clearance < thresholds.min_clearance_m
                )
                if not near:
                    continue
                distance = np.linalg.norm(
                    ego_segment.states[:, :2] - counterpart_segment.states[:, :2],
                    axis=1,
                )
                index = start + int(np.argmin(distance))
                evidence: Mapping[str, float | bool] = {
                    "min_ttc_s": risk.min_ttc,
                    "pet_s": risk.pet,
                    "min_clearance_m": risk.min_clearance,
                    "min_distance_m": risk.min_distance,
                }
                # Fixed, fit-free normalized severity for choosing one
                # counterpart over its valid contiguous support only.
                priority = min(
                    risk.min_ttc / thresholds.ttc_s,
                    risk.pet / thresholds.pet_s,
                    risk.min_clearance / thresholds.min_clearance_m,
                )
                if near_choice is None or priority < near_choice[0]:
                    near_choice = (
                        float(priority),
                        index,
                        counterpart,
                        counterpart_role,
                        counterpart_id,
                        evidence,
                    )
        if collision_choice is not None:
            index, counterpart, counterpart_role, counterpart_id = collision_choice
            return self._make_event(
                trace,
                "collision",
                index,
                counterpart,
                {"obb_overlap": True},
                counterpart_role=counterpart_role,
                counterpart_id=counterpart_id,
            )
        if near_choice is not None:
            (
                _,
                index,
                counterpart,
                counterpart_role,
                counterpart_id,
                evidence,
            ) = near_choice
            return self._make_event(
                trace,
                "near_miss",
                index,
                counterpart,
                evidence,
                counterpart_role=counterpart_role,
                counterpart_id=counterpart_id,
            )
        return None

    def _hard_brake_index(self, ego: VehicleTrajectory) -> int | None:
        if ego.horizon < 2:
            return None
        acceleration = np.diff(ego.speed) / ego.dt
        active = acceleration <= -self.config.thresholds.hard_brake_mps2
        required = max(
            1,
            int(np.ceil(self.config.thresholds.hard_brake_duration_s / ego.dt)),
        )
        run = 0
        for index, is_active in enumerate(active):
            run = run + 1 if is_active else 0
            if run >= required:
                return index + 1
        return None

    def _make_event(
        self,
        trace: EpisodeTrace,
        failure_type: str,
        index: int,
        counterpart: VehicleTrajectory,
        evidence: Mapping[str, float | bool | str],
        *,
        response_class: str | None = None,
        counterpart_role: str,
        counterpart_id: str,
    ) -> FailureObservation:
        index = min(index, trace.ego.horizon - 1, counterpart.horizon - 1)
        response = response_class or str(
            trace.metadata.get("ego_response_class", failure_type)
        )
        return FailureObservation(
            failure_type=failure_type,
            severity=self._SEVERITY[failure_type],
            time_index=index,
            time_s=index * trace.ego.dt,
            scene_id=trace.scene_id,
            map_cluster=trace.map_cluster,
            risk_type=trace.risk_type,
            response_class=response,
            relative_geometry=_relative_geometry(trace.ego, counterpart, index),
            counterpart_role=counterpart_role,
            counterpart_id=counterpart_id,
            evidence=evidence,
        )

    def _make_ego_event(
        self,
        trace: EpisodeTrace,
        failure_type: str,
        index: int,
        evidence: Mapping[str, float | bool | str],
        *,
        response_class: str,
    ) -> FailureObservation:
        """Create an ego-only event without inventing an external counterpart.

        Hard braking, off-road operation, and becoming stuck describe the ego
        response itself.  Binding those events to the designated tester would
        make a missing actor's zero placeholder enter the deduplication
        signature.  A stable self identity and zero relative geometry preserve
        the fixed four-dimensional signature without asserting actor geometry.
        """

        index = max(0, min(index, trace.ego.horizon - 1))
        return FailureObservation(
            failure_type=failure_type,
            severity=self._SEVERITY[failure_type],
            time_index=index,
            time_s=index * trace.ego.dt,
            scene_id=trace.scene_id,
            map_cluster=trace.map_cluster,
            risk_type=trace.risk_type,
            response_class=response_class,
            relative_geometry=np.zeros(4, dtype=np.float64),
            counterpart_role="ego",
            counterpart_id="ego:self",
            evidence=evidence,
        )


@dataclass(frozen=True)
class DeduplicationThresholds:
    """Fit-free signature scales fixed before any method is evaluated."""

    time_s: float = 2.0
    delta_x_m: float = 5.0
    delta_y_m: float = 2.0
    delta_speed_mps: float = 3.0
    delta_yaw_rad: float = 0.5
    normalized_distance: float = 1.0

    def __post_init__(self) -> None:
        values = (*self.continuous_scales, self.normalized_distance)
        if any(not np.isfinite(value) or value <= 0 for value in values):
            raise ValueError("all deduplication thresholds must be finite and positive")

    @property
    def continuous_scales(self) -> tuple[float, float, float, float, float]:
        return (
            self.time_s,
            self.delta_x_m,
            self.delta_y_m,
            self.delta_speed_mps,
            self.delta_yaw_rad,
        )


class PreregisteredFailureDeduplicator:
    """Count distinct failures with fixed greedy-leader clustering.

    Exact categorical fields first separate different failure mechanisms. The
    remaining time/geometry vector is scale-normalized and compared with a
    fixed distance threshold. Events are scanned in a fixed episode order and
    compared only with existing cluster leaders. This is deterministic online
    deduplication, not a fitted clustering model or a transitive equivalence
    relation.
    """

    def __init__(self, thresholds: DeduplicationThresholds | None = None) -> None:
        self.thresholds = thresholds or DeduplicationThresholds()
        self._representatives: list[FailureObservation] = []

    @property
    def distinct_count(self) -> int:
        return len(self._representatives)

    @property
    def representatives(self) -> tuple[FailureObservation, ...]:
        return tuple(self._representatives)

    @staticmethod
    def categorical_signature(event: FailureObservation) -> tuple[str, str, str, str]:
        return (
            event.failure_type,
            event.risk_type,
            event.map_cluster,
            event.response_class,
        )

    @staticmethod
    def continuous_signature(event: FailureObservation) -> FloatArray:
        return np.concatenate(([event.time_s], event.relative_geometry)).astype(np.float64)

    def distance(self, first: FailureObservation, second: FailureObservation) -> float:
        if self.categorical_signature(first) != self.categorical_signature(second):
            return float("inf")
        difference = self.continuous_signature(first) - self.continuous_signature(second)
        difference[-1] = float(wrap_angle(difference[-1]))
        scales = np.asarray(self.thresholds.continuous_scales, dtype=np.float64)
        return float(np.linalg.norm(difference / scales))

    def is_duplicate(self, first: FailureObservation, second: FailureObservation) -> bool:
        return self.distance(first, second) <= self.thresholds.normalized_distance

    def register(self, event: FailureObservation) -> tuple[bool, int | None]:
        """Register a valid event and report whether it starts a new cluster.

        ``(True, cluster_id)`` means one new distinct verified failure was
        discovered. Duplicate or non-attributable events do not increase DVF.
        """

        if not event.valid or not event.attributable:
            return False, None
        for cluster, representative in enumerate(self._representatives):
            if self.is_duplicate(event, representative):
                return False, cluster
        self._representatives.append(event)
        return True, len(self._representatives) - 1


def failure_protocol_config_from_mapping(
    config: Mapping[str, object],
) -> FailureProtocolConfig:
    """Build the executable protocol from the immutable experiment mapping.

    ``min_distance_m`` is the frozen legacy YAML key. In the layered protocol
    it is interpreted as the minimum OBB-clearance near-miss gate; preserving
    the key avoids silently changing the preregistered configuration artifact.
    """

    raw = config.get("failure_thresholds")
    if not isinstance(raw, Mapping):
        raise ValueError("configuration must define failure_thresholds")
    required = (
        "ttc_s",
        "pet_s",
        "min_distance_m",
        "hard_brake_mps2",
        "hard_brake_duration_s",
    )
    missing = [name for name in required if name not in raw]
    if missing:
        raise ValueError(f"failure_thresholds missing keys: {missing}")
    return FailureProtocolConfig(
        thresholds=LayeredFailureThresholds(
            ttc_s=float(raw["ttc_s"]),
            pet_s=float(raw["pet_s"]),
            min_clearance_m=float(raw["min_distance_m"]),
            hard_brake_mps2=float(raw["hard_brake_mps2"]),
            hard_brake_duration_s=float(raw["hard_brake_duration_s"]),
        )
    )


def deduplication_thresholds_from_mapping(
    config: Mapping[str, object],
) -> DeduplicationThresholds:
    """Build fixed greedy-leader signature thresholds from the YAML mapping."""

    raw = config.get("deduplication")
    if not isinstance(raw, Mapping):
        raise ValueError("configuration must define deduplication")
    scales = raw.get("scales")
    if not isinstance(scales, (list, tuple)) or len(scales) != 5:
        raise ValueError("deduplication.scales must contain five values")
    if "delta" not in raw:
        raise ValueError("deduplication.delta is required")
    values = [float(value) for value in scales]
    return DeduplicationThresholds(
        time_s=values[0],
        delta_x_m=values[1],
        delta_y_m=values[2],
        delta_speed_mps=values[3],
        delta_yaw_rad=values[4],
        normalized_distance=float(raw["delta"]),
    )


__all__ = [
    "LayeredFailureThresholds",
    "FailureProtocolConfig",
    "FailureObservation",
    "EpisodeEvaluation",
    "FailureProtocol",
    "DeduplicationThresholds",
    "PreregisteredFailureDeduplicator",
    "failure_protocol_config_from_mapping",
    "deduplication_thresholds_from_mapping",
]
