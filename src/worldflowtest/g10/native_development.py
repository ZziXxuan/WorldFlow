"""Development-only native boundary for G10 direction-conditioned actors."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..g8.native_development import (
    G8FixedDomainMetaDriveDevelopmentAdapter,
    G8NativeAnchorBundle,
)
from ..geometry import wrap_angle
from ..phase2_native_labels import (
    NativeFailureEvidence,
    extract_native_failure_evidence,
)
from ..validation_api import AttackExecutionRequest, VerifiedAttackResult
from .actor_assignment import G10ProbeFrame, probe_frame_from_replayed_actor


class G10ActorSelectableEnvironment:
    """Delegate to ScenarioEnv while selecting one existing actor per reset.

    Scenario files stay byte-identical. MetaDrive first materializes the fixed
    scene; immediately before the shared simulator reads ``objects_of_interest``
    this proxy replaces only that in-memory designation. All tracks, map data,
    SDC identity, scenario order, and planner inputs remain in the same world.
    """

    _selected_actor_id: str | None

    def __init__(self, environment: Any) -> None:
        object.__setattr__(self, "_environment", environment)
        object.__setattr__(self, "_selected_actor_id", None)

    @property
    def selected_actor_id(self) -> str | None:
        return self._selected_actor_id

    def select_g10_actor(self, actor_id: str) -> None:
        value = str(actor_id).strip()
        if not value:
            raise ValueError("G10 selected actor id must be non-empty")
        object.__setattr__(self, "_selected_actor_id", value)

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        result = self._environment.reset(*args, **kwargs)
        friction = __import__("os").environ.get("WF_EGO_WHEEL_FRICTION")
        if friction:
            # Prompt-demo road-surface edit (default off): tyre friction of the tested ego.
            # MetaDrive 0.4.3 disables set_wheel_friction(); set every Bullet wheel directly.
            for wheel in self._environment.agent.wheels:
                wheel.setFrictionSlip(float(friction))
        if self._selected_actor_id is None:
            raise RuntimeError("select a G10 actor before resetting ScenarioEnv")
        scenario = self._environment.engine.data_manager.current_scenario
        if not isinstance(scenario, MutableMapping):
            raise TypeError("MetaDrive current scenario must be mutable")
        metadata = scenario.get("metadata")
        tracks = scenario.get("tracks")
        if not isinstance(metadata, MutableMapping) or not isinstance(tracks, MutableMapping):
            raise TypeError("MetaDrive scenario metadata and tracks must be mutable")
        sdc_id = str(metadata.get("sdc_id", "")).strip()
        actor_id = self._selected_actor_id
        track_ids = {str(value) for value in tracks}
        if not sdc_id or actor_id == sdc_id or actor_id not in track_ids:
            raise ValueError("G10 selected actor is not a non-SDC source track")
        actor_key = next(value for value in tracks if str(value) == actor_id)
        actor_track = tracks[actor_key]
        if not isinstance(actor_track, MutableMapping):
            raise TypeError("G10 selected actor track must be a mapping")
        state = actor_track.get("state")
        if not isinstance(state, MutableMapping):
            raise TypeError("G10 selected actor state must be a mapping")
        anchor = int(metadata.get("current_time_index", -1))
        valid = np.asarray(state.get("valid"), dtype=bool)
        if valid.ndim != 1 or anchor < 0 or anchor >= len(valid) or not valid[anchor]:
            raise ValueError("G10 selected actor is invalid at the common anchor")
        metadata["objects_of_interest"] = [sdc_id, actor_id]
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._environment, name)

    def __setattr__(self, name: str, value: Any) -> None:
        # Native event capture temporarily replaces ScenarioEnv's private
        # ``_step_simulator`` seam. It must land on the delegated environment
        # because ScenarioEnv.step() reads its own instance dictionary.
        if name in {"_environment", "_selected_actor_id"}:
            object.__setattr__(self, name, value)
            return
        setattr(self._environment, name, value)


@dataclass(frozen=True)
class G10NativeAnchorBundle:
    """Actor-bound anchor and matched-control evidence transferable to workers."""

    actor_id: str
    anchor: G8NativeAnchorBundle


class G10FixedDomainMetaDriveDevelopmentAdapter(G8FixedDomainMetaDriveDevelopmentAdapter):
    """G8 physical encoder with explicit G10 tester identity binding."""

    environment: G10ActorSelectableEnvironment

    def select_g10_actor(self, actor_id: str) -> None:
        self.environment.select_g10_actor(actor_id)

    @property
    def selected_g10_actor_id(self) -> str:
        value = self.environment.selected_actor_id
        if value is None:
            raise RuntimeError("no G10 actor is selected")
        return value

    def g10_anchor_bundle(self, scene_id: str) -> G10NativeAnchorBundle:
        actor_id = self.selected_g10_actor_id
        bundle = self.g8_anchor_bundle(scene_id)
        observed = bundle.control_trace.observed_adversary.identifier
        if observed != actor_id:
            raise RuntimeError("G10 matched control is bound to another actor")
        return G10NativeAnchorBundle(actor_id=actor_id, anchor=bundle)

    def g10_assignment_frame(
        self, scenario: Mapping[str, Any], scene_id: str
    ) -> G10ProbeFrame:
        """Bind assignment to the same pre-attack local frame as Flow/probe."""

        bundle = self.g10_anchor_bundle(scene_id)
        frame = probe_frame_from_replayed_actor(
            scenario, bundle.actor_id,
            np.asarray(bundle.anchor.observation.adversary_history[-1], dtype=np.float64),
        )
        if frame.scene_id != scene_id:
            raise ValueError("assignment source and native anchor scenes differ")
        return frame

    def install_g10_anchor_bundle(self, bundle: G10NativeAnchorBundle) -> float:
        self.select_g10_actor(bundle.actor_id)
        observed = bundle.anchor.control_trace.observed_adversary.identifier
        if observed != bundle.actor_id:
            raise ValueError("G10 anchor bundle actor identity is inconsistent")
        return self.install_g8_anchor_bundle(bundle.anchor)

    def install_g10_shared_nominal_control(
        self, source: G10NativeAnchorBundle
    ) -> float:
        """Reuse one complete native no-attack episode for another observed actor.

        Selecting a G10 actor changes only ``objects_of_interest``.  It does
        not change the fixed Waymo world or IDM response.  The Phase-2 native
        adapter records the ego's exact physics contacts with every traffic
        actor and the trace records every actor timeline.  This method binds
        that immutable episode to the current actor-specific warm-up anchor;
        it never rewrites the episode's designated tester identity.
        """

        actor_id = self.selected_g10_actor_id
        scene_id = source.anchor.scene_id
        anchor = self._anchor(scene_id)
        if anchor.control_trace is not None:
            raise ValueError("G10 target anchor already has matched-control evidence")
        if source.anchor.control_trace.scene_id != scene_id:
            raise ValueError("G10 shared control references a different scene")
        expected = anchor.observation
        observed = source.anchor.observation
        if (
            expected.scene_id != observed.scene_id
            or expected.map_cluster != observed.map_cluster
            or expected.step != observed.step
            or not np.isclose(expected.dt, observed.dt, rtol=0.0, atol=1.0e-12)
        ):
            raise ValueError("G10 shared control and target anchor worlds differ")
        differences = [
            np.max(np.abs(expected.ego_history - observed.ego_history)),
            np.max(np.abs(expected.frame_origin - observed.frame_origin)),
            abs(float(wrap_angle(expected.frame_yaw - observed.frame_yaw))),
        ]
        maximum = float(max(differences))
        if maximum > self.replay_tolerance:
            raise RuntimeError(
                "G10 shared control ego anchor drifted from its target reset: "
                f"{maximum} > {self.replay_tolerance}"
            )
        evidence = extract_native_failure_evidence(
            source.anchor.control_trace,
            trace_start_index=0,
            response_horizon=self.horizon,
            role="matched_control",
            attribution_actor_id=actor_id,
        )
        if not evidence.evidence_complete or not evidence.label_mask[0]:
            raise RuntimeError(
                "G10 shared control lacks complete actor-specific collision evidence"
            )
        self._anchors[scene_id] = replace(
            anchor, control_trace=source.anchor.control_trace
        )
        return maximum

    def _matched_control_failure_evidence(self, anchor: Any) -> NativeFailureEvidence:
        """Query the selected G10 actor from the shared native control ledger."""

        return extract_native_failure_evidence(
            self._matched_control(anchor),
            trace_start_index=0,
            response_horizon=self.horizon,
            role="matched_control",
            attribution_actor_id=self.selected_g10_actor_id,
        )

    def execute_attacks(
        self, planner: Any, requests: Sequence[AttackExecutionRequest]
    ) -> Sequence[VerifiedAttackResult]:
        """Bind every native outcome to the simulator-observed assigned actor."""

        actor_id = self.selected_g10_actor_id
        results: list[VerifiedAttackResult] = []
        for request in requests:
            current = tuple(super().execute_attacks(planner, (request,)))
            if len(current) != 1 or current[0].candidate_id != request.candidate_id:
                raise RuntimeError("G10 native execution returned a mismatched result")
            observed = self.simulator.trace().observed_adversary.identifier
            if observed != actor_id:
                raise RuntimeError("G10 native trace used a different assigned actor")
            results.append(
                replace(
                    current[0],
                    metadata={
                        **dict(current[0].metadata),
                        "g10_assigned_actor_id": actor_id,
                        "g10_actor_identity_verified": True,
                    },
                )
            )
        return tuple(results)


__all__ = [
    "G10ActorSelectableEnvironment",
    "G10FixedDomainMetaDriveDevelopmentAdapter",
    "G10NativeAnchorBundle",
]
