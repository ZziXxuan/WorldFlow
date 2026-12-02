"""Selector comparison and speedup reporting for ``validate(planner, dataset, budget)``.

:mod:`worldflowtest.validation_api` runs exactly one selection method per call and
never states a speedup: ``PlannerValidationReport.speedup_claim_available`` is
always ``False`` there, because a single method's endpoint carries no baseline.
Until now the acceleration numbers were recomputed by hand in each ``aggregate_*``
script.

This module closes that gap without touching the public API contract.  The
analysis layer is pure -- it consumes already-produced reports, so it is testable
without a simulator.

Numeric semantics are taken unchanged from the audited aggregate scripts:

* an endpoint is right-censored at ``observed value plus one`` when the target
  mode count was never reached;
* speedup is ``baseline mean / method mean`` for both parallel rounds and attack
  rollouts;
* significance is an exact two-sided sign test over paired blocks.

Two separate questions are answered separately, because conflating them is how a
null result turns into a press release:

``numeric_gate_passed``
    Did the observed ratios and safety deltas clear the pre-frozen numeric
    margins?  This is arithmetic about one dataset.

``speedup_claim_available``
    Is the *evidence* strong enough to state an acceleration claim?  That
    additionally requires enough blocks, enough baseline events to make
    retention identifiable, a significant primary sign test, a verified binding
    to the frozen protocol that defined the gate, and an evidence class that
    admits a formal claim at all.

The second is never implied by the first.  In particular a block in which both
selectors found zero valid collisions has an *unidentifiable* collision
retention -- represented as ``None``, never as ``1.0`` -- and can license
nothing.

What "the protocol came first" can and cannot mean here
-------------------------------------------------------

A self-consistent protocol file proves only that the file agrees with its own
digest *right now*.  Anyone who has already seen the outcomes can write such a
file.  What actually orders protocol before outcome is the chain the runners
build while executing: the protocol is frozen, a per-block commitment (the
phase-A preflight receipt) names it and freezes a candidate pool, a per-block
authorization names both, an ``O_EXCL`` STARTED marker names all three, and the
result names the marker.  Each link is created before the next one can exist,
and each records the previous link's digest, so a result produced under a
protocol written afterwards cannot present a complete chain.

Every link is *opened*, not merely quoted.  A digest that appears only inside
the artifact citing it proves nothing: the protocol, the authorization file, the
candidate pool manifest and the pool's states array are read from disk,
re-hashed and re-loaded, and the pool's own digest is recomputed from its
contents.  A chain whose protocol, authorization or pool files do not exist
fails closed.

Every *number* the comparison consumes is likewise re-derived rather than read.
The mode histogram, the valid-collision count, the discovery endpoints and the
parallel-round count are all replayed from the per-attack rows, the guard's
execution journal and the frozen candidate pool, and the nominal-probe charge
and budget plan are replayed against the phase-A receipt.  Re-hashing the files
while trusting their summary fields would have secured the envelope around an
editable speedup.

The journal binds the *payloads*, not only the candidate ids.  Each batch is two
hash-chained entries -- one fsynced before ``execute_attacks`` runs, carrying a
canonical digest of every request, one fsynced after it returns, carrying one of
every outcome.  Binding ids alone left the contents editable: keeping the
journal, the ids and the order untouched while rewriting ``collision`` and
``semantic_mode``, then rebuilding every summary around the new outcomes,
produced a chain that verified end to end with a different attack-rollout
speedup.

What the hash chain is, and is not
----------------------------------

The journal is *runner-enforced* and *crash-auditable*.  Its chain makes the
file append-only in substance -- editing or removing an entry invalidates every
digest after it -- and its two-phase entries make a process killed mid-batch
leave durable evidence that scenes may have been spent with no recorded answer.

Its tip is not anchored anywhere outside this repository.  An operator with
write access to the tree can therefore rewrite the journal and the result that
cites it together and recompute both, exactly as they can rewrite the rest of
the commitment chain.  This is not cryptographically immutable append-only
evidence and must not be described as such.

An external timestamp on the *protocol* would establish that the protocol
predates execution.  It would say nothing about the outcomes, which are produced
afterwards: authenticating those needs the post-execution result and journal
digests archived or signed by an independent party as well.

That is a **runner-enforced pre-execution commitment chain**, not a
cryptographic proof of time order.  Every link is signed by this repository
alone: an operator with write access to the whole tree could regenerate the
entire chain after the fact.  Ordering evidence that survives that adversary
needs an external immutable witness -- a public preregistration, a timestamping
authority, or a third party holding the protocol digest before execution.  Until
one exists, :data:`RESIDUAL_EVIDENCE_LIMITATIONS` is attached to every report and
a formal ICLR-level claim keeps that blocker open.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .dataset_identity import runtime_view_identity
from .phase2_native_labels import PHASE2_FAILURE_TYPES
from .provenance import canonical_sha256, file_sha256
from .selector_replay import SELECTION_METHODS, replay_method_selection
from .v36_candidate_pool import FrozenCandidatePool, plan_block_budget
from .v36_execution_digest import (
    ExecutionDigestError,
    outcome_digest_from_mapping,
    request_digest_from_pool_record,
)
from .v36_native_execution import read_execution_journal

__all__ = [
    "BLOCK_AUTHORIZATION_SCHEMA",
    "BLOCK_COMMITMENT_SCHEMA",
    "BLOCK_PROTOCOL_SCHEMA",
    "BLOCK_RESULT_SCHEMA",
    "EVIDENCE_CLASS_ALLOWS_FORMAL_CLAIM",
    "EVIDENCE_CLASS_BOUNDARY",
    "EXTERNAL_WITNESS_KINDS",
    "EXTERNAL_WITNESS_VERIFIERS",
    "RESIDUAL_EVIDENCE_LIMITATIONS",
    "STARTED_MARKER_SCHEMA",
    "UNVERIFIED_WITNESS_STATE",
    "AcceleratedValidationReport",
    "BindingVerification",
    "BlockComparison",
    "BlockMethodSummary",
    "CommitmentChainVerification",
    "ConfirmationGate",
    "ExecutionProvenance",
    "ExternalWitnessAttestation",
    "ExternalWitnessBinding",
    "FrozenProtocolBinding",
    "MethodEndpoint",
    "PooledMethodSummary",
    "SignTest",
    "SpeedupAgainstBaseline",
    "compare",
    "evidence_boundary_for",
    "load_block_result",
    "load_frozen_gate",
    "summarize_block",
]

#: Schemas of the three artifacts that make up one executed block's chain.
BLOCK_RESULT_SCHEMA = "worldflowtest.v36_sealed_residual_block_v2"
BLOCK_COMMITMENT_SCHEMA = "worldflowtest.v36_sealed_residual_block_preflight_v1"
BLOCK_AUTHORIZATION_SCHEMA = (
    "worldflowtest.v36_block_native_attack_authorization_v1"
)
BLOCK_PROTOCOL_SCHEMA = "worldflowtest.v36_sealed_residual_attack_protocol_v2"
STARTED_MARKER_SCHEMA = "worldflowtest.v36_block_started_marker_v1"

#: Limitations that no amount of in-repository verification can remove.
#:
#: These are reported on every comparison, including one whose every check
#: passed, because they bound what the passing checks are evidence *of*.
RESIDUAL_EVIDENCE_LIMITATIONS: tuple[str, ...] = (
    (
        "the commitment chain is runner-enforced and self-signed; every link is "
        "produced by this repository, so it orders protocol before outcome only "
        "against an operator who did not rewrite the whole chain"
    ),
    (
        "no external immutable witness (public preregistration, timestamping "
        "authority, or third-party digest escrow) is bound to any link, so "
        "cryptographic proof of time order is not claimed"
    ),
    (
        "the execution journal is runner-enforced and crash-auditable, not "
        "cryptographically immutable: its hash-chain tip is not independently "
        "anchored, so an operator with write access can rewrite the journal "
        "and the result together and recompute both"
    ),
    (
        "an external timestamp on the protocol would establish only that the "
        "protocol predates execution; authenticating the outcomes additionally "
        "requires the post-execution result and journal digests to be archived "
        "or signed by an independent party"
    ),
    (
        "a formal preregistered claim still requires such an external witness; "
        "this blocker stays open regardless of how many internal checks pass"
    ),
)


#: The complete boundary each evidence class pins, in one place.
#:
#: Every artifact in a chain -- protocol, phase-A commitment, per-block
#: authorization and result -- must restate exactly these values.  Splitting the
#: flags across four files without a shared table is how a run ends up declaring
#: a preregistered evidence class while its authorization says the run is
#: development-only: each file is locally plausible and the combination is
#: incoherent.
#:
#: ``contaminated_heldout_robustness`` is the v36 case: the scenes were never
#: attacked, but every model version after Phase-30 was developed while its
#: sealed-test outcomes were known, so the *model* is contaminated even though
#: the *scenes* are fresh.  That is a robustness probe, not a confirmation, and
#: it cannot stand alone.
EVIDENCE_CLASS_BOUNDARY: Mapping[str, Mapping[str, bool]] = {
    "preregistered_sealed_confirmation": {
        "development_only": False,
        "formal_sealed_confirmation": True,
        "standalone_iclr_acceleration_claim_allowed": True,
    },
    "preregistered_independent_confirmation": {
        "development_only": False,
        "formal_sealed_confirmation": False,
        "standalone_iclr_acceleration_claim_allowed": True,
    },
    "contaminated_heldout_robustness": {
        "development_only": True,
        "formal_sealed_confirmation": False,
        "standalone_iclr_acceleration_claim_allowed": False,
    },
    "development_pilot": {
        "development_only": True,
        "formal_sealed_confirmation": False,
        "standalone_iclr_acceleration_claim_allowed": False,
    },
    "train_only_development": {
        "development_only": True,
        "formal_sealed_confirmation": False,
        "standalone_iclr_acceleration_claim_allowed": False,
    },
}

#: Which evidence classes may carry a formal acceleration claim.
#:
#: Derived from the table above so the two cannot drift: a class that forbids a
#: standalone claim cannot be quietly re-admitted here.
EVIDENCE_CLASS_ALLOWS_FORMAL_CLAIM: Mapping[str, bool] = {
    name: bool(row["standalone_iclr_acceleration_claim_allowed"])
    for name, row in EVIDENCE_CLASS_BOUNDARY.items()
}

#: Witness kinds that are genuinely outside this repository's control.
EXTERNAL_WITNESS_KINDS: tuple[str, ...] = (
    "public_preregistration",
    "timestamping_authority",
    "third_party_digest_escrow",
)


def evidence_boundary_for(evidence_class: str) -> dict[str, Any]:
    """Return the full frozen boundary an evidence class pins."""

    row = EVIDENCE_CLASS_BOUNDARY.get(str(evidence_class))
    if row is None:
        raise ValueError(f"unknown evidence class: {evidence_class!r}")
    return {"evidence_class": str(evidence_class), **dict(row)}


#: The independent verifiers this repository can actually consult.
#:
#: Empty, and honestly so.  Closing temporal priority needs a check against
#: something outside this tree -- a registration API, a timestamping
#: authority's signed token, an escrow agent's receipt -- and none is
#: integrated.  While this tuple is empty no
#: :class:`ExternalWitnessAttestation` can be promoted to a verified witness,
#: which is why :attr:`AcceleratedValidationReport.formal_preregistered_claim_available`
#: is ``False`` by construction rather than by policy.
EXTERNAL_WITNESS_VERIFIERS: tuple[str, ...] = ()

#: The only verification state an in-repository object may declare.
UNVERIFIED_WITNESS_STATE = "unverified_operator_attestation"

# The only label-specific gaps ``extract_native_failure_evidence`` may emit
# while collision evidence remains admissible.  Collision gaps make the row
# invalid in the simulator adapter; trace-level/unknown gaps must likewise not
# be laundered through an otherwise true collision mask.
_OFFROAD_ONLY_NATIVE_GAPS = frozenset(
    {
        "non_native_or_malformed_out_of_road_event",
        "ego_out_of_road_precedes_response_anchor",
    }
)


@dataclass(frozen=True)
class ExternalWitnessAttestation:
    """What an operator *says* about an external witness.  Nothing more.

    An earlier version let this object declare its own ``verification_state``.
    Setting the string ``"externally_verified"`` -- next to a
    ``checked_by_this_repository: False`` that the same object emitted --
    opened the formal claim.  That is not weak evidence, it is no evidence:
    the adversary a witness exists to defeat is exactly someone who can write
    anywhere in this tree, and they can write this string.

    So the attestation is now pure metadata.  It records what was claimed and
    by whom, so a reader can go and check; it has no path to changing any claim
    boolean.  Promotion would require a
    :class:`ExternalWitnessVerificationReceipt` issued by one of
    :data:`EXTERNAL_WITNESS_VERIFIERS`, which is empty.

    A self-signed JSON file inside this repository is explicitly not a witness,
    and neither is a URL nobody fetched.
    """

    protocol_logical_sha256: str
    witness_kind: str
    immutable_reference: str
    attested_by: str
    attested_publication_utc: str | None = None
    verification_state: str = UNVERIFIED_WITNESS_STATE

    def __post_init__(self) -> None:
        for value, label in (
            (self.protocol_logical_sha256, "protocol_logical_sha256"),
            (self.witness_kind, "witness_kind"),
            (self.immutable_reference, "immutable_reference"),
            (self.attested_by, "attested_by"),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{label} must be a non-empty string")
        if self.witness_kind not in EXTERNAL_WITNESS_KINDS:
            raise ValueError(
                f"witness_kind must be one of {list(EXTERNAL_WITNESS_KINDS)}"
            )
        reference = self.immutable_reference.strip().lower()
        if reference.startswith(("file:", "/", ".")):
            raise ValueError(
                "a local path is not an external witness; the reference must "
                "resolve outside this repository"
            )
        if self.verification_state != UNVERIFIED_WITNESS_STATE:
            raise ValueError(
                "an in-repository object cannot declare its own verification "
                f"state; the only admissible value is {UNVERIFIED_WITNESS_STATE!r}. "
                "Verification requires a receipt from an independent verifier, "
                f"and none is integrated (EXTERNAL_WITNESS_VERIFIERS is empty)."
            )

    @property
    def is_externally_verified(self) -> bool:
        """Always ``False``: nothing in this tree can establish it."""

        return False

    def closes_temporal_priority_for(
        self, binding: FrozenProtocolBinding | None
    ) -> bool:
        """Always ``False``, whatever the attestation says.

        ``binding`` is accepted so the call site reads the same as it will once
        a real verifier exists, and so a future receipt-carrying implementation
        is a change here rather than a change at every caller.
        """

        del binding
        return False

    def to_mapping(self) -> dict[str, Any]:
        return {
            "protocol_logical_sha256": self.protocol_logical_sha256,
            "witness_kind": self.witness_kind,
            "immutable_reference": self.immutable_reference,
            "attested_by": self.attested_by,
            "attested_publication_utc": self.attested_publication_utc,
            "verification_state": self.verification_state,
            "is_externally_verified": False,
            "checked_by_this_repository": False,
            "independent_verifiers_available": list(EXTERNAL_WITNESS_VERIFIERS),
            "status": (
                "recorded for human follow-up; pending independent verification "
                "of the protocol digest, the immutable external identifier, the "
                "witness timestamp and that the timestamp precedes candidate "
                "generation, attack execution and every result"
            ),
        }


#: Backwards-compatible name.  It is deliberately the *attestation* type: any
#: caller that still constructs a witness gets pure metadata, never a claim.
ExternalWitnessBinding = ExternalWitnessAttestation


@dataclass(frozen=True)
class MethodEndpoint:
    """One right-censored discovery endpoint for a frozen mode-count target."""

    target: int
    reached: bool
    right_censored_parallel_rounds: int
    right_censored_attack_rollouts: int

    def to_mapping(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "target_reached": self.reached,
            "right_censored_parallel_rounds": self.right_censored_parallel_rounds,
            "right_censored_attack_rollouts": self.right_censored_attack_rollouts,
        }


@dataclass(frozen=True)
class BlockMethodSummary:
    """One selector's terminal state on one statistical unit."""

    method: str
    attack_rollouts: int
    parallel_rounds: int
    valid_collisions: int
    distinct_collision_modes: int
    invalid_attacks: int
    offroad_attacks: int
    offroad_observed_attacks: int
    endpoints: Mapping[int, MethodEndpoint]

    def to_mapping(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "attack_rollouts": self.attack_rollouts,
            "parallel_rounds": self.parallel_rounds,
            "valid_collisions": self.valid_collisions,
            "distinct_collision_modes": self.distinct_collision_modes,
            "invalid_attacks": self.invalid_attacks,
            "offroad_attacks": self.offroad_attacks,
            "offroad_observed_attacks": self.offroad_observed_attacks,
            "endpoints": {
                str(target): endpoint.to_mapping()
                for target, endpoint in sorted(self.endpoints.items())
            },
        }


@dataclass(frozen=True)
class BlockComparison:
    """All selectors on one statistical unit, over one shared candidate pool.

    ``provenance`` is ``None`` for a block assembled by hand from report
    mappings.  Such a block is perfectly usable for arithmetic -- and the tests
    use it constantly -- but it carries no evidence about when the protocol was
    written, so it can never license a formal claim.  Only
    :func:`load_block_result`, which reads an executed block's result artifact
    and walks its chain back to the frozen protocol, produces a block with
    provenance.
    """

    block_id: str
    candidate_universe_sha256: str
    summaries: Mapping[str, BlockMethodSummary]
    provenance: ExecutionProvenance | None = None

    def to_mapping(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "candidate_universe_sha256": self.candidate_universe_sha256,
            "summaries": {
                method: summary.to_mapping()
                for method, summary in sorted(self.summaries.items())
            },
            "provenance": (
                None if self.provenance is None else self.provenance.to_mapping()
            ),
        }


@dataclass(frozen=True)
class PooledMethodSummary:
    """One selector pooled across every block."""

    method: str
    blocks: int
    attack_rollouts: int
    valid_collisions: int
    pooled_invalid_rate: float
    offroad_observed_attacks: int
    offroad_observation_complete: bool
    pooled_offroad_rate: float | None
    mean_terminal_distinct_collision_modes: float
    target_reached_blocks: Mapping[int, int]
    mean_right_censored_parallel_rounds: Mapping[int, float]
    mean_right_censored_attack_rollouts: Mapping[int, float]

    def to_mapping(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "blocks": self.blocks,
            "attack_rollouts": self.attack_rollouts,
            "valid_collisions": self.valid_collisions,
            "pooled_invalid_rate": self.pooled_invalid_rate,
            "offroad_observed_attacks": self.offroad_observed_attacks,
            "offroad_observation_complete": self.offroad_observation_complete,
            "pooled_offroad_rate": self.pooled_offroad_rate,
            "mean_terminal_distinct_collision_modes": (
                self.mean_terminal_distinct_collision_modes
            ),
            "target_reached_blocks": {
                str(key): value
                for key, value in sorted(self.target_reached_blocks.items())
            },
            "mean_right_censored_parallel_rounds": {
                str(key): value
                for key, value in sorted(
                    self.mean_right_censored_parallel_rounds.items()
                )
            },
            "mean_right_censored_attack_rollouts": {
                str(key): value
                for key, value in sorted(
                    self.mean_right_censored_attack_rollouts.items()
                )
            },
        }


@dataclass(frozen=True)
class SignTest:
    """Exact two-sided sign test over paired blocks."""

    positive_blocks: int
    negative_blocks: int
    tied_blocks: int
    exact_two_sided_p: float

    def to_mapping(self) -> dict[str, Any]:
        return {
            "positive_blocks": self.positive_blocks,
            "negative_blocks": self.negative_blocks,
            "tied_blocks": self.tied_blocks,
            "exact_two_sided_p": self.exact_two_sided_p,
        }


@dataclass(frozen=True)
class SpeedupAgainstBaseline:
    """Primary-versus-one-baseline acceleration and safety deltas.

    ``valid_collision_retention`` is ``None`` when the baseline found no valid
    collision at all.  The ratio is then undefined, not perfect: with a zero
    denominator there is no evidence that the primary selector preserved
    anything, so the retention gate must fail rather than pass vacuously.
    """

    baseline: str
    target: int
    parallel_round_speedup: float
    attack_rollout_speedup: float
    target_reached_blocks_delta: int
    terminal_modes_delta: float
    valid_collision_retention: float | None
    baseline_valid_collisions: int
    primary_valid_collisions: int
    invalid_rate_delta_pp: float
    offroad_rate_delta_pp: float | None
    baseline_offroad_observed_attacks: int
    primary_offroad_observed_attacks: int
    parallel_round_sign_test: SignTest
    attack_rollout_sign_test: SignTest

    @property
    def collision_retention_identifiable(self) -> bool:
        return self.valid_collision_retention is not None

    @property
    def offroad_rate_identifiable(self) -> bool:
        """Whether both methods observed off-road status on every valid attack.

        A rate over only the convenient observed subset is descriptive but is
        not a non-inferiority test: missingness can differ by selector.  The
        frozen off-road safety gate therefore opens only when both pooled rates
        cover every non-invalid attack.
        """

        return self.offroad_rate_delta_pp is not None

    def to_mapping(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline,
            "target": self.target,
            "parallel_round_speedup": self.parallel_round_speedup,
            "attack_rollout_speedup": self.attack_rollout_speedup,
            "target_reached_blocks_delta": self.target_reached_blocks_delta,
            "terminal_modes_delta": self.terminal_modes_delta,
            "valid_collision_retention": self.valid_collision_retention,
            "collision_retention_identifiable": self.collision_retention_identifiable,
            "baseline_valid_collisions": self.baseline_valid_collisions,
            "primary_valid_collisions": self.primary_valid_collisions,
            "invalid_rate_delta_pp": self.invalid_rate_delta_pp,
            "offroad_rate_delta_pp": self.offroad_rate_delta_pp,
            "offroad_rate_identifiable": self.offroad_rate_identifiable,
            "baseline_offroad_observed_attacks": (
                self.baseline_offroad_observed_attacks
            ),
            "primary_offroad_observed_attacks": (
                self.primary_offroad_observed_attacks
            ),
            "parallel_round_sign_test": self.parallel_round_sign_test.to_mapping(),
            "attack_rollout_sign_test": self.attack_rollout_sign_test.to_mapping(),
        }


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value <= 0:
        raise ValueError(f"{label} must be positive")
    return int(value)


@dataclass(frozen=True)
class ConfirmationGate:
    """Numeric margins that must be frozen before any outcome is observed.

    A gate supplied after results exist is not a gate.  Callers are expected to
    build this from a frozen protocol -- see :func:`load_frozen_gate` -- which is
    why no margin has a permissive default and ``posthoc_relaxation_allowed`` is
    always ``False``.

    ``minimum_blocks``, ``minimum_baseline_valid_collisions`` and
    ``significance_alpha`` are evidence-sufficiency margins rather than numeric
    ones: they do not enter :meth:`evaluate`, they gate the *claim*.  They live
    here because they must be frozen at the same moment and by the same protocol
    as the numeric margins.
    """

    primary_baseline: str
    primary_target: int
    parallel_round_speedup_minimum_exclusive: float
    attack_rollout_speedup_minimum_exclusive: float
    target_reached_blocks_minimum_delta: int
    collision_retention_minimum: float
    invalid_rate_delta_maximum_pp: float
    offroad_rate_delta_maximum_pp: float
    minimum_blocks: int
    minimum_baseline_valid_collisions: int
    significance_alpha: float
    posthoc_relaxation_allowed: bool = False

    def __post_init__(self) -> None:
        if self.posthoc_relaxation_allowed:
            raise ValueError("post-hoc margin relaxation is never admissible")
        if not isinstance(self.primary_baseline, str) or not self.primary_baseline:
            raise ValueError("primary_baseline must be a non-empty method name")
        _positive_int(self.primary_target, "primary_target")
        _positive_int(self.minimum_blocks, "minimum_blocks")
        _positive_int(
            self.minimum_baseline_valid_collisions,
            "minimum_baseline_valid_collisions",
        )
        if isinstance(self.target_reached_blocks_minimum_delta, bool) or not isinstance(
            self.target_reached_blocks_minimum_delta, int
        ):
            raise TypeError("target_reached_blocks_minimum_delta must be an integer")
        for value, label in (
            (
                self.parallel_round_speedup_minimum_exclusive,
                "parallel_round_speedup_minimum_exclusive",
            ),
            (
                self.attack_rollout_speedup_minimum_exclusive,
                "attack_rollout_speedup_minimum_exclusive",
            ),
            (self.collision_retention_minimum, "collision_retention_minimum"),
            (self.invalid_rate_delta_maximum_pp, "invalid_rate_delta_maximum_pp"),
            (self.offroad_rate_delta_maximum_pp, "offroad_rate_delta_maximum_pp"),
            (self.significance_alpha, "significance_alpha"),
        ):
            if not math.isfinite(float(value)):
                raise ValueError(f"{label} must be finite")
        # A non-positive speedup threshold would accept a slowdown as a speedup.
        if float(self.parallel_round_speedup_minimum_exclusive) <= 0.0:
            raise ValueError(
                "parallel_round_speedup_minimum_exclusive must be positive"
            )
        if float(self.attack_rollout_speedup_minimum_exclusive) <= 0.0:
            raise ValueError(
                "attack_rollout_speedup_minimum_exclusive must be positive"
            )
        if not 0.0 <= float(self.collision_retention_minimum) <= 1.0:
            raise ValueError("collision_retention_minimum must lie in [0, 1]")
        if not 0.0 < float(self.significance_alpha) < 1.0:
            raise ValueError("significance_alpha must lie in (0, 1)")

    @property
    def identity_sha256(self) -> str:
        """Digest of the frozen margins, used to bind a gate to its protocol."""

        return canonical_sha256(self.to_mapping())

    def evaluate(self, speedup: SpeedupAgainstBaseline) -> dict[str, bool]:
        """Check one comparison row against the frozen *numeric* margins."""

        retention = speedup.valid_collision_retention
        return {
            "parallel_round_speedup": (
                speedup.parallel_round_speedup
                > self.parallel_round_speedup_minimum_exclusive
            ),
            "attack_rollout_speedup": (
                speedup.attack_rollout_speedup
                > self.attack_rollout_speedup_minimum_exclusive
            ),
            "target_reached_blocks": (
                speedup.target_reached_blocks_delta
                >= self.target_reached_blocks_minimum_delta
            ),
            # An unidentifiable retention fails: a zero-denominator ratio is not
            # evidence that nothing was lost.
            "collision_retention": (
                retention is not None and retention >= self.collision_retention_minimum
            ),
            "invalid_rate": (
                speedup.invalid_rate_delta_pp <= self.invalid_rate_delta_maximum_pp
            ),
            "offroad_rate": (
                speedup.offroad_rate_delta_pp is not None
                and speedup.offroad_rate_delta_pp
                <= self.offroad_rate_delta_maximum_pp
            ),
        }

    @classmethod
    def from_protocol_mapping(cls, value: Mapping[str, Any]) -> ConfirmationGate:
        """Build a gate from a frozen protocol's ``confirmation_gate`` block."""

        if bool(value.get("posthoc_margin_relaxation_allowed", False)):
            raise ValueError("post-hoc margin relaxation is never admissible")
        return cls(
            primary_baseline=str(value["primary_baseline"]),
            primary_target=int(value["primary_target"]),
            parallel_round_speedup_minimum_exclusive=float(
                value["parallel_round_speedup_minimum_exclusive"]
            ),
            attack_rollout_speedup_minimum_exclusive=float(
                value["attack_rollout_speedup_minimum_exclusive"]
            ),
            target_reached_blocks_minimum_delta=int(
                value["target_reached_blocks_minimum_delta"]
            ),
            collision_retention_minimum=float(value["collision_retention_minimum"]),
            invalid_rate_delta_maximum_pp=float(
                value["invalid_rate_delta_maximum_pp"]
            ),
            offroad_rate_delta_maximum_pp=float(
                value["offroad_rate_delta_maximum_pp"]
            ),
            minimum_blocks=int(value["minimum_blocks"]),
            minimum_baseline_valid_collisions=int(
                value["minimum_baseline_valid_collisions"]
            ),
            significance_alpha=float(value["significance_alpha"]),
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "primary_baseline": self.primary_baseline,
            "primary_target": self.primary_target,
            "parallel_round_speedup_minimum_exclusive": (
                self.parallel_round_speedup_minimum_exclusive
            ),
            "attack_rollout_speedup_minimum_exclusive": (
                self.attack_rollout_speedup_minimum_exclusive
            ),
            "target_reached_blocks_minimum_delta": (
                self.target_reached_blocks_minimum_delta
            ),
            "collision_retention_minimum": self.collision_retention_minimum,
            "invalid_rate_delta_maximum_pp": self.invalid_rate_delta_maximum_pp,
            "offroad_rate_delta_maximum_pp": self.offroad_rate_delta_maximum_pp,
            "minimum_blocks": self.minimum_blocks,
            "minimum_baseline_valid_collisions": (
                self.minimum_baseline_valid_collisions
            ),
            "significance_alpha": self.significance_alpha,
            "posthoc_margin_relaxation_allowed": False,
        }


@dataclass(frozen=True)
class BindingVerification:
    """Outcome of re-deriving a gate from the protocol file it claims to come from."""

    verified: bool
    checks: Mapping[str, bool]
    failures: tuple[str, ...]

    def to_mapping(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "checks": dict(sorted(self.checks.items())),
            "failures": list(self.failures),
        }


@dataclass(frozen=True)
class FrozenProtocolBinding:
    """Bind a gate to the on-disk protocol that froze it.

    Without this, "the gate was frozen before the outcomes" is an unverifiable
    assertion: any caller could construct a :class:`ConfirmationGate` after
    seeing the results and pass it in.  Verification re-reads the protocol file,
    recomputes both its file digest and its logical digest, re-derives the gate
    from its ``confirmation_gate`` block, and compares the gate identity.  A
    binding that fails any of these licenses nothing; the numeric ratios are
    still reported.
    """

    protocol_path: str
    protocol_file_sha256: str
    protocol_logical_sha256: str
    gate_identity_sha256: str
    evidence_class: str

    def __post_init__(self) -> None:
        for value, label in (
            (self.protocol_path, "protocol_path"),
            (self.protocol_file_sha256, "protocol_file_sha256"),
            (self.protocol_logical_sha256, "protocol_logical_sha256"),
            (self.gate_identity_sha256, "gate_identity_sha256"),
            (self.evidence_class, "evidence_class"),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{label} must be a non-empty string")

    @property
    def allows_formal_claim(self) -> bool:
        return bool(EVIDENCE_CLASS_ALLOWS_FORMAL_CLAIM.get(self.evidence_class, False))

    def verify(self, gate: ConfirmationGate) -> BindingVerification:
        """Re-derive every bound quantity from disk.  Never raises."""

        checks: dict[str, bool] = {
            "protocol_file_readable": False,
            "protocol_file_sha256": False,
            "protocol_logical_sha256": False,
            "protocol_declares_its_logical_sha256": False,
            "evidence_class_matches_protocol": False,
            "evidence_class_known": self.evidence_class
            in EVIDENCE_CLASS_ALLOWS_FORMAL_CLAIM,
            "gate_reproduced_from_protocol": False,
            "gate_identity_sha256": False,
            "posthoc_relaxation_refused": False,
        }
        try:
            path = Path(self.protocol_path).expanduser()
            payload = json.loads(path.read_text(encoding="utf-8"))
            checks["protocol_file_readable"] = isinstance(payload, dict)
            checks["protocol_file_sha256"] = (
                file_sha256(path) == self.protocol_file_sha256
            )
        except (OSError, ValueError):
            return BindingVerification(
                verified=False,
                checks=checks,
                failures=tuple(sorted(key for key, ok in checks.items() if not ok)),
            )
        if not checks["protocol_file_readable"]:
            return BindingVerification(
                verified=False,
                checks=checks,
                failures=tuple(sorted(key for key, ok in checks.items() if not ok)),
            )
        unsigned = dict(payload)
        declared = unsigned.pop("logical_sha256", None)
        try:
            recomputed = canonical_sha256(unsigned)
        except ValueError:
            recomputed = None
        checks["protocol_declares_its_logical_sha256"] = (
            isinstance(declared, str) and declared == recomputed
        )
        checks["protocol_logical_sha256"] = declared == self.protocol_logical_sha256
        checks["evidence_class_matches_protocol"] = (
            str(payload.get("evidence_class", "")) == self.evidence_class
        )
        block = payload.get("confirmation_gate")
        if isinstance(block, Mapping):
            checks["posthoc_relaxation_refused"] = (
                bool(block.get("posthoc_margin_relaxation_allowed", False)) is False
            )
            try:
                rebuilt = ConfirmationGate.from_protocol_mapping(block)
            except (KeyError, TypeError, ValueError):
                rebuilt = None
            if rebuilt is not None:
                checks["gate_reproduced_from_protocol"] = rebuilt == gate
                checks["gate_identity_sha256"] = (
                    rebuilt.identity_sha256 == self.gate_identity_sha256
                    and gate.identity_sha256 == self.gate_identity_sha256
                )
        failures = tuple(sorted(key for key, ok in checks.items() if not ok))
        return BindingVerification(
            verified=not failures, checks=checks, failures=failures
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "protocol_path": self.protocol_path,
            "protocol_file_sha256": self.protocol_file_sha256,
            "protocol_logical_sha256": self.protocol_logical_sha256,
            "gate_identity_sha256": self.gate_identity_sha256,
            "evidence_class": self.evidence_class,
            "evidence_class_allows_formal_claim": self.allows_formal_claim,
        }


def load_frozen_gate(
    protocol_path: Path | str,
) -> tuple[ConfirmationGate, FrozenProtocolBinding]:
    """Read a protocol and return its gate together with a live binding.

    This establishes *protocol integrity* only: the gate's values come from the
    file and the file agrees with its own digest.  It says nothing about when
    the file was written, because a protocol authored after the outcomes is
    equally self-consistent.  Ordering evidence comes from
    :func:`load_block_result`, which walks each result's commitment chain back
    to this protocol; without it :func:`compare` keeps the claim closed.
    """

    path = Path(protocol_path).expanduser()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"frozen protocol is not a JSON object: {path}")
    unsigned = dict(payload)
    declared = unsigned.pop("logical_sha256", None)
    if not isinstance(declared, str) or declared != canonical_sha256(unsigned):
        raise ValueError(f"frozen protocol does not carry its own logical digest: {path}")
    block = payload.get("confirmation_gate")
    if not isinstance(block, Mapping):
        raise TypeError(f"frozen protocol has no confirmation_gate block: {path}")
    evidence_class = str(payload.get("evidence_class", ""))
    if evidence_class not in EVIDENCE_CLASS_ALLOWS_FORMAL_CLAIM:
        raise ValueError(
            f"frozen protocol declares an unknown evidence class: {evidence_class!r}"
        )
    gate = ConfirmationGate.from_protocol_mapping(block)
    binding = FrozenProtocolBinding(
        protocol_path=str(path),
        protocol_file_sha256=file_sha256(path),
        protocol_logical_sha256=declared,
        gate_identity_sha256=gate.identity_sha256,
        evidence_class=evidence_class,
    )
    return gate, binding


@dataclass(frozen=True)
class ExecutionProvenance:
    """One executed block's chain back to the protocol that authorized it.

    Read from the block's result artifact, then checked link by link against the
    files each link names.  ``chain_checks`` records every individual test so a
    failure says which link broke rather than only that something did.
    """

    block_id: int
    generation_seed: int
    protocol_path: str
    protocol_file_sha256: str
    protocol_logical_sha256: str
    commitment_path: str
    commitment_file_sha256: str
    commitment_logical_sha256: str
    authorization_path: str
    authorization_file_sha256: str
    authorization_logical_sha256: str
    authorization_id: str
    candidate_pool_manifest_path: str
    candidate_pool_manifest_file_sha256: str
    candidate_pool_states_path: str
    candidate_pool_states_file_sha256: str
    candidate_pool_sha256: str
    candidate_count: int
    candidate_universe_sha256: str
    started_marker_path: str
    started_marker_file_sha256: str
    started_marker_logical_sha256: str
    result_path: str
    result_file_sha256: str
    result_logical_sha256: str
    planner_identity_logical_sha256: str
    world_model_checkpoint_sha256: str
    planner_checkpoint_sha256: str
    dataset_identity_sha256: str
    evidence_class: str
    scene_ids: tuple[str, ...]
    selection_methods: tuple[str, ...]
    exact_attack_rollouts_per_method: int
    chain_checks: Mapping[str, bool]

    @property
    def chain_verified(self) -> bool:
        return bool(self.chain_checks) and all(self.chain_checks.values())

    @property
    def chain_failures(self) -> tuple[str, ...]:
        return tuple(sorted(key for key, ok in self.chain_checks.items() if not ok))

    def to_mapping(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "generation_seed": self.generation_seed,
            "protocol_path": self.protocol_path,
            "protocol_file_sha256": self.protocol_file_sha256,
            "protocol_logical_sha256": self.protocol_logical_sha256,
            "commitment_path": self.commitment_path,
            "commitment_file_sha256": self.commitment_file_sha256,
            "commitment_logical_sha256": self.commitment_logical_sha256,
            "authorization_path": self.authorization_path,
            "authorization_file_sha256": self.authorization_file_sha256,
            "authorization_logical_sha256": self.authorization_logical_sha256,
            "authorization_id": self.authorization_id,
            "candidate_pool_manifest_path": self.candidate_pool_manifest_path,
            "candidate_pool_manifest_file_sha256": (
                self.candidate_pool_manifest_file_sha256
            ),
            "candidate_pool_states_path": self.candidate_pool_states_path,
            "candidate_pool_states_file_sha256": (
                self.candidate_pool_states_file_sha256
            ),
            "candidate_pool_sha256": self.candidate_pool_sha256,
            "candidate_count": self.candidate_count,
            "candidate_universe_sha256": self.candidate_universe_sha256,
            "started_marker_path": self.started_marker_path,
            "started_marker_file_sha256": self.started_marker_file_sha256,
            "started_marker_logical_sha256": self.started_marker_logical_sha256,
            "result_path": self.result_path,
            "result_file_sha256": self.result_file_sha256,
            "result_logical_sha256": self.result_logical_sha256,
            "planner_identity_logical_sha256": self.planner_identity_logical_sha256,
            "world_model_checkpoint_sha256": self.world_model_checkpoint_sha256,
            "planner_checkpoint_sha256": self.planner_checkpoint_sha256,
            "dataset_identity_sha256": self.dataset_identity_sha256,
            "evidence_class": self.evidence_class,
            "scene_ids": list(self.scene_ids),
            "selection_methods": list(self.selection_methods),
            "exact_attack_rollouts_per_method": (
                self.exact_attack_rollouts_per_method
            ),
            "chain_checks": dict(sorted(self.chain_checks.items())),
            "chain_verified": self.chain_verified,
            "chain_failures": list(self.chain_failures),
        }


@dataclass(frozen=True)
class CommitmentChainVerification:
    """Whether every compared block came out of one pre-frozen protocol."""

    verified: bool
    checks: Mapping[str, bool]
    failures: tuple[str, ...]
    blocks_with_provenance: int
    blocks_total: int

    def to_mapping(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "checks": dict(sorted(self.checks.items())),
            "failures": list(self.failures),
            "blocks_with_provenance": self.blocks_with_provenance,
            "blocks_total": self.blocks_total,
            "proves": (
                "each result names a STARTED marker that names the commitment, "
                "the candidate pool and the protocol; every digest recomputes"
            ),
            "does_not_prove": (
                "time order against an operator who could rewrite the whole "
                "self-signed chain -- the execution journal included, since its "
                "hash-chain tip is not independently anchored; that needs an "
                "external immutable witness for the protocol and independent "
                "archival of the post-execution digests"
            ),
        }


def _resolve(root: Path, value: str) -> Path:
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (root / path)


def _self_signed(payload: Mapping[str, Any]) -> tuple[bool, str | None]:
    """Return whether ``payload`` carries a reproducible logical digest."""

    unsigned = {key: value for key, value in payload.items() if key != "logical_sha256"}
    declared = payload.get("logical_sha256")
    try:
        recomputed = canonical_sha256(unsigned)
    except ValueError:
        return False, None
    return (isinstance(declared, str) and declared == recomputed), (
        declared if isinstance(declared, str) else None
    )


def _read_json(path: Path) -> Mapping[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _as_int(value: Any) -> int | None:
    """Return a genuine integer, or ``None`` -- ``True`` is not ``1`` here."""

    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _native_failure_masks(
    row: Mapping[str, Any],
) -> tuple[tuple[bool, ...], tuple[bool, ...]] | None:
    """Return attacked/control label observability when explicitly recorded.

    The order is part of the evidence contract.  Accepting a bare mask without
    its frozen label order would make index 1 mean whatever a rewritten report
    wanted it to mean.  Values must be genuine booleans: JSON ``0``/``1`` is
    not accepted as evidence metadata.
    """

    metadata = row.get("metadata")
    if not isinstance(metadata, Mapping):
        return None
    if tuple(metadata.get("native_failure_label_order") or ()) != tuple(
        PHASE2_FAILURE_TYPES
    ):
        return None
    attacked = metadata.get("native_failure_label_mask")
    control = metadata.get("matched_control_failure_label_mask")
    if not isinstance(attacked, (list, tuple)) or not isinstance(
        control, (list, tuple)
    ):
        return None
    if len(attacked) != len(PHASE2_FAILURE_TYPES) or len(control) != len(
        PHASE2_FAILURE_TYPES
    ):
        return None
    if any(not isinstance(value, bool) for value in (*attacked, *control)):
        return None
    return tuple(attacked), tuple(control)


def _offroad_label_observed(row: Mapping[str, Any]) -> bool:
    """Whether this valid row can enter an off-road-rate denominator.

    Hand-assembled arithmetic-only reports predate native masks, so they keep
    their legacy meaning.  A provenance-bearing v36 result is separately
    required to carry explicit masks on every row by
    :func:`_check_rows_against_pool`.
    """

    if bool(row.get("invalid_attack")):
        return False
    masks = _native_failure_masks(row)
    if masks is None:
        return True
    attacked, _ = masks
    return bool(attacked[1])


def _string_sequence(value: Any, *, exact_length: int | None = None) -> bool:
    if not isinstance(value, (list, tuple)):
        return False
    if exact_length is not None and len(value) != exact_length:
        return False
    return all(isinstance(item, str) and bool(item) for item in value)


def _lower_sha256_or_none(value: Any) -> bool:
    return value is None or (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _admissible_native_gaps_are_label_scoped(row: Mapping[str, Any]) -> bool:
    metadata = row.get("metadata")
    masks = _native_failure_masks(row)
    if not isinstance(metadata, Mapping) or masks is None:
        return False
    attacked, control = masks
    attacked_gaps = set(metadata.get("native_failure_gap_reasons") or ())
    control_gaps = set(metadata.get("matched_control_failure_gap_reasons") or ())
    if not attacked_gaps <= _OFFROAD_ONLY_NATIVE_GAPS:
        return False
    if not control_gaps <= _OFFROAD_ONLY_NATIVE_GAPS:
        return False
    return (not attacked_gaps or not attacked[1]) and (
        not control_gaps or not control[1]
    )


def _rebuilt_terminal_statistics(report: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute a report's headline numbers from its own per-attack rows.

    The summary fields are what the comparison consumes, so trusting them is
    trusting an editable summary of the evidence rather than the evidence.

    ``rollouts_to_mode_count`` is rebuilt here too, and it is not a summary
    statistic like the others: the attack-rollout speedup *is* the ratio of
    those endpoints.  Leaving it unchecked meant the one number the whole block
    exists to measure was taken on the artifact's word while its supporting
    rows were re-derived around it.

    ``rows_are_internally_consistent`` re-applies the invariant
    :class:`~worldflowtest.validation_api.VerifiedAttackResult` enforces at
    construction -- only a valid collision may carry a semantic mode, and a
    valid collision must carry one.  A hand-written row marked as both a
    collision and an invalid attack would otherwise inflate the collision
    retention that the safety gate is built on.
    """

    rows = [row for row in (report.get("verified_results") or [])]
    counts: dict[int, int] = {}
    first_reached: dict[int, int] = {}
    consistent = bool(rows)
    invalid_attacks = 0
    offroad = 0
    offroad_observed = 0
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            consistent = False
            continue
        invalid = bool(row.get("invalid_attack"))
        invalid_attacks += invalid
        offroad += bool(row.get("offroad"))
        offroad_observed += _offroad_label_observed(row)
        valid = bool(row.get("collision")) and not invalid
        mode = _as_int(row.get("semantic_mode"))
        if valid and mode is None:
            consistent = False
        if not valid and row.get("semantic_mode") is not None:
            consistent = False
        if valid and mode is not None:
            before = len(counts)
            counts[mode] = counts.get(mode, 0) + 1
            if len(counts) > before:
                first_reached[len(counts)] = index
    return {
        "attack_rollouts": len(rows),
        "rows_are_internally_consistent": consistent,
        "distinct_collision_modes": tuple(sorted(counts)),
        "collision_mode_counts": {str(key): counts[key] for key in sorted(counts)},
        "valid_collisions": sum(counts.values()),
        "invalid_attacks": invalid_attacks,
        "offroad": offroad,
        "offroad_observed": offroad_observed,
        "rollouts_to_mode_count": {
            str(key): value for key, value in sorted(first_reached.items())
        },
    }


def _rebuilt_discovery_curve(report: Mapping[str, Any]) -> dict[str, Any] | None:
    """Replay a report's per-round curve against its rows.

    ``parallel_rounds`` and ``rounds_to_mode_count`` cannot be derived from the
    attack rows alone -- a row does not record which batch executed it -- but
    the report carries the round-by-round ``discovery_curve`` the validator
    appended as it went.  Replaying that curve against the rows recovers both:
    every round must name its own position, consume a strictly growing prefix
    of the rows, end exactly at the last row, and report precisely the
    statistics that prefix produces.

    Returns ``None`` for any curve that does not replay, so the caller records
    a failed check rather than substituting a plausible number.
    """

    rows = [row for row in (report.get("verified_results") or [])]
    curve = [row for row in (report.get("discovery_curve") or [])]
    if not rows or not curve:
        return None
    consumed = 0
    rounds_to: dict[int, int] = {}
    for position, entry in enumerate(curve, start=1):
        if not isinstance(entry, Mapping):
            return None
        if _as_int(entry.get("parallel_round")) != position:
            return None
        cumulative = _as_int(entry.get("attack_rollouts"))
        if cumulative is None or cumulative <= consumed or cumulative > len(rows):
            return None
        prefix = _rebuilt_terminal_statistics({"verified_results": rows[:cumulative]})
        if not prefix["rows_are_internally_consistent"]:
            return None
        reached = len(prefix["distinct_collision_modes"])
        if (
            _as_int(entry.get("distinct_collision_modes")) != reached
            or _as_int(entry.get("valid_collisions")) != prefix["valid_collisions"]
            or _as_int(entry.get("invalid_attacks")) != prefix["invalid_attacks"]
        ):
            return None
        for target in range(len(rounds_to) + 1, reached + 1):
            rounds_to[target] = position
        consumed = cumulative
    # A curve that stops short of the rows describes a different execution.
    if consumed != len(rows):
        return None
    return {
        "parallel_rounds": len(curve),
        "rounds_to_mode_count": {
            str(key): value for key, value in sorted(rounds_to.items())
        },
    }


def _string_keyed_ints(value: Any) -> dict[str, int] | None:
    """Normalize a declared ``{target: endpoint}`` mapping, or refuse it."""

    if not isinstance(value, Mapping):
        return None
    rebuilt: dict[str, int] = {}
    for key, item in value.items():
        number = _as_int(item)
        if number is None:
            return None
        rebuilt[str(key)] = number
    return rebuilt


def _maximum_row_drift(report: Mapping[str, Any]) -> float | None:
    """Rebuild one method's worst replay-anchor drift from every row.

    ``None`` when any row cannot supply a finite drift, so a missing value
    fails the comparison rather than quietly lowering the maximum.
    """

    drifts: list[float] = []
    for row in report.get("verified_results") or []:
        if not isinstance(row, Mapping) or not isinstance(row.get("metadata"), Mapping):
            return None
        value = _finite(row["metadata"].get("replay_anchor_max_abs_drift"))
        if value is None:
            return None
        drifts.append(value)
    return max(drifts) if drifts else None


def _scene_index_by_id(payload: Mapping[str, Any]) -> dict[str, int] | None:
    """Rebuild the exact scene selection the dataset identity was taken over."""

    selection: dict[str, int] = {}
    for row in payload.get("scenes_in_frozen_order") or []:
        if not isinstance(row, Mapping):
            return None
        scene_id = row.get("scene_id")
        view_index = row.get("view_index")
        if not isinstance(scene_id, str) or not scene_id:
            return None
        if isinstance(view_index, bool) or not isinstance(view_index, int):
            return None
        if view_index < 0 or scene_id in selection:
            return None
        selection[scene_id] = view_index
    if not selection or len(set(selection.values())) != len(selection):
        return None
    return selection


def _check_result_internals(
    payload: Mapping[str, Any],
    reports: Mapping[str, Any],
    *,
    result_schema: str,
    methods: tuple[str, ...],
    scene_ids: tuple[str, ...],
    universe_sha: str,
    exact_attacks: int,
    block_id: int,
) -> tuple[dict[str, bool], str | None]:
    """Check the result against itself before believing anything it cites."""

    checks: dict[str, bool] = {}
    checks["result_schema_matches"] = payload.get("schema") == result_schema
    signed, logical = _self_signed(payload)
    checks["result_declares_its_logical_sha256"] = signed
    checks["result_scene_ids_are_unique"] = bool(scene_ids) and len(
        set(scene_ids)
    ) == len(scene_ids)
    checks["result_methods_are_unique"] = bool(methods) and len(set(methods)) == len(
        methods
    )
    # Neither a missing method nor a smuggled extra one may pass.
    checks["result_reports_cover_exactly_the_declared_methods"] = set(
        reports
    ) == set(methods)
    rows = [reports[method] for method in methods if method in reports]
    checks["result_reports_share_the_recorded_candidate_universe"] = bool(rows) and all(
        str(row.get("candidate_universe_sha256")) == universe_sha for row in rows
    )
    checks["result_reports_spend_exactly_the_frozen_budget"] = bool(rows) and all(
        int(row.get("attack_rollouts", -1)) == exact_attacks for row in rows
    )
    counts = payload.get("attack_rollouts_by_method") or {}
    checks["result_attack_counts_match_the_reports"] = set(counts) == set(
        methods
    ) and all(
        int(counts.get(method, -1)) == int(reports[method].get("attack_rollouts", -2))
        for method in methods
        if method in reports
    )
    checks["result_attack_counts_are_exact"] = bool(methods) and all(
        int(counts.get(method, -1)) == exact_attacks for method in methods
    )
    checks["result_reports_share_one_planner_identity"] = (
        len({str(row.get("planner_identity")) for row in rows}) == 1 if rows else False
    )
    checks["result_reports_share_one_dataset_identity"] = (
        len({str(row.get("dataset_identity")) for row in rows}) == 1 if rows else False
    )
    # Each report must announce the selector it was actually run under.  Without
    # this, one method's numbers can be filed under another's name.
    checks["result_reports_declare_their_own_selection_method"] = bool(methods) and all(
        str(reports[method].get("selection_method")) == method
        for method in methods
        if method in reports
    )

    identity = payload.get("planner_identity") or {}
    planner_logical = str(identity.get("logical_sha256", ""))
    planner_name = str(identity.get("planner_name", ""))
    # Exact equality, not containment: a foreign planner whose identity string
    # merely embeds the right digest is still a foreign planner.
    expected_planner = f"{planner_name}:{planner_logical}"
    checks["result_planner_identity_matches_the_reports"] = (
        bool(planner_logical)
        and bool(planner_name)
        and bool(rows)
        and all(str(row.get("planner_identity")) == expected_planner for row in rows)
    )

    selection = _scene_index_by_id(payload)
    checks["result_scene_table_is_well_formed"] = selection is not None and tuple(
        selection
    ) == scene_ids
    manifest_sha = str(payload.get("runtime_view_manifest_sha256", ""))
    if selection is None or not manifest_sha:
        checks["result_dataset_identity_rebuilds_from_the_scene_table"] = False
    else:
        expected_dataset = runtime_view_identity(
            view_manifest_sha256=manifest_sha, scene_index_by_id=selection
        )
        checks["result_dataset_identity_rebuilds_from_the_scene_table"] = bool(
            rows
        ) and all(str(row.get("dataset_identity")) == expected_dataset for row in rows)

    declared_version = str(payload.get("world_model_version", ""))
    checks["result_reports_share_one_model_version"] = (
        len({str(row.get("model_version")) for row in rows}) == 1 if rows else False
    )
    checks["result_model_version_matches_the_reports"] = bool(
        declared_version
    ) and all(str(row.get("model_version")) == declared_version for row in rows)

    charged = payload.get("scientific_nominal_probe_rollouts_charged_per_method")
    checks["result_reports_share_the_charged_nominal_probes"] = (
        isinstance(charged, int)
        and not isinstance(charged, bool)
        and bool(rows)
        and all(int(row.get("nominal_probe_rollouts", -1)) == charged for row in rows)
    )

    checks["result_reports_have_one_row_per_attack"] = bool(rows) and all(
        len(list(row.get("verified_results") or [])) == int(row.get("attack_rollouts", -1))
        for row in rows
    )
    checks["result_reports_never_claim_a_speedup"] = bool(rows) and all(
        bool(row.get("speedup_claim_available", False)) is False for row in rows
    )

    # Every number the comparison consumes is re-derived from the per-attack
    # rows the same report carries.  Recomputing the mode histogram while
    # trusting the endpoints would have left the speedup itself -- the ratio of
    # those endpoints -- as the one editable field in the artifact.
    rebuilt = [_rebuilt_terminal_statistics(row) for row in rows]
    curves = [_rebuilt_discovery_curve(row) for row in rows]
    checks["result_report_rows_are_internally_consistent"] = bool(rebuilt) and all(
        row["rows_are_internally_consistent"] for row in rebuilt
    )
    checks["result_report_statistics_rebuild_from_their_rows"] = bool(rows) and all(
        stats["distinct_collision_modes"]
        == tuple(int(value) for value in row.get("distinct_collision_modes") or ())
        and stats["collision_mode_counts"]
        == {str(k): int(v) for k, v in (row.get("collision_mode_counts") or {}).items()}
        for row, stats in zip(rows, rebuilt)
    )
    checks["result_report_rollout_endpoints_rebuild_from_their_rows"] = bool(
        rows
    ) and all(
        _string_keyed_ints(row.get("rollouts_to_mode_count"))
        == stats["rollouts_to_mode_count"]
        for row, stats in zip(rows, rebuilt)
    )
    checks["result_report_discovery_curve_replays_its_rows"] = bool(curves) and all(
        curve is not None for curve in curves
    )
    checks["result_report_parallel_rounds_match_their_discovery_curve"] = bool(
        curves
    ) and all(
        curve is not None
        and _as_int(row.get("parallel_rounds")) == curve["parallel_rounds"]
        for row, curve in zip(rows, curves)
    )
    checks["result_report_round_endpoints_rebuild_from_their_curve"] = bool(
        curves
    ) and all(
        curve is not None
        and _string_keyed_ints(row.get("rounds_to_mode_count"))
        == curve["rounds_to_mode_count"]
        for row, curve in zip(rows, curves)
    )

    total = payload.get("native_attack_rollouts")
    marker_rollouts = (payload.get("started_marker") or {}).get(
        "attack_rollouts_through_guard"
    )
    marker_batches = (payload.get("started_marker") or {}).get("attack_batches")
    checks["result_native_attack_total_is_consistent"] = (
        isinstance(total, int)
        and not isinstance(total, bool)
        and bool(methods)
        and total == sum(int(counts.get(method, 0)) for method in methods)
        and total == exact_attacks * len(methods)
    )
    # The guard is the only thing that could have executed an attack, so its own
    # tally has to agree with the totals the artifact reports.
    checks["result_guard_rollout_count_matches"] = (
        isinstance(marker_rollouts, int)
        and not isinstance(marker_rollouts, bool)
        and isinstance(total, int)
        and not isinstance(total, bool)
        and marker_rollouts == total
    )
    batches = _as_int(marker_batches)
    guard_rollouts = _as_int(total)
    checks["result_guard_batch_count_is_positive"] = (
        batches is not None and batches > 0
    )
    # One batch executes at least one rollout, so more batches than rollouts
    # describes an execution that cannot have happened.
    checks["result_guard_batch_count_does_not_exceed_the_rollouts"] = (
        batches is not None and guard_rollouts is not None and batches <= guard_rollouts
    )
    generations = payload.get("candidate_pool_generations")
    checks["result_generated_no_candidate_pool"] = (
        isinstance(generations, int)
        and not isinstance(generations, bool)
        and generations == 0
    )

    # The nominal probes are charged to every method's budget, so an inflated
    # charge silently changes what "the exact budget" meant.  The physically
    # executed count, the per-method charge and the budget plan the block ran
    # under must all be the same number.
    physical = _as_int(payload.get("physical_nominal_probe_rollouts"))
    checks["result_nominal_probe_charge_matches_the_executed_probes"] = (
        physical is not None and _as_int(charged) == physical and physical >= 0
    )
    # The runner publishes a per-method drift maximum.  It is a summary of the
    # rows, so it is rebuilt from them rather than read.
    declared_drift = payload.get("maximum_replay_anchor_drift_by_method")
    checks["result_replay_drift_summary_rebuilds_from_the_rows"] = (
        isinstance(declared_drift, Mapping)
        and set(declared_drift) == set(methods)
        and all(
            _finite(declared_drift.get(method)) is not None
            and _finite(declared_drift[method])
            == _maximum_row_drift(reports[method])
            for method in methods
            if method in reports
        )
    )

    plan = payload.get("budget_plan")
    preflight_plan = payload.get("preflight_budget_plan")
    checks["result_budget_plan_matches_the_frozen_budget"] = (
        isinstance(plan, Mapping)
        and isinstance(preflight_plan, Mapping)
        and dict(plan) == dict(preflight_plan)
        and _as_int(plan.get("nominal_probe_rollouts")) == physical
        and _as_int(plan.get("frozen_attack_rollouts_per_method")) == exact_attacks
        and _as_int(plan.get("block_id")) == block_id
        and plan.get("native_attacks_authorized") is True
    )
    return checks, logical


def _check_protocol_link(
    protocol: Mapping[str, Any] | None,
    protocol_path: Path,
    protocol_ref: Mapping[str, Any],
    *,
    protocol_schema: str,
    evidence_class: str,
) -> dict[str, bool]:
    """Open the protocol the result names, rather than only the one passed in.

    ``compare`` receives a :class:`FrozenProtocolBinding` from the caller.  If
    the result's own protocol reference is never opened, a result citing a
    correct digest for a file that does not exist still passes, and the two are
    only tied together by a string.
    """

    checks: dict[str, bool] = {}
    checks["protocol_file_readable"] = protocol is not None
    checks["protocol_schema_matches"] = (
        protocol is not None and protocol.get("schema") == protocol_schema
    )
    checks["protocol_file_sha256"] = protocol is not None and (
        _safe_file_sha256(protocol_path) == str(protocol_ref.get("file_sha256"))
    )
    signed, logical = (
        _self_signed(protocol) if protocol is not None else (False, None)
    )
    checks["protocol_declares_its_logical_sha256"] = signed
    checks["protocol_logical_sha256_matches_result"] = (
        logical is not None and logical == str(protocol_ref.get("logical_sha256"))
    )
    checks["protocol_declares_the_result_evidence_class"] = protocol is not None and (
        str(protocol.get("evidence_class", "")) == evidence_class
    )
    return checks


def _boundary_of(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "evidence_class": payload.get("evidence_class"),
        "development_only": payload.get("development_only"),
        "formal_sealed_confirmation": payload.get("formal_sealed_confirmation"),
        "standalone_iclr_acceleration_claim_allowed": payload.get(
            "standalone_iclr_acceleration_claim_allowed"
        ),
    }


def _check_evidence_boundary(
    *,
    evidence_class: str,
    result: Mapping[str, Any],
    protocol: Mapping[str, Any] | None,
    commitment: Mapping[str, Any] | None,
    authorization: Mapping[str, Any] | None,
) -> dict[str, bool]:
    """Four artifacts, one boundary -- or no claim.

    A run that declares a preregistered evidence class while its authorization
    says the run is development-only is not stricter than either; it is
    incoherent, and the incoherence is exactly what would let a development
    result be quoted as a confirmation.
    """

    checks: dict[str, bool] = {}
    known = evidence_class in EVIDENCE_CLASS_BOUNDARY
    checks["evidence_class_is_known"] = known
    if not known:
        checks["evidence_boundary_matches_the_evidence_class"] = False
        checks["evidence_boundary_agrees_across_the_chain"] = False
        checks["formal_evidence_is_not_development_only"] = False
        return checks

    expected = evidence_boundary_for(evidence_class)
    observed = [_boundary_of(result)]
    for artifact in (protocol, commitment, authorization):
        if artifact is None:
            checks["evidence_boundary_matches_the_evidence_class"] = False
            checks["evidence_boundary_agrees_across_the_chain"] = False
            checks["formal_evidence_is_not_development_only"] = False
            return checks
        observed.append(_boundary_of(artifact))
    checks["evidence_boundary_matches_the_evidence_class"] = all(
        row == expected for row in observed
    )
    checks["evidence_boundary_agrees_across_the_chain"] = (
        len({tuple(sorted(row.items(), key=lambda item: item[0])) for row in observed})
        == 1
    )
    # A class that admits a formal claim cannot simultaneously be development.
    checks["formal_evidence_is_not_development_only"] = not (
        EVIDENCE_CLASS_ALLOWS_FORMAL_CLAIM[evidence_class]
        and any(bool(row["development_only"]) for row in observed)
    )
    return checks


def _check_commitment(
    commitment: Mapping[str, Any] | None,
    commitment_path: Path,
    commitment_ref: Mapping[str, Any],
    *,
    commitment_schema: str,
    protocol_logical: str,
    block_id: int,
    generation_seed: int,
    pool_sha: str,
    universe_sha: str,
    scene_ids: tuple[str, ...],
    methods: tuple[str, ...],
    exact_attacks: int,
    payload: Mapping[str, Any],
) -> dict[str, bool]:
    """The phase-A receipt: frozen before a single attack, or worthless."""

    checks: dict[str, bool] = {}
    checks["commitment_readable"] = commitment is not None
    checks["commitment_schema_matches"] = (
        commitment is not None and commitment.get("schema") == commitment_schema
    )
    checks["commitment_file_sha256"] = commitment is not None and (
        _safe_file_sha256(commitment_path) == str(commitment_ref.get("file_sha256"))
    )
    signed, logical = (
        _self_signed(commitment) if commitment is not None else (False, None)
    )
    checks["commitment_declares_its_logical_sha256"] = signed
    checks["commitment_logical_sha256_matches_result"] = (
        logical is not None and logical == str(commitment_ref.get("logical_sha256"))
    )
    if commitment is None:
        for name in (
            "commitment_names_the_same_protocol",
            "commitment_names_the_same_block",
            "commitment_names_the_same_generation_seed",
            "commitment_names_the_same_candidate_pool",
            "commitment_names_the_same_candidate_universe",
            "commitment_names_the_same_scenes",
            "commitment_names_the_same_methods",
            "commitment_names_the_same_planner_identity",
            "commitment_names_the_same_world_model_checkpoint",
            "commitment_names_the_same_planner_checkpoint",
            "commitment_names_the_same_dataset_identity",
            "commitment_precedes_any_attack",
            "commitment_generated_exactly_one_pool",
            "commitment_budget_authorizes_execution",
            "commitment_budget_matches_the_result",
            "commitment_names_the_same_nominal_probe_charge",
            "commitment_budget_plan_matches_the_result",
        ):
            checks[name] = False
        return checks

    pool_ref = commitment.get("frozen_candidate_pool") or {}
    plan = commitment.get("budget_plan") or {}
    checks["commitment_names_the_same_protocol"] = (
        str((commitment.get("protocol") or {}).get("logical_sha256"))
        == protocol_logical
    )
    checks["commitment_names_the_same_block"] = (
        int(commitment.get("block_id", -2)) == block_id
    )
    checks["commitment_names_the_same_generation_seed"] = (
        int(commitment.get("generation_seed", -2)) == generation_seed
    )
    checks["commitment_names_the_same_candidate_pool"] = (
        str(pool_ref.get("pool_sha256")) == pool_sha
    )
    checks["commitment_names_the_same_candidate_universe"] = (
        str(commitment.get("candidate_universe_sha256")) == universe_sha
    )
    checks["commitment_names_the_same_scenes"] = (
        tuple(str(v) for v in commitment.get("scene_ids_in_frozen_order", ()))
        == scene_ids
    )
    checks["commitment_names_the_same_methods"] = (
        tuple(str(v) for v in commitment.get("selection_methods", ())) == methods
    )
    checks["commitment_names_the_same_planner_identity"] = str(
        (commitment.get("planner_identity") or {}).get("logical_sha256", "")
    ) == str((payload.get("planner_identity") or {}).get("logical_sha256", ""))
    checks["commitment_names_the_same_world_model_checkpoint"] = str(
        commitment.get("world_model_checkpoint_sha256")
    ) == str(payload.get("world_model_checkpoint_sha256"))
    checks["commitment_names_the_same_planner_checkpoint"] = str(
        commitment.get("planner_checkpoint_sha256")
    ) == str(payload.get("planner_checkpoint_sha256"))
    checks["commitment_names_the_same_dataset_identity"] = str(
        commitment.get("runtime_view_manifest_sha256")
    ) == str(payload.get("runtime_view_manifest_sha256"))
    # A commitment that had already attacked is not a commitment.
    checks["commitment_precedes_any_attack"] = (
        int(commitment.get("native_attack_rollouts", -1)) == 0
    )
    checks["commitment_generated_exactly_one_pool"] = (
        int(commitment.get("candidate_pool_generations", -1)) == 1
    )
    checks["commitment_budget_authorizes_execution"] = (
        bool(plan.get("native_attacks_authorized", False))
        and bool(commitment.get("native_attacks_authorized_by_preflight", False))
    )
    checks["commitment_budget_matches_the_result"] = (
        int(plan.get("frozen_attack_rollouts_per_method", -1)) == exact_attacks
    )
    # Phase A measured the nominal probes and planned the budget around them.
    # Phase B re-measures both; if the two disagree the block did not execute
    # the plan its own receipt authorized.
    checks["commitment_names_the_same_nominal_probe_charge"] = (
        _as_int(commitment.get("physical_nominal_probe_rollouts")) is not None
        and _as_int(commitment.get("physical_nominal_probe_rollouts"))
        == _as_int(payload.get("physical_nominal_probe_rollouts"))
    )
    checks["commitment_budget_plan_matches_the_result"] = isinstance(
        plan, Mapping
    ) and dict(plan) == dict(payload.get("preflight_budget_plan") or {})
    return checks


def _check_authorization(
    authorization: Mapping[str, Any] | None,
    authorization_path: Path,
    authorization_ref: Mapping[str, Any],
    *,
    authorization_schema: str,
    protocol_logical: str,
    commitment_ref: Mapping[str, Any],
    block_id: int,
    pool_sha: str,
    universe_sha: str,
    scene_ids: tuple[str, ...],
    methods: tuple[str, ...],
    exact_attacks: int,
    evidence_class: str,
) -> dict[str, bool]:
    """The human decision to spend this block, read from disk rather than cited.

    A digest quoted inside the artifact that cites it is self-referential.  The
    authorization is opened, re-hashed and compared field by field, so a chain
    whose authorization file never existed cannot pass.
    """

    checks: dict[str, bool] = {}
    checks["authorization_readable"] = authorization is not None
    checks["authorization_schema_matches"] = (
        authorization is not None
        and authorization.get("schema") == authorization_schema
    )
    checks["authorization_file_sha256"] = authorization is not None and (
        _safe_file_sha256(authorization_path)
        == str(authorization_ref.get("file_sha256"))
    )
    signed, logical = (
        _self_signed(authorization) if authorization is not None else (False, None)
    )
    checks["authorization_declares_its_logical_sha256"] = signed
    checks["authorization_logical_sha256_matches_result"] = (
        logical is not None and logical == str(authorization_ref.get("logical_sha256"))
    )
    if authorization is None:
        for name in (
            "authorization_id_matches_result",
            "authorization_names_the_same_block",
            "authorization_names_the_same_protocol",
            "authorization_names_the_same_commitment",
            "authorization_names_the_same_candidate_pool",
            "authorization_names_the_same_candidate_universe",
            "authorization_names_the_same_scenes",
            "authorization_names_the_same_methods",
            "authorization_names_the_same_attack_budget",
            "authorization_names_the_same_evidence_class",
            "authorization_declares_the_full_evidence_boundary",
        ):
            checks[name] = False
        return checks

    commitment_in_authorization = authorization.get("preflight") or {}
    checks["authorization_id_matches_result"] = str(
        authorization.get("authorization_id")
    ) == str(authorization_ref.get("authorization_id"))
    checks["authorization_names_the_same_block"] = (
        int(authorization.get("block_id", -2)) == block_id
    )
    checks["authorization_names_the_same_protocol"] = (
        str(authorization.get("protocol_logical_sha256")) == protocol_logical
    )
    checks["authorization_names_the_same_commitment"] = all(
        str(commitment_in_authorization.get(field))
        == str(commitment_ref.get(field))
        for field in ("path", "file_sha256", "logical_sha256")
    )
    checks["authorization_names_the_same_candidate_pool"] = (
        str(authorization.get("candidate_pool_sha256")) == pool_sha
    )
    checks["authorization_names_the_same_candidate_universe"] = (
        str(authorization.get("candidate_universe_sha256")) == universe_sha
    )
    checks["authorization_names_the_same_scenes"] = (
        tuple(str(v) for v in authorization.get("scene_ids_in_frozen_order", ()))
        == scene_ids
    )
    checks["authorization_names_the_same_methods"] = (
        tuple(str(v) for v in authorization.get("selection_methods", ())) == methods
    )
    checks["authorization_names_the_same_attack_budget"] = (
        int(authorization.get("authorized_attack_rollouts_per_method", -1))
        == exact_attacks
    )
    checks["authorization_names_the_same_evidence_class"] = (
        str(authorization.get("evidence_class")) == evidence_class
    )
    # Presence only: whether the values are *right* is decided against the
    # evidence class in ``_check_evidence_boundary``, so a development-only
    # authorization is not hardcoded as correct for every class.
    checks["authorization_declares_the_full_evidence_boundary"] = all(
        isinstance(authorization.get(field), bool)
        for field in (
            "development_only",
            "formal_sealed_confirmation",
            "standalone_iclr_acceleration_claim_allowed",
        )
    ) and bool(str(authorization.get("evidence_class", "")))
    return checks


def _check_candidate_pool(
    commitment: Mapping[str, Any] | None,
    root_path: Path,
    *,
    block_id: int,
    generation_seed: int,
    pool_sha: str,
    universe_sha: str,
    scene_ids: tuple[str, ...],
    marker: Mapping[str, Any] | None,
    authorization: Mapping[str, Any] | None,
    exact_attacks: int,
) -> tuple[dict[str, bool], dict[str, Any], FrozenCandidatePool | None]:
    """Open the frozen pool, recompute its digest, and re-derive the budget.

    The pool is the object the whole comparison rests on -- it is what makes the
    three selectors comparable at all -- so it is loaded and re-hashed rather
    than trusted through a digest quoted in the receipt.  A missing manifest or
    a missing states array fails closed.
    """

    checks: dict[str, bool] = {}
    facts: dict[str, Any] = {
        "manifest_path": "",
        "manifest_file_sha256": "",
        "states_path": "",
        "states_file_sha256": "",
        "candidate_count": 0,
    }
    pool_ref = (commitment or {}).get("frozen_candidate_pool") or {}
    manifest_relative = str(pool_ref.get("manifest_path", ""))
    states_relative = str(pool_ref.get("states_path", ""))
    facts["manifest_path"] = manifest_relative
    facts["states_path"] = states_relative
    manifest_path = _resolve(root_path, manifest_relative)
    states_path = _resolve(root_path, states_relative)
    manifest_digest = _safe_file_sha256(manifest_path) if manifest_relative else None
    states_digest = _safe_file_sha256(states_path) if states_relative else None
    facts["manifest_file_sha256"] = manifest_digest or ""
    facts["states_file_sha256"] = states_digest or ""

    checks["candidate_pool_manifest_present"] = manifest_digest is not None
    checks["candidate_pool_manifest_file_sha256"] = manifest_digest is not None and (
        manifest_digest == str(pool_ref.get("manifest_file_sha256"))
    )
    checks["candidate_pool_states_present"] = states_digest is not None
    checks["candidate_pool_states_file_sha256"] = states_digest is not None and (
        states_digest == str(pool_ref.get("states_file_sha256"))
    )

    pool: FrozenCandidatePool | None = None
    if manifest_digest is not None and states_digest is not None:
        try:
            # ``load`` recomputes the pool digest over manifest plus states and
            # refuses the file if it no longer reproduces.
            pool = FrozenCandidatePool.load(manifest_path)
        except (OSError, ValueError, TypeError, KeyError):
            pool = None
    checks["candidate_pool_loads_and_reproduces_its_digest"] = pool is not None
    if pool is None:
        for name in (
            "candidate_pool_states_file_is_the_pinned_file",
            "candidate_pool_manifest_states_digest_matches",
            "candidate_pool_manifest_state_shape_matches",
            "candidate_pool_manifest_candidate_count_matches",
            "candidate_pool_names_the_same_block",
            "candidate_pool_names_the_same_generation_seed",
            "candidate_pool_names_the_same_candidate_universe",
            "candidate_pool_names_the_same_scenes",
            "candidate_pool_candidate_count_matches_the_commitment",
            "candidate_pool_digest_matches_the_result",
            "candidate_pool_digest_matches_the_marker",
            "candidate_pool_digest_matches_the_authorization",
            "candidate_pool_can_fund_the_frozen_budget",
        ):
            checks[name] = False
        return checks, facts, None

    facts["candidate_count"] = len(pool.records)
    manifest_payload = _read_json(manifest_path) or {}
    loaded_states = manifest_path.parent / str(manifest_payload.get("states_file", ""))
    # The loader reads whatever ``states_file`` names.  If that is not the file
    # the commitment pinned, the digest above attests to a decoy.
    checks["candidate_pool_states_file_is_the_pinned_file"] = _same_file(
        loaded_states, states_path
    )
    loaded_digest = _safe_file_sha256(loaded_states)
    facts["states_file_sha256"] = loaded_digest or ""
    checks["candidate_pool_states_file_sha256"] = loaded_digest is not None and (
        loaded_digest == str(pool_ref.get("states_file_sha256"))
    )
    canonical_states = np.ascontiguousarray(pool.states, dtype=np.float64).tobytes()
    checks["candidate_pool_manifest_states_digest_matches"] = str(
        manifest_payload.get("states_sha256", "")
    ) == hashlib.sha256(canonical_states).hexdigest()
    checks["candidate_pool_manifest_state_shape_matches"] = [
        int(value) for value in manifest_payload.get("state_shape") or []
    ] == list(pool.states.shape)
    checks["candidate_pool_manifest_candidate_count_matches"] = int(
        manifest_payload.get("candidate_count", -1)
    ) == len(pool.records)
    checks["candidate_pool_names_the_same_block"] = pool.block_id == block_id
    checks["candidate_pool_names_the_same_generation_seed"] = (
        pool.generation_seed == generation_seed
    )
    checks["candidate_pool_names_the_same_candidate_universe"] = (
        pool.candidate_universe_sha256 == universe_sha
    )
    checks["candidate_pool_names_the_same_scenes"] = (
        pool.scene_ids_in_frozen_order == scene_ids
    )
    checks["candidate_pool_candidate_count_matches_the_commitment"] = int(
        pool_ref.get("candidate_count", -1)
    ) == len(pool.records)
    recomputed = pool.pool_sha256
    checks["candidate_pool_digest_matches_the_result"] = recomputed == pool_sha
    checks["candidate_pool_digest_matches_the_marker"] = marker is not None and (
        str(marker.get("candidate_pool_sha256")) == recomputed
    )
    checks["candidate_pool_digest_matches_the_authorization"] = (
        authorization is not None
        and str(authorization.get("candidate_pool_sha256")) == recomputed
    )
    plan_recorded = (commitment or {}).get("budget_plan") or {}
    try:
        replanned = plan_block_budget(
            pool,
            total_rollout_budget_per_method=int(
                plan_recorded["total_rollout_budget_per_method"]
            ),
            nominal_probe_rollouts=int(plan_recorded["nominal_probe_rollouts"]),
            per_scene_attack_cap=int(plan_recorded["per_scene_attack_cap"]),
            frozen_attack_rollouts_per_method=exact_attacks,
        )
    except (KeyError, TypeError, ValueError):
        replanned = None
    checks["candidate_pool_can_fund_the_frozen_budget"] = (
        replanned is not None
        and replanned.native_attacks_authorized
        and replanned.to_mapping() == dict(plan_recorded)
    )
    return checks, facts, pool


def _check_started_marker(
    marker: Mapping[str, Any] | None,
    marker_path: Path,
    marker_ref: Mapping[str, Any],
    result_path: Path,
    root_path: Path,
    *,
    marker_schema: str,
    protocol_logical: str,
    commitment_ref: Mapping[str, Any],
    authorization_ref: Mapping[str, Any],
    block_id: int,
    pool_sha: str,
    universe_sha: str,
    scene_ids: tuple[str, ...],
    methods: tuple[str, ...],
    exact_attacks: int,
) -> dict[str, bool]:
    """The atomic claim on the block, and what it must already have known."""

    checks: dict[str, bool] = {}
    checks["started_marker_readable"] = marker is not None
    checks["started_marker_schema_matches"] = (
        marker is not None and marker.get("schema") == marker_schema
    )
    checks["started_marker_file_sha256"] = marker is not None and (
        _safe_file_sha256(marker_path) == str(marker_ref.get("file_sha256"))
    )
    signed, logical = _self_signed(marker) if marker is not None else (False, None)
    checks["started_marker_declares_its_logical_sha256"] = signed
    checks["started_marker_logical_sha256_matches_result"] = (
        logical is not None and logical == str(marker_ref.get("logical_sha256"))
    )
    if marker is None:
        for name in (
            "started_marker_names_the_same_protocol",
            "started_marker_names_the_same_commitment",
            "started_marker_names_the_same_authorization",
            "started_marker_names_the_same_authorization_id",
            "started_marker_names_the_same_candidate_pool",
            "started_marker_names_the_same_candidate_universe",
            "started_marker_names_the_same_block",
            "started_marker_names_the_same_scenes",
            "started_marker_names_the_same_methods",
            "started_marker_names_the_same_attack_budget",
            "started_marker_result_path_resolves_to_this_result",
        ):
            checks[name] = False
        return checks

    checks["started_marker_names_the_same_protocol"] = (
        str(marker.get("protocol_logical_sha256")) == protocol_logical
    )
    checks["started_marker_names_the_same_commitment"] = str(
        marker.get("preflight_logical_sha256")
    ) == str(commitment_ref.get("logical_sha256"))
    checks["started_marker_names_the_same_authorization"] = str(
        marker.get("authorization_logical_sha256")
    ) == str(authorization_ref.get("logical_sha256"))
    checks["started_marker_names_the_same_authorization_id"] = str(
        marker.get("authorization_id")
    ) == str(authorization_ref.get("authorization_id"))
    checks["started_marker_names_the_same_candidate_pool"] = (
        str(marker.get("candidate_pool_sha256")) == pool_sha
    )
    checks["started_marker_names_the_same_candidate_universe"] = (
        str(marker.get("candidate_universe_sha256")) == universe_sha
    )
    checks["started_marker_names_the_same_block"] = (
        int(marker.get("block_id", -2)) == block_id
    )
    checks["started_marker_names_the_same_scenes"] = (
        tuple(str(v) for v in marker.get("scene_ids_in_frozen_order", ())) == scene_ids
    )
    checks["started_marker_names_the_same_methods"] = (
        tuple(str(v) for v in marker.get("selection_methods", ())) == methods
    )
    checks["started_marker_names_the_same_attack_budget"] = (
        int(marker.get("authorized_attack_rollouts_per_method", -1)) == exact_attacks
    )
    # A marker pointing at some other result is a marker for some other run.
    declared_result = str(marker.get("result_path", ""))
    checks["started_marker_result_path_resolves_to_this_result"] = bool(
        declared_result
    ) and _same_file(_resolve(root_path, declared_result), result_path)
    return checks


def _row_candidate_ids(report: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(
        str(row.get("candidate_id", ""))
        for row in (report.get("verified_results") or [])
        if isinstance(row, Mapping)
    )


def _check_execution_journal(
    journal_ref: Mapping[str, Any],
    journal_path: Path,
    marker_payload: Mapping[str, Any] | None,
    marker_path: Path,
    pool: FrozenCandidatePool | None,
    *,
    reports: Mapping[str, Any],
    methods: tuple[str, ...],
    marker_ref: Mapping[str, Any],
    native_total: Any,
    parallel_slots: int | None,
    root_path: Path,
    expected_header: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, tuple[int, ...]]]:
    """Open the guard's journal and make it the authority on the whole batch.

    Binding candidate ids alone was not enough.  Keeping the journal, the ids
    and the order untouched while rewriting ``collision`` and ``semantic_mode``
    -- then rebuilding the discovery curve, the endpoints and every summary
    field around the new outcomes -- produced a chain that verified end to end
    with a different attack-rollout speedup.  A candidate id says which
    candidate; it says nothing about which trajectory went in or what came back.

    So each batch is now two hash-chained entries.  The ``started`` entry,
    fsynced before the delegate runs, carries a canonical digest of every
    request; the ``completed`` entry, fsynced after it returns, carries one of
    every outcome.  Here the request digests are rebuilt from the frozen
    candidate pool and the outcome digests from the report rows, so neither
    side is trusted to report its own.

    Returns the per-method batch sizes, which the selector replay consumes.
    """

    checks: dict[str, bool] = {}
    read: Any = None
    try:
        read = read_execution_journal(journal_path)
    except (OSError, ValueError, TypeError, KeyError):
        read = None
    receipts: tuple[Any, ...] = () if read is None else read.receipts
    header: Mapping[str, Any] = {} if read is None else read.header

    checks["execution_journal_readable_and_chain_intact"] = read is not None
    # A batch opened and never closed is the SIGKILL case: rollouts may have
    # run whose answers nothing recorded.  It fails closed.
    checks["execution_journal_batches_all_completed"] = (
        read is not None and read.complete and bool(receipts)
    )
    checks["execution_journal_file_sha256"] = (
        _safe_file_sha256(journal_path) == str(journal_ref.get("file_sha256"))
    )
    checks["execution_journal_logical_sha256_matches_result"] = (
        read is not None
        and bool(read.entries)
        and read.entries[-1].entry_sha256 == str(journal_ref.get("logical_sha256"))
    )
    checks["execution_journal_batch_count_matches_the_guard"] = (
        bool(receipts)
        and _as_int(marker_ref.get("attack_batches")) == len(receipts)
        and _as_int(journal_ref.get("batches")) == len(receipts)
    )
    journalled = sum(receipt.request_count for receipt in receipts)
    checks["execution_journal_rollout_count_matches_the_guard"] = (
        bool(receipts)
        and _as_int(marker_ref.get("attack_rollouts_through_guard")) == journalled
        and _as_int(journal_ref.get("attack_rollouts")) == journalled
        and _as_int(native_total) == journalled
    )
    checks["execution_journal_requests_match_their_outcomes"] = bool(receipts) and all(
        receipt.request_candidate_ids == receipt.outcome_candidate_ids
        and len(receipt.request_digests) == receipt.request_count
        and len(receipt.outcome_digests) == receipt.request_count
        and receipt.request_count > 0
        for receipt in receipts
    )
    checks["execution_journal_batches_fit_the_frozen_parallel_slots"] = (
        bool(receipts)
        and parallel_slots is not None
        and all(0 < receipt.request_count <= parallel_slots for receipt in receipts)
    )

    # ---- the journal's own header, and the two paths that must round-trip --
    checks["execution_journal_header_binds_the_whole_chain"] = bool(header) and all(
        header.get(field) == value
        for field, value in expected_header.items()
    ) and all(field in header for field in expected_header)
    checks["execution_journal_header_resolves_to_this_journal"] = bool(
        header
    ) and _same_file(_resolve(root_path, str(header.get("journal_path", ""))), journal_path)
    checks["execution_journal_header_resolves_to_the_started_marker"] = bool(
        header
    ) and _same_file(_resolve(root_path, str(header.get("marker_path", ""))), marker_path)
    declared_journal = str((marker_payload or {}).get("execution_journal_path", ""))
    checks["started_marker_names_this_execution_journal"] = bool(
        declared_journal
    ) and _same_file(_resolve(root_path, declared_journal), journal_path)

    # ---- what was actually sent, rebuilt from the frozen pool --------------
    expected_requests: dict[str, str] = {}
    if pool is not None:
        try:
            expected_requests = {
                record.candidate_id: request_digest_from_pool_record(
                    record, pool.states[index]
                )
                for index, record in enumerate(pool.records)
            }
        except (ExecutionDigestError, IndexError, TypeError, ValueError):
            expected_requests = {}
    checks["execution_journal_request_digests_rebuild_from_the_frozen_pool"] = bool(
        receipts
    ) and bool(expected_requests) and all(
        expected_requests.get(candidate_id) == digest
        for receipt in receipts
        for candidate_id, digest in zip(
            receipt.request_candidate_ids, receipt.request_digests
        )
    )

    # ---- segmentation by method, with the outcome payloads --------------
    #
    # A candidate id is only unique *within* a method: every selector draws
    # from the same frozen pool, so the same candidate is normally attacked
    # once per method with different results.  Outcome digests are therefore
    # compared per method, in order, against the batches the journal
    # attributes to that method -- a single id-keyed map would let one
    # method's outcome stand in for another's.
    per_method: dict[str, tuple[int, ...]] = {}
    position = 0
    aligned = bool(receipts) and bool(methods)
    attributed = aligned
    digests_match = aligned
    for method in methods:
        rows = [
            row
            for row in (reports.get(method) or {}).get("verified_results") or []
            if isinstance(row, Mapping)
        ]
        expected = _row_candidate_ids(reports[method]) if method in reports else ()
        try:
            expected_digests = tuple(
                outcome_digest_from_mapping(row) for row in rows
            )
        except (ExecutionDigestError, TypeError, ValueError):
            expected_digests = ()
            digests_match = False
        observed: list[str] = []
        observed_digests: list[str] = []
        sizes: list[int] = []
        while len(observed) < len(expected) and position < len(receipts):
            receipt = receipts[position]
            position += 1
            observed.extend(receipt.outcome_candidate_ids)
            observed_digests.extend(receipt.outcome_digests)
            sizes.append(receipt.request_count)
            if receipt.selection_method != method:
                attributed = False
        per_method[method] = tuple(sizes)
        if tuple(observed) != expected or not expected:
            aligned = False
        if not expected_digests or tuple(observed_digests) != expected_digests:
            digests_match = False
    if position != len(receipts):
        aligned = False
    checks["execution_journal_outcomes_are_the_report_rows_in_order"] = aligned
    # The check the outcome-only bypass runs into first.
    checks["execution_journal_outcome_digests_match_report_rows"] = (
        aligned and digests_match
    )
    # The guard names the selector before it spends anything, so the journal
    # attributes rounds to methods independently of what the reports say.
    checks["execution_journal_attributes_batches_to_the_declared_method"] = (
        aligned and attributed
    )
    checks["execution_journal_batch_counts_match_the_report_rounds"] = aligned and all(
        _as_int(reports[method].get("parallel_rounds")) == len(per_method[method])
        for method in methods
        if method in reports
    )
    # The discovery curve is a derived artifact: its cumulative counts must be
    # the journal's batch sizes, summed.
    checks["execution_journal_batches_rebuild_the_discovery_curve"] = aligned and all(
        _cumulative(per_method[method])
        == tuple(
            _as_int(entry.get("attack_rollouts"))
            for entry in (reports[method].get("discovery_curve") or [])
            if isinstance(entry, Mapping)
        )
        for method in methods
        if method in reports
    )
    return checks, per_method


def _cumulative(sizes: Sequence[int]) -> tuple[int, ...]:
    total = 0
    running: list[int] = []
    for size in sizes:
        total += int(size)
        running.append(total)
    return tuple(running)


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _check_rows_against_pool(
    reports: Mapping[str, Any],
    methods: tuple[str, ...],
    pool: FrozenCandidatePool | None,
    *,
    replay_tolerance: float | None,
) -> dict[str, bool]:
    """Every attacked row must name a candidate the frozen pool actually holds.

    A report whose candidate ids intersect the pool in zero places describes an
    attack on something else entirely, and until now nothing checked it: the
    pool was loaded and re-hashed as a *file*, then never compared to the rows
    that claim to have consumed it.
    """

    checks: dict[str, bool] = {}
    if pool is None:
        for name in (
            "report_rows_name_pool_candidates",
            "report_rows_name_their_pool_scene",
            "report_rows_are_distinct_within_a_method",
            "report_rows_carry_well_typed_outcomes",
            "report_rows_carry_a_positive_simulator_step_count",
            "report_rows_carry_a_taxonomy_semantic_mode",
            "report_rows_carry_metadata",
            "report_rows_declare_the_frozen_native_failure_label_order",
            "report_rows_carry_well_typed_native_failure_masks",
            "report_rows_carry_well_typed_native_evidence_flags",
            "report_rows_carry_well_typed_native_evidence_sources",
            "report_rows_carry_well_typed_native_evidence_gaps",
            "report_rows_carry_well_typed_native_evidence_digests",
            "report_admissible_rows_carry_complete_native_evidence",
            "report_admissible_rows_carry_observed_collision_evidence",
            "report_admissible_native_gaps_are_label_scoped",
            "report_offroad_positive_rows_carry_observed_offroad_evidence",
            "report_admissible_rows_stay_inside_the_frozen_replay_tolerance",
            "report_collisions_are_not_matched_control_events",
            "report_invalid_rows_assert_nothing_the_adapter_suppresses",
            "report_rows_never_used_predictions_as_labels",
        ):
            checks[name] = False
        return checks

    scene_by_candidate = {
        record.candidate_id: record.scene_id for record in pool.records
    }
    mode_dimension = len(pool.records[0].mode_mass) if pool.records else 0
    rows_by_method = {
        method: [
            row
            for row in (reports[method].get("verified_results") or [])
            if isinstance(row, Mapping)
        ]
        for method in methods
        if method in reports
    }
    every_row = [row for rows in rows_by_method.values() for row in rows]
    present = bool(every_row) and all(
        len(rows) == len(reports[method].get("verified_results") or [])
        for method, rows in rows_by_method.items()
    )

    checks["report_rows_name_pool_candidates"] = present and all(
        isinstance(row.get("candidate_id"), str)
        and str(row["candidate_id"]) in scene_by_candidate
        for row in every_row
    )
    checks["report_rows_name_their_pool_scene"] = present and all(
        isinstance(row.get("scene_id"), str)
        and bool(row["scene_id"])
        and scene_by_candidate.get(str(row.get("candidate_id", ""))) == row["scene_id"]
        for row in every_row
    )
    # Attacks are drawn without replacement, so a repeated candidate inside one
    # method means one rollout was reported twice.
    checks["report_rows_are_distinct_within_a_method"] = present and all(
        len({str(row.get("candidate_id")) for row in rows}) == len(rows)
        for rows in rows_by_method.values()
    )
    checks["report_rows_carry_well_typed_outcomes"] = present and all(
        isinstance(row.get(field), bool)
        for row in every_row
        for field in ("collision", "invalid_attack", "offroad")
    )
    checks["report_rows_carry_a_positive_simulator_step_count"] = present and all(
        (_as_int(row.get("simulator_steps")) or 0) > 0 for row in every_row
    )
    checks["report_rows_carry_a_taxonomy_semantic_mode"] = (
        present
        and mode_dimension > 0
        and all(
            row.get("semantic_mode") is None
            or (
                _as_int(row.get("semantic_mode")) is not None
                and 0 <= int(row["semantic_mode"]) < mode_dimension
            )
            for row in every_row
        )
    )
    checks["report_rows_carry_metadata"] = present and all(
        isinstance(row.get("metadata"), Mapping) for row in every_row
    )

    checks["report_rows_declare_the_frozen_native_failure_label_order"] = (
        present
        and all(
            tuple((row.get("metadata") or {}).get("native_failure_label_order") or ())
            == tuple(PHASE2_FAILURE_TYPES)
            for row in every_row
            if isinstance(row.get("metadata"), Mapping)
        )
    )
    masks_by_row = [_native_failure_masks(row) for row in every_row]
    checks["report_rows_carry_well_typed_native_failure_masks"] = present and all(
        masks is not None for masks in masks_by_row
    )
    checks["report_rows_carry_well_typed_native_evidence_flags"] = present and all(
        isinstance(metadata.get("native_event_evidence_complete"), bool)
        and isinstance(
            metadata.get("matched_control_event_evidence_complete"), bool
        )
        for metadata in (
            row.get("metadata") for row in every_row
        )
        if isinstance(metadata, Mapping)
    )
    checks["report_rows_carry_well_typed_native_evidence_sources"] = present and all(
        _string_sequence(
            metadata.get("native_failure_label_sources"),
            exact_length=len(PHASE2_FAILURE_TYPES),
        )
        and _string_sequence(
            metadata.get("matched_control_failure_label_sources"),
            exact_length=len(PHASE2_FAILURE_TYPES),
        )
        for metadata in (
            row.get("metadata") for row in every_row
        )
        if isinstance(metadata, Mapping)
    )
    checks["report_rows_carry_well_typed_native_evidence_gaps"] = present and all(
        _string_sequence(metadata.get("native_failure_gap_reasons"))
        and _string_sequence(metadata.get("matched_control_failure_gap_reasons"))
        for metadata in (
            row.get("metadata") for row in every_row
        )
        if isinstance(metadata, Mapping)
    )
    checks["report_rows_carry_well_typed_native_evidence_digests"] = present and all(
        _lower_sha256_or_none(metadata.get("native_event_evidence_sha256"))
        and _lower_sha256_or_none(
            metadata.get("matched_control_event_evidence_sha256")
        )
        for metadata in (
            row.get("metadata") for row in every_row
        )
        if isinstance(metadata, Mapping)
    )

    # An *admissible* row is one the adapter did not mark invalid.  Every such
    # row -- collision or not -- is evidence the comparison consumes: a clean
    # rollout is what makes a discovery rate a rate.  Restricting the native
    # evidence rules to valid collisions left every non-colliding admissible
    # row unchecked, so a row could report a clean outcome on evidence the
    # adapter had flagged as incomplete.
    admissible = [row for row in every_row if not bool(row.get("invalid_attack"))]
    admissible_metadata: list[Mapping[str, Any]] = [
        row["metadata"] if isinstance(row.get("metadata"), Mapping) else {}
        for row in admissible
    ]
    all_metadata: list[Mapping[str, Any]] = [
        row["metadata"] if isinstance(row.get("metadata"), Mapping) else {}
        for row in every_row
    ]
    checks["report_admissible_rows_carry_complete_native_evidence"] = bool(
        admissible
    ) and all(
        row.get("native_event_evidence_complete") is True
        and row.get("matched_control_event_evidence_complete") is True
        and isinstance(row.get("native_event_evidence_sha256"), str)
        and isinstance(row.get("matched_control_event_evidence_sha256"), str)
        for row in admissible_metadata
    )
    # Collision discovery consumes positive *and negative* rows.  Both sides of
    # the matched comparison therefore need an observed collision label on
    # every admissible attack.  This is deliberately not restricted to rows
    # whose collision value is true: doing so would leave the denominator
    # unaudited.
    checks["report_admissible_rows_carry_observed_collision_evidence"] = bool(
        admissible
    ) and all(
        masks is not None and masks[0][0] and masks[1][0]
        for row, masks in zip(every_row, masks_by_row)
        if not bool(row.get("invalid_attack"))
    )
    checks["report_admissible_native_gaps_are_label_scoped"] = bool(
        admissible
    ) and all(_admissible_native_gaps_are_label_scoped(row) for row in admissible)
    # Off-road observability is label-specific.  A positive may never be
    # asserted without an observed native label.  A negative with an unknown
    # off-road label remains a sound collision row but is excluded from the
    # descriptive off-road denominator; the formal safety gate is separately
    # made unidentifiable unless every admissible row was observed.
    checks["report_offroad_positive_rows_carry_observed_offroad_evidence"] = (
        present
        and all(
            not bool(row.get("offroad"))
            or (masks is not None and masks[0][1])
            for row, masks in zip(every_row, masks_by_row)
        )
    )
    checks["report_rows_never_used_predictions_as_labels"] = present and all(
        row.get("predictions_used_as_labels") is False for row in all_metadata
    )
    checks["report_admissible_rows_stay_inside_the_frozen_replay_tolerance"] = (
        bool(admissible)
        and replay_tolerance is not None
        and all(
            (value := _finite(row.get("replay_anchor_max_abs_drift"))) is not None
            and value <= replay_tolerance
            for row in admissible_metadata
        )
    )
    # The adapter never lets a matched-control collision establish an attack
    # discovery: the control vehicle collided too, so the attack explains
    # nothing.  A row claiming otherwise contradicts the adapter that produced
    # it.
    checks["report_collisions_are_not_matched_control_events"] = present and all(
        (row.get("metadata") or {}).get("matched_control_collision") is False
        for row in every_row
        if bool(row.get("collision")) and isinstance(row.get("metadata"), Mapping)
    )
    # The adapter's own invariant: ``invalid`` short-circuits collision,
    # semantic mode and offroad, so an invalid row asserting any of them
    # describes an outcome that adapter cannot emit.
    checks["report_invalid_rows_assert_nothing_the_adapter_suppresses"] = present and all(
        row.get("collision") is False
        and row.get("offroad") is False
        and row.get("semantic_mode") is None
        for row in every_row
        if bool(row.get("invalid_attack"))
    )
    return checks


def _check_selector_replay(
    reports: Mapping[str, Any],
    methods: tuple[str, ...],
    pool: FrozenCandidatePool | None,
    *,
    seed: int,
    uncertainty_weight: float | None,
    per_scene_attack_cap: int | None,
    parallel_slots: int | None,
    per_method_batch_sizes: Mapping[str, tuple[int, ...]],
) -> dict[str, bool]:
    """Re-derive each method's candidate order from the frozen pool.

    Declaring ``selection_method`` correctly is a label; this is the evidence.
    :func:`~worldflowtest.selector_replay.replay_method_selection` is the same
    function the validator ranks with, driven here by the frozen pool, the
    frozen experiment parameters, the guard's real batch sizes and the
    simulator outcomes -- so a report whose rows were not actually chosen by the
    selector it names cannot reproduce.
    """

    checks: dict[str, bool] = {}
    replayable = (
        pool is not None
        and bool(methods)
        and uncertainty_weight is not None
        and per_scene_attack_cap is not None
        and parallel_slots is not None
        and all(method in reports for method in methods)
        and all(bool(per_method_batch_sizes.get(method)) for method in methods)
    )
    checks["selector_replay_inputs_are_available"] = replayable
    if (
        not replayable
        or pool is None
        or uncertainty_weight is None
        or per_scene_attack_cap is None
        or parallel_slots is None
    ):
        checks["report_rows_are_the_selector_order"] = False
        checks["report_methods_are_the_frozen_selectors"] = False
        return checks

    weight = float(uncertainty_weight)
    cap = int(per_scene_attack_cap)
    slots = int(parallel_slots)
    checks["report_methods_are_the_frozen_selectors"] = all(
        method in SELECTION_METHODS
        and str(reports[method].get("selection_method")) == method
        for method in methods
    )
    matches = True
    for method in methods:
        report = reports[method]
        outcome_modes: dict[str, int | None] = {}
        for row in report.get("verified_results") or []:
            if not isinstance(row, Mapping):
                matches = False
                continue
            mode = _as_int(row.get("semantic_mode"))
            valid = bool(row.get("collision")) and not bool(row.get("invalid_attack"))
            outcome_modes[str(row.get("candidate_id"))] = mode if valid else None
        replay = replay_method_selection(
            records=pool.records,
            selection_method=method,
            seed=seed,
            uncertainty_weight=weight,
            per_scene_attack_cap=cap,
            parallel_slots=slots,
            batch_sizes=per_method_batch_sizes[method],
            outcome_modes=outcome_modes,
        )
        if not replay.complete or replay.candidate_ids != _row_candidate_ids(report):
            matches = False
    checks["report_rows_are_the_selector_order"] = matches
    return checks


def _same_file(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return False


def load_block_result(
    result_path: Path | str,
    *,
    root: Path | str,
    targets: Sequence[int],
    result_schema: str = BLOCK_RESULT_SCHEMA,
    commitment_schema: str = BLOCK_COMMITMENT_SCHEMA,
    authorization_schema: str = BLOCK_AUTHORIZATION_SCHEMA,
    marker_schema: str = STARTED_MARKER_SCHEMA,
    protocol_schema: str = BLOCK_PROTOCOL_SCHEMA,
) -> BlockComparison:
    """Load one executed block and walk its chain back to the frozen protocol.

    This is the only constructor that yields a block able to support a formal
    claim.  Every artifact the result names is *opened*: the phase-A commitment,
    the per-block authorization, the frozen candidate pool (manifest and states
    array both) and the ``O_EXCL`` STARTED marker.  Each is re-hashed, each must
    declare its own logical digest, and each must agree with the others about
    the protocol, the block, its scenes, its methods, its candidate pool and its
    attack budget.

    Structural damage raises: a file that cannot be parsed, or that carries no
    per-method reports, is not a result.  Identity *mismatches* and missing
    links do not raise -- they are recorded as failed chain checks so the
    numeric comparison can still be reported while the claim stays closed.
    """

    root_path = Path(root).expanduser()
    path = Path(result_path).expanduser()
    payload = _read_json(path)
    if payload is None:
        raise ValueError(f"block result is not a readable JSON object: {path}")
    reports = payload.get("reports")
    if not isinstance(reports, Mapping) or not reports:
        raise ValueError(f"block result carries no per-method reports: {path}")

    protocol_ref = payload.get("protocol") or {}
    commitment_ref = payload.get("preflight") or {}
    marker_ref = payload.get("started_marker") or {}
    authorization_ref = payload.get("authorization") or {}
    protocol_logical = str(protocol_ref.get("logical_sha256"))

    scene_ids = tuple(
        str(row["scene_id"]) for row in payload.get("scenes_in_frozen_order", [])
    )
    methods = tuple(str(value) for value in payload.get("method_execution_order", []))
    pool_sha = str(payload.get("candidate_pool_sha256", ""))
    universe_sha = str(payload.get("candidate_universe_sha256", ""))
    block_id = int(payload.get("block_id", -1))
    generation_seed = int(payload.get("generation_seed", -1))
    exact_attacks = int(payload.get("exact_attack_rollouts_per_method", 0))
    evidence_class = str(payload.get("evidence_class", ""))

    checks, result_logical = _check_result_internals(
        payload,
        reports,
        result_schema=result_schema,
        methods=methods,
        scene_ids=scene_ids,
        universe_sha=universe_sha,
        exact_attacks=exact_attacks,
        block_id=block_id,
    )

    protocol_path = _resolve(root_path, str(protocol_ref.get("path", "")))
    protocol = _read_json(protocol_path)
    checks.update(
        _check_protocol_link(
            protocol,
            protocol_path,
            protocol_ref,
            protocol_schema=protocol_schema,
            evidence_class=evidence_class,
        )
    )

    commitment_path = _resolve(root_path, str(commitment_ref.get("path", "")))
    commitment = _read_json(commitment_path)
    checks.update(
        _check_commitment(
            commitment,
            commitment_path,
            commitment_ref,
            commitment_schema=commitment_schema,
            protocol_logical=protocol_logical,
            block_id=block_id,
            generation_seed=generation_seed,
            pool_sha=pool_sha,
            universe_sha=universe_sha,
            scene_ids=scene_ids,
            methods=methods,
            exact_attacks=exact_attacks,
            payload=payload,
        )
    )

    authorization_path = _resolve(root_path, str(authorization_ref.get("path", "")))
    authorization = _read_json(authorization_path)
    checks.update(
        _check_authorization(
            authorization,
            authorization_path,
            authorization_ref,
            authorization_schema=authorization_schema,
            protocol_logical=protocol_logical,
            commitment_ref=commitment_ref,
            block_id=block_id,
            pool_sha=pool_sha,
            universe_sha=universe_sha,
            scene_ids=scene_ids,
            methods=methods,
            exact_attacks=exact_attacks,
            evidence_class=evidence_class,
        )
    )

    marker_path = _resolve(root_path, str(marker_ref.get("path", "")))
    marker = _read_json(marker_path)
    checks.update(
        _check_started_marker(
            marker,
            marker_path,
            marker_ref,
            path,
            root_path,
            marker_schema=marker_schema,
            protocol_logical=protocol_logical,
            commitment_ref=commitment_ref,
            authorization_ref=authorization_ref,
            block_id=block_id,
            pool_sha=pool_sha,
            universe_sha=universe_sha,
            scene_ids=scene_ids,
            methods=methods,
            exact_attacks=exact_attacks,
        )
    )

    checks.update(
        _check_evidence_boundary(
            evidence_class=evidence_class,
            result=payload,
            protocol=protocol,
            commitment=commitment,
            authorization=authorization,
        )
    )

    pool_checks, pool_facts, loaded_pool = _check_candidate_pool(
        commitment,
        root_path,
        block_id=block_id,
        generation_seed=generation_seed,
        pool_sha=pool_sha,
        universe_sha=universe_sha,
        scene_ids=scene_ids,
        marker=marker,
        authorization=authorization,
        exact_attacks=exact_attacks,
    )
    checks.update(pool_checks)

    # The frozen experiment parameters come from the protocol, never from the
    # result's own restatement of them; the restatement is separately bound.
    experiment = (protocol or {}).get("experiment")
    experiment = experiment if isinstance(experiment, Mapping) else {}
    parallel_slots = _as_int(experiment.get("parallel_slots"))
    per_scene_attack_cap = _as_int(experiment.get("per_scene_attack_cap"))
    uncertainty_weight = _finite(experiment.get("uncertainty_weight"))
    replay_tolerance = _finite(experiment.get("anchor_replay_tolerance"))
    declared_config = payload.get("base_validation_config")
    declared_config = declared_config if isinstance(declared_config, Mapping) else {}
    checks["result_config_restates_the_frozen_experiment"] = bool(experiment) and (
        _as_int(declared_config.get("parallel_slots")) == parallel_slots
        and _as_int(declared_config.get("per_scene_attack_cap"))
        == per_scene_attack_cap
        and _finite(declared_config.get("uncertainty_weight")) == uncertainty_weight
        and _as_int(declared_config.get("seed")) == generation_seed
    )

    journal_ref = payload.get("execution_journal") or {}
    journal_path = _resolve(root_path, str(journal_ref.get("path", "")))
    # Every link the marker names, the journal header must name too.  A header
    # that binds only the marker leaves the journal attachable to any block.
    expected_header = {
        "block_id": block_id,
        "protocol_logical_sha256": protocol_logical,
        "preflight_logical_sha256": str(commitment_ref.get("logical_sha256", "")),
        "authorization_id": str(authorization_ref.get("authorization_id", "")),
        "authorization_logical_sha256": str(
            authorization_ref.get("logical_sha256", "")
        ),
        "candidate_pool_sha256": pool_sha,
        "candidate_universe_sha256": universe_sha,
        "scene_ids_in_frozen_order": list(scene_ids),
        "selection_methods": list(methods),
        "authorized_attack_rollouts_per_method": exact_attacks,
        "result_path": str((marker or {}).get("result_path", "")),
        "marker_logical_sha256": str(marker_ref.get("logical_sha256", "")),
    }
    journal_checks, per_method_batch_sizes = _check_execution_journal(
        journal_ref,
        journal_path,
        marker,
        marker_path,
        loaded_pool,
        reports=reports,
        methods=methods,
        marker_ref=payload.get("started_marker") or {},
        native_total=payload.get("native_attack_rollouts"),
        parallel_slots=parallel_slots,
        root_path=root_path,
        expected_header=expected_header,
    )
    checks.update(journal_checks)
    checks.update(
        _check_rows_against_pool(
            reports, methods, loaded_pool, replay_tolerance=replay_tolerance
        )
    )
    checks.update(
        _check_selector_replay(
            reports,
            methods,
            loaded_pool,
            seed=generation_seed,
            uncertainty_weight=uncertainty_weight,
            per_scene_attack_cap=per_scene_attack_cap,
            parallel_slots=parallel_slots,
            per_method_batch_sizes=per_method_batch_sizes,
        )
    )

    comparison = summarize_block(
        str(payload.get("block_id", path.stem)), reports, targets=targets
    )
    checks["reports_match_the_recorded_candidate_universe"] = (
        comparison.candidate_universe_sha256 == universe_sha
    )

    provenance = ExecutionProvenance(
        block_id=block_id,
        generation_seed=generation_seed,
        protocol_path=str(protocol_ref.get("path", "")),
        protocol_file_sha256=str(protocol_ref.get("file_sha256", "")),
        protocol_logical_sha256=protocol_logical,
        commitment_path=str(commitment_ref.get("path", "")),
        commitment_file_sha256=str(commitment_ref.get("file_sha256", "")),
        commitment_logical_sha256=str(commitment_ref.get("logical_sha256", "")),
        authorization_path=str(authorization_ref.get("path", "")),
        authorization_file_sha256=str(authorization_ref.get("file_sha256", "")),
        authorization_logical_sha256=str(authorization_ref.get("logical_sha256", "")),
        authorization_id=str(authorization_ref.get("authorization_id", "")),
        candidate_pool_manifest_path=str(pool_facts["manifest_path"]),
        candidate_pool_manifest_file_sha256=str(pool_facts["manifest_file_sha256"]),
        candidate_pool_states_path=str(pool_facts["states_path"]),
        candidate_pool_states_file_sha256=str(pool_facts["states_file_sha256"]),
        candidate_pool_sha256=pool_sha,
        candidate_count=int(pool_facts["candidate_count"]),
        candidate_universe_sha256=universe_sha,
        started_marker_path=str(marker_ref.get("path", "")),
        started_marker_file_sha256=str(marker_ref.get("file_sha256", "")),
        started_marker_logical_sha256=str(marker_ref.get("logical_sha256", "")),
        result_path=str(path),
        result_file_sha256=_safe_file_sha256(path) or "",
        result_logical_sha256=result_logical or "",
        planner_identity_logical_sha256=str(
            (payload.get("planner_identity") or {}).get("logical_sha256", "")
        ),
        world_model_checkpoint_sha256=str(
            payload.get("world_model_checkpoint_sha256", "")
        ),
        planner_checkpoint_sha256=str(payload.get("planner_checkpoint_sha256", "")),
        dataset_identity_sha256=str(payload.get("runtime_view_manifest_sha256", "")),
        evidence_class=evidence_class,
        scene_ids=scene_ids,
        selection_methods=methods,
        exact_attack_rollouts_per_method=exact_attacks,
        chain_checks=checks,
    )
    return replace(comparison, provenance=provenance)


def _safe_file_sha256(path: Path) -> str | None:
    try:
        return file_sha256(path)
    except OSError:
        return None


def _verify_commitment_chain(
    blocks: Sequence[BlockComparison], binding: FrozenProtocolBinding | None
) -> CommitmentChainVerification:
    """Check that every compared block came out of one pre-frozen protocol."""

    rows = [block.provenance for block in blocks]
    present = [row for row in rows if row is not None]
    checks: dict[str, bool] = {
        "every_block_bound_to_a_result_artifact": len(present) == len(blocks)
        and bool(blocks),
        "every_block_chain_verified": bool(present)
        and all(row.chain_verified for row in present),
        "one_protocol_across_blocks": bool(present)
        and len({row.protocol_logical_sha256 for row in present}) == 1
        and len({row.protocol_file_sha256 for row in present}) == 1,
        "one_evidence_class_across_blocks": bool(present)
        and len({row.evidence_class for row in present}) == 1,
        "one_planner_identity_across_blocks": bool(present)
        and len({row.planner_identity_logical_sha256 for row in present}) == 1,
        "one_world_model_across_blocks": bool(present)
        and len({row.world_model_checkpoint_sha256 for row in present}) == 1,
        "one_dataset_identity_across_blocks": bool(present)
        and len({row.dataset_identity_sha256 for row in present}) == 1,
        "block_ids_are_distinct": len({row.block_id for row in present})
        == len(present)
        and bool(present),
        "started_markers_are_distinct": len(
            {row.started_marker_logical_sha256 for row in present}
        )
        == len(present)
        and bool(present),
        "authorizations_are_distinct": bool(present)
        and len({row.authorization_logical_sha256 for row in present}) == len(present)
        and len({row.authorization_id for row in present}) == len(present),
        "candidate_pools_are_distinct": len(
            {row.candidate_pool_sha256 for row in present}
        )
        == len(present)
        and bool(present),
        "scene_ids_are_unique_within_each_block": bool(present)
        and all(len(set(row.scene_ids)) == len(row.scene_ids) for row in present),
        "scene_sets_are_disjoint": bool(present)
        and sum(len(set(row.scene_ids)) for row in present)
        == len({scene for row in present for scene in row.scene_ids}),
        "one_method_order_across_blocks": bool(present)
        and len({row.selection_methods for row in present}) == 1,
        "one_attack_budget_across_blocks": bool(present)
        and len({row.exact_attack_rollouts_per_method for row in present}) == 1,
        "one_planner_checkpoint_across_blocks": bool(present)
        and len({row.planner_checkpoint_sha256 for row in present}) == 1,
        "protocol_matches_the_frozen_binding": binding is not None
        and bool(present)
        and all(
            row.protocol_logical_sha256 == binding.protocol_logical_sha256
            and row.protocol_file_sha256 == binding.protocol_file_sha256
            for row in present
        ),
        "evidence_class_matches_the_frozen_binding": binding is not None
        and bool(present)
        and all(row.evidence_class == binding.evidence_class for row in present),
    }
    failures = tuple(sorted(key for key, ok in checks.items() if not ok))
    return CommitmentChainVerification(
        verified=not failures,
        checks=checks,
        failures=failures,
        blocks_with_provenance=len(present),
        blocks_total=len(blocks),
    )


@dataclass(frozen=True)
class AcceleratedValidationReport:
    """What ``validate`` could not say on its own: how much faster, versus what."""

    primary_method: str
    baselines: tuple[str, ...]
    targets: tuple[int, ...]
    blocks: int
    statistical_unit: str
    pooled: Mapping[str, PooledMethodSummary]
    speedups: tuple[SpeedupAgainstBaseline, ...]
    gate: ConfirmationGate | None
    binding: FrozenProtocolBinding | None = None
    binding_verification: BindingVerification | None = None
    gate_results: Mapping[str, Mapping[str, bool]] = field(default_factory=dict)
    numeric_gate_passed: bool | None = None
    commitment_verification: CommitmentChainVerification | None = None
    external_witness: ExternalWitnessAttestation | None = None
    claim_checks: Mapping[str, bool] = field(default_factory=dict)
    claim_blockers: tuple[str, ...] = ()
    block_comparisons: tuple[BlockComparison, ...] = ()
    residual_limitations: tuple[str, ...] = RESIDUAL_EVIDENCE_LIMITATIONS
    claim_boundary: str = (
        "network predictions prioritize tests; only simulator results establish "
        "failures.  A numeric gate is arithmetic about one dataset.  "
        "internally_audited_acceleration_supported additionally requires "
        "sufficient blocks, an identifiable collision retention, a significant "
        "primary sign test, a coherent evidence boundary across protocol, "
        "commitment, authorization and result, and a runner-enforced "
        "pre-execution commitment chain from every result back to that one "
        "protocol, with the guard's hash-chained execution journal as the "
        "authority on batch boundaries and the selector order replayed from the "
        "frozen pool.  formal_preregistered_claim_available requires all of "
        "that AND an external immutable witness whose binding to the protocol "
        "digest was checked by an independent verifier outside this "
        "repository.  No such verifier is integrated, so that conclusion is "
        "False by construction: an operator attestation is recorded as pending "
        "human follow-up and cannot move any claim boolean.  "
        "speedup_claim_available is an alias of the formal conclusion, never "
        "of the internal one"
    )

    @property
    def evidence_class(self) -> str | None:
        return None if self.binding is None else self.binding.evidence_class

    @property
    def execution_provenance(self) -> tuple[ExecutionProvenance, ...]:
        return tuple(
            block.provenance
            for block in self.block_comparisons
            if block.provenance is not None
        )

    @property
    def internally_audited_acceleration_supported(self) -> bool:
        """Everything this repository can check, and nothing it cannot.

        True means: the numbers cleared pre-frozen margins, the design had
        enough blocks and events, the primary sign test was significant, the
        evidence boundary is coherent, and every result traces back through an
        opened commitment chain to one protocol.  It does **not** mean the
        protocol predates the outcomes in any externally checkable sense.
        """

        if self.gate is None or not self.claim_checks:
            return False
        return all(self.claim_checks.values())

    @property
    def external_witness_closes_temporal_priority(self) -> bool:
        witness = self.external_witness
        return witness is not None and witness.closes_temporal_priority_for(
            self.binding
        )

    @property
    def external_witness_independently_verified(self) -> bool:
        """Whether any verifier outside this tree checked the witness.

        Structurally ``False`` while :data:`EXTERNAL_WITNESS_VERIFIERS` is
        empty.  An operator attestation -- however confidently phrased, whatever
        registry URL it names, whatever publication time it asserts -- is not a
        verification, because whoever can write the attestation can write the
        assertion.
        """

        return bool(EXTERNAL_WITNESS_VERIFIERS) and (
            self.external_witness_closes_temporal_priority
        )

    @property
    def formal_preregistered_claim_available(self) -> bool:
        """The internal conclusion plus an *independently verified* witness.

        No such verifier is integrated, so this is ``False`` by construction
        rather than by policy: there is no string a caller can pass, and no
        object it can hand-build, that opens it.  That is the honest state of
        the evidence, not a placeholder to be relaxed later.
        """

        return (
            self.internally_audited_acceleration_supported
            and self.external_witness_independently_verified
        )

    @property
    def speedup_claim_available(self) -> bool:
        """Alias of :attr:`formal_preregistered_claim_available`.

        Kept because callers and artifacts already read this name, and pointed
        at the *formal* conclusion so the name cannot be read as licensing a
        claim the evidence does not support.
        """

        return self.formal_preregistered_claim_available

    def to_mapping(self) -> dict[str, Any]:
        return {
            "primary_method": self.primary_method,
            "baselines": list(self.baselines),
            "targets": list(self.targets),
            "blocks": self.blocks,
            "statistical_unit": self.statistical_unit,
            "pooled": {
                method: summary.to_mapping()
                for method, summary in sorted(self.pooled.items())
            },
            "speedups": [row.to_mapping() for row in self.speedups],
            "gate": None if self.gate is None else self.gate.to_mapping(),
            "gate_identity_sha256": (
                None if self.gate is None else self.gate.identity_sha256
            ),
            "binding": None if self.binding is None else self.binding.to_mapping(),
            "binding_verification": (
                None
                if self.binding_verification is None
                else self.binding_verification.to_mapping()
            ),
            "commitment_verification": (
                None
                if self.commitment_verification is None
                else self.commitment_verification.to_mapping()
            ),
            "execution_provenance": [
                row.to_mapping() for row in self.execution_provenance
            ],
            "gate_results": {
                key: dict(value) for key, value in sorted(self.gate_results.items())
            },
            "numeric_gate_passed": self.numeric_gate_passed,
            "claim_checks": dict(sorted(self.claim_checks.items())),
            "claim_blockers": list(self.claim_blockers),
            "evidence_class": self.evidence_class,
            "external_witness": (
                None if self.external_witness is None else self.external_witness.to_mapping()
            ),
            "external_witness_closes_temporal_priority": (
                self.external_witness_closes_temporal_priority
            ),
            "external_witness_independently_verified": (
                self.external_witness_independently_verified
            ),
            "external_witness_verifiers_available": list(
                EXTERNAL_WITNESS_VERIFIERS
            ),
            "internally_audited_acceleration_supported": (
                self.internally_audited_acceleration_supported
            ),
            "formal_preregistered_claim_available": (
                self.formal_preregistered_claim_available
            ),
            "speedup_claim_available": self.speedup_claim_available,
            "residual_limitations": list(self.residual_limitations),
            "block_comparisons": [row.to_mapping() for row in self.block_comparisons],
            "claim_boundary": self.claim_boundary,
        }



def _mean(values: Sequence[float]) -> float:
    return float(statistics.fmean(float(value) for value in values))


def _sign_test(differences: Sequence[float]) -> SignTest:
    positive = sum(value > 0.0 for value in differences)
    negative = sum(value < 0.0 for value in differences)
    ties = len(differences) - positive - negative
    nonzero = positive + negative
    if nonzero == 0:
        p_value = 1.0
    else:
        tail = min(positive, negative)
        probability = sum(math.comb(nonzero, index) for index in range(tail + 1))
        p_value = min(1.0, 2.0 * probability / float(2**nonzero))
    return SignTest(
        positive_blocks=positive,
        negative_blocks=negative,
        tied_blocks=ties,
        exact_two_sided_p=p_value,
    )


def _endpoint(report: Mapping[str, Any], target: int) -> MethodEndpoint:
    key = str(target)
    rounds_to = report["rounds_to_mode_count"]
    rollouts_to = report["rollouts_to_mode_count"]
    reached = key in rounds_to
    return MethodEndpoint(
        target=target,
        reached=reached,
        right_censored_parallel_rounds=(
            int(rounds_to[key]) if reached else int(report["parallel_rounds"]) + 1
        ),
        right_censored_attack_rollouts=(
            int(rollouts_to[key]) if reached else int(report["attack_rollouts"]) + 1
        ),
    )


def summarize_block(
    block_id: str,
    reports: Mapping[str, Any],
    *,
    targets: Sequence[int],
) -> BlockComparison:
    """Reduce one block's per-method reports to comparable terminal states.

    ``reports`` maps a selection method to either a
    :class:`~worldflowtest.validation_api.PlannerValidationReport` or its
    ``to_mapping()`` form.  Every method must report the identical candidate
    universe: a comparison across different candidate pools is not a comparison
    of selectors.
    """

    if not reports:
        raise ValueError("a block comparison needs at least one method")
    resolved = {
        method: (value if isinstance(value, Mapping) else value.to_mapping())
        for method, value in reports.items()
    }
    universes = {str(row["candidate_universe_sha256"]) for row in resolved.values()}
    if len(universes) != 1:
        raise ValueError(
            "selectors did not share one candidate universe; "
            f"observed {sorted(universes)}"
        )
    ordered_targets = tuple(int(value) for value in targets)
    if not ordered_targets or len(set(ordered_targets)) != len(ordered_targets):
        raise ValueError("targets must be non-empty and unique")

    summaries: dict[str, BlockMethodSummary] = {}
    for method, report in resolved.items():
        verified = list(report["verified_results"])
        summaries[method] = BlockMethodSummary(
            method=method,
            attack_rollouts=int(report["attack_rollouts"]),
            parallel_rounds=int(report["parallel_rounds"]),
            # A collision produced by an inadmissible attack is not a valid
            # collision, and the safety gate is a ratio of *valid* collisions.
            # Counting the invalid ones here would let a selector that degraded
            # execution validity report perfect retention.
            valid_collisions=sum(
                bool(row["collision"]) and not bool(row["invalid_attack"])
                for row in verified
            ),
            distinct_collision_modes=len(report["distinct_collision_modes"]),
            invalid_attacks=sum(bool(row["invalid_attack"]) for row in verified),
            offroad_attacks=sum(bool(row["offroad"]) for row in verified),
            offroad_observed_attacks=sum(
                _offroad_label_observed(row) for row in verified
            ),
            endpoints={
                target: _endpoint(report, target) for target in ordered_targets
            },
        )
    return BlockComparison(
        block_id=str(block_id),
        candidate_universe_sha256=universes.pop(),
        summaries=summaries,
    )


def _pool(
    method: str, blocks: Sequence[BlockComparison], targets: Sequence[int]
) -> PooledMethodSummary:
    rows = [block.summaries[method] for block in blocks]
    attacks = sum(row.attack_rollouts for row in rows)
    if attacks <= 0:
        raise ValueError(f"method {method!r} executed no attack rollouts")
    invalid_attacks = sum(row.invalid_attacks for row in rows)
    offroad_observed = sum(row.offroad_observed_attacks for row in rows)
    offroad_attacks = sum(row.offroad_attacks for row in rows)
    admissible_attacks = attacks - invalid_attacks
    return PooledMethodSummary(
        method=method,
        blocks=len(rows),
        attack_rollouts=attacks,
        valid_collisions=sum(row.valid_collisions for row in rows),
        pooled_invalid_rate=invalid_attacks / attacks,
        offroad_observed_attacks=offroad_observed,
        offroad_observation_complete=(
            admissible_attacks > 0 and offroad_observed == admissible_attacks
        ),
        pooled_offroad_rate=(
            offroad_attacks / offroad_observed
            if offroad_observed > 0
            else None
        ),
        mean_terminal_distinct_collision_modes=_mean(
            [row.distinct_collision_modes for row in rows]
        ),
        target_reached_blocks={
            target: sum(row.endpoints[target].reached for row in rows)
            for target in targets
        },
        mean_right_censored_parallel_rounds={
            target: _mean(
                [row.endpoints[target].right_censored_parallel_rounds for row in rows]
            )
            for target in targets
        },
        mean_right_censored_attack_rollouts={
            target: _mean(
                [row.endpoints[target].right_censored_attack_rollouts for row in rows]
            )
            for target in targets
        },
    )


def _claim_checks(
    *,
    gate: ConfirmationGate,
    binding: FrozenProtocolBinding | None,
    verification: BindingVerification | None,
    chain: CommitmentChainVerification | None,
    numeric_gate_passed: bool,
    blocks: int,
    primary_row: SpeedupAgainstBaseline,
) -> dict[str, bool]:
    """Split "the file is intact" from "the file predates the outcomes".

    ``protocol_integrity_verified`` is what a self-consistent protocol file can
    establish on its own, which is nothing about ordering.
    ``preoutcome_commitment_verified`` is the separate, stronger claim that the
    results were produced by executing that protocol.
    """

    return {
        "numeric_gate_passed": numeric_gate_passed,
        "minimum_blocks": blocks >= gate.minimum_blocks,
        "minimum_baseline_valid_collisions": (
            primary_row.baseline_valid_collisions
            >= gate.minimum_baseline_valid_collisions
        ),
        "collision_retention_identifiable": (
            primary_row.collision_retention_identifiable
        ),
        "primary_parallel_round_significance": (
            primary_row.parallel_round_sign_test.exact_two_sided_p
            <= gate.significance_alpha
        ),
        "primary_attack_rollout_significance": (
            primary_row.attack_rollout_sign_test.exact_two_sided_p
            <= gate.significance_alpha
        ),
        "protocol_integrity_verified": (
            binding is not None and verification is not None and verification.verified
        ),
        "preoutcome_commitment_verified": (
            chain is not None and chain.verified
        ),
        "evidence_class_permits_formal_claim": (
            binding is not None and binding.allows_formal_claim
        ),
    }


def compare(
    blocks: Sequence[BlockComparison],
    *,
    primary: str,
    baselines: Sequence[str],
    targets: Sequence[int],
    gate: ConfirmationGate | None = None,
    binding: FrozenProtocolBinding | None = None,
    external_witness: ExternalWitnessAttestation | None = None,
    statistical_unit: str = "one block",
) -> AcceleratedValidationReport:
    """Turn per-block selector results into speedups against each baseline.

    ``gate`` and ``binding`` come from :func:`load_frozen_gate`, which verifies
    that the protocol file is internally intact.  That alone licenses nothing:
    a protocol written after the outcomes is just as self-consistent as one
    written before them.  A formal claim additionally needs every block to have
    been loaded with :func:`load_block_result`, so that each result carries the
    commitment chain -- commitment, STARTED marker, candidate pool -- linking it
    back to this one protocol.

    Without either, the report still states every ratio, but
    :attr:`AcceleratedValidationReport.speedup_claim_available` stays ``False``.
    """

    if not blocks:
        raise ValueError("at least one block is required")
    if binding is not None and gate is None:
        raise ValueError("a protocol binding without its gate cannot be evaluated")
    ordered_targets = tuple(int(value) for value in targets)
    if not ordered_targets or len(set(ordered_targets)) != len(ordered_targets):
        raise ValueError("targets must be non-empty and unique")
    ordered_baselines = tuple(str(value) for value in baselines)
    if not ordered_baselines or len(set(ordered_baselines)) != len(ordered_baselines):
        raise ValueError("baselines must be non-empty and unique")
    if primary in ordered_baselines:
        raise ValueError("the primary method cannot also be a baseline")
    if gate is not None:
        if gate.primary_baseline not in ordered_baselines:
            raise ValueError(
                "the frozen gate names a primary baseline that was not compared"
            )
        if gate.primary_target not in ordered_targets:
            raise ValueError(
                "the frozen gate names a primary target that was not reported"
            )
    required = {primary, *ordered_baselines}
    for block in blocks:
        missing = required - set(block.summaries)
        if missing:
            raise ValueError(f"block {block.block_id!r} lacks methods {sorted(missing)}")
        for target in ordered_targets:
            for method in required:
                if target not in block.summaries[method].endpoints:
                    raise ValueError(
                        f"block {block.block_id!r} lacks target {target} for {method!r}"
                    )

    pooled = {
        method: _pool(method, blocks, ordered_targets)
        for method in sorted(required)
    }
    primary_pool = pooled[primary]

    speedups: list[SpeedupAgainstBaseline] = []
    for baseline in ordered_baselines:
        other = pooled[baseline]
        for target in ordered_targets:
            primary_rounds = primary_pool.mean_right_censored_parallel_rounds[target]
            primary_attacks = primary_pool.mean_right_censored_attack_rollouts[target]
            if primary_rounds <= 0.0 or primary_attacks <= 0.0:
                raise ValueError("primary endpoint means must be positive")
            round_differences = [
                float(
                    block.summaries[baseline]
                    .endpoints[target]
                    .right_censored_parallel_rounds
                    - block.summaries[primary]
                    .endpoints[target]
                    .right_censored_parallel_rounds
                )
                for block in blocks
            ]
            rollout_differences = [
                float(
                    block.summaries[baseline]
                    .endpoints[target]
                    .right_censored_attack_rollouts
                    - block.summaries[primary]
                    .endpoints[target]
                    .right_censored_attack_rollouts
                )
                for block in blocks
            ]
            # A zero baseline event count leaves retention undefined, not one.
            retention = (
                None
                if other.valid_collisions == 0
                else primary_pool.valid_collisions / other.valid_collisions
            )
            offroad_delta = (
                100.0
                * (
                    primary_pool.pooled_offroad_rate
                    - other.pooled_offroad_rate
                )
                if primary_pool.offroad_observation_complete
                and other.offroad_observation_complete
                and primary_pool.pooled_offroad_rate is not None
                and other.pooled_offroad_rate is not None
                else None
            )
            speedups.append(
                SpeedupAgainstBaseline(
                    baseline=baseline,
                    target=target,
                    parallel_round_speedup=(
                        other.mean_right_censored_parallel_rounds[target]
                        / primary_rounds
                    ),
                    attack_rollout_speedup=(
                        other.mean_right_censored_attack_rollouts[target]
                        / primary_attacks
                    ),
                    target_reached_blocks_delta=(
                        primary_pool.target_reached_blocks[target]
                        - other.target_reached_blocks[target]
                    ),
                    terminal_modes_delta=(
                        primary_pool.mean_terminal_distinct_collision_modes
                        - other.mean_terminal_distinct_collision_modes
                    ),
                    valid_collision_retention=retention,
                    baseline_valid_collisions=other.valid_collisions,
                    primary_valid_collisions=primary_pool.valid_collisions,
                    invalid_rate_delta_pp=(
                        100.0
                        * (
                            primary_pool.pooled_invalid_rate
                            - other.pooled_invalid_rate
                        )
                    ),
                    offroad_rate_delta_pp=offroad_delta,
                    baseline_offroad_observed_attacks=(
                        other.offroad_observed_attacks
                    ),
                    primary_offroad_observed_attacks=(
                        primary_pool.offroad_observed_attacks
                    ),
                    parallel_round_sign_test=_sign_test(round_differences),
                    attack_rollout_sign_test=_sign_test(rollout_differences),
                )
            )

    gate_results: dict[str, dict[str, bool]] = {}
    numeric_gate_passed: bool | None = None
    claim_checks: dict[str, bool] = {}
    verification: BindingVerification | None = None
    chain: CommitmentChainVerification | None = None
    if gate is not None:
        for row in speedups:
            gate_results[f"{row.baseline}@{row.target}"] = gate.evaluate(row)
        numeric_gate_passed = all(
            all(checks.values()) for checks in gate_results.values()
        )
        if binding is not None:
            verification = binding.verify(gate)
        chain = _verify_commitment_chain(blocks, binding)
        primary_row = next(
            row
            for row in speedups
            if row.baseline == gate.primary_baseline and row.target == gate.primary_target
        )
        claim_checks = _claim_checks(
            gate=gate,
            binding=binding,
            verification=verification,
            chain=chain,
            numeric_gate_passed=numeric_gate_passed,
            blocks=len(blocks),
            primary_row=primary_row,
        )

    return AcceleratedValidationReport(
        primary_method=primary,
        baselines=ordered_baselines,
        targets=ordered_targets,
        blocks=len(blocks),
        statistical_unit=statistical_unit,
        pooled=pooled,
        speedups=tuple(speedups),
        gate=gate,
        binding=binding,
        binding_verification=verification,
        commitment_verification=chain,
        external_witness=external_witness,
        gate_results=gate_results,
        numeric_gate_passed=numeric_gate_passed,
        claim_checks=claim_checks,
        claim_blockers=tuple(
            sorted(key for key, ok in claim_checks.items() if not ok)
        ),
        block_comparisons=tuple(blocks),
    )
