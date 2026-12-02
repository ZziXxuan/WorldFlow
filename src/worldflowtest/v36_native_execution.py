"""Fail-closed control of v36 native attack execution.

Sealed-residual scenes are consumed permanently the first time an attack runs on
them, so the dangerous failure is not a crash -- it is a *retry*.  A block that
died halfway and was restarted would spend a second, unrecorded set of rollouts
on scenes that can never be replenished, and nothing in the artifact would say
so.  Checking whether the result file already exists does not prevent this: the
result is written after execution, so a crash leaves no evidence at all.

The order that does prevent it is a marker created before the first attack with
``O_CREAT | O_EXCL``, which the kernel makes atomic against concurrent creators.
Once the marker exists the block is spent, whether or not a result was ever
produced, and re-running requires a human to look at what happened.

*Before the first attack* has to be read narrowly.  Writing the marker at the
top of a runner marks the block as consumed while a missing checkpoint, an
unavailable GPU or a MetaDrive initialization failure is still perfectly
recoverable -- the block would be permanently burned having executed zero
attacks.  :class:`OneShotNativeExecutionGuard` therefore creates the marker
inside ``execute_attacks``, on the first non-empty batch: everything that can
fail cheaply has already failed by then, and nothing irreversible has happened
yet.  A failure before that batch leaves no marker and the block stays runnable.

The guard also writes the **execution journal**: a hash-chained, per-entry
fsynced record of every real ``execute_attacks`` call.  Without it the only
evidence of where the batch boundaries fell is the report's own
``discovery_curve``, and a curve is just a summary -- the same attack rows can
be re-segmented into different batches, the curve rebuilt around them, and both
the parallel-round endpoints and (for the adaptive selector) the selection order
itself silently change while every digest still reproduces.

Each batch is journalled **twice**.  The ``started`` entry is written and
fsynced before the delegate is called and carries a canonical digest of every
request; the ``completed`` entry is written after it returns and carries one of
every outcome.  Binding candidate ids alone was not enough: keeping the journal,
the ids and the order untouched while rewriting what the simulator was said to
have answered, then rebuilding every summary around it, produced a chain that
verified end to end with a different measured speedup.  Two entries also mean a
process killed mid-batch leaves an opened batch with no completion -- durable
evidence that scenes may have been spent with nothing recording the answer.

The scope of that chain, stated plainly: it is **runner-enforced and
crash-auditable, not cryptographically immutable**.  Editing or removing an
entry invalidates every digest after it, but the tip is not anchored outside
this repository, so an operator with write access can rewrite the journal and
the result that cites it together.  Closing that would need the post-execution
result and journal digests archived or signed by an independent party; an
external timestamp on the protocol alone establishes only that the protocol
predates execution, never what the outcomes were.

This module also holds the per-block authorization record and the exact-count
enforcement.  ``<= cap`` is not enough: a method that ran out of candidates and
executed fewer attacks than its peers produces an unmatched comparison, which is
precisely the defect that made the v35.1 pilot's budget unspendable.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .provenance import canonical_sha256
from .v36_execution_digest import outcome_digest, request_digest

__all__ = [
    "AUTHORIZATION_SCHEMA",
    "ENTRY_ABORTED",
    "ENTRY_COMPLETED",
    "ENTRY_STARTED",
    "JOURNAL_SCHEMA",
    "STARTED_MARKER_SCHEMA",
    "BatchReceipt",
    "BlockAuthorization",
    "ExecutionMarkerExistsError",
    "JournalEntry",
    "JournalReadResult",
    "NativeExecutionJournal",
    "OneShotNativeExecutionGuard",
    "StartedMarker",
    "create_started_marker",
    "enforce_exact_attack_counts",
    "load_block_authorization",
    "read_execution_journal",
    "read_started_marker",
    "refuse_if_already_started",
]

AUTHORIZATION_SCHEMA = "worldflowtest.v36_block_native_attack_authorization_v1"
STARTED_MARKER_SCHEMA = "worldflowtest.v36_block_started_marker_v1"
JOURNAL_SCHEMA = "worldflowtest.v36_native_execution_journal_v1"

#: The chain's anchor.  A first entry whose predecessor is anything else was
#: not the first entry.
JOURNAL_GENESIS_SHA256 = "0" * 64
_JOURNAL_STRUCTURAL_HEADER_FIELDS = frozenset(
    {
        "schema",
        "entry_kind",
        "batch_ordinal",
        "opened_at_utc",
        "previous_sha256",
        "entry_sha256",
    }
)


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


class ExecutionMarkerExistsError(RuntimeError):
    """Raised when a block has already begun native execution."""


@dataclass(frozen=True)
class BlockAuthorization:
    """One human decision to spend one block's irreplaceable scenes.

    Authorization is per block, never per protocol: approving block 0 says
    nothing about block 1, and a single protocol-wide flag would let a loop
    consume every remaining sealed-residual scene from one approval.
    """

    authorization_id: str
    block_id: int
    protocol_logical_sha256: str
    candidate_pool_sha256: str
    candidate_universe_sha256: str
    authorized_attack_rollouts_per_method: int
    selection_methods: tuple[str, ...]
    scene_ids_in_frozen_order: tuple[str, ...]
    preflight_path: str
    preflight_file_sha256: str
    preflight_logical_sha256: str
    evidence_class: str
    development_only: bool
    formal_sealed_confirmation: bool
    standalone_iclr_acceleration_claim_allowed: bool
    scope: str
    logical_sha256: str

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema": AUTHORIZATION_SCHEMA,
            "authorization_id": self.authorization_id,
            "block_id": self.block_id,
            "protocol_logical_sha256": self.protocol_logical_sha256,
            "candidate_pool_sha256": self.candidate_pool_sha256,
            "candidate_universe_sha256": self.candidate_universe_sha256,
            "authorized_attack_rollouts_per_method": (
                self.authorized_attack_rollouts_per_method
            ),
            "selection_methods": list(self.selection_methods),
            "scene_ids_in_frozen_order": list(self.scene_ids_in_frozen_order),
            "preflight": {
                "path": self.preflight_path,
                "file_sha256": self.preflight_file_sha256,
                "logical_sha256": self.preflight_logical_sha256,
            },
            "evidence_class": self.evidence_class,
            "development_only": self.development_only,
            "formal_sealed_confirmation": self.formal_sealed_confirmation,
            "standalone_iclr_acceleration_claim_allowed": (
                self.standalone_iclr_acceleration_claim_allowed
            ),
            "scope": self.scope,
        }


def _required(payload: Mapping[str, Any], field: str, path: Path) -> Any:
    """An absent field is a refusal, never a default.

    The offline verifier rejects an authorization that omits its preflight
    binding or its evidence boundary.  If the runner accepted the same file, the
    scenes would already be spent by the time anyone found out -- so the runner
    must be at least as strict, and it must be strict *here*, before setup.
    """

    if field not in payload:
        raise ValueError(f"v36 block authorization lacks {field!r}: {path}")
    return payload[field]


def _required_bool(payload: Mapping[str, Any], field: str, path: Path) -> bool:
    value = _required(payload, field, path)
    if not isinstance(value, bool):
        raise TypeError(f"v36 block authorization field {field!r} must be a boolean")
    return value


def _required_str(payload: Mapping[str, Any], field: str, path: Path) -> str:
    value = _required(payload, field, path)
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"v36 block authorization field {field!r} must be a non-empty string"
        )
    return value


def load_block_authorization(
    path: Path,
    *,
    block_id: int,
    protocol_logical_sha256: str,
    candidate_pool_sha256: str,
    candidate_universe_sha256: str,
    expected_preflight: Mapping[str, Any],
    expected_scene_ids: Sequence[str],
    expected_selection_methods: Sequence[str],
    expected_attack_rollouts_per_method: int,
    expected_evidence_boundary: Mapping[str, Any],
) -> BlockAuthorization:
    """Load one block authorization and bind every field, or refuse to run.

    The caller passes what the protocol and the phase-A commitment already say;
    nothing here is taken on the authorization's own word.  A file that omits
    its preflight binding, its evidence class or its development boundary is
    refused outright rather than defaulted -- the previous version accepted such
    a file and would have consumed the block, leaving an artifact that a later
    verifier correctly rejects.
    """

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"v36 block authorization is not a JSON object: {path}")
    if payload.get("schema") != AUTHORIZATION_SCHEMA:
        raise ValueError(f"not a v36 block authorization: {path}")
    unsigned = dict(payload)
    declared = unsigned.pop("logical_sha256", None)
    if not isinstance(declared, str) or declared != canonical_sha256(unsigned):
        raise ValueError(f"v36 block authorization identity changed: {path}")

    if int(_required(payload, "block_id", path)) != int(block_id):
        raise PermissionError(
            f"authorization is for block {payload['block_id']}, not {block_id}"
        )
    if _required_str(payload, "protocol_logical_sha256", path) != (
        protocol_logical_sha256
    ):
        raise PermissionError("authorization was issued against another protocol")
    if _required_str(payload, "candidate_pool_sha256", path) != candidate_pool_sha256:
        raise PermissionError("authorization was issued against another candidate pool")
    if _required_str(payload, "candidate_universe_sha256", path) != (
        candidate_universe_sha256
    ):
        raise PermissionError(
            "authorization was issued against another candidate universe"
        )

    preflight = _required(payload, "preflight", path)
    if not isinstance(preflight, Mapping):
        raise TypeError(f"v36 block authorization preflight must be a mapping: {path}")
    for field in ("path", "file_sha256", "logical_sha256"):
        if field not in preflight:
            raise ValueError(
                f"v36 block authorization preflight lacks {field!r}: {path}"
            )
        if str(preflight[field]) != str(expected_preflight[field]):
            raise PermissionError(
                f"authorization was issued against another preflight {field}"
            )

    budget = _required(payload, "authorized_attack_rollouts_per_method", path)
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("authorized attack budget must be a positive integer")
    if budget != int(expected_attack_rollouts_per_method):
        raise PermissionError(
            "authorized attack budget differs from the frozen protocol budget"
        )
    methods = tuple(str(v) for v in _required(payload, "selection_methods", path))
    if methods != tuple(str(v) for v in expected_selection_methods):
        raise PermissionError("authorization covers a different method set")
    scenes = tuple(str(v) for v in _required(payload, "scene_ids_in_frozen_order", path))
    if scenes != tuple(str(v) for v in expected_scene_ids):
        raise PermissionError("authorization covers a different scene set")

    # The evidence boundary is frozen by the protocol.  An authorization may
    # restate it; it may never move it.
    evidence_class = _required_str(payload, "evidence_class", path)
    development_only = _required_bool(payload, "development_only", path)
    formal_sealed = _required_bool(payload, "formal_sealed_confirmation", path)
    standalone = _required_bool(
        payload, "standalone_iclr_acceleration_claim_allowed", path
    )
    scope = _required_str(payload, "scope", path)
    observed_boundary = {
        "evidence_class": evidence_class,
        "development_only": development_only,
        "formal_sealed_confirmation": formal_sealed,
        "standalone_iclr_acceleration_claim_allowed": standalone,
    }
    for field, expected_value in dict(expected_evidence_boundary).items():
        if observed_boundary.get(field) != expected_value:
            raise PermissionError(
                f"authorization moved the frozen evidence boundary {field!r}: "
                f"{observed_boundary.get(field)!r} != {expected_value!r}"
            )

    return BlockAuthorization(
        authorization_id=_required_str(payload, "authorization_id", path),
        block_id=int(payload["block_id"]),
        protocol_logical_sha256=str(payload["protocol_logical_sha256"]),
        candidate_pool_sha256=str(payload["candidate_pool_sha256"]),
        candidate_universe_sha256=str(payload["candidate_universe_sha256"]),
        authorized_attack_rollouts_per_method=budget,
        selection_methods=methods,
        scene_ids_in_frozen_order=scenes,
        preflight_path=str(preflight["path"]),
        preflight_file_sha256=str(preflight["file_sha256"]),
        preflight_logical_sha256=str(preflight["logical_sha256"]),
        evidence_class=evidence_class,
        development_only=development_only,
        formal_sealed_confirmation=formal_sealed,
        standalone_iclr_acceleration_claim_allowed=standalone,
        scope=scope,
        logical_sha256=declared,
    )


@dataclass(frozen=True)
class StartedMarker:
    """Durable proof that native execution began, written before it did."""

    path: Path
    file_sha256: str
    logical_sha256: str
    payload: Mapping[str, Any]

    def to_mapping(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "file_sha256": self.file_sha256,
            "logical_sha256": self.logical_sha256,
            "payload": dict(self.payload),
        }


def _render(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def create_started_marker(path: Path, payload: Mapping[str, Any]) -> StartedMarker:
    """Claim a block exclusively, before the first native attack.

    ``O_CREAT | O_EXCL`` makes the claim atomic: exactly one process can create
    the marker, and a second attempt -- a concurrent worker or a restart after a
    crash -- raises :class:`ExecutionMarkerExistsError` instead of quietly
    spending the scenes again.  The bytes are fsynced before the descriptor
    closes so the claim survives a power loss, which is the case the marker
    exists for.
    """

    body = dict(payload)
    body["schema"] = STARTED_MARKER_SCHEMA
    body["started_at_utc"] = datetime.now(timezone.utc).isoformat()
    body["logical_sha256"] = canonical_sha256(
        {key: value for key, value in body.items() if key != "logical_sha256"}
    )
    rendered = _render(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o444)
    except FileExistsError as error:
        raise ExecutionMarkerExistsError(
            f"block already started native execution: {path}. "
            "A crashed block is never retried automatically; inspect the marker "
            "and decide by hand what was already spent."
        ) from error
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(rendered)
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)

    return StartedMarker(
        path=path,
        file_sha256=hashlib.sha256(rendered).hexdigest(),
        logical_sha256=str(body["logical_sha256"]),
        payload=body,
    )


def read_started_marker(path: Path) -> StartedMarker:
    """Read back a marker and verify it still carries its own digest."""

    raw = path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if payload.get("schema") != STARTED_MARKER_SCHEMA:
        raise ValueError(f"not a v36 started marker: {path}")
    unsigned = {
        key: value for key, value in payload.items() if key != "logical_sha256"
    }
    declared = payload.get("logical_sha256")
    if not isinstance(declared, str) or declared != canonical_sha256(unsigned):
        raise ValueError(f"v36 started marker identity changed: {path}")
    return StartedMarker(
        path=path,
        file_sha256=hashlib.sha256(raw).hexdigest(),
        logical_sha256=declared,
        payload=payload,
    )


#: The three entry kinds one batch can produce.
ENTRY_STARTED = "attack_batch_started"
ENTRY_COMPLETED = "attack_batch_completed"
ENTRY_ABORTED = "attack_batch_aborted"


@dataclass(frozen=True)
class JournalEntry:
    """One line of the journal: a batch opening, closing, or failing.

    A batch is written **twice**.  The ``started`` entry is fsynced *before*
    ``execute_attacks`` is called, so a process killed mid-batch leaves an
    opened batch with no completion -- durable evidence that scenes may have
    been spent without a recorded answer.  The ``completed`` entry, fsynced
    after the delegate returns, names the started entry it closes.

    Recording the batch only after the delegate returned, as the first version
    did, meant a ``SIGKILL`` between injection and return left no trace at all.
    """

    entry_kind: str
    batch_ordinal: int
    selection_method: str
    request_candidate_ids: tuple[str, ...]
    request_digests: tuple[str, ...]
    request_count: int
    outcome_candidate_ids: tuple[str, ...]
    outcome_digests: tuple[str, ...]
    outcome_count: int
    started_entry_sha256: str
    previous_sha256: str
    entry_sha256: str

    def __post_init__(self) -> None:
        if self.entry_kind not in {ENTRY_STARTED, ENTRY_COMPLETED, ENTRY_ABORTED}:
            raise ValueError(f"unknown journal entry kind {self.entry_kind!r}")
        if (
            isinstance(self.batch_ordinal, bool)
            or not isinstance(self.batch_ordinal, int)
            or self.batch_ordinal <= 0
        ):
            raise ValueError("journal batch_ordinal must be a positive integer")
        if not isinstance(self.selection_method, str) or not self.selection_method:
            raise ValueError("journal selection_method must be a non-empty string")
        for field, values in (
            ("request_candidate_ids", self.request_candidate_ids),
            ("outcome_candidate_ids", self.outcome_candidate_ids),
        ):
            if not isinstance(values, tuple) or any(
                not isinstance(value, str) or not value for value in values
            ):
                raise ValueError(f"journal {field} must contain non-empty strings")
        for field, values in (
            ("request_digests", self.request_digests),
            ("outcome_digests", self.outcome_digests),
        ):
            if not isinstance(values, tuple) or any(
                not _is_sha256(value) for value in values
            ):
                raise ValueError(f"journal {field} must contain SHA-256 digests")
        for field, count, values in (
            ("request_count", self.request_count, self.request_candidate_ids),
            ("outcome_count", self.outcome_count, self.outcome_candidate_ids),
        ):
            if isinstance(count, bool) or not isinstance(count, int):
                raise TypeError(f"journal {field} must be an integer")
            if count != len(values):
                raise ValueError(f"journal {field} does not match its identifiers")
        if len(self.request_candidate_ids) != len(self.request_digests):
            raise ValueError("journal request identifiers and digests differ in length")
        if len(self.outcome_candidate_ids) != len(self.outcome_digests):
            raise ValueError("journal outcome identifiers and digests differ in length")
        if not _is_sha256(self.previous_sha256):
            raise ValueError("journal previous_sha256 is not a SHA-256 digest")
        if self.entry_sha256 and not _is_sha256(self.entry_sha256):
            raise ValueError("journal entry_sha256 is not a SHA-256 digest")

        if self.entry_kind == ENTRY_STARTED:
            if not self.request_candidate_ids or self.outcome_candidate_ids:
                raise ValueError("a started journal entry must carry requests only")
            if self.started_entry_sha256:
                raise ValueError("a started journal entry cannot cite itself")
        elif self.entry_kind == ENTRY_COMPLETED:
            if self.request_candidate_ids or not self.outcome_candidate_ids:
                raise ValueError("a completed journal entry must carry outcomes only")
            if not _is_sha256(self.started_entry_sha256):
                raise ValueError("a completed entry must cite its started entry")
        else:
            if not self.request_candidate_ids or self.outcome_candidate_ids:
                raise ValueError("an aborted journal entry must carry requests only")
            if not _is_sha256(self.started_entry_sha256):
                raise ValueError("an aborted entry must cite its started entry")

    def body(self) -> dict[str, Any]:
        """The signed payload, without the digest that signs it."""

        return {
            "schema": JOURNAL_SCHEMA,
            "entry_kind": self.entry_kind,
            "batch_ordinal": self.batch_ordinal,
            "selection_method": self.selection_method,
            "request_candidate_ids": list(self.request_candidate_ids),
            "request_digests": list(self.request_digests),
            "request_count": self.request_count,
            "outcome_candidate_ids": list(self.outcome_candidate_ids),
            "outcome_digests": list(self.outcome_digests),
            "outcome_count": self.outcome_count,
            "started_entry_sha256": self.started_entry_sha256,
            "previous_sha256": self.previous_sha256,
        }

    def to_mapping(self) -> dict[str, Any]:
        return {**self.body(), "entry_sha256": self.entry_sha256}


@dataclass(frozen=True)
class BatchReceipt:
    """A started entry and the completed entry that closed it."""

    batch_ordinal: int
    selection_method: str
    request_candidate_ids: tuple[str, ...]
    request_digests: tuple[str, ...]
    outcome_candidate_ids: tuple[str, ...]
    outcome_digests: tuple[str, ...]
    started_entry_sha256: str
    completed_entry_sha256: str

    @property
    def request_count(self) -> int:
        return len(self.request_candidate_ids)


@dataclass(frozen=True)
class JournalReadResult:
    """A journal read back, with its chain re-derived from the anchor."""

    header: Mapping[str, Any]
    entries: tuple[JournalEntry, ...]
    receipts: tuple[BatchReceipt, ...]
    complete: bool
    incompleteness: str | None = None


def _chain(previous_sha256: str, body: Mapping[str, Any]) -> str:
    """Link one entry to its predecessor.

    Hashing the body *with* the predecessor's digest makes the file append-only
    in substance rather than only in the mode it was opened with: editing or
    reordering any entry invalidates every digest after it, so a later reader
    cannot be shown a prefix that never happened.

    What this does **not** do is defeat someone who can write anywhere in this
    tree.  The chain tip is not anchored anywhere outside the repository, so an
    operator able to rewrite the journal can also rewrite the result that cites
    it and recompute both.  This is crash-auditable, runner-enforced evidence,
    not cryptographically immutable evidence.
    """

    return hashlib.sha256(
        f"{previous_sha256}:{canonical_sha256(body)}".encode()
    ).hexdigest()


class NativeExecutionJournal:
    """Append-only, hash-chained, per-entry-fsynced record of real attacks.

    Two entries per batch: one before the delegate is called and one after it
    returns (or an ``aborted`` entry if it raised).  Each carries the canonical
    digests of every request sent and every outcome returned, so the journal
    binds *what was executed and what came back*, not merely which candidate
    ids were involved.

    Created with ``O_EXCL`` alongside the STARTED marker, so a second run
    cannot append to a first run's journal.

    Scope, stated plainly: this is runner-enforced and crash-auditable.  Its
    tip is not independently anchored, so it does not stop an operator with
    write access to this tree from rewriting the journal and the result
    together.  Closing that would need the post-execution result and journal
    digests archived or signed somewhere outside the repository.
    """

    def __init__(self, path: Path, header: Mapping[str, Any]) -> None:
        overlap = _JOURNAL_STRUCTURAL_HEADER_FIELDS.intersection(header)
        if overlap:
            raise ValueError(
                "journal header cannot override structural fields: "
                f"{sorted(overlap)}"
            )
        self._path = Path(path)
        self._header = dict(header)
        self._entries: list[JournalEntry] = []
        self._tip = JOURNAL_GENESIS_SHA256
        self._opened = False

    @property
    def path(self) -> Path:
        return self._path

    @property
    def entries(self) -> tuple[JournalEntry, ...]:
        return tuple(self._entries)

    @property
    def batches(self) -> int:
        """Batches opened.  A batch counts once, not once per entry."""

        return sum(
            1 for row in self._entries if row.entry_kind == ENTRY_STARTED
        )

    @property
    def completed_batches(self) -> int:
        return sum(
            1 for row in self._entries if row.entry_kind == ENTRY_COMPLETED
        )

    @property
    def rollouts(self) -> int:
        return sum(
            row.request_count
            for row in self._entries
            if row.entry_kind == ENTRY_STARTED
        )

    @property
    def batch_sizes(self) -> tuple[int, ...]:
        return tuple(
            row.request_count
            for row in self._entries
            if row.entry_kind == ENTRY_STARTED
        )

    @property
    def logical_sha256(self) -> str:
        """The chain tip: one digest covering every entry, in order."""

        return self._tip

    @property
    def file_sha256(self) -> str:
        try:
            return hashlib.sha256(self._path.read_bytes()).hexdigest()
        except OSError:
            return ""

    def open(self) -> None:
        """Claim the journal file exclusively and write the header entry."""

        if self._opened:
            raise RuntimeError("execution journal is already open")
        body = {
            "schema": JOURNAL_SCHEMA,
            "entry_kind": "header",
            "batch_ordinal": 0,
            "opened_at_utc": datetime.now(timezone.utc).isoformat(),
            "previous_sha256": JOURNAL_GENESIS_SHA256,
            **self._header,
        }
        entry_sha256 = _chain(JOURNAL_GENESIS_SHA256, body)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(
                self._path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644
            )
        except FileExistsError as error:
            raise ExecutionMarkerExistsError(
                f"block already has an execution journal: {self._path}. "
                "A crashed block is never retried automatically; inspect the "
                "journal and decide by hand what was already spent."
            ) from error
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(_line({**body, "entry_sha256": entry_sha256}))
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(self._path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        self._tip = entry_sha256
        self._opened = True

    def _append(self, entry: JournalEntry) -> JournalEntry:
        if not self._opened:
            raise RuntimeError("execution journal was never opened")
        signed = replace(entry, entry_sha256=_chain(self._tip, entry.body()))
        descriptor = os.open(self._path, os.O_WRONLY | os.O_APPEND)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(_line(signed.to_mapping()))
            stream.flush()
            os.fsync(stream.fileno())
        self._tip = signed.entry_sha256
        self._entries.append(signed)
        return signed

    def start_batch(
        self,
        *,
        selection_method: str,
        request_candidate_ids: Sequence[str],
        request_digests: Sequence[str],
    ) -> JournalEntry:
        """Record and fsync one batch *before* the delegate executes it."""

        requests = tuple(str(value) for value in request_candidate_ids)
        digests = tuple(str(value) for value in request_digests)
        if len(requests) != len(digests) or not requests:
            raise ValueError("every journalled request needs exactly one digest")
        return self._append(
            JournalEntry(
                entry_kind=ENTRY_STARTED,
                batch_ordinal=self.batches + 1,
                selection_method=str(selection_method),
                request_candidate_ids=requests,
                request_digests=digests,
                request_count=len(requests),
                outcome_candidate_ids=(),
                outcome_digests=(),
                outcome_count=0,
                started_entry_sha256="",
                previous_sha256=self._tip,
                entry_sha256="",
            )
        )

    def complete_batch(
        self,
        started: JournalEntry,
        *,
        outcome_candidate_ids: Sequence[str],
        outcome_digests: Sequence[str],
    ) -> JournalEntry:
        """Record and fsync what the delegate returned for one batch."""

        outcomes = tuple(str(value) for value in outcome_candidate_ids)
        digests = tuple(str(value) for value in outcome_digests)
        if len(outcomes) != len(digests):
            raise ValueError("every journalled outcome needs exactly one digest")
        return self._append(
            JournalEntry(
                entry_kind=ENTRY_COMPLETED,
                batch_ordinal=started.batch_ordinal,
                selection_method=started.selection_method,
                request_candidate_ids=(),
                request_digests=(),
                request_count=0,
                outcome_candidate_ids=outcomes,
                outcome_digests=digests,
                outcome_count=len(outcomes),
                started_entry_sha256=started.entry_sha256,
                previous_sha256=self._tip,
                entry_sha256="",
            )
        )

    def abort_batch(self, started: JournalEntry, reason: str) -> JournalEntry:
        """Record that a batch was opened and did not return normally."""

        return self._append(
            JournalEntry(
                entry_kind=ENTRY_ABORTED,
                batch_ordinal=started.batch_ordinal,
                selection_method=f"{started.selection_method}:{reason}"[:200],
                request_candidate_ids=started.request_candidate_ids,
                request_digests=started.request_digests,
                request_count=started.request_count,
                outcome_candidate_ids=(),
                outcome_digests=(),
                outcome_count=0,
                started_entry_sha256=started.entry_sha256,
                previous_sha256=self._tip,
                entry_sha256="",
            )
        )


def _line(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")


def _entry_from_mapping(entry: Mapping[str, Any]) -> JournalEntry:
    def integer(field: str) -> int:
        value = entry.get(field)
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"journal {field} must be an integer")
        return value

    def strings(field: str) -> tuple[str, ...]:
        value = entry.get(field)
        if not isinstance(value, list) or any(
            not isinstance(item, str) for item in value
        ):
            raise TypeError(f"journal {field} must be a list of strings")
        return tuple(value)

    return JournalEntry(
        entry_kind=_required_journal_string(entry, "entry_kind"),
        batch_ordinal=integer("batch_ordinal"),
        selection_method=_required_journal_string(entry, "selection_method"),
        request_candidate_ids=strings("request_candidate_ids"),
        request_digests=strings("request_digests"),
        request_count=integer("request_count"),
        outcome_candidate_ids=strings("outcome_candidate_ids"),
        outcome_digests=strings("outcome_digests"),
        outcome_count=integer("outcome_count"),
        started_entry_sha256=_journal_string(entry, "started_entry_sha256"),
        previous_sha256=_required_journal_string(entry, "previous_sha256"),
        entry_sha256=_required_journal_string(entry, "entry_sha256"),
    )


def _journal_string(entry: Mapping[str, Any], field: str) -> str:
    value = entry.get(field)
    if not isinstance(value, str):
        raise TypeError(f"journal {field} must be a string")
    return value


def _required_journal_string(entry: Mapping[str, Any], field: str) -> str:
    value = _journal_string(entry, field)
    if not value:
        raise ValueError(f"journal {field} must be non-empty")
    return value


def _pair_receipts(
    entries: Sequence[JournalEntry],
) -> tuple[tuple[BatchReceipt, ...], str | None]:
    """Match every started entry to the completed entry that closed it.

    Anything else -- an abort, a started entry with no completion (the
    ``SIGKILL`` case), a completion that closes the wrong entry -- leaves the
    journal incomplete, and an incomplete journal fails closed: attacks may
    have run whose answers were never recorded.
    """

    receipts: list[BatchReceipt] = []
    pending: JournalEntry | None = None
    for entry in entries:
        if entry.entry_kind == ENTRY_STARTED:
            if pending is not None:
                return tuple(receipts), "a batch was opened while another was open"
            if entry.batch_ordinal != len(receipts) + 1:
                return tuple(receipts), "batch ordinals are not consecutive"
            pending = entry
            continue
        if entry.entry_kind == ENTRY_ABORTED:
            return tuple(receipts), "a batch was aborted"
        if entry.entry_kind != ENTRY_COMPLETED:
            return tuple(receipts), f"unknown entry kind {entry.entry_kind!r}"
        if pending is None:
            return tuple(receipts), "a batch was completed without being started"
        if (
            entry.started_entry_sha256 != pending.entry_sha256
            or entry.batch_ordinal != pending.batch_ordinal
        ):
            return tuple(receipts), "a completion closed a different batch"
        receipts.append(
            BatchReceipt(
                batch_ordinal=pending.batch_ordinal,
                selection_method=pending.selection_method,
                request_candidate_ids=pending.request_candidate_ids,
                request_digests=pending.request_digests,
                outcome_candidate_ids=entry.outcome_candidate_ids,
                outcome_digests=entry.outcome_digests,
                started_entry_sha256=pending.entry_sha256,
                completed_entry_sha256=entry.entry_sha256,
            )
        )
        pending = None
    if pending is not None:
        return tuple(receipts), "a batch was started and never completed"
    if not receipts:
        return (), "the journal records no completed batch"
    return tuple(receipts), None


def read_execution_journal(path: Path) -> JournalReadResult:
    """Read a journal back and re-derive its hash chain from the first entry.

    Raises on any structural break: a wrong schema, a header that is not first,
    an entry whose predecessor digest does not match the previous entry's, or an
    entry whose own digest does not recompute.  A reader that tolerated a break
    would accept a journal with entries removed from the middle, which is the
    whole thing the chain exists to prevent.

    Batch-level incompleteness -- an abort, or a started entry with no
    completion -- is *reported* rather than raised, so the verifier can record
    which check failed instead of only that reading failed.
    """

    lines = [row for row in path.read_text(encoding="utf-8").splitlines() if row.strip()]
    if not lines:
        raise ValueError(f"v36 execution journal is empty: {path}")
    payloads = [json.loads(row) for row in lines]
    header = payloads[0]
    if (
        not isinstance(header, dict)
        or header.get("schema") != JOURNAL_SCHEMA
        or header.get("entry_kind") != "header"
        or header.get("previous_sha256") != JOURNAL_GENESIS_SHA256
    ):
        raise ValueError(f"v36 execution journal has no valid header: {path}")
    previous = JOURNAL_GENESIS_SHA256
    entries: list[JournalEntry] = []
    for position, payload in enumerate(payloads):
        if not isinstance(payload, dict):
            raise TypeError(f"v36 execution journal entry {position} is not an object")
        declared = payload.get("entry_sha256")
        body = {key: value for key, value in payload.items() if key != "entry_sha256"}
        if payload.get("previous_sha256") != previous:
            raise ValueError(f"v36 execution journal chain breaks at entry {position}")
        recomputed = _chain(previous, body)
        if declared != recomputed:
            raise ValueError(f"v36 execution journal entry {position} was edited")
        previous = recomputed
        if position == 0:
            continue
        if payload.get("schema") != JOURNAL_SCHEMA:
            raise ValueError(f"v36 execution journal entry {position} is foreign")
        entries.append(_entry_from_mapping(payload))
    receipts, incompleteness = _pair_receipts(entries)
    return JournalReadResult(
        header=dict(header),
        entries=tuple(entries),
        receipts=receipts,
        complete=incompleteness is None,
        incompleteness=incompleteness,
    )


def refuse_if_already_started(path: Path) -> None:
    """Fail early, before expensive setup, if the block was already claimed.

    This is a courtesy check, not the guarantee: it races, and the guarantee is
    the ``O_EXCL`` creation itself.  Its value is that an operator re-running a
    finished block learns so in milliseconds instead of after loading a model.
    """

    if path.exists():
        raise ExecutionMarkerExistsError(
            f"block already started native execution: {path}. "
            "A crashed block is never retried automatically; inspect the marker "
            "and decide by hand what was already spent."
        )


class OneShotNativeExecutionGuard:
    """Claim the block on the first native attack, and only then.

    Wraps a validation simulator adapter.  Nominal probes pass straight through
    -- they are not attacks and must not consume the block -- and so does an
    empty attack batch.  The first batch that actually contains requests creates
    the ``O_EXCL`` marker and, immediately afterwards, executes.  Later batches
    reuse the same marker rather than creating a second one.

    If the delegate raises after the marker exists, the marker stays: attacks
    may already have run, so the block is spent and must not be retried
    automatically.
    """

    def __init__(
        self,
        delegate: Any,
        *,
        marker_path: Path,
        marker_payload: Mapping[str, Any],
        journal_path: Path,
        journal_header: Mapping[str, Any] | None = None,
        parallel_slots: int | None = None,
    ) -> None:
        header = dict(journal_header or {})
        overlap = (
            set(header).intersection(marker_payload) - {"marker_path", "journal_path"}
        )
        overlap.update(
            set(header).intersection(
                _JOURNAL_STRUCTURAL_HEADER_FIELDS | {"marker_logical_sha256"}
            )
        )
        if overlap:
            raise ValueError(
                "journal header cannot override marker or structural fields: "
                f"{sorted(overlap)}"
            )
        self._delegate = delegate
        self._marker_path = Path(marker_path)
        self._marker_payload = dict(marker_payload)
        self._journal_path = Path(journal_path)
        self._journal_header = header
        self._parallel_slots = parallel_slots
        self._marker: StartedMarker | None = None
        self._journal: NativeExecutionJournal | None = None
        self._selection_method = ""
        self._attack_batches = 0
        self._attack_rollouts = 0

    @property
    def marker(self) -> StartedMarker | None:
        """The marker this guard created, or ``None`` if no attack ever ran."""

        return self._marker

    @property
    def marker_path(self) -> Path:
        return self._marker_path

    @property
    def journal(self) -> NativeExecutionJournal | None:
        """The journal this guard wrote, or ``None`` if no attack ever ran."""

        return self._journal

    @property
    def journal_path(self) -> Path:
        return self._journal_path

    @property
    def selection_method(self) -> str:
        return self._selection_method

    def begin_selection_method(self, method: str) -> None:
        """Name the selector whose batches follow.

        The guard sees requests, not the loop that produced them, so the phase-B
        driver tells it which method is running.  Without this the journal could
        say how the rollouts were batched but not which selector spent them, and
        the per-method round counts -- which the round speedup is measured in --
        would have no primary evidence.
        """

        if not isinstance(method, str) or not method:
            raise ValueError("a selection method must be a non-empty string")
        self._selection_method = method

    @property
    def attack_batches(self) -> int:
        return self._attack_batches

    @property
    def attack_rollouts(self) -> int:
        return self._attack_rollouts

    def planner_identity(self, planner: Any) -> str:
        identity = self._delegate.planner_identity(planner)
        return str(identity)

    def collect_nominal_probes(self, planner: Any, scene_ids: Any) -> Any:
        return self._delegate.collect_nominal_probes(planner, scene_ids)

    def execute_attacks(self, planner: Any, requests: Any) -> Any:
        rows = tuple(requests)
        if not rows:
            # An empty batch consumes nothing, so it must not claim the block.
            return ()
        if self._parallel_slots is not None and len(rows) > self._parallel_slots:
            raise ValueError(
                f"attack batch of {len(rows)} exceeds the frozen parallel_slots "
                f"({self._parallel_slots}); refusing before execution"
            )
        if not self._selection_method:
            raise RuntimeError(
                "no selection method is in scope; call begin_selection_method "
                "before the first attack so the journal can attribute it"
            )
        requested = tuple(_candidate_id(row) for row in rows)
        digests = tuple(request_digest(row) for row in rows)
        if self._marker is None:
            self._marker = create_started_marker(
                self._marker_path, self._marker_payload
            )
        if self._journal is None:
            self._journal = NativeExecutionJournal(
                self._journal_path,
                {
                    "marker_logical_sha256": self._marker.logical_sha256,
                    "marker_path": str(self._marker_path),
                    "journal_path": str(self._journal_path),
                    **self._marker_payload,
                    **self._journal_header,
                },
            )
            self._journal.open()
        # Written and fsynced *before* the delegate runs.  A process killed
        # between here and the completion entry leaves an opened batch with no
        # answer -- which the verifier refuses, correctly: scenes may have been
        # spent and nothing recorded what came back.
        started = self._journal.start_batch(
            selection_method=self._selection_method,
            request_candidate_ids=requested,
            request_digests=digests,
        )
        self._attack_batches += 1
        self._attack_rollouts += len(rows)
        try:
            outcomes = tuple(self._delegate.execute_attacks(planner, rows))
        except BaseException as error:
            self._journal.abort_batch(started, type(error).__name__)
            raise
        self._journal.complete_batch(
            started,
            outcome_candidate_ids=tuple(_candidate_id(row) for row in outcomes),
            outcome_digests=tuple(outcome_digest(row) for row in outcomes),
        )
        return outcomes


def _candidate_id(row: Any) -> str:
    """Every journalled request and outcome must name the candidate it is.

    A batch record whose entries cannot be identified proves nothing about
    which frozen candidates were spent, so an unidentifiable row is refused
    rather than recorded as a placeholder.
    """

    value = getattr(row, "candidate_id", None)
    if not isinstance(value, str) or not value:
        raise TypeError(
            "native execution journal requires every request and outcome to "
            "carry a non-empty candidate_id"
        )
    return value


def enforce_exact_attack_counts(
    attack_rollouts_by_method: Mapping[str, int], *, expected: int
) -> None:
    """Require every method to have spent exactly the frozen budget.

    A ceiling check (``<= cap``) passes when one selector exhausted its
    candidates early, which turns a matched comparison into an unmatched one and
    biases every endpoint that is right-censored at "observed plus one".
    """

    if isinstance(expected, bool) or not isinstance(expected, int) or expected <= 0:
        raise ValueError("expected attack count must be a positive integer")
    if not attack_rollouts_by_method:
        raise ValueError("no method reported an attack count")
    deviations = {
        method: int(count)
        for method, count in attack_rollouts_by_method.items()
        if int(count) != expected
    }
    if deviations:
        raise RuntimeError(
            f"v36 block did not spend exactly {expected} attacks per method: "
            f"{dict(sorted(deviations.items()))}"
        )
