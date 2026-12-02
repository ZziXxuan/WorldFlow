"""Single definition of the provenance primitives the audit chain rests on.

Every promotion gate, checkpoint receipt and frozen-plan verification in this
project reduces to "hash a payload, compare it to a recorded digest".  That
makes the hash function itself the root of trust, so it must have exactly one
definition.  Before this module the tree carried sixteen private copies of
``_canonical_sha256`` split across three incompatible dialects:

* eight strict (``allow_nan=False``);
* three lenient (``allow_nan`` left at its permissive default), which hash
  ``NaN``/``Infinity`` into a digest as non-standard JSON instead of refusing;
* three coercing (``default=str``), which stringify anything unserialisable.

The coercing dialect is the dangerous one.  ``default=str`` turns a ``Path``
into its absolute text, so the same artifact hashes differently under a
different user or mount point -- precisely the property that a move between
machines is supposed to preserve.  Applied to an object without ``__str__`` it
embeds ``<... object at 0x7f...>``, i.e. a heap address, into a digest that is
labelled canonical.

The rule here is that a payload which is not strict, portable JSON is a bug at
the call site, not something the hasher should paper over.  Callers that hold a
``Path`` are expected to decide what the portable identity of that path is --
usually a repo-relative string, or the file's own content digest via
:func:`file_sha256` -- and pass that instead.

The durability helpers are consolidated for the same reason.  The tree mixed
``mkstemp``-based writers that ``fsync`` before rename with writers that used a
fixed ``.tmp`` sibling and no flush; the fixed name makes two concurrent
producers of the same artifact clobber each other's temporary, which matters
because the screening and execution entry points are run several at a time
under tmux.  One evaluator had already been repaired to use a pid suffix; that
repair was never propagated.  Everything here uses ``mkstemp`` in the
destination directory, so uniqueness comes from the OS rather than from a
naming convention, and every writer fsyncs before ``os.replace``.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "ProvenanceError",
    "atomic_bytes",
    "atomic_json",
    "atomic_text",
    "atomic_torch_save",
    "canonical_json",
    "canonical_sha256",
    "configure_reproducibility",
    "file_sha256",
]

# Read size for streaming file digests.  Kept explicit so that every artifact
# in the tree is hashed with identical chunking regardless of caller.
_FILE_CHUNK_BYTES = 1024 * 1024

# cuBLAS refuses to run a deterministic GEMM on CUDA >= 10.2 unless a workspace
# configuration is declared, so determinism and this variable are one setting.
_CUBLAS_DETERMINISTIC_WORKSPACE = ":4096:8"


class ProvenanceError(ValueError):
    """A payload could not be reduced to a portable canonical digest."""


def canonical_json(value: object) -> str:
    """Serialise ``value`` to the one canonical JSON form used for digests.

    Strict by construction: keys are sorted, separators carry no whitespace,
    non-ASCII is preserved rather than escaped, and ``NaN``/``Infinity`` are
    rejected.  There is deliberately no ``default=`` hook -- a type that JSON
    cannot represent is a call-site error, because any coercion this function
    could invent would be either machine-dependent or address-dependent.
    """

    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except ValueError as error:
        raise ProvenanceError(
            "payload is not canonical JSON: out-of-range floats (NaN/Infinity) "
            "cannot appear in a provenance digest"
        ) from error
    except TypeError as error:
        raise ProvenanceError(
            "payload is not canonical JSON: it contains a value JSON cannot "
            "represent. Convert it at the call site to a portable form (for a "
            "filesystem path, use a repo-relative string or file_sha256), "
            "because stringifying it here would embed a machine-dependent "
            "absolute path or a heap address in the digest"
        ) from error


def canonical_sha256(value: object) -> str:
    """Return the SHA-256 hex digest of ``value``'s canonical JSON form."""

    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """Stream ``path`` and return its SHA-256 hex digest."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(_FILE_CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _fsync_directory(directory: Path) -> None:
    """Persist a directory entry so a completed rename survives a crash.

    Fsyncing the file only guarantees its *contents*; the rename that publishes
    it lives in the parent directory and can still be lost. This mattered
    enough that ``examples/run_kill_test.py`` already did it by hand -- that
    version was the strongest writer in the tree, and consolidating on anything
    weaker would have been a regression, so its behaviour is the baseline here.
    """

    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_bytes(path: Path, payload: bytes) -> None:
    """Publish ``payload`` at ``path`` atomically and durably.

    The temporary name comes from ``mkstemp`` in the destination directory, so
    concurrent writers of the same artifact cannot collide, and the bytes are
    fsynced before the rename so a crash cannot leave a torn or empty file
    behind a digest that claims otherwise.  The directory entry is fsynced
    after the rename so the publication itself is durable.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_text(path: Path, payload: str) -> None:
    """Publish ``payload`` at ``path`` atomically as UTF-8."""

    atomic_bytes(path, payload.encode("utf-8"))


def atomic_json(path: Path, payload: Mapping[str, Any] | Any, *, indent: int = 2) -> None:
    """Publish ``payload`` at ``path`` as strict, human-readable JSON.

    Uses the same strictness as :func:`canonical_json` -- an artifact that
    cannot be hashed must not be written either, or the audit trail records a
    file the verifier will later refuse to reproduce.  The on-disk form keeps
    indentation and a trailing newline for reviewability; digests are always
    taken from :func:`canonical_json`, never from this rendering.
    """

    try:
        rendered = json.dumps(
            payload, indent=indent, sort_keys=True, ensure_ascii=False, allow_nan=False
        )
    except (TypeError, ValueError) as error:
        raise ProvenanceError(
            f"refusing to write non-canonical JSON artifact to {path}"
        ) from error
    atomic_text(path, rendered + "\n")


def atomic_torch_save(payload: Mapping[str, Any], path: Path, *, torch: Any = None) -> None:
    """Publish a torch checkpoint at ``path`` atomically.

    ``torch`` may be injected by callers that import it lazily; otherwise it is
    imported here.  ``torch.save`` writes through its own handle, so this
    fsyncs the finished temporary by reopening it before the rename.
    """

    if torch is None:  # pragma: no cover - trivial lazy import branch
        import torch as torch_module

        torch = torch_module

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary)
        handle = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def configure_reproducibility(
    torch: Any, seed: int, deterministic: bool
) -> dict[str, Any]:
    """Seed every RNG stream and return the receipt recorded in audit output.

    ``deterministic`` is applied in both directions.  Setting it only when true
    leaks a previously enabled deterministic mode into a run that declares
    itself non-deterministic, which then records a receipt that does not
    describe what actually executed.

    ``CUBLAS_WORKSPACE_CONFIG`` is bound before the first GEMM because
    ``use_deterministic_algorithms(True)`` makes cuBLAS raise without it on
    CUDA >= 10.2; declaring determinism without declaring the workspace is not
    a stricter setting, it is a crash.  ``setdefault`` preserves a stricter
    choice already made by the caller or the launch script.
    """

    if deterministic:
        os.environ.setdefault(
            "CUBLAS_WORKSPACE_CONFIG", _CUBLAS_DETERMINISTIC_WORKSPACE
        )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic
    return {
        "seed": seed,
        "deterministic_algorithms": deterministic,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
    }
