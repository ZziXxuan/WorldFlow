"""Versioned checkpoint contract shared by all learned model components.

The helpers intentionally avoid importing PyTorch.  A model only needs to
provide ``state_dict()``; this keeps source-level package inspection usable in
lightweight environments where the optional training stack is absent.

Every FM, DDPM, world-model, or calibration checkpoint records its model type,
constructor configuration, normalization statistics, and state dictionary.
These helpers provide provenance and compatibility checks; they do not train or
deserialize a VUT policy.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


CHECKPOINT_SCHEMA_NAME = "worldflowtest.model"
CHECKPOINT_SCHEMA_VERSION = 1
CHECKPOINT_METADATA_KEY = "checkpoint_metadata"


def make_checkpoint_metadata(
    model_type: str,
    model_version: str,
    *,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create the small JSON-serialisable identity block for one model type."""
    if not model_type:
        raise ValueError("model_type must be non-empty")
    if not model_version:
        raise ValueError("model_version must be non-empty")
    metadata: dict[str, Any] = {
        "schema_name": CHECKPOINT_SCHEMA_NAME,
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_type": model_type,
        "model_version": model_version,
    }
    if extra:
        reserved = set(metadata).intersection(extra)
        if reserved:
            raise ValueError(f"extra metadata overrides reserved keys: {sorted(reserved)}")
        metadata.update(dict(extra))
    return metadata


def validate_checkpoint_metadata(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """Validate schema identity/version before model weights are accepted."""
    top_level_version = checkpoint.get("format_version")
    if top_level_version is not None and top_level_version != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported top-level format_version: {top_level_version!r}; "
            f"expected {CHECKPOINT_SCHEMA_VERSION}"
        )
    raw = checkpoint.get(CHECKPOINT_METADATA_KEY)
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"checkpoint must contain mapping field {CHECKPOINT_METADATA_KEY!r}"
        )
    metadata = dict(raw)
    if metadata.get("schema_name") != CHECKPOINT_SCHEMA_NAME:
        raise ValueError(f"unsupported checkpoint schema: {metadata.get('schema_name')!r}")
    if metadata.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            "unsupported checkpoint schema version: "
            f"{metadata.get('schema_version')!r}; expected {CHECKPOINT_SCHEMA_VERSION}"
        )
    if not metadata.get("model_type") or not metadata.get("model_version"):
        raise ValueError("checkpoint metadata must define model_type and model_version")
    return metadata


def build_versioned_checkpoint(
    model: Any,
    *,
    model_type: str,
    model_version: str,
    model_config: Mapping[str, Any],
    normalization: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
    payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the canonical checkpoint payload without importing PyTorch.

    ``model_config`` must reconstruct the architecture and ``normalization``
    must reproduce training-time feature scaling.
    """
    checkpoint = dict(payload or {})
    reserved = {
        CHECKPOINT_METADATA_KEY,
        "format_version",
        "model_type",
        "model_config",
        "normalization",
        "state_dict",
    }
    collisions = reserved.intersection(checkpoint)
    if collisions:
        raise ValueError(f"payload overrides reserved checkpoint keys: {sorted(collisions)}")
    checkpoint.update(
        {
            CHECKPOINT_METADATA_KEY: make_checkpoint_metadata(
                model_type, model_version, extra=metadata
            ),
            # Retain the established top-level keys for runtime compatibility.
            "format_version": CHECKPOINT_SCHEMA_VERSION,
            "model_type": model_type,
            "model_config": dict(model_config),
            "normalization": dict(normalization),
            "state_dict": model.state_dict(),
        }
    )
    return checkpoint


class VersionedCheckpointMixin:
    """Give each learned component one auditable checkpoint construction API."""

    CHECKPOINT_MODEL_TYPE = "unassigned"
    CHECKPOINT_MODEL_VERSION = "0.0.0"

    def checkpoint_metadata(
        self, *, extra: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        return make_checkpoint_metadata(
            self.CHECKPOINT_MODEL_TYPE,
            self.CHECKPOINT_MODEL_VERSION,
            extra=extra,
        )

    def build_checkpoint(
        self,
        *,
        model_config: Mapping[str, Any],
        normalization: Mapping[str, Any],
        metadata: Mapping[str, Any] | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return build_versioned_checkpoint(
            self,
            model_type=self.CHECKPOINT_MODEL_TYPE,
            model_version=self.CHECKPOINT_MODEL_VERSION,
            model_config=model_config,
            normalization=normalization,
            metadata=metadata,
            payload=payload,
        )


__all__ = [
    "CHECKPOINT_METADATA_KEY",
    "CHECKPOINT_SCHEMA_NAME",
    "CHECKPOINT_SCHEMA_VERSION",
    "VersionedCheckpointMixin",
    "build_versioned_checkpoint",
    "make_checkpoint_metadata",
    "validate_checkpoint_metadata",
]
