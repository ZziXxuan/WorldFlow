"""The runtime-view identity, as a pure function a verifier can re-derive.

``MetaDrivePlannerValidationAdapter`` stamps every report with a dataset
identity computed from the view manifest digest and the exact scene-index
selection.  A verifier that only compares that string across reports learns
whether the reports agree with *each other*, not whether they describe the
dataset the result claims to be about: two reports produced against a foreign
view agree perfectly.

Re-deriving the identity from the result's own recorded manifest digest and
scene table closes that gap.  The computation lives here, free of torch and
MetaDrive, so the offline comparison layer can perform it.

``simulators.metadrive_validation.runtime_view_identity`` keeps its own copy
because its file digest is bound in a frozen protocol and must not change.
:func:`tests.test_validation_compare` pins the two against each other.
"""

from __future__ import annotations

from collections.abc import Mapping

from .provenance import canonical_sha256

__all__ = ["RUNTIME_VIEW_IDENTITY_SCHEMA", "runtime_view_identity"]

RUNTIME_VIEW_IDENTITY_SCHEMA = "worldflowtest.v33_metadrive_validation_view_v1"


def runtime_view_identity(
    *, view_manifest_sha256: str, scene_index_by_id: Mapping[str, int]
) -> str:
    """Return the selected runtime-view identity without opening scene content."""

    return canonical_sha256(
        {
            "schema": RUNTIME_VIEW_IDENTITY_SCHEMA,
            "view_manifest_sha256": view_manifest_sha256,
            "scene_index_by_id": dict(scene_index_by_id),
        }
    )
