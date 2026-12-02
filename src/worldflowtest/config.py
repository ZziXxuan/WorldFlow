"""Strict loaders for preregistered experiment configuration.

The formal failure thresholds are part of the experimental protocol, not
ordinary model hyperparameters.  Runners therefore load them from YAML through
this module instead of constructing :class:`FailureProtocol` with dataclass
defaults.  Exact-key validation makes a misspelled, removed, or newly added
threshold fail before any VUT episode is consumed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Union

import yaml  # type: ignore[import-untyped]

from .evaluation.protocol import (
    FailureProtocolConfig,
    LayeredFailureThresholds,
)
from .provenance import canonical_sha256, file_sha256


# The single ``flo`` publication environment uses Python 3.10. ``Union`` keeps
# this loader straightforward and avoids coupling protocol configuration to
# runtime-only typing conveniences.
ConfigSource = Union[str, Path, Mapping[str, object]]

_FAILURE_THRESHOLD_KEYS = (
    "ttc_s",
    "pet_s",
    "min_distance_m",
    "hard_brake_mps2",
    "hard_brake_duration_s",
)
FROZEN_FAILURE_THRESHOLD_AUTHORITY_ID = (
    "worldflowtest.configs.main_and_kill_test.failure_thresholds_v1"
)
FROZEN_FAILURE_THRESHOLD_AUTHORITY_SCHEMA = (
    "worldflowtest.frozen_failure_threshold_authority_v1"
)


def _config_mapping(source: ConfigSource) -> Mapping[str, object]:
    """Return a root configuration mapping without applying any defaults."""

    if isinstance(source, Mapping):
        return source
    path = Path(source).expanduser().resolve(strict=True)
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        raise ValueError(f"configuration root must be a mapping: {path}")
    return loaded


def load_frozen_thresholds(source: ConfigSource) -> FailureProtocolConfig:
    """Load the exact preregistered failure-threshold section.

    The legacy YAML name ``min_distance_m`` maps explicitly to the formal
    protocol's ``min_clearance_m`` field.  The set of YAML keys must match the
    frozen schema exactly: missing and unknown keys both raise ``ValueError``.
    No dataclass default is used for a threshold value.
    """

    config = _config_mapping(source)
    raw = config.get("failure_thresholds")
    if not isinstance(raw, Mapping):
        raise ValueError("configuration must define failure_thresholds as a mapping")

    expected = set(_FAILURE_THRESHOLD_KEYS)
    actual = {str(key) for key in raw}
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing:
        raise ValueError(f"failure_thresholds missing keys: {missing}")
    if unknown:
        raise ValueError(f"failure_thresholds contains unknown keys: {unknown}")

    try:
        thresholds = LayeredFailureThresholds(
            ttc_s=float(raw["ttc_s"]),
            pet_s=float(raw["pet_s"]),
            min_clearance_m=float(raw["min_distance_m"]),
            hard_brake_mps2=float(raw["hard_brake_mps2"]),
            hard_brake_duration_s=float(raw["hard_brake_duration_s"]),
        )
    except (TypeError, ValueError) as error:
        raise ValueError("failure_thresholds values must be finite positive numbers") from error
    return FailureProtocolConfig(thresholds=thresholds)


def frozen_thresholds_provenance(
    config: FailureProtocolConfig,
) -> dict[str, float]:
    """Serialize effective thresholds with the original frozen YAML keys."""

    thresholds = config.thresholds
    return {
        "ttc_s": thresholds.ttc_s,
        "pet_s": thresholds.pet_s,
        "min_distance_m": thresholds.min_clearance_m,
        "hard_brake_mps2": thresholds.hard_brake_mps2,
        "hard_brake_duration_s": thresholds.hard_brake_duration_s,
    }


def frozen_failure_threshold_authority(
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Bind effective thresholds to both unchanged physical YAML files."""

    root = (
        Path(project_root).expanduser().resolve(strict=True)
        if project_root is not None
        else Path(__file__).resolve().parents[2]
    )
    main_path = (root / "configs" / "main.yaml").resolve(strict=True)
    kill_path = (root / "configs" / "kill_test.yaml").resolve(strict=True)
    main = load_frozen_thresholds(main_path)
    kill = load_frozen_thresholds(kill_path)
    if main != kill:
        raise ValueError(
            "main and kill-test frozen failure-threshold authorities disagree"
        )
    payload: dict[str, Any] = {
        "schema": FROZEN_FAILURE_THRESHOLD_AUTHORITY_SCHEMA,
        "authority_id": FROZEN_FAILURE_THRESHOLD_AUTHORITY_ID,
        "source_sha256": {
            "configs/kill_test.yaml": file_sha256(kill_path),
            "configs/main.yaml": file_sha256(main_path),
        },
        "effective_thresholds": frozen_thresholds_provenance(main),
    }
    payload["logical_sha256"] = canonical_sha256(payload)
    return payload


__all__ = [
    "FROZEN_FAILURE_THRESHOLD_AUTHORITY_ID",
    "FROZEN_FAILURE_THRESHOLD_AUTHORITY_SCHEMA",
    "frozen_failure_threshold_authority",
    "frozen_thresholds_provenance",
    "load_frozen_thresholds",
]
