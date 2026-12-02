"""Create deterministic, hash-audited group-disjoint dataset splits.

The unit of separation is a semantic group such as ``scene_id`` or
``map_cluster``, not an individual window. This prevents nearly identical
windows from one driving scene leaking across train/validation/test. Manifests
reference existing NPZ files instead of copying them and record SHA-256 hashes
so later loading can detect silent replacement.

The split protects ordinary model evaluation. Any relationship between the
attack-generator training set and the independently trained VUT-planner set is
also declared separately in experiment configuration via ``overlap_declared``;
this module does not infer or conceal that lineage relationship.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SplitConfig:
    """Fractions, seed, and grouping key for a three-way partition."""

    train_fraction: float = 0.7
    validation_fraction: float = 0.15
    seed: int = 0
    group_field: str = "scene_id"

    def __post_init__(self) -> None:
        if not 0.0 < self.train_fraction < 1.0:
            raise ValueError("train_fraction must be between zero and one")
        if not 0.0 <= self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in [0, 1)")
        if self.train_fraction + self.validation_fraction >= 1.0:
            raise ValueError("train and validation fractions must leave a test split")


def _scalar_text(value: np.ndarray, fallback: str) -> str:
    array = np.asarray(value)
    if array.size != 1:
        return fallback
    return str(array.reshape(-1)[0])


def _stable_group_order(groups: list[str], seed: int) -> list[str]:
    """Order groups by a seeded content hash, independent of filesystem order."""

    def key(group: str) -> str:
        return hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()

    return sorted(groups, key=key)


def create_grouped_split_manifest(
    input_directory: str | Path,
    output_path: str | Path,
    config: SplitConfig | None = None,
) -> dict[str, object]:
    """Create a preregisterable JSON manifest without copying large arrays.

    All samples sharing ``group_field`` are assigned to one split. The manifest
    records file hashes so later experiments can detect silent data replacement.
    """

    cfg = config or SplitConfig()
    root = Path(input_directory).expanduser().resolve()
    files = sorted(root.glob("*.npz"))
    if not files:
        raise ValueError(f"no NPZ samples found in {root}")
    grouped: dict[str, list[Path]] = defaultdict(list)
    file_hashes: dict[str, str] = {}
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            group = (
                _scalar_text(data[cfg.group_field], file.stem)
                if cfg.group_field in data.files
                else file.stem
            )
        grouped[group].append(file)
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        file_hashes[str(file.relative_to(root).as_posix())] = digest.hexdigest()

    ordered = _stable_group_order(list(grouped), cfg.seed)
    group_count = len(ordered)
    if group_count < 3:
        raise ValueError("at least three disjoint groups are required for train/val/test")
    train_end = round(group_count * cfg.train_fraction)
    train_end = min(max(train_end, 1), group_count - 2)
    validation_count = round(group_count * cfg.validation_fraction)
    validation_count = max(validation_count, 1)
    validation_end = min(train_end + validation_count, group_count - 1)

    group_splits = {
        "train": ordered[:train_end],
        "val": ordered[train_end:validation_end],
        "test": ordered[validation_end:],
    }
    splits = {
        name: [
            str(file.relative_to(root).as_posix())
            for group in groups
            for file in grouped[group]
        ]
        for name, groups in group_splits.items()
    }
    assigned = [entry for values in splits.values() for entry in values]
    if len(assigned) != len(files) or len(set(assigned)) != len(files):
        raise RuntimeError("split assignment is not a disjoint partition")
    manifest: dict[str, object] = {
        "format_version": 1,
        "root": str(root),
        "seed": cfg.seed,
        "group_field": cfg.group_field,
        "fractions": {
            "train": cfg.train_fraction,
            "val": cfg.validation_fraction,
            "test": 1.0 - cfg.train_fraction - cfg.validation_fraction,
        },
        "groups": group_splits,
        "splits": splits,
        "sha256": file_hashes,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def files_from_manifest(
    path: str | Path, split: str, *, verify_hashes: bool = True
) -> list[Path]:
    """Resolve one manifest split and optionally verify every NPZ content hash.

    Returned paths preserve the manifest order. Hash verification should remain
    enabled for publication runs so the training arrays are exactly those
    declared when the split was created.
    """

    source = Path(path).expanduser().resolve(strict=True)
    manifest = json.loads(source.read_text(encoding="utf-8"))
    splits = manifest.get("splits")
    if not isinstance(splits, dict) or split not in splits:
        raise ValueError(f"manifest does not define split {split!r}")
    declared_root = Path(str(manifest["root"])).expanduser()
    root = declared_root
    if not root.is_dir():
        # Release archives historically stored the source machine's absolute
        # data root.  A moved archive remains auditable when the identically
        # named dataset directory sits beside its manifest: every resolved
        # file is still checked against the frozen per-file SHA-256 below.
        relocated = source.parent / declared_root.name
        if relocated.is_dir():
            root = relocated
    files = [(root / str(relative)).resolve() for relative in splits[split]]
    if not files:
        raise ValueError(f"manifest split {split!r} is empty")
    if len(files) != len(set(files)):
        raise ValueError(f"manifest split {split!r} contains duplicate files")
    missing = [str(file) for file in files if not file.is_file()]
    if missing:
        raise FileNotFoundError(f"manifest references missing files: {missing[:3]}")
    if verify_hashes:
        expected = manifest.get("sha256")
        if not isinstance(expected, dict):
            raise ValueError("manifest does not contain file SHA-256 values")
        for relative, file in zip(splits[split], files):
            expected_digest = expected.get(str(relative), expected.get(file.name))
            if not isinstance(expected_digest, str):
                raise TypeError(f"manifest has no SHA-256 for {relative}")
            digest = hashlib.sha256()
            with file.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected_digest:
                raise ValueError(f"dataset hash mismatch: {file}")
    return files
