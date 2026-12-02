"""Loader for flattened NPZ arrays and split manifests."""

from __future__ import annotations

from pathlib import Path
import numpy as np

def load_training_arrays(
    path: str | Path, *, split: str | None = None
) -> dict[str, np.ndarray]:
    """Load and validate a split manifest, NPZ directory, or batched NPZ file.

    The required contract is ``condition[N,C]`` plus ``adv_future[N,T,4]`` and
    ``ego_future[N,T,4]``. Optional masks have shape ``[N,T]``. A JSON manifest
    is resolved through :mod:`worldflowtest.data.splits`, including file-hash
    verification, so group-disjoint partitions remain auditable.
    """

    source = Path(path)
    required = {"condition", "adv_future", "ego_future", "risk_type"}
    if source.suffix.lower() == ".json":
        from .data.splits import files_from_manifest

        files = files_from_manifest(source, split or "train")
    elif source.is_dir():
        files = sorted(source.glob("*.npz"))
    else:
        files = []
    if files:
        if not files:
            raise ValueError(f"dataset directory contains no NPZ samples: {source}")
        rows: list[dict[str, np.ndarray]] = []
        for file in files:
            with np.load(file, allow_pickle=False) as data:
                missing = required.difference(data.files)
                if missing:
                    raise ValueError(f"{file} is missing arrays: {sorted(missing)}")
                rows.append({key: np.asarray(data[key]) for key in data.files})
        common = set.intersection(*(set(row) for row in rows))
        arrays = {
            key: np.stack([np.asarray(row[key]) for row in rows], axis=0)
            for key in common
        }
    elif source.is_dir():
        raise ValueError(f"dataset directory contains no NPZ samples: {source}")
    else:
        with np.load(source, allow_pickle=False) as data:
            missing = required.difference(data.files)
            if missing:
                raise ValueError(f"dataset is missing arrays: {sorted(missing)}")
            arrays = {key: np.asarray(data[key]) for key in data.files}
    condition = arrays["condition"]
    adversary = arrays["adv_future"]
    ego = arrays["ego_future"]
    if condition.ndim != 2 or adversary.ndim != 3 or ego.shape != adversary.shape:
        raise ValueError("expected condition[N,C] and matching futures[N,T,4]")
    if adversary.shape[2] != 4 or len(condition) != len(adversary):
        raise ValueError("future arrays must have shape [N,T,4]")
    if len(condition) == 0:
        raise ValueError("dataset is empty")
    return arrays


__all__ = ['load_training_arrays']
