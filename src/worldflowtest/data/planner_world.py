"""Structured data contract for the planner-conditioned world model.

Legacy learned components consume a flattened ``condition`` vector.  The new
world model keeps agent, time, map, candidate, and planner axes explicit so its
attention layers can model interactions and batch candidate screening on GPU.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class StructuredNormalization:
    """Training-split statistics for vehicle states and ego-local map points."""

    state_mean: np.ndarray
    state_std: np.ndarray
    map_mean: np.ndarray
    map_std: np.ndarray

    def to_mapping(self) -> dict[str, list[float]]:
        return {
            "state_mean": self.state_mean.tolist(),
            "state_std": self.state_std.tolist(),
            "map_mean": self.map_mean.tolist(),
            "map_std": self.map_std.tolist(),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> StructuredNormalization:
        return cls(
            state_mean=np.asarray(value["state_mean"], dtype=np.float32),
            state_std=np.asarray(value["state_std"], dtype=np.float32),
            map_mean=np.asarray(value["map_mean"], dtype=np.float32),
            map_std=np.asarray(value["map_std"], dtype=np.float32),
        )


@dataclass(frozen=True)
class PlannerWorldArrays:
    """One validated, structured split in NumPy form."""

    ego_history: np.ndarray
    attacker_history: np.ndarray
    neighbor_history: np.ndarray
    map_context: np.ndarray
    drivable_sdf_grid: np.ndarray | None
    drivable_geometry_valid: np.ndarray
    drivable_grid_origin_xy: np.ndarray
    drivable_grid_resolution_m: np.ndarray
    drivable_metric_metadata_valid: np.ndarray
    ego_size_m: np.ndarray
    ego_size_valid: np.ndarray
    attacker_size_m: np.ndarray
    attacker_size_valid: np.ndarray
    attack_future: np.ndarray
    ego_future: np.ndarray
    planner_behavior_probe: np.ndarray
    ego_history_mask: np.ndarray
    attacker_history_mask: np.ndarray
    neighbor_history_mask: np.ndarray
    map_mask: np.ndarray
    attack_future_mask: np.ndarray
    ego_future_mask: np.ndarray
    planner_behavior_probe_mask: np.ndarray
    sample_weight: np.ndarray
    planner_id: np.ndarray
    failure_labels: np.ndarray
    failure_label_mask: np.ndarray
    failure_time_index: np.ndarray
    failure_time_mask: np.ndarray
    # Optional row identities used by Phase-10 grouped-candidate training.
    # Legacy structured datasets remain valid without them.
    scene_id: np.ndarray | None = None
    planner_identity_sha256: np.ndarray | None = None
    candidate_id: np.ndarray | None = None

    @property
    def sample_count(self) -> int:
        return int(self.ego_history.shape[0])

    @property
    def history_steps(self) -> int:
        return int(self.ego_history.shape[1])

    @property
    def future_steps(self) -> int:
        return int(self.attack_future.shape[1])

    @property
    def neighbor_count(self) -> int:
        return int(self.neighbor_history.shape[1])

    @property
    def map_points(self) -> int:
        return int(self.map_context.shape[1])

    @property
    def drivable_grid_shape(self) -> tuple[int, int] | None:
        if self.drivable_sdf_grid is None:
            return None
        height, width = self.drivable_sdf_grid.shape[1:]
        return int(height), int(width)


def _mask(arrays: Mapping[str, np.ndarray], key: str, shape: tuple[int, ...]) -> np.ndarray:
    value = arrays.get(key)
    if value is None:
        return np.ones(shape, dtype=bool)
    result = np.asarray(value, dtype=bool)
    if result.shape != shape:
        raise ValueError(f"{key} must have shape {shape}, got {result.shape}")
    return result


def planner_world_arrays_from_mapping(
    arrays: Mapping[str, np.ndarray],
    *,
    failure_type_count: int = 5,
    default_planner_id: int = 0,
    use_drivable_sdf: bool = False,
    require_valid_drivable_sdf: bool = False,
) -> PlannerWorldArrays:
    """Validate existing NPZ arrays and expose the structured model contract.

    Legacy callers may explicitly use ``use_drivable_sdf=False``.  This mode
    stores ``None`` for the grid and never creates a zero raster.  Active PCWM
    training enables both SDF flags and therefore fails before training if a
    grid or any per-row validity evidence is missing.
    """

    if failure_type_count <= 0:
        raise ValueError("failure_type_count must be positive")
    if not isinstance(use_drivable_sdf, bool):
        raise TypeError("use_drivable_sdf must be boolean")
    if not isinstance(require_valid_drivable_sdf, bool):
        raise TypeError("require_valid_drivable_sdf must be boolean")
    if require_valid_drivable_sdf and not use_drivable_sdf:
        raise ValueError("require_valid_drivable_sdf requires use_drivable_sdf=True")
    required = {
        "ego_history",
        "adv_history",
        "neighbor_history",
        "map_context",
        "adv_future",
        "ego_future",
    }
    missing = required.difference(arrays)
    if missing:
        raise ValueError(f"structured world data is missing arrays: {sorted(missing)}")
    ego = np.asarray(arrays["ego_history"], dtype=np.float32)
    attacker = np.asarray(arrays["adv_history"], dtype=np.float32)
    neighbors = np.asarray(arrays["neighbor_history"], dtype=np.float32)
    map_context = np.asarray(arrays["map_context"], dtype=np.float32)
    attack_future = np.asarray(arrays["adv_future"], dtype=np.float32)
    ego_future = np.asarray(arrays["ego_future"], dtype=np.float32)
    if ego.ndim != 3 or ego.shape[-1] != 4:
        raise ValueError("ego_history must have shape [N,H,4]")
    count, history_steps, _ = ego.shape
    if attacker.shape != ego.shape:
        raise ValueError("adv_history must match ego_history")
    if neighbors.ndim != 4 or neighbors.shape[0] != count:
        raise ValueError("neighbor_history must have shape [N,A,H,4]")
    if neighbors.shape[2:] != (history_steps, 4):
        raise ValueError("neighbor_history history/state dimensions mismatch")
    if map_context.ndim != 3 or map_context.shape[0] != count or map_context.shape[2] != 2:
        raise ValueError("map_context must have shape [N,M,2]")
    if attack_future.ndim != 3 or attack_future.shape[0] != count:
        raise ValueError("adv_future must have shape [N,T,4]")
    if attack_future.shape[-1] != 4 or ego_future.shape != attack_future.shape:
        raise ValueError("ego_future must match adv_future [N,T,4]")
    if count == 0:
        raise ValueError("structured world dataset is empty")
    finite_arrays = {
        "ego_history": ego,
        "adv_history": attacker,
        "neighbor_history": neighbors,
        "map_context": map_context,
        "adv_future": attack_future,
        "ego_future": ego_future,
    }
    for name, value in finite_arrays.items():
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} contains NaN or infinity")

    drivable_sdf_grid: np.ndarray | None = None
    drivable_geometry_valid = np.zeros(count, dtype=bool)
    if use_drivable_sdf:
        if "drivable_sdf_grid" not in arrays:
            raise ValueError(
                "drivable_sdf_grid is required when use_drivable_sdf=True; "
                "legacy callers must explicitly disable SDF"
            )
        if "drivable_geometry_valid" not in arrays:
            raise ValueError(
                "drivable_geometry_valid is required when use_drivable_sdf=True"
            )
        drivable_sdf_grid = np.asarray(arrays["drivable_sdf_grid"], dtype=np.float32)
        if (
            drivable_sdf_grid.ndim != 3
            or drivable_sdf_grid.shape[0] != count
            or min(drivable_sdf_grid.shape[1:]) <= 0
        ):
            raise ValueError(
                "drivable_sdf_grid must have fixed non-empty shape [N,H,W]"
            )
        if not np.all(np.isfinite(drivable_sdf_grid)):
            raise ValueError("drivable_sdf_grid contains NaN or infinity")
        raw_drivable_valid = np.asarray(arrays["drivable_geometry_valid"])
        if raw_drivable_valid.dtype != np.bool_ or raw_drivable_valid.shape != (count,):
            raise ValueError("drivable_geometry_valid must be boolean with shape [N]")
        drivable_geometry_valid = raw_drivable_valid.astype(bool, copy=False)
        if require_valid_drivable_sdf and not np.all(drivable_geometry_valid):
            invalid_count = int((~drivable_geometry_valid).sum())
            raise ValueError(
                "active PCWM training requires valid drivable SDF for every row; "
                f"found {invalid_count} invalid rows"
            )

    metric_names = {
        "drivable_grid_origin_xy",
        "drivable_grid_resolution_m",
    }
    metric_presence = {name: name in arrays for name in metric_names}
    if any(metric_presence.values()) and not all(metric_presence.values()):
        raise ValueError("drivable metric metadata must provide origin and resolution")
    if all(metric_presence.values()):
        drivable_grid_origin_xy = np.asarray(
            arrays["drivable_grid_origin_xy"], dtype=np.float32
        )
        drivable_grid_resolution_m = np.asarray(
            arrays["drivable_grid_resolution_m"], dtype=np.float32
        ).reshape(-1)
        if drivable_grid_origin_xy.shape != (count, 2):
            raise ValueError("drivable_grid_origin_xy must have shape [N,2]")
        if drivable_grid_resolution_m.shape != (count,):
            raise ValueError("drivable_grid_resolution_m must have shape [N]")
        if (
            not np.isfinite(drivable_grid_origin_xy).all()
            or not np.isfinite(drivable_grid_resolution_m).all()
            or np.any(drivable_grid_resolution_m <= 0.0)
        ):
            raise ValueError("drivable metric metadata must be finite and positive")
        drivable_metric_metadata_valid = np.ones(count, dtype=bool)
    else:
        # Legacy structured data remain loadable, but the explicit v24
        # geometry branch rejects these placeholders before training.
        drivable_grid_origin_xy = np.zeros((count, 2), dtype=np.float32)
        drivable_grid_resolution_m = np.ones(count, dtype=np.float32)
        drivable_metric_metadata_valid = np.zeros(count, dtype=bool)

    def vehicle_size(prefix: str) -> tuple[np.ndarray, np.ndarray]:
        size_name = f"{prefix}_size_m"
        valid_name = f"{prefix}_size_valid"
        if size_name not in arrays:
            return (
                np.broadcast_to(
                    np.asarray([4.8, 2.0], dtype=np.float32), (count, 2)
                ).copy(),
                np.zeros(count, dtype=bool),
            )
        size = np.asarray(arrays[size_name], dtype=np.float32)
        if size.shape != (count, 2):
            raise ValueError(f"{size_name} must have shape [N,2]")
        if not np.isfinite(size).all() or np.any(size <= 0.0):
            raise ValueError(f"{size_name} must contain finite positive dimensions")
        if valid_name not in arrays:
            raise ValueError(f"{size_name} requires {valid_name}")
        valid = np.asarray(arrays[valid_name])
        if valid.dtype != np.bool_ or valid.shape != (count,):
            raise ValueError(f"{valid_name} must be boolean with shape [N]")
        return size, valid.astype(bool, copy=False)

    ego_size_m, ego_size_valid = vehicle_size("ego")
    attacker_size_m, attacker_size_valid = vehicle_size("attacker")

    neighbor_count = neighbors.shape[1]
    future_steps = attack_future.shape[1]
    map_points = map_context.shape[1]
    ego_history_mask = _mask(arrays, "ego_history_mask", (count, history_steps))
    attacker_history_mask = _mask(arrays, "adv_history_mask", (count, history_steps))
    neighbor_history_mask = _mask(
        arrays, "neighbor_history_mask", (count, neighbor_count, history_steps)
    )
    map_mask = _mask(arrays, "map_mask", (count, map_points))
    attack_future_mask = _mask(arrays, "adv_future_mask", (count, future_steps))
    ego_future_mask = _mask(arrays, "ego_future_mask", (count, future_steps))
    raw_behavior_probe = arrays.get("planner_behavior_probe")
    if raw_behavior_probe is None:
        planner_behavior_probe = np.zeros_like(ego_future)
        planner_behavior_probe_mask = np.zeros((count, future_steps), dtype=bool)
    else:
        planner_behavior_probe = np.asarray(raw_behavior_probe, dtype=np.float32)
        if planner_behavior_probe.shape != ego_future.shape:
            raise ValueError("planner_behavior_probe must match ego_future [N,T,4]")
        if not np.all(np.isfinite(planner_behavior_probe)):
            raise ValueError("planner_behavior_probe contains NaN or infinity")
        if "planner_behavior_probe_mask" not in arrays:
            raise ValueError("planner_behavior_probe requires planner_behavior_probe_mask")
        planner_behavior_probe_mask = _mask(
            arrays, "planner_behavior_probe_mask", (count, future_steps)
        )
        planner_behavior_probe = planner_behavior_probe.copy()
        planner_behavior_probe[~planner_behavior_probe_mask] = 0.0

    raw_planner = arrays.get("planner_id")
    if raw_planner is None:
        planner_id = np.full(count, default_planner_id, dtype=np.int64)
    else:
        planner_id = np.asarray(raw_planner, dtype=np.int64).reshape(-1)
        if planner_id.shape != (count,):
            raise ValueError("planner_id must have shape [N]")
    if np.any(planner_id < 0):
        raise ValueError("planner_id values must be non-negative")

    raw_sample_weight = arrays.get("sample_weight")
    sample_weight = (
        np.ones(count, dtype=np.float32)
        if raw_sample_weight is None
        else np.asarray(raw_sample_weight, dtype=np.float32).reshape(-1)
    )
    if sample_weight.shape != (count,):
        raise ValueError("sample_weight must have shape [N]")
    if not np.all(np.isfinite(sample_weight)) or np.any(sample_weight <= 0.0):
        raise ValueError("sample_weight must contain finite positive values")

    raw_labels = arrays.get("failure_labels")
    if raw_labels is None:
        failure_labels = np.zeros((count, failure_type_count), dtype=np.float32)
        failure_label_mask = np.zeros_like(failure_labels, dtype=bool)
    else:
        failure_labels = np.asarray(raw_labels, dtype=np.float32)
        if failure_labels.shape != (count, failure_type_count):
            raise ValueError(
                "failure_labels must have shape "
                f"[{count},{failure_type_count}], got {failure_labels.shape}"
            )
        if np.any((failure_labels < 0) | (failure_labels > 1)):
            raise ValueError("failure_labels must be probabilities in [0,1]")
        failure_label_mask = _mask(arrays, "failure_label_mask", (count, failure_type_count))

    raw_time = arrays.get("failure_time_index")
    if raw_time is None:
        failure_time_index = np.full(count, -1, dtype=np.int64)
        failure_time_mask = np.zeros(count, dtype=bool)
    else:
        failure_time_index = np.asarray(raw_time, dtype=np.int64).reshape(-1)
        if failure_time_index.shape != (count,):
            raise ValueError("failure_time_index must have shape [N]")
        if np.any((failure_time_index < -1) | (failure_time_index >= future_steps)):
            raise ValueError("failure_time_index lies outside [-1,T-1]")
        failure_time_mask = _mask(arrays, "failure_time_mask", (count,))

    def optional_row_text(name: str) -> np.ndarray | None:
        raw = arrays.get(name)
        if raw is None:
            return None
        value = np.asarray(raw).astype(str)
        if value.shape != (count,) or np.any(value == ""):
            raise ValueError(f"{name} must contain {count} non-empty row identities")
        return value

    return PlannerWorldArrays(
        ego_history=ego,
        attacker_history=attacker,
        neighbor_history=neighbors,
        map_context=map_context,
        drivable_sdf_grid=drivable_sdf_grid,
        drivable_geometry_valid=drivable_geometry_valid,
        drivable_grid_origin_xy=drivable_grid_origin_xy,
        drivable_grid_resolution_m=drivable_grid_resolution_m,
        drivable_metric_metadata_valid=drivable_metric_metadata_valid,
        ego_size_m=ego_size_m,
        ego_size_valid=ego_size_valid,
        attacker_size_m=attacker_size_m,
        attacker_size_valid=attacker_size_valid,
        attack_future=attack_future,
        ego_future=ego_future,
        planner_behavior_probe=planner_behavior_probe,
        ego_history_mask=ego_history_mask,
        attacker_history_mask=attacker_history_mask,
        neighbor_history_mask=neighbor_history_mask,
        map_mask=map_mask,
        attack_future_mask=attack_future_mask,
        ego_future_mask=ego_future_mask,
        planner_behavior_probe_mask=planner_behavior_probe_mask,
        sample_weight=sample_weight,
        planner_id=planner_id,
        failure_labels=failure_labels,
        failure_label_mask=failure_label_mask,
        failure_time_index=failure_time_index,
        failure_time_mask=failure_time_mask,
        scene_id=optional_row_text("scene_id"),
        planner_identity_sha256=optional_row_text("planner_identity_sha256"),
        candidate_id=optional_row_text("candidate_id"),
    )


def concatenate_planner_world_arrays(
    parts: list[PlannerWorldArrays],
) -> PlannerWorldArrays:
    """Concatenate already validated structured parts in their source order."""

    if not parts:
        raise ValueError("structured world dataset has no parts")
    grid_presence = [part.drivable_sdf_grid is not None for part in parts]
    if any(grid_presence) and not all(grid_presence):
        raise ValueError("structured dataset parts disagree on drivable SDF presence")

    def concatenate(name: str) -> np.ndarray:
        return np.concatenate([getattr(part, name) for part in parts], axis=0)

    def concatenate_optional(name: str) -> np.ndarray | None:
        values = [getattr(part, name) for part in parts]
        if all(value is None for value in values):
            return None
        if any(value is None for value in values):
            raise ValueError(f"structured dataset parts disagree on {name} presence")
        return np.concatenate(values, axis=0)  # type: ignore[arg-type]

    return PlannerWorldArrays(
        ego_history=concatenate("ego_history"),
        attacker_history=concatenate("attacker_history"),
        neighbor_history=concatenate("neighbor_history"),
        map_context=concatenate("map_context"),
        drivable_sdf_grid=(
            np.concatenate(
                [part.drivable_sdf_grid for part in parts],  # type: ignore[list-item]
                axis=0,
            )
            if all(grid_presence)
            else None
        ),
        drivable_geometry_valid=concatenate("drivable_geometry_valid"),
        drivable_grid_origin_xy=concatenate("drivable_grid_origin_xy"),
        drivable_grid_resolution_m=concatenate("drivable_grid_resolution_m"),
        drivable_metric_metadata_valid=concatenate(
            "drivable_metric_metadata_valid"
        ),
        ego_size_m=concatenate("ego_size_m"),
        ego_size_valid=concatenate("ego_size_valid"),
        attacker_size_m=concatenate("attacker_size_m"),
        attacker_size_valid=concatenate("attacker_size_valid"),
        attack_future=concatenate("attack_future"),
        ego_future=concatenate("ego_future"),
        planner_behavior_probe=concatenate("planner_behavior_probe"),
        ego_history_mask=concatenate("ego_history_mask"),
        attacker_history_mask=concatenate("attacker_history_mask"),
        neighbor_history_mask=concatenate("neighbor_history_mask"),
        map_mask=concatenate("map_mask"),
        attack_future_mask=concatenate("attack_future_mask"),
        ego_future_mask=concatenate("ego_future_mask"),
        planner_behavior_probe_mask=concatenate("planner_behavior_probe_mask"),
        sample_weight=concatenate("sample_weight"),
        planner_id=concatenate("planner_id"),
        failure_labels=concatenate("failure_labels"),
        failure_label_mask=concatenate("failure_label_mask"),
        failure_time_index=concatenate("failure_time_index"),
        failure_time_mask=concatenate("failure_time_mask"),
        scene_id=concatenate_optional("scene_id"),
        planner_identity_sha256=concatenate_optional("planner_identity_sha256"),
        candidate_id=concatenate_optional("candidate_id"),
    )


def load_planner_world_arrays(
    path: str | Path,
    *,
    split: str | None = None,
    failure_type_count: int = 5,
    default_planner_id: int = 0,
    use_drivable_sdf: bool = False,
    require_valid_drivable_sdf: bool = False,
) -> PlannerWorldArrays:
    """Load native structured NPZ data or a legacy directory/manifest.

    Planner-response buffers are already batched PCWM datasets and deliberately
    do not contain the flattened legacy ``condition`` or ``risk_type`` arrays.
    Read those files directly; retain the old loader only for ScenarioNet
    directories and split manifests used by Phase-1.
    """

    from .legacy_arrays import load_training_arrays

    source = Path(path)
    structured_required = {
        "ego_history",
        "adv_history",
        "neighbor_history",
        "map_context",
        "adv_future",
        "ego_future",
    }
    direct_arrays: dict[str, np.ndarray] | None = None
    if source.is_file() and source.suffix.lower() == ".npz":
        with np.load(source, allow_pickle=False) as data:
            if structured_required.issubset(data.files):
                direct_arrays = {key: np.asarray(data[key]) for key in data.files}
    elif source.is_dir():
        part_files = sorted(
            file
            for file in source.glob("*.npz")
            if not file.name.endswith(".all_attempts.npz")
        )
        if part_files:
            with np.load(part_files[0], allow_pickle=False) as first:
                is_structured_directory = structured_required.issubset(first.files)
            if is_structured_directory:
                parts: list[PlannerWorldArrays] = []
                for file in part_files:
                    with np.load(file, allow_pickle=False) as data:
                        mapping = {key: np.asarray(data[key]) for key in data.files}
                    parts.append(
                        planner_world_arrays_from_mapping(
                            mapping,
                            failure_type_count=failure_type_count,
                            default_planner_id=default_planner_id,
                            use_drivable_sdf=use_drivable_sdf,
                            require_valid_drivable_sdf=require_valid_drivable_sdf,
                        )
                    )
                return concatenate_planner_world_arrays(parts)

    return planner_world_arrays_from_mapping(
        direct_arrays if direct_arrays is not None else load_training_arrays(path, split=split),
        failure_type_count=failure_type_count,
        default_planner_id=default_planner_id,
        use_drivable_sdf=use_drivable_sdf,
        require_valid_drivable_sdf=require_valid_drivable_sdf,
    )


def fit_structured_normalization(
    arrays: PlannerWorldArrays,
    *,
    sample_weight: np.ndarray | None = None,
) -> StructuredNormalization:
    """Fit statistics using valid training rows only."""

    state_sources = [
        (arrays.ego_history, arrays.ego_history_mask),
        (arrays.attacker_history, arrays.attacker_history_mask),
        (arrays.neighbor_history, arrays.neighbor_history_mask),
        (arrays.attack_future, arrays.attack_future_mask),
        (arrays.ego_future, arrays.ego_future_mask),
        (arrays.planner_behavior_probe, arrays.planner_behavior_probe_mask),
    ]
    if sample_weight is None:
        state_rows = [value[mask] for value, mask in state_sources]
        states = np.concatenate(
            [rows.reshape(-1, 4) for rows in state_rows if rows.size], axis=0
        )
        state_weights = None
        maps = arrays.map_context[arrays.map_mask].reshape(-1, 2)
        map_weights = None
    else:
        row_weight = np.asarray(sample_weight, dtype=np.float64)
        if row_weight.shape != (arrays.sample_count,):
            raise ValueError("normalization sample_weight must have shape [N]")
        if not np.all(np.isfinite(row_weight)) or np.any(row_weight <= 0.0):
            raise ValueError("normalization sample_weight must be finite and positive")

        def selected(
            value: np.ndarray, mask: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            expanded = np.broadcast_to(
                row_weight.reshape((-1,) + (1,) * (mask.ndim - 1)), mask.shape
            )
            return value[mask], expanded[mask]

        selected_states = [selected(value, mask) for value, mask in state_sources]
        states = np.concatenate(
            [values.reshape(-1, 4) for values, _ in selected_states if values.size],
            axis=0,
        )
        state_weights = np.concatenate(
            [weights.reshape(-1) for values, weights in selected_states if values.size]
        )
        maps, map_weights = selected(arrays.map_context, arrays.map_mask)
        maps = maps.reshape(-1, 2)
    if not len(states):
        raise ValueError("dataset has no valid vehicle states")
    if not len(maps):
        maps = np.zeros((1, 2), dtype=np.float32)
        map_weights = None

    def moments(
        values: np.ndarray, weights: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        if weights is None:
            mean = values.mean(axis=0, dtype=np.float64)
            variance = values.var(axis=0, dtype=np.float64)
        else:
            denominator = weights.sum(dtype=np.float64)
            mean = (values * weights[:, None]).sum(axis=0, dtype=np.float64) / denominator
            variance = (
                ((values - mean) ** 2 * weights[:, None]).sum(
                    axis=0, dtype=np.float64
                )
                / denominator
            )
        return mean.astype(np.float32), np.sqrt(variance).astype(np.float32)

    state_mean, state_std = moments(states, state_weights)
    map_mean, map_std = moments(maps, map_weights)
    return StructuredNormalization(
        state_mean=state_mean,
        state_std=np.maximum(state_std, 1e-4).astype(np.float32),
        map_mean=map_mean,
        map_std=np.maximum(map_std, 1e-4).astype(np.float32),
    )


def normalize_planner_world_arrays(
    arrays: PlannerWorldArrays,
    normalization: StructuredNormalization,
    *,
    copy_drivable_sdf: bool = True,
) -> PlannerWorldArrays:
    """Normalize continuous fields and restore every padded position to zero."""

    def state(value: np.ndarray, mask: np.ndarray) -> np.ndarray:
        result = (value - normalization.state_mean) / normalization.state_std
        result = result.astype(np.float32, copy=False)
        result[~mask] = 0.0
        return result

    normalized_map = ((arrays.map_context - normalization.map_mean) / normalization.map_std).astype(
        np.float32
    )
    normalized_map[~arrays.map_mask] = 0.0
    return PlannerWorldArrays(
        ego_history=state(arrays.ego_history, arrays.ego_history_mask),
        attacker_history=state(arrays.attacker_history, arrays.attacker_history_mask),
        neighbor_history=state(arrays.neighbor_history, arrays.neighbor_history_mask),
        map_context=normalized_map,
        drivable_sdf_grid=(
            None
            if arrays.drivable_sdf_grid is None
            else arrays.drivable_sdf_grid.astype(
                np.float32, copy=copy_drivable_sdf
            )
        ),
        drivable_geometry_valid=arrays.drivable_geometry_valid.copy(),
        drivable_grid_origin_xy=arrays.drivable_grid_origin_xy.copy(),
        drivable_grid_resolution_m=arrays.drivable_grid_resolution_m.copy(),
        drivable_metric_metadata_valid=arrays.drivable_metric_metadata_valid.copy(),
        ego_size_m=arrays.ego_size_m.copy(),
        ego_size_valid=arrays.ego_size_valid.copy(),
        attacker_size_m=arrays.attacker_size_m.copy(),
        attacker_size_valid=arrays.attacker_size_valid.copy(),
        attack_future=state(arrays.attack_future, arrays.attack_future_mask),
        ego_future=state(arrays.ego_future, arrays.ego_future_mask),
        planner_behavior_probe=state(
            arrays.planner_behavior_probe, arrays.planner_behavior_probe_mask
        ),
        ego_history_mask=arrays.ego_history_mask,
        attacker_history_mask=arrays.attacker_history_mask,
        neighbor_history_mask=arrays.neighbor_history_mask,
        map_mask=arrays.map_mask,
        attack_future_mask=arrays.attack_future_mask,
        ego_future_mask=arrays.ego_future_mask,
        planner_behavior_probe_mask=arrays.planner_behavior_probe_mask,
        sample_weight=arrays.sample_weight,
        planner_id=arrays.planner_id,
        failure_labels=arrays.failure_labels,
        failure_label_mask=arrays.failure_label_mask,
        failure_time_index=arrays.failure_time_index,
        failure_time_mask=arrays.failure_time_mask,
        scene_id=(None if arrays.scene_id is None else arrays.scene_id.copy()),
        planner_identity_sha256=(
            None
            if arrays.planner_identity_sha256 is None
            else arrays.planner_identity_sha256.copy()
        ),
        candidate_id=(
            None if arrays.candidate_id is None else arrays.candidate_id.copy()
        ),
    )


__all__ = [
    "PlannerWorldArrays",
    "StructuredNormalization",
    "concatenate_planner_world_arrays",
    "fit_structured_normalization",
    "load_planner_world_arrays",
    "normalize_planner_world_arrays",
    "planner_world_arrays_from_mapping",
]
