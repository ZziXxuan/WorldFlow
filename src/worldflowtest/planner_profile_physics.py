"""Attack-independent physics baselines for planner characterization."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def constant_velocity_baseline(
    ego_history: NDArray[np.float32],
    ego_history_mask: NDArray[np.bool_],
    *,
    horizon: int,
    timestep_seconds: float,
) -> NDArray[np.float32]:
    """Propagate the last valid local state with constant speed and heading."""

    if ego_history.ndim != 3 or ego_history.shape[-1] != 4:
        raise ValueError("constant-velocity history must have shape [N,H,4]")
    if ego_history_mask.shape != ego_history.shape[:-1]:
        raise ValueError("constant-velocity history mask differs")
    if horizon <= 0 or not math.isfinite(timestep_seconds) or timestep_seconds <= 0:
        raise ValueError("constant-velocity horizon/timestep must be positive")
    last = ego_history_mask.sum(axis=-1).clip(min=1) - 1
    state = ego_history[np.arange(len(ego_history)), last]
    time = (
        np.arange(1, horizon + 1, dtype=np.float32)
        * np.float32(timestep_seconds)
    )
    output = np.empty((len(state), horizon, 4), dtype=np.float32)
    output[..., 0] = state[:, 0, None] + (
        state[:, 2, None] * np.cos(state[:, 3, None]) * time
    )
    output[..., 1] = state[:, 1, None] + (
        state[:, 2, None] * np.sin(state[:, 3, None]) * time
    )
    output[..., 2] = state[:, 2, None]
    output[..., 3] = state[:, 3, None]
    return output


__all__ = ["constant_velocity_baseline"]
