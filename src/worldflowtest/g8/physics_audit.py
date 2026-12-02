"""Auditable kinematic summaries for the WorldFlow-G8 data contract."""

from __future__ import annotations

from dataclasses import dataclass, fields
from numbers import Real
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class G8MotionSamples:
    """Flattened samples without joining across invalid mask gaps."""

    speed_mps: NDArray[np.float64]
    positive_acceleration_mps2: NDArray[np.float64]
    braking_magnitude_mps2: NDArray[np.float64]
    absolute_longitudinal_jerk_mps3: NDArray[np.float64]
    absolute_yaw_rate_rps: NDArray[np.float64]
    absolute_lateral_acceleration_mps2: NDArray[np.float64]
    absolute_lateral_jerk_mps3: NDArray[np.float64]
    displacement_speed_error_mps: NDArray[np.float64]


def measure_masked_motion(
    states: NDArray[np.floating[Any]],
    mask: NDArray[np.bool_],
    *,
    dt_seconds: float = 0.1,
    minimum_turn_speed_mps: float = 1.0,
) -> G8MotionSamples:
    """Measure ``[x,y,speed,yaw]`` sequences over valid consecutive steps.

    Yaw-derived quantities below one metre per second are excluded because
    dataset headings are weakly identified for stationary tracked objects.
    Longitudinal quantities remain available at all non-negative speeds.
    """

    if (
        isinstance(dt_seconds, bool)
        or not isinstance(dt_seconds, Real)
        or not np.isfinite(dt_seconds)
        or dt_seconds <= 0.0
    ):
        raise ValueError("dt_seconds must be finite and positive")
    if (
        isinstance(minimum_turn_speed_mps, bool)
        or not isinstance(minimum_turn_speed_mps, Real)
        or not np.isfinite(minimum_turn_speed_mps)
        or minimum_turn_speed_mps < 0.0
    ):
        raise ValueError("minimum_turn_speed_mps must be finite and non-negative")
    value = np.asarray(states, dtype=np.float64)
    valid = np.asarray(mask)
    if value.ndim < 2 or value.shape[-1] != 4:
        raise ValueError("states must have shape [...,T,4]")
    if valid.dtype != np.bool_ or valid.shape != value.shape[:-1]:
        raise ValueError("mask must be boolean with shape [...,T]")
    if value.shape[-2] < 2:
        raise ValueError("motion measurement requires at least two steps")
    if not np.isfinite(value).all():
        raise ValueError("states contain NaN or infinity")
    leading = int(np.prod(value.shape[:-2], dtype=np.int64))
    trajectory = value.reshape(leading, value.shape[-2], 4)
    valid = valid.reshape(leading, valid.shape[-1])
    speed = trajectory[..., 2]
    if np.any(speed[valid] < 0.0):
        raise ValueError("valid states cannot have negative speed")

    pair = valid[:, 1:] & valid[:, :-1]
    midpoint_speed = 0.5 * (speed[:, 1:] + speed[:, :-1])
    acceleration = np.diff(speed, axis=1) / float(dt_seconds)
    yaw_delta = np.arctan2(
        np.sin(np.diff(trajectory[..., 3], axis=1)),
        np.cos(np.diff(trajectory[..., 3], axis=1)),
    )
    yaw_rate = yaw_delta / float(dt_seconds)
    lateral_acceleration = midpoint_speed * yaw_rate
    displacement_speed = (
        np.linalg.norm(np.diff(trajectory[..., :2], axis=1), axis=-1)
        / float(dt_seconds)
    )
    displacement_error = np.abs(displacement_speed - midpoint_speed)
    triple = pair[:, 1:] & pair[:, :-1]
    turn_pair = pair & (midpoint_speed >= float(minimum_turn_speed_mps))
    turn_triple = triple & turn_pair[:, 1:] & turn_pair[:, :-1]
    jerk = np.diff(acceleration, axis=1) / float(dt_seconds)
    lateral_jerk = np.diff(lateral_acceleration, axis=1) / float(dt_seconds)
    positive = pair & (acceleration >= 0.0)
    braking = pair & (acceleration < 0.0)
    return G8MotionSamples(
        speed_mps=speed[valid],
        positive_acceleration_mps2=acceleration[positive],
        braking_magnitude_mps2=-acceleration[braking],
        absolute_longitudinal_jerk_mps3=np.abs(jerk[triple]),
        absolute_yaw_rate_rps=np.abs(yaw_rate[turn_pair]),
        absolute_lateral_acceleration_mps2=np.abs(
            lateral_acceleration[turn_pair]
        ),
        absolute_lateral_jerk_mps3=np.abs(lateral_jerk[turn_triple]),
        displacement_speed_error_mps=displacement_error[pair],
    )


def concatenate_motion_samples(parts: list[G8MotionSamples]) -> G8MotionSamples:
    if not parts:
        raise ValueError("at least one motion sample part is required")
    return G8MotionSamples(
        **{
            field.name: np.concatenate(
                [np.asarray(getattr(part, field.name)) for part in parts]
            )
            for field in fields(G8MotionSamples)
        }
    )


def summarize_motion_samples(
    samples: G8MotionSamples,
    *,
    quantiles: tuple[float, ...] = (0.5, 0.9, 0.95, 0.99, 0.995, 0.999, 1.0),
) -> dict[str, dict[str, float | int | None | dict[str, float]]]:
    if not quantiles or any(
        isinstance(value, bool) or not 0.0 <= value <= 1.0 for value in quantiles
    ):
        raise ValueError("quantiles must lie in [0,1]")
    report: dict[str, dict[str, float | int | None | dict[str, float]]] = {}
    for field in fields(G8MotionSamples):
        values = np.asarray(getattr(samples, field.name), dtype=np.float64)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError(f"{field.name} must contain finite one-dimensional data")
        if not len(values):
            report[field.name] = {"count": 0, "mean": None, "quantiles": {}}
            continue
        report[field.name] = {
            "count": len(values),
            "mean": float(values.mean()),
            "quantiles": {
                f"q{100.0 * quantile:g}": float(np.quantile(values, quantile))
                for quantile in quantiles
            },
        }
    return report


__all__ = [
    "G8MotionSamples",
    "concatenate_motion_samples",
    "measure_masked_motion",
    "summarize_motion_samples",
]
