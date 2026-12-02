"""Geometry helpers shared by analytical risk and verified failure checks."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


def wrap_angle(angle: FloatArray | float) -> FloatArray:
    """Wrap radians to ``[-pi, pi)`` for stable yaw differences."""

    return (np.asarray(angle, dtype=np.float64) + np.pi) % (2 * np.pi) - np.pi


def oriented_box_corners(
    state: NDArray[np.floating], length: float, width: float
) -> FloatArray:
    """Return four corners for a state ``[x, y, speed, yaw]``."""

    x, y, _, yaw = np.asarray(state, dtype=np.float64)
    local = np.array(
        [
            [length / 2, width / 2],
            [length / 2, -width / 2],
            [-length / 2, -width / 2],
            [-length / 2, width / 2],
        ],
        dtype=np.float64,
    )
    cosine, sine = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    return local @ rotation.T + np.array([x, y], dtype=np.float64)


def _separating_axis_exists(first: FloatArray, second: FloatArray) -> bool:
    """Return whether two convex vehicle boxes are separated on any edge normal."""

    for polygon in (first, second):
        edges = np.roll(polygon, -1, axis=0) - polygon
        for edge in edges[:2]:
            norm = float(np.linalg.norm(edge))
            if norm <= 1e-12:
                continue
            axis = np.array([-edge[1], edge[0]], dtype=np.float64) / norm
            first_projection = first @ axis
            second_projection = second @ axis
            if first_projection.max() < second_projection.min() or second_projection.max() < first_projection.min():
                return True
    return False


def obb_overlap(
    first_state: NDArray[np.floating],
    first_length: float,
    first_width: float,
    second_state: NDArray[np.floating],
    second_length: float,
    second_width: float,
) -> bool:
    """Test collision between two oriented vehicle bounding boxes (OBBs)."""

    first = oriented_box_corners(first_state, first_length, first_width)
    second = oriented_box_corners(second_state, second_length, second_width)
    return not _separating_axis_exists(first, second)


def trajectory_obb_overlap(
    first: FloatArray,
    first_length: float,
    first_width: float,
    second: FloatArray,
    second_length: float,
    second_width: float,
) -> NDArray[np.bool_]:
    """Apply the OBB collision test at every aligned trajectory step."""

    horizon = min(len(first), len(second))
    return np.asarray(
        [
            obb_overlap(
                first[index],
                first_length,
                first_width,
                second[index],
                second_length,
                second_width,
            )
            for index in range(horizon)
        ],
        dtype=bool,
    )


def local_to_world(states: FloatArray, origin: FloatArray, yaw: float) -> FloatArray:
    """Transform ego-local ``[x, y, speed, yaw]`` states to world coordinates."""

    result = np.asarray(states, dtype=np.float64).copy()
    cosine, sine = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    result[:, :2] = result[:, :2] @ rotation.T + np.asarray(origin, dtype=np.float64)
    result[:, 3] = wrap_angle(result[:, 3] + yaw)
    return result


def world_to_local(states: FloatArray, origin: FloatArray, yaw: float) -> FloatArray:
    """Transform world ``[x, y, speed, yaw]`` states to the current ego frame."""

    result = np.asarray(states, dtype=np.float64).copy()
    cosine, sine = np.cos(yaw), np.sin(yaw)
    inverse_rotation = np.array([[cosine, sine], [-sine, cosine]], dtype=np.float64)
    result[:, :2] = (result[:, :2] - np.asarray(origin, dtype=np.float64)) @ inverse_rotation.T
    result[:, 3] = wrap_angle(result[:, 3] - yaw)
    return result
