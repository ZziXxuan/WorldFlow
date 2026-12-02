"""Immutable JSON snapshots of predictions, never simulator outcome labels."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from ..validation_api import AttackExecutionRequest


def snapshot_request(request: AttackExecutionRequest) -> dict[str, Any]:
    states = np.ascontiguousarray(request.states)
    if states.ndim != 2 or states.shape[1] != 4 or not np.isfinite(states).all():
        raise ValueError("request states must be finite [T,4]")
    mode = list(request.predicted_mode_probability)
    probabilities = [
        request.predicted_collision_probability,
        request.predicted_execution_validity,
        request.predicted_geometry_offroad_probability,
        *mode,
    ]
    if len(mode) != 8 or not all(np.isfinite(v) and 0 <= v <= 1 for v in probabilities):
        raise ValueError("finite eight-direction probabilities required")
    return {
        "candidate_id": request.candidate_id,
        "scene_id": request.scene_id,
        "source": "model_prediction_before_execution_not_native_label",
        "states": states.tolist(),
        "states_dtype": states.dtype.str,
        "states_sha256": hashlib.sha256(states.tobytes()).hexdigest(),
        "predicted_collision_probability": request.predicted_collision_probability,
        "predicted_mode_probability": mode,
        "predicted_execution_validity": request.predicted_execution_validity,
        "predicted_geometry_offroad_probability": request.predicted_geometry_offroad_probability,
        "predicted_uncertainty": request.predicted_uncertainty,
    }


def snapshot_response(
    request: AttackExecutionRequest, response: np.ndarray[Any, Any] | None
) -> dict[str, Any]:
    """Attach a pre-execution prediction; never a verified response or label."""
    if response is None:
        raise ValueError("trace diagnostics require predicted ego response")
    states = np.asarray(response)
    if states.shape != np.asarray(request.states).shape or not np.isfinite(states).all():
        raise ValueError("predicted ego response must align with finite request states")
    return {
        **snapshot_request(request),
        "predicted_ego_response": states.tolist(),
        "prediction_frame": "request_anchor_local_xy_speed_yaw",
        "prediction_dt_seconds": 0.1,
    }
