"""Interpretable trajectory-risk features used by the screening stage.

The scalar ``score`` helps rank imagined candidates, while the returned TTC,
PET, DRAC, clearance, braking, and collision fields remain available for
diagnostics.  Final paper failures are still determined from real closed-loop
traces by the preregistered evaluation protocol, not by this imagined score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import trajectory_obb_overlap
from .types import RiskMetrics, VehicleTrajectory


@dataclass(frozen=True)
class RiskConfig:
    """Scales and weights for the bounded candidate-ranking score."""

    ttc_scale_s: float = 3.0
    clearance_scale_m: float = 4.0
    drac_scale_mps2: float = 4.0
    hard_brake_scale_mps2: float = 4.0
    conflict_radius_m: float = 2.5
    collision_weight: float = 4.0
    ttc_weight: float = 1.5
    clearance_weight: float = 1.0
    drac_weight: float = 1.0
    hard_brake_weight: float = 0.5


def _aligned(ego: VehicleTrajectory, adversary: VehicleTrajectory) -> tuple[np.ndarray, np.ndarray, int]:
    """Crop two predictions to their common time horizon."""

    horizon = min(ego.horizon, adversary.horizon)
    if horizon < 1:
        raise ValueError("trajectories must overlap")
    return ego.states[:horizon], adversary.states[:horizon], horizon


def _pet(ego_positions: np.ndarray, adversary_positions: np.ndarray, dt: float, radius: float) -> float:
    """Approximate post-encroachment time at the closest shared conflict zone."""

    pairwise = np.linalg.norm(
        ego_positions[:, None, :] - adversary_positions[None, :, :], axis=-1
    )
    index = np.unravel_index(int(np.argmin(pairwise)), pairwise.shape)
    if float(pairwise[index]) > radius:
        return float("inf")
    return float(abs(index[0] - index[1]) * dt)


def evaluate_risk(
    ego: VehicleTrajectory,
    adversary: VehicleTrajectory,
    config: RiskConfig | None = None,
) -> RiskMetrics:
    """Compute interpretable risk metrics for two aligned trajectories.

    Both trajectories must be expressed in the same frame and use
    ``[x, y, speed, yaw]`` states.  Infinite TTC/PET means that the predicted
    pair does not close or does not share the configured conflict region.
    """

    cfg = config or RiskConfig()
    ego_states, adv_states, horizon = _aligned(ego, adversary)
    ego_position, adv_position = ego_states[:, :2], adv_states[:, :2]
    relative_position = adv_position - ego_position
    center_distance = np.linalg.norm(relative_position, axis=-1)

    # Convert scalar speed and heading into planar velocities so closing speed
    # works for cut-ins and crossing conflicts, not only longitudinal following.
    ego_velocity = np.column_stack(
        (ego_states[:, 2] * np.cos(ego_states[:, 3]), ego_states[:, 2] * np.sin(ego_states[:, 3]))
    )
    adv_velocity = np.column_stack(
        (adv_states[:, 2] * np.cos(adv_states[:, 3]), adv_states[:, 2] * np.sin(adv_states[:, 3]))
    )
    relative_velocity = adv_velocity - ego_velocity
    safe_distance = np.maximum(center_distance, 1e-6)
    closing_speed = -np.sum(relative_position * relative_velocity, axis=-1) / safe_distance

    # This radius gives a cheap clearance proxy; exact collision is computed
    # separately with oriented vehicle boxes below.
    conservative_radius = 0.25 * (
        ego.length + ego.width + adversary.length + adversary.width
    )
    clearance = center_distance - conservative_radius
    ttc = np.full(horizon, np.inf, dtype=np.float64)
    closing = closing_speed > 1e-6
    ttc[closing] = np.maximum(clearance[closing], 0.0) / closing_speed[closing]
    drac = np.zeros(horizon, dtype=np.float64)
    positive_clearance = np.maximum(clearance, 1e-3)
    drac[closing] = closing_speed[closing] ** 2 / (2.0 * positive_clearance[closing])

    overlap = trajectory_obb_overlap(
        ego_states,
        ego.length,
        ego.width,
        adv_states,
        adversary.length,
        adversary.width,
    )
    acceleration = np.diff(ego_states[:, 2]) / ego.dt if horizon > 1 else np.array([0.0])
    maximum_deceleration = max(0.0, float(-np.min(acceleration)))
    minimum_ttc = float(np.min(ttc))
    minimum_clearance = float(np.min(clearance))
    maximum_drac = float(np.max(drac))
    collision = bool(np.any(overlap))
    pet = _pet(ego_position, adv_position, ego.dt, cfg.conflict_radius_m)

    # Continuous bounded terms keep one extreme metric from numerically
    # dominating every other candidate.  Collision remains a strong discrete
    # term, while the raw diagnostics are preserved in ``RiskMetrics``.
    ttc_term = 0.0 if np.isinf(minimum_ttc) else np.exp(-minimum_ttc / cfg.ttc_scale_s)
    clearance_term = np.exp(-max(minimum_clearance, 0.0) / cfg.clearance_scale_m)
    drac_term = np.tanh(maximum_drac / cfg.drac_scale_mps2)
    brake_term = np.tanh(maximum_deceleration / cfg.hard_brake_scale_mps2)
    score = (
        cfg.collision_weight * float(collision)
        + cfg.ttc_weight * float(ttc_term)
        + cfg.clearance_weight * float(clearance_term)
        + cfg.drac_weight * float(drac_term)
        + cfg.hard_brake_weight * float(brake_term)
    )
    return RiskMetrics(
        score=float(score),
        min_distance=float(np.min(center_distance)),
        min_clearance=minimum_clearance,
        min_ttc=minimum_ttc,
        pet=float(pet),
        max_drac=maximum_drac,
        max_ego_deceleration=maximum_deceleration,
        collision=collision,
    )
