"""Clean WorldFlow-G8 research namespace."""

from .collision_geometry import (
    G8_CONTACT_DIRECTIONS,
    G8CollisionGeometry,
    g8_collision_geometry,
    g8_direction_from_local_relative,
    g8_direction_geometry_logits,
)
from .dynamics import (
    G8DynamicsConfig,
    G8MotionMeasurements,
    g8_control_targets_from_trajectory,
    g8_motion_measurements,
    integrate_g8_control_logits,
    project_g8_anchor_accelerations,
)
from .guidance import G8GuidanceConfig, G8GuidanceResult, refine_g8_flow_candidates
from .metrics import g8_development_metrics, g8_development_selection_score
from .model import (
    G8ResponsePrediction,
    G8WorldContext,
    PlannerConditionedWorldFlowG8,
    WorldFlowG8Config,
    g8_response_nll,
)
from .physics_audit import (
    G8MotionSamples,
    concatenate_motion_samples,
    measure_masked_motion,
    summarize_motion_samples,
)
from .runtime import (
    G8CandidateRound,
    G8NativeCoverageTracker,
    g8_candidate_request_grid,
    generate_g8_candidate_round,
    load_worldflow_g8_checkpoint,
)
from .targets import (
    G8TrainingTargets,
    concatenate_g8_targets,
    derive_g8_training_targets,
)

__all__ = [
    "G8_CONTACT_DIRECTIONS",
    "G8CandidateRound",
    "G8CollisionGeometry",
    "G8DynamicsConfig",
    "G8GuidanceConfig",
    "G8GuidanceResult",
    "G8MotionMeasurements",
    "G8MotionSamples",
    "G8NativeCoverageTracker",
    "G8ResponsePrediction",
    "G8TrainingTargets",
    "G8WorldContext",
    "PlannerConditionedWorldFlowG8",
    "WorldFlowG8Config",
    "concatenate_g8_targets",
    "concatenate_motion_samples",
    "derive_g8_training_targets",
    "g8_candidate_request_grid",
    "g8_collision_geometry",
    "g8_control_targets_from_trajectory",
    "g8_development_metrics",
    "g8_development_selection_score",
    "g8_direction_from_local_relative",
    "g8_direction_geometry_logits",
    "g8_motion_measurements",
    "g8_response_nll",
    "generate_g8_candidate_round",
    "integrate_g8_control_logits",
    "load_worldflow_g8_checkpoint",
    "measure_masked_motion",
    "project_g8_anchor_accelerations",
    "refine_g8_flow_candidates",
    "summarize_motion_samples",
]
