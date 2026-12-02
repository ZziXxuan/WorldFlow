"""Unified planner-conditioned Flow world model for budgeted validation.

This module is the v33 research backbone.  It is deliberately one trainable
``nn.Module``: a structured scene is encoded once, an attack flow proposes
many candidate futures from that shared encoding, and the same interaction
representation predicts the black-box planner response, collision mode,
execution validity, road departure, TTC, novelty, and uncertainty.

The model never certifies a failure.  Its output is a priority distribution
over expensive tests; only a closed-loop simulator execution may create a
reported planner failure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..collision_outcomes import CONTACT_SECTORS, TIME_BINS
from .checkpointing import VersionedCheckpointMixin
from .flow_matching import ConditionalFlowMatchingTransformer
from .planner_behavior import PlannerBehaviorEncoder
from .planner_world_model import PlannerConditionedWorldModel, SceneEncoding


@dataclass(frozen=True)
class PlannerFlowWorldContext:
    """Attack-independent scene and black-box-planner representation."""

    scene: SceneEncoding
    planner_behavior_context: Tensor
    planner_behavior_probe: Tensor
    planner_behavior_mask: Tensor
    flow_condition: Tensor

    @property
    def batch_size(self) -> int:
        return int(self.flow_condition.shape[0])


@dataclass(frozen=True)
class PlannerFlowWorldConfig:
    """Constructor contract for the unified v33 network."""

    history_steps: int = 11
    horizon: int = 30
    state_dim: int = 4
    map_dim: int = 2
    trajectory_dim: int = 4
    num_risk_types: int = 2
    num_failure_types: int = 5
    model_dim: int = 192
    num_heads: int = 6
    feedforward_dim: int = 768
    temporal_layers: int = 2
    map_layers: int = 2
    scene_layers: int = 4
    attack_layers: int = 3
    interaction_layers: int = 4
    planner_behavior_layers: int = 3
    flow_layers: int = 6
    max_map_points: int = 256
    novelty_dim: int = 64
    dropout: float = 0.1
    use_drivable_sdf: bool = True
    geometry_conditioned_response: bool = True
    physics_anchored_outcomes: bool = True
    factorized_semantic_modes: bool = True
    drivable_sdf_distance_scale_m: float = 10.0
    drivable_sdf_token_grid: tuple[int, int] = (4, 6)

    @property
    def collision_mode_count(self) -> int:
        return self.num_risk_types * len(CONTACT_SECTORS) * len(TIME_BINS)

    @property
    def outcome_class_count(self) -> int:
        # Class zero is no collision; classes 1..M are semantic modes.
        return 1 + self.collision_mode_count


class _UnifiedOutcomeHead(nn.Module):
    """Joint outcome and realism heads over one interaction token."""

    def __init__(
        self,
        *,
        model_dim: int,
        feedforward_dim: int,
        outcome_class_count: int,
        num_risk_types: int,
        dropout: float,
        use_geometry_features: bool,
        physics_anchored_outcomes: bool,
        factorized_semantic_modes: bool,
    ) -> None:
        super().__init__()
        self.risk_embedding = nn.Embedding(num_risk_types, model_dim)
        self.backbone = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, feedforward_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, model_dim),
            nn.GELU(),
        )
        self.physics_anchored_outcomes = physics_anchored_outcomes
        self.factorized_semantic_modes = (
            physics_anchored_outcomes and factorized_semantic_modes
        )
        self.num_risk_types = num_risk_types
        self.mode = (
            None
            if self.factorized_semantic_modes
            else nn.Linear(
                model_dim,
                (
                    outcome_class_count - 1
                    if physics_anchored_outcomes
                    else outcome_class_count
                ),
            )
        )
        self.contact_sector = (
            nn.Linear(model_dim, len(CONTACT_SECTORS))
            if self.factorized_semantic_modes
            else None
        )
        self.event_time = (
            nn.Linear(model_dim, len(TIME_BINS))
            if self.factorized_semantic_modes
            else None
        )
        self.collision = (
            nn.Linear(model_dim, 1) if physics_anchored_outcomes else None
        )
        self.validity = nn.Linear(model_dim, 1)
        self.geometry_offroad = nn.Linear(model_dim, 1)
        self.ttc = nn.Linear(model_dim, 1)
        self.road_geometry = (
            nn.Sequential(
                nn.Linear(3, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            if use_geometry_features
            else None
        )
        self.ttc_geometry = (
            nn.Sequential(
                nn.Linear(3, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            if use_geometry_features
            else None
        )

    def forward(
        self,
        interaction: Tensor,
        risk_type_ids: Tensor,
        *,
        minimum_road_clearance_m: Tensor | None = None,
        road_query_complete: Tensor | None = None,
        maximum_collision_margin_m: Tensor | None = None,
        minimum_approx_ttc_s: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if interaction.ndim != 3:
            raise ValueError("interaction must have shape [B,K,D]")
        if tuple(risk_type_ids.shape) != tuple(interaction.shape[:2]):
            raise ValueError("risk_type_ids must have shape [B,K]")
        if risk_type_ids.is_floating_point() or risk_type_ids.is_complex():
            raise TypeError("risk_type_ids must be an integer tensor")
        features = self.backbone(
            interaction + self.risk_embedding(risk_type_ids.long())
        )
        offroad_residual = self.geometry_offroad(features).squeeze(-1)
        ttc_logit = self.ttc(features).squeeze(-1)
        if self.road_geometry is not None or self.ttc_geometry is not None:
            geometry = (
                minimum_road_clearance_m,
                road_query_complete,
                maximum_collision_margin_m,
                minimum_approx_ttc_s,
            )
            if any(value is None for value in geometry):
                raise ValueError("geometry-conditioned v33 outcome head lacks diagnostics")
            expected = tuple(interaction.shape[:2])
            if any(tuple(value.shape) != expected for value in geometry):  # type: ignore[union-attr]
                raise ValueError("v33 geometry diagnostics must have shape [B,K]")
            assert minimum_road_clearance_m is not None
            assert road_query_complete is not None
            assert maximum_collision_margin_m is not None
            assert minimum_approx_ttc_s is not None
            road_features = torch.stack(
                (
                    minimum_road_clearance_m.float().clamp(-10.0, 20.0) / 5.0,
                    torch.sigmoid(-minimum_road_clearance_m.float() / 0.35),
                    road_query_complete.float(),
                ),
                dim=-1,
            ).to(dtype=features.dtype)
            ttc_features = torch.stack(
                (
                    torch.log1p(minimum_approx_ttc_s.float().clamp(0.0, 30.0))
                    / math.log(31.0),
                    maximum_collision_margin_m.float().clamp(-20.0, 5.0) / 5.0,
                    road_query_complete.float(),
                ),
                dim=-1,
            ).to(dtype=features.dtype)
            assert self.road_geometry is not None and self.ttc_geometry is not None
            learned_road = offroad_residual + self.road_geometry(road_features).squeeze(-1)
            offroad_logit = (
                -minimum_road_clearance_m.float() / 0.35
                + 0.75 * torch.tanh(learned_road.float())
                if self.physics_anchored_outcomes
                else learned_road
            )
            ttc_logit = ttc_logit + self.ttc_geometry(ttc_features).squeeze(-1)
        else:
            offroad_logit = offroad_residual
        if self.physics_anchored_outcomes:
            if maximum_collision_margin_m is None or self.collision is None:
                raise ValueError("physics-anchored v33 lacks OBB collision margin")
            collision_logit = (
                maximum_collision_margin_m.float() / 0.35
                + 0.75 * torch.tanh(self.collision(features).squeeze(-1).float())
            )
            if self.factorized_semantic_modes:
                assert self.contact_sector is not None and self.event_time is not None
                sector_logits = self.contact_sector(features)
                time_logits = self.event_time(features)
                within_risk_log_probability = (
                    F.log_softmax(sector_logits.float(), dim=-1)[..., :, None]
                    + F.log_softmax(time_logits.float(), dim=-1)[..., None, :]
                ).flatten(-2)
                risk_is_selected = F.one_hot(
                    risk_type_ids.long(), num_classes=self.num_risk_types
                ).bool()
                risk_log_probability = torch.where(
                    risk_is_selected,
                    torch.zeros_like(risk_is_selected, dtype=torch.float32),
                    torch.full_like(risk_is_selected, -60.0, dtype=torch.float32),
                )
                semantic_logits = (
                    risk_log_probability[..., :, None]
                    + within_risk_log_probability[..., None, :]
                ).flatten(-2)
            else:
                if self.mode is None:  # pragma: no cover - construction invariant
                    raise RuntimeError("v33 semantic outcome head disappeared")
                sector_logits = None
                time_logits = None
                semantic_logits = self.mode(features)
            class_log_probability = torch.cat(
                (
                    F.logsigmoid(-collision_logit)[..., None],
                    F.logsigmoid(collision_logit)[..., None]
                    + F.log_softmax(semantic_logits.float(), dim=-1),
                ),
                dim=-1,
            )
            ttc_seconds = torch.expm1(F.softplus(ttc_logit.float())).clamp(0.0, 30.0)
        else:
            collision_logit = None
            semantic_logits = None
            sector_logits = None
            time_logits = None
            if self.mode is None:  # pragma: no cover - construction invariant
                raise RuntimeError("v33 flat outcome head disappeared")
            class_log_probability = self.mode(features)
            ttc_seconds = F.softplus(ttc_logit)
        return {
            "collision_mode_logits": class_log_probability,
            "execution_validity_logit": self.validity(features).squeeze(-1),
            "geometry_offroad_logit": offroad_logit,
            "ttc_seconds": ttc_seconds,
            **(
                {}
                if collision_logit is None or semantic_logits is None
                else {
                    "collision_logit": collision_logit,
                    "semantic_mode_logits": semantic_logits,
                    **(
                        {}
                        if sector_logits is None or time_logits is None
                        else {
                            "contact_sector_logits": sector_logits,
                            "event_time_logits": time_logits,
                        }
                    ),
                }
            ),
        }


class PlannerConditionedFlowWorldModelV33(VersionedCheckpointMixin, nn.Module):
    """One network that proposes and prioritizes planner-validation tests."""

    CHECKPOINT_MODEL_TYPE = "planner_conditioned_flow_world_model"
    CHECKPOINT_MODEL_VERSION = "33.3.0"

    def __init__(self, config: PlannerFlowWorldConfig | None = None) -> None:
        super().__init__()
        self.config = config or PlannerFlowWorldConfig()
        cfg = self.config
        dimensions = {
            "history_steps": cfg.history_steps,
            "horizon": cfg.horizon,
            "state_dim": cfg.state_dim,
            "map_dim": cfg.map_dim,
            "trajectory_dim": cfg.trajectory_dim,
            "num_risk_types": cfg.num_risk_types,
            "num_failure_types": cfg.num_failure_types,
            "model_dim": cfg.model_dim,
            "num_heads": cfg.num_heads,
            "feedforward_dim": cfg.feedforward_dim,
            "planner_behavior_layers": cfg.planner_behavior_layers,
            "flow_layers": cfg.flow_layers,
        }
        invalid = [name for name, value in dimensions.items() if value <= 0]
        if invalid:
            raise ValueError(f"v33 dimensions must be positive: {invalid}")
        if cfg.model_dim % cfg.num_heads:
            raise ValueError("v33 model_dim must be divisible by num_heads")
        if not math.isfinite(cfg.dropout) or not 0.0 <= cfg.dropout < 1.0:
            raise ValueError("v33 dropout must lie in [0,1)")

        # The scene backbone below is the single source of scene/map tokens
        # for both attack generation and attacked-response prediction.
        use_geometry_features = cfg.use_drivable_sdf and cfg.geometry_conditioned_response
        physics_anchored_outcomes = (
            use_geometry_features and cfg.physics_anchored_outcomes
        )
        self.world_model = PlannerConditionedWorldModel(
            history_steps=cfg.history_steps,
            horizon=cfg.horizon,
            state_dim=cfg.state_dim,
            map_dim=cfg.map_dim,
            trajectory_dim=cfg.trajectory_dim,
            num_planners=1,
            num_failure_types=cfg.num_failure_types,
            novelty_dim=cfg.novelty_dim,
            model_dim=cfg.model_dim,
            num_heads=cfg.num_heads,
            feedforward_dim=cfg.feedforward_dim,
            temporal_layers=cfg.temporal_layers,
            map_layers=cfg.map_layers,
            scene_layers=cfg.scene_layers,
            attack_layers=cfg.attack_layers,
            interaction_layers=cfg.interaction_layers,
            max_map_points=cfg.max_map_points,
            dropout=cfg.dropout,
            use_drivable_sdf=cfg.use_drivable_sdf,
            drivable_sdf_distance_scale_m=cfg.drivable_sdf_distance_scale_m,
            drivable_sdf_token_grid=cfg.drivable_sdf_token_grid,
            behavior_interaction_fusion=(
                "behavior_nominal_residual_explicit_geometry_temporal_selection_v25"
                if use_geometry_features
                else "behavior_cross_attention_gated_v1"
            ),
        )
        self.planner_behavior_encoder = PlannerBehaviorEncoder(
            horizon=cfg.horizon,
            feature_dim=cfg.trajectory_dim,
            model_dim=cfg.model_dim,
            num_heads=cfg.num_heads,
            feedforward_dim=cfg.feedforward_dim,
            num_layers=cfg.planner_behavior_layers,
            dropout=cfg.dropout,
        )
        self.flow_condition_fusion = nn.Sequential(
            nn.LayerNorm(2 * cfg.model_dim),
            nn.Linear(2 * cfg.model_dim, cfg.model_dim),
            nn.SiLU(),
            nn.Linear(cfg.model_dim, cfg.model_dim),
        )
        self.attack_flow = ConditionalFlowMatchingTransformer(
            condition_dim=cfg.model_dim,
            horizon=cfg.horizon,
            trajectory_dim=cfg.trajectory_dim,
            num_risk_types=cfg.num_risk_types,
            model_dim=cfg.model_dim,
            num_heads=cfg.num_heads,
            num_layers=cfg.flow_layers,
            feedforward_dim=cfg.feedforward_dim,
            dropout=cfg.dropout,
            condition_dropout_prob=0.1,
        )
        self.outcome_head = _UnifiedOutcomeHead(
            model_dim=cfg.model_dim,
            feedforward_dim=cfg.feedforward_dim,
            outcome_class_count=cfg.outcome_class_count,
            num_risk_types=cfg.num_risk_types,
            dropout=cfg.dropout,
            use_geometry_features=use_geometry_features,
            physics_anchored_outcomes=physics_anchored_outcomes,
            factorized_semantic_modes=cfg.factorized_semantic_modes,
        )

    def set_physical_state_normalization(
        self, state_mean: Tensor, state_std: Tensor
    ) -> None:
        """Bind train-split state units to the explicit OBB/SDF response path."""

        if self.config.use_drivable_sdf and self.config.geometry_conditioned_response:
            self.world_model.set_physical_state_normalization(state_mean, state_std)

    def encode_context(
        self,
        ego_history: Tensor,
        attacker_history: Tensor,
        neighbor_history: Tensor,
        map_context: Tensor,
        planner_behavior_probe: Tensor,
        *,
        ego_history_mask: Tensor | None = None,
        attacker_history_mask: Tensor | None = None,
        neighbor_history_mask: Tensor | None = None,
        map_mask: Tensor | None = None,
        planner_behavior_mask: Tensor | None = None,
        **scene_geometry: Tensor | None,
    ) -> PlannerFlowWorldContext:
        """Encode a dataset scene and a short nominal black-box planner probe."""

        batch = int(ego_history.shape[0])
        expected_probe = (
            batch,
            self.config.horizon,
            self.config.trajectory_dim,
        )
        if tuple(planner_behavior_probe.shape) != expected_probe:
            raise ValueError(f"planner_behavior_probe must have shape {expected_probe}")
        if planner_behavior_mask is None:
            checked_probe_mask = torch.ones(
                expected_probe[:-1],
                dtype=torch.bool,
                device=planner_behavior_probe.device,
            )
        else:
            if tuple(planner_behavior_mask.shape) != expected_probe[:-1]:
                raise ValueError("planner_behavior_mask must have shape [B,T]")
            if planner_behavior_mask.dtype != torch.bool:
                raise TypeError("planner_behavior_mask must be boolean")
            if planner_behavior_mask.device != planner_behavior_probe.device:
                raise ValueError("planner behavior tensors must share a device")
            checked_probe_mask = planner_behavior_mask
        if not bool(checked_probe_mask.any(dim=-1).all().item()):
            raise ValueError("every planner probe must contain a valid timestep")
        scene = self.world_model.encode_scene(
            ego_history,
            attacker_history,
            neighbor_history,
            map_context,
            ego_history_mask=ego_history_mask,
            attacker_history_mask=attacker_history_mask,
            neighbor_history_mask=neighbor_history_mask,
            map_mask=map_mask,
            **scene_geometry,
        )
        probe = planner_behavior_probe[:, None]
        probe_mask = checked_probe_mask[:, None]
        behavior = self.planner_behavior_encoder(probe, probe_mask)
        weights = probe_mask[..., None].to(dtype=behavior.dtype)
        pooled_behavior = (behavior * weights).sum(dim=2) / weights.sum(dim=2).clamp_min(1.0)
        flow_condition = self.flow_condition_fusion(
            torch.cat((scene.global_token, pooled_behavior[:, 0]), dim=-1)
        )
        return PlannerFlowWorldContext(
            scene=scene,
            planner_behavior_context=behavior,
            planner_behavior_probe=probe,
            planner_behavior_mask=probe_mask,
            flow_condition=flow_condition,
        )

    def predict_candidates(
        self,
        context: PlannerFlowWorldContext,
        attack_candidates: Tensor,
        risk_type_ids: Tensor,
        *,
        attack_mask: Tensor | None = None,
        candidate_chunk_size: int | None = None,
    ) -> dict[str, Tensor]:
        """Predict joint planner outcomes for candidate attacks in one call."""

        if not isinstance(context, PlannerFlowWorldContext):
            raise TypeError("context must be returned by encode_context")
        expected_prefix = (context.batch_size, attack_candidates.shape[1])
        if tuple(risk_type_ids.shape) != expected_prefix:
            raise ValueError("risk_type_ids must align with candidates [B,K]")
        if torch.any(risk_type_ids < 0) or torch.any(
            risk_type_ids >= self.config.num_risk_types
        ):
            raise ValueError("risk_type_ids lie outside the configured attack families")
        predictions = self.world_model.predict_from_scene(
            context.scene,
            attack_candidates,
            None,
            planner_behavior_context=context.planner_behavior_context,
            planner_behavior_mask=context.planner_behavior_mask,
            planner_behavior_probe=context.planner_behavior_probe,
            use_planner_id=False,
            attack_mask=attack_mask,
            candidate_chunk_size=candidate_chunk_size,
        )
        interaction = predictions["interaction_embedding"][:, 0]
        geometry_kwargs: dict[str, Tensor] = {}
        if self.config.use_drivable_sdf and self.config.geometry_conditioned_response:
            geometry_kwargs = {
                "minimum_road_clearance_m": predictions[
                    "geometry_min_ego_road_clearance_m"
                ][:, 0],
                "road_query_complete": predictions["geometry_road_query_complete"][:, 0],
                "maximum_collision_margin_m": predictions[
                    "geometry_max_collision_margin_m"
                ][:, 0],
                "minimum_approx_ttc_s": predictions["geometry_min_approx_ttc_s"][:, 0],
            }
        outcomes = self.outcome_head(
            interaction, risk_type_ids, **geometry_kwargs
        )
        result = {
            "attack_candidates": attack_candidates,
            "ego_mean": predictions["ego_mean"][:, 0],
            "ego_logvar": predictions["ego_logvar"][:, 0],
            "generic_failure_logits": predictions["failure_logits"][:, 0],
            "failure_hazard": predictions["failure_hazard"][:, 0],
            "novelty_embedding": predictions["novelty_embedding"][:, 0],
            "interaction_embedding": interaction,
            "interaction_sequence": predictions["interaction_sequence"][:, 0],
            **outcomes,
        }
        if geometry_kwargs:
            result["predicted_minimum_road_clearance_m"] = geometry_kwargs[
                "minimum_road_clearance_m"
            ]
            result["predicted_maximum_collision_margin_m"] = geometry_kwargs[
                "maximum_collision_margin_m"
            ]
            result["predicted_minimum_approx_ttc_s"] = geometry_kwargs[
                "minimum_approx_ttc_s"
            ]
        mode_probability = torch.softmax(result["collision_mode_logits"].float(), dim=-1)
        result["collision_mode_probability"] = mode_probability[..., 1:]
        # Sum the collision classes directly.  ``1 - P(no collision)`` is
        # mathematically equivalent but suffers float32 cancellation for rare
        # collisions, so the two public fields can otherwise violate their
        # exact probability invariant by more than the frozen-pool tolerance.
        result["collision_probability"] = result[
            "collision_mode_probability"
        ].sum(dim=-1)
        result["execution_validity_probability"] = torch.sigmoid(
            result["execution_validity_logit"].float()
        )
        result["geometry_offroad_probability"] = torch.sigmoid(
            result["geometry_offroad_logit"].float()
        )
        result["trajectory_uncertainty"] = result["ego_logvar"].float().exp().mean(
            dim=(-1, -2)
        )
        return result

    def sample_attacks(
        self,
        context: PlannerFlowWorldContext,
        risk_type_ids: Tensor,
        *,
        integration_steps: int = 8,
        method: str = "heun",
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
        guidance_scale: float = 1.0,
        candidate_chunk_size: int | None = None,
    ) -> Tensor:
        """Generate a normalized ``[B,K,T,4]`` attack bank with Flow Matching."""

        if risk_type_ids.ndim != 2 or risk_type_ids.shape[0] != context.batch_size:
            raise ValueError("risk_type_ids must have shape [B,K]")
        batch, candidates = risk_type_ids.shape
        if candidates <= 0:
            raise ValueError("sample_and_predict requires at least one candidate")
        condition = context.flow_condition[:, None].expand(-1, candidates, -1).reshape(
            batch * candidates, -1
        )
        intent = context.planner_behavior_probe[:, 0, None].expand(
            -1, candidates, -1, -1
        ).reshape(
            batch * candidates,
            self.config.horizon,
            self.config.trajectory_dim,
        )
        flat_noise = None
        if noise is not None:
            expected = (
                batch,
                candidates,
                self.config.horizon,
                self.config.trajectory_dim,
            )
            if tuple(noise.shape) != expected:
                raise ValueError(f"noise must have shape {expected}")
            flat_noise = noise.reshape(batch * candidates, *expected[2:])
        return self.attack_flow.sample(
            condition,
            intent,
            risk_type_ids.reshape(-1),
            num_steps=integration_steps,
            method=method,  # type: ignore[arg-type]
            noise=flat_noise,
            generator=generator,
            guidance_scale=guidance_scale,
        ).reshape(
            batch,
            candidates,
            self.config.horizon,
            self.config.trajectory_dim,
        )

    def sample_and_predict(
        self,
        context: PlannerFlowWorldContext,
        risk_type_ids: Tensor,
        *,
        integration_steps: int = 8,
        method: str = "heun",
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
        guidance_scale: float = 1.0,
        candidate_chunk_size: int | None = None,
    ) -> dict[str, Tensor]:
        """Generate ``K`` attacks and predict their planner-conditioned outcomes."""

        generated = self.sample_attacks(
            context,
            risk_type_ids,
            integration_steps=integration_steps,
            method=method,
            noise=noise,
            generator=generator,
            guidance_scale=guidance_scale,
        )
        return self.predict_candidates(
            context,
            generated,
            risk_type_ids,
            candidate_chunk_size=candidate_chunk_size,
        )

    @staticmethod
    def _masked_mean(values: Tensor, mask: Tensor | None) -> Tensor:
        if mask is None:
            return values.mean()
        weights = mask.to(device=values.device, dtype=values.dtype)
        return (values * weights).sum() / weights.sum().clamp_min(1.0)

    def joint_training_loss(
        self,
        context: PlannerFlowWorldContext,
        attack_target: Tensor,
        ego_target: Tensor,
        risk_type_ids: Tensor,
        collision_mode_target: Tensor,
        execution_valid_target: Tensor,
        geometry_offroad_target: Tensor,
        ttc_target_seconds: Tensor,
        *,
        future_mask: Tensor | None = None,
        trajectory_loss_mask: Tensor | None = None,
        collision_mode_mask: Tensor | None = None,
        execution_valid_mask: Tensor | None = None,
        geometry_offroad_mask: Tensor | None = None,
        ttc_mask: Tensor | None = None,
        collision_mode_class_weight: Tensor | None = None,
        invalid_execution_weight: float = 1.0,
        flow_noise: Tensor | None = None,
        flow_time: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Jointly train generation, response, failure modes, and realism heads."""

        batch = context.batch_size
        expected = (batch, self.config.horizon, self.config.trajectory_dim)
        if tuple(attack_target.shape) != expected or tuple(ego_target.shape) != expected:
            raise ValueError(f"trajectory targets must have shape {expected}")
        vector_shape = (batch,)
        targets = (
            risk_type_ids,
            collision_mode_target,
            execution_valid_target,
            geometry_offroad_target,
            ttc_target_seconds,
        )
        if any(tuple(value.shape) != vector_shape for value in targets):
            raise ValueError("joint scalar targets must have shape [B]")
        for name, mask, shape in (
            ("future_mask", future_mask, expected[:-1]),
            ("trajectory_loss_mask", trajectory_loss_mask, expected[:-1]),
            ("collision_mode_mask", collision_mode_mask, vector_shape),
            ("execution_valid_mask", execution_valid_mask, vector_shape),
            ("geometry_offroad_mask", geometry_offroad_mask, vector_shape),
            ("ttc_mask", ttc_mask, vector_shape),
        ):
            if mask is not None and (tuple(mask.shape) != shape or mask.dtype != torch.bool):
                raise ValueError(f"{name} must be boolean with shape {shape}")
        if torch.any(collision_mode_target < 0) or torch.any(
            collision_mode_target >= self.config.outcome_class_count
        ):
            raise ValueError("collision_mode_target lies outside the v33 taxonomy")
        if collision_mode_class_weight is not None:
            if tuple(collision_mode_class_weight.shape) != (
                self.config.outcome_class_count,
            ):
                raise ValueError("collision_mode_class_weight must have shape [C]")
            if (
                collision_mode_class_weight.device != attack_target.device
                or not collision_mode_class_weight.is_floating_point()
                or not torch.isfinite(collision_mode_class_weight).all()
                or torch.any(collision_mode_class_weight <= 0.0)
            ):
                raise ValueError(
                    "collision_mode_class_weight must be finite, positive and on device"
                )
        if not math.isfinite(invalid_execution_weight) or invalid_execution_weight <= 0.0:
            raise ValueError("invalid_execution_weight must be finite and positive")
        flow_dtype = context.flow_condition.dtype
        flow_loss = self.attack_flow.training_loss(
            attack_target.to(dtype=flow_dtype),
            context.flow_condition,
            context.planner_behavior_probe[:, 0].to(dtype=flow_dtype),
            risk_type_ids,
            noise=None if flow_noise is None else flow_noise.to(dtype=flow_dtype),
            time=None if flow_time is None else flow_time.to(dtype=flow_dtype),
            mask=future_mask if trajectory_loss_mask is None else trajectory_loss_mask,
        )
        prediction = self.predict_candidates(
            context,
            attack_target[:, None],
            risk_type_ids[:, None],
            attack_mask=None if future_mask is None else future_mask[:, None],
            candidate_chunk_size=1,
        )
        ego_mean = prediction["ego_mean"][:, 0].float()
        ego_logvar = prediction["ego_logvar"][:, 0].float().clamp(-20.0, 10.0)
        response_row = 0.5 * (
            ego_logvar + (ego_mean - ego_target.float()).square() * torch.exp(-ego_logvar)
        ).mean(dim=-1)
        response_loss = self._masked_mean(
            response_row,
            future_mask if trajectory_loss_mask is None else trajectory_loss_mask,
        )
        if "semantic_mode_logits" in prediction:
            collision_target = collision_mode_target > 0
            collision_row = F.binary_cross_entropy_with_logits(
                prediction["collision_logit"][:, 0].float(),
                collision_target.float(),
                reduction="none",
            )
            collision_loss = self._masked_mean(collision_row, collision_mode_mask)
            positive = collision_target & (
                torch.ones_like(collision_target)
                if collision_mode_mask is None
                else collision_mode_mask
            )
            semantic_class_weight = (
                None
                if collision_mode_class_weight is None
                else collision_mode_class_weight[1:]
            )
            semantic_target = (collision_mode_target - 1).clamp_min(0).long()
            if "contact_sector_logits" in prediction:
                within_risk_target = semantic_target % (
                    len(CONTACT_SECTORS) * len(TIME_BINS)
                )
                sector_target = torch.div(
                    within_risk_target,
                    len(TIME_BINS),
                    rounding_mode="floor",
                )
                time_target = within_risk_target % len(TIME_BINS)
                semantic_row = F.cross_entropy(
                    prediction["contact_sector_logits"][:, 0].float(),
                    sector_target,
                    reduction="none",
                ) + F.cross_entropy(
                    prediction["event_time_logits"][:, 0].float(),
                    time_target,
                    reduction="none",
                )
                # Apply joint rarity only after the two shared factors have
                # been learned, retaining data sharing across sparse cells.
                if semantic_class_weight is not None:
                    semantic_row = semantic_row * semantic_class_weight[
                        semantic_target
                    ]
            else:
                semantic_row = F.cross_entropy(
                    prediction["semantic_mode_logits"][:, 0].float(),
                    semantic_target,
                    weight=semantic_class_weight,
                    reduction="none",
                )
            if semantic_class_weight is None:
                semantic_mode_loss = self._masked_mean(semantic_row, positive)
            else:
                selected_weight = semantic_class_weight[semantic_target]
                semantic_mode_loss = (
                    semantic_row * positive.to(dtype=semantic_row.dtype)
                ).sum() / (
                    selected_weight * positive.to(dtype=selected_weight.dtype)
                ).sum().clamp_min(1.0)
            mode_loss = collision_loss + semantic_mode_loss
        else:
            mode_row = F.cross_entropy(
                prediction["collision_mode_logits"][:, 0].float(),
                collision_mode_target.long(),
                weight=collision_mode_class_weight,
                reduction="none",
            )
            mode_loss = self._masked_mean(mode_row, collision_mode_mask)
            collision_loss = mode_loss.new_zeros(())
            semantic_mode_loss = mode_loss.new_zeros(())
        validity_row = F.binary_cross_entropy_with_logits(
            prediction["execution_validity_logit"][:, 0].float(),
            execution_valid_target.float(),
            reduction="none",
        )
        validity_row = validity_row * torch.where(
            execution_valid_target > 0.5,
            torch.ones_like(validity_row),
            torch.full_like(validity_row, invalid_execution_weight),
        )
        validity_loss = self._masked_mean(validity_row, execution_valid_mask)
        offroad_row = F.binary_cross_entropy_with_logits(
            prediction["geometry_offroad_logit"][:, 0].float(),
            geometry_offroad_target.float(),
            reduction="none",
        )
        offroad_loss = self._masked_mean(offroad_row, geometry_offroad_mask)
        ttc_row = F.smooth_l1_loss(
            torch.log1p(prediction["ttc_seconds"][:, 0].float()),
            torch.log1p(ttc_target_seconds.float().clamp_min(0.0)),
            reduction="none",
        )
        ttc_loss = self._masked_mean(ttc_row, ttc_mask)
        total = (
            flow_loss
            + response_loss
            + mode_loss
            + 0.5 * validity_loss
            + 0.5 * offroad_loss
            + 0.25 * ttc_loss
        )
        return {
            "loss": total,
            "flow_loss": flow_loss,
            "response_nll": response_loss,
            "collision_mode_loss": mode_loss,
            "collision_presence_loss": collision_loss,
            "semantic_mode_loss": semantic_mode_loss,
            "execution_validity_loss": validity_loss,
            "geometry_offroad_loss": offroad_loss,
            "ttc_loss": ttc_loss,
        }

    def forward(
        self,
        context: PlannerFlowWorldContext,
        attack_candidates: Tensor,
        risk_type_ids: Tensor,
        *,
        attack_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        return self.predict_candidates(
            context,
            attack_candidates,
            risk_type_ids,
            attack_mask=attack_mask,
        )


__all__ = [
    "PlannerConditionedFlowWorldModelV33",
    "PlannerFlowWorldConfig",
    "PlannerFlowWorldContext",
]
