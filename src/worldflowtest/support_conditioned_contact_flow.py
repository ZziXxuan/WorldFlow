"""Few-support, query-adaptive set-level Contact Flow world model.

The supplied black-box planner is characterized by a small set of real,
attack-independent nominal responses.  Their unordered behavior token directly
conditions the same network that generates attacks, predicts attacked planner
responses and scores outcomes.  Query worlds use a deterministic constant-
velocity ego baseline and therefore require no query planner rollout.  Each
support response remains paired with the world that elicited it, and a query
to-support attention block predicts the nominal response for the current
world before the shared Flow/response/outcome/game trunk is evaluated.
"""

from __future__ import annotations

import copy
import math
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn

from .amortized_contact_flow import (
    CONTACT_MANIFOLD_COORDINATE_FIELDS,
    MOTION_PRIMITIVE_FIELDS,
    AmortizedContactFlowConfig,
    AmortizedContactFlowWorldModel,
    AmortizedContactPortfolio,
    AmortizedWorldContext,
    PrimitiveSetFlowVectorField,
    _selected_actor_planner_probe,
    decode_contact_motion_primitives,
)
from .g8.collision_geometry import G8_CONTACT_DIRECTIONS
from .g8.dynamics import (
    G8DynamicsConfig,
    integrate_g8_control_logits,
    project_g8_anchor_accelerations,
)
from .g8.sequential_response import SequentialPlannerResponseDecoder
from .native_onpolicy_generator import (
    NATIVE_POLICY_ARCHITECTURE,
    NATIVE_POLICY_TRAINING_SIGNAL,
    LearnedPlannerNativePolicy,
    NativePolicyStep,
    apply_primitive_logit_residual,
    bounded_logit_residual,
    gaussian_log_prob,
    primitive_logits,
)

SUPPORT_CONDITIONED_CONTACT_FLOW_SCHEMA = (
    "worldflowtest.support_conditioned_contact_flow_v4"
)


@dataclass(frozen=True)
class PlannerSupportSetConfig:
    """Architecture and evidence contract for the planner support set."""

    minimum_supports: int = 4
    temporal_layers: int = 2
    set_layers: int = 2
    query_response_layers: int = 2
    acceleration_scale_mps2: float = 8.0
    yaw_rate_scale_radps: float = 1.2
    dropout: float = 0.1
    planner_adaptive_refinement_layers: int = 0
    planner_interaction_refinement_layers: int = 0
    planner_adaptive_max_logit_residual: float = 2.0
    planner_adaptive_experts: int = 1
    planner_adaptive_router_temperature: float = 1.0
    planner_outcome_calibration_enabled: bool = False
    planner_outcome_calibration_max_logit_residual: float = 4.0
    intervention_memory_layers: int = 0
    intervention_memory_set_layers: int = 2
    intervention_memory_query_attention: bool = False
    planner_family_response_experts: int = 1
    interactive_response_closed_loop: bool = False
    planner_family_flow_experts: int = 1
    planner_family_refiner_experts: int = 1
    planner_flow_condition_adapter_enabled: bool = False
    planner_flow_condition_residual_cap: float = 0.5
    planner_direction_transport_enabled: bool = False
    planner_direction_transport_max_logit_residual: float = 6.0
    # Zero denotes the legacy planner-token linear transport retained only so
    # earlier development checkpoints remain loadable. New transports use a
    # compact permutation-equivariant Transformer over the candidate set.
    planner_direction_transport_layers: int = 0
    planner_set_outcome_transformer_enabled: bool = False
    planner_set_outcome_transformer_layers: int = 0
    planner_set_outcome_max_logit_residual: float = 4.0
    planner_set_outcome_primitive_features: bool = False
    actor_conditioned_query_response_enabled: bool = False
    actor_conditioned_query_response_layers: int = 0
    actor_conditioned_query_max_control_residual: float = 3.0
    # Zero disables the native-reward on-policy generator.  When positive the
    # branch runs only on non-analytic planner routes.
    learned_planner_native_policy_layers: int = 0
    learned_planner_native_policy_max_logit_residual: float = 1.5
    learned_planner_native_policy_initial_std: float = 0.35

    def __post_init__(self) -> None:
        for value in (
            self.minimum_supports,
            self.temporal_layers,
            self.set_layers,
            self.query_response_layers,
            self.planner_adaptive_experts,
            self.intervention_memory_set_layers,
            self.planner_family_response_experts,
            self.planner_family_flow_experts,
            self.planner_family_refiner_experts,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("planner-support counts must be positive integers")
        if (
            isinstance(self.planner_adaptive_refinement_layers, bool)
            or not isinstance(self.planner_adaptive_refinement_layers, int)
            or self.planner_adaptive_refinement_layers < 0
        ):
            raise ValueError("planner-adaptive refinement layers must be non-negative")
        if (
            isinstance(self.planner_interaction_refinement_layers, bool)
            or not isinstance(self.planner_interaction_refinement_layers, int)
            or self.planner_interaction_refinement_layers < 0
        ):
            raise ValueError("planner-interaction refinement layers must be non-negative")
        if (
            self.planner_interaction_refinement_layers > 0
            and self.planner_adaptive_refinement_layers == 0
        ):
            raise ValueError(
                "planner-interaction refinement requires the set-level refiner"
            )
        if (
            isinstance(self.intervention_memory_layers, bool)
            or not isinstance(self.intervention_memory_layers, int)
            or self.intervention_memory_layers < 0
        ):
            raise ValueError("intervention-memory layers must be non-negative")
        if not isinstance(self.planner_outcome_calibration_enabled, bool):
            raise TypeError("planner outcome calibration flag must be boolean")
        if not isinstance(self.intervention_memory_query_attention, bool):
            raise TypeError("intervention-memory query-attention flag must be boolean")
        if not isinstance(self.planner_flow_condition_adapter_enabled, bool):
            raise TypeError("planner Flow condition adapter flag must be boolean")
        if not isinstance(self.planner_direction_transport_enabled, bool):
            raise TypeError("planner direction transport flag must be boolean")
        if not isinstance(self.planner_set_outcome_transformer_enabled, bool):
            raise TypeError("planner set-outcome Transformer flag must be boolean")
        if not isinstance(self.planner_set_outcome_primitive_features, bool):
            raise TypeError("planner set-outcome primitive-feature flag must be boolean")
        if not isinstance(self.actor_conditioned_query_response_enabled, bool):
            raise TypeError("actor-conditioned query-response flag must be boolean")
        if (
            self.planner_set_outcome_primitive_features
            and not self.planner_set_outcome_transformer_enabled
        ):
            raise ValueError(
                "planner set-outcome primitive features require the Transformer"
            )
        if not isinstance(self.interactive_response_closed_loop, bool):
            raise TypeError("interactive response closed-loop flag must be boolean")
        if (
            isinstance(self.planner_direction_transport_layers, bool)
            or not isinstance(self.planner_direction_transport_layers, int)
            or self.planner_direction_transport_layers < 0
        ):
            raise ValueError(
                "planner direction transport layers must be a non-negative integer"
            )
        if (
            isinstance(self.planner_set_outcome_transformer_layers, bool)
            or not isinstance(self.planner_set_outcome_transformer_layers, int)
            or self.planner_set_outcome_transformer_layers < 0
        ):
            raise ValueError(
                "planner set-outcome layers must be a non-negative integer"
            )
        if self.planner_set_outcome_transformer_enabled != (
            self.planner_set_outcome_transformer_layers > 0
        ):
            raise ValueError(
                "planner set-outcome Transformer requires positive layers"
            )
        if (
            isinstance(self.actor_conditioned_query_response_layers, bool)
            or not isinstance(self.actor_conditioned_query_response_layers, int)
            or self.actor_conditioned_query_response_layers < 0
        ):
            raise ValueError(
                "actor-conditioned query-response layers must be non-negative"
            )
        if self.actor_conditioned_query_response_enabled != (
            self.actor_conditioned_query_response_layers > 0
        ):
            raise ValueError(
                "actor-conditioned query response requires positive layers"
            )
        if self.planner_family_response_experts not in {1, 2, 3}:
            raise ValueError("planner-family response experts must be one, two or three")
        if (
            self.interactive_response_closed_loop
            and self.planner_family_response_experts != 3
        ):
            raise ValueError(
                "interactive closed-loop response requires three response experts"
            )
        if self.planner_family_flow_experts not in {1, 2, 3}:
            raise ValueError("planner-family Flow experts must be one, two or three")
        if (
            self.planner_family_flow_experts == 3
            and self.planner_family_response_experts != 3
        ):
            raise ValueError(
                "interactive Flow expert requires the interactive response route"
            )
        if self.planner_family_refiner_experts not in {1, 2, 3}:
            raise ValueError("planner-family refiner experts must be one, two or three")
        if (
            self.planner_family_refiner_experts == 2
            and self.planner_adaptive_refinement_layers == 0
        ):
            raise ValueError("planner-family refiner experts require a refiner")
        if (
            self.planner_family_refiner_experts == 2
            and self.planner_family_response_experts < 2
        ):
            raise ValueError(
                "planner-family refiner experts require matched response experts"
            )
        if (
            self.planner_family_refiner_experts == 3
            and self.planner_family_response_experts != 3
        ):
            raise ValueError(
                "interactive refiner expert requires the interactive response route"
            )
        if (
            self.planner_family_refiner_experts == 3
            and self.planner_interaction_refinement_layers == 0
        ):
            raise ValueError(
                "interactive refiner expert requires temporal interaction layers"
            )
        if self.intervention_memory_query_attention and self.intervention_memory_layers == 0:
            raise ValueError("query-aware intervention memory requires memory layers")
        for scalar, name in (
            (self.acceleration_scale_mps2, "acceleration scale"),
            (self.yaw_rate_scale_radps, "yaw-rate scale"),
            (
                self.planner_adaptive_max_logit_residual,
                "planner-adaptive maximum logit residual",
            ),
            (
                self.planner_adaptive_router_temperature,
                "planner-adaptive router temperature",
            ),
            (
                self.planner_outcome_calibration_max_logit_residual,
                "planner outcome calibration maximum logit residual",
            ),
            (
                self.planner_flow_condition_residual_cap,
                "planner Flow condition residual cap",
            ),
            (
                self.planner_direction_transport_max_logit_residual,
                "planner direction transport maximum logit residual",
            ),
            (
                self.planner_set_outcome_max_logit_residual,
                "planner set-outcome maximum logit residual",
            ),
            (
                self.actor_conditioned_query_max_control_residual,
                "actor-conditioned query maximum control residual",
            ),
        ):
            if not math.isfinite(scalar) or scalar <= 0.0:
                raise ValueError(f"planner-support {name} must be finite and positive")
        if not math.isfinite(self.dropout) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("planner-support dropout must lie in [0,1)")
        if (
            isinstance(self.learned_planner_native_policy_layers, bool)
            or not isinstance(self.learned_planner_native_policy_layers, int)
            or self.learned_planner_native_policy_layers < 0
        ):
            raise ValueError("learned-planner native policy layers must be non-negative")
        if (
            self.learned_planner_native_policy_layers > 0
            and self.planner_family_response_experts < 2
        ):
            raise ValueError(
                "learned-planner native policy requires a separate learned route"
            )
        if (
            not math.isfinite(self.learned_planner_native_policy_max_logit_residual)
            or self.learned_planner_native_policy_max_logit_residual <= 0.0
        ):
            raise ValueError("native policy residual bound must be finite and positive")
        if not 0.05 < self.learned_planner_native_policy_initial_std < 1.0:
            raise ValueError("native policy initial std must lie in (0.05,1)")


@dataclass(frozen=True)
class PlannerAdaptiveRefinementResult:
    """One learned set-level correction after the Flow proposal."""

    portfolio: AmortizedContactPortfolio
    parameter_logit_residual: Tensor
    expert_weights: Tensor | None = None
    response_features: Tensor | None = None
    native_policy_logit_residual: Tensor | None = None


class PlannerConditionedOutcomeCalibrator(nn.Module):
    """Calibrate native outcome logits from continuous planner behavior.

    The last layer is zero initialized, so adding the module preserves every
    inherited prediction exactly.  It receives the support-derived planner
    token rather than a hard-coded planner identity.
    """

    def __init__(
        self,
        contact_config: AmortizedContactFlowConfig,
        support_config: PlannerSupportSetConfig,
    ) -> None:
        super().__init__()
        self.contact_config = contact_config
        dim = contact_config.model_dim
        scalar_features = 13
        self.maximum_logit_residual = (
            support_config.planner_outcome_calibration_max_logit_residual
        )
        self.network = nn.Sequential(
            nn.LayerNorm(2 * dim + scalar_features),
            nn.Linear(2 * dim + scalar_features, contact_config.feedforward_dim),
            nn.GELU(),
            nn.Linear(contact_config.feedforward_dim, 11),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(
        self,
        context: AmortizedWorldContext,
        portfolio: AmortizedContactPortfolio,
        predictions: dict[str, Tensor],
        edge_mask: Tensor,
    ) -> dict[str, Tensor]:
        planner_token = context.planner_behavior_token
        if planner_token is None:
            raise ValueError("planner outcome calibration requires a behavior token")
        batch, edges = edge_mask.shape
        if planner_token.shape != (batch, portfolio.edge_condition.shape[-1]):
            raise ValueError("planner behavior token does not align with outcome edges")
        if portfolio.edge_condition.shape[:2] != (batch, edges):
            raise ValueError("outcome edge condition does not align with its mask")
        base_features = torch.cat(
            (
                predictions["collision_logit"][..., None],
                predictions["direction_logits"],
                predictions["validity_logit"][..., None],
                predictions["offroad_logit"][..., None],
                predictions["ttc_mean_s"][..., None] / 3.0,
                predictions["response_uncertainty"][..., None],
            ),
            dim=-1,
        ).to(dtype=portfolio.edge_condition.dtype)
        expanded_planner = planner_token[:, None].expand(-1, edges, -1)
        raw = self.network(
            torch.cat(
                (portfolio.edge_condition, expanded_planner, base_features),
                dim=-1,
            )
        )
        residual = self.maximum_logit_residual * torch.tanh(raw)
        residual = torch.where(
            edge_mask[..., None], residual, torch.zeros_like(residual)
        )
        collision_logit = predictions["collision_logit"] + residual[..., 0]
        direction_logits = predictions["direction_logits"] + residual[..., 1:9]
        validity_logit = predictions["validity_logit"] + residual[..., 9]
        offroad_logit = predictions["offroad_logit"] + residual[..., 10]
        calibrated = dict(predictions)
        calibrated.update(
            {
                "collision_logit": collision_logit,
                "collision_probability": torch.sigmoid(collision_logit),
                "direction_logits": direction_logits,
                "direction_probability": torch.softmax(direction_logits, dim=-1),
                "validity_logit": validity_logit,
                "validity_probability": torch.sigmoid(validity_logit),
                "offroad_logit": offroad_logit,
                "offroad_probability": torch.sigmoid(offroad_logit),
            }
        )
        calibrated["collision_direction_probability"] = calibrated[
            "collision_probability"
        ][..., None] * calibrated["direction_probability"]
        return calibrated


class PlannerDirectionTransportHead(nn.Module):
    """Map generated attack geometry to planner-closed-loop contact direction.

    The generated direction describes the attacker's geometric contact
    manifold.  A reactive planner can move the ego before contact, so the
    native first-contact direction need not be identical.  This head learns
    that transport from the continuous support-set planner token and the
    candidate/world condition.  It only redistributes direction probability;
    collision, validity, off-road and TTC marginals remain unchanged.
    """

    def __init__(
        self,
        contact_config: AmortizedContactFlowConfig,
        support_config: PlannerSupportSetConfig,
    ) -> None:
        super().__init__()
        dim = contact_config.model_dim
        self.maximum_logit_residual = (
            support_config.planner_direction_transport_max_logit_residual
        )
        self.transformer_layers = support_config.planner_direction_transport_layers
        if self.transformer_layers == 0:
            # Kept solely for exact loading of the rejected v65 development
            # checkpoints. New models are created through
            # enable_planner_direction_transport(), which requires attention.
            self.transport_matrix: nn.Linear | None = nn.Linear(
                dim,
                8 * 8,
                bias=False,
            )
            nn.init.zeros_(self.transport_matrix.weight)
            self.candidate_projection: nn.Sequential | None = None
            self.planner_projection: nn.LayerNorm | None = None
            self.candidate_set_encoder: nn.TransformerEncoder | None = None
            self.matrix_output: nn.Linear | None = None
        else:
            self.transport_matrix = None
            # edge condition + base direction distribution + contact geometry
            # direction distribution + response uncertainty.
            self.candidate_projection = nn.Sequential(
                nn.LayerNorm(dim + 17),
                nn.Linear(dim + 17, dim),
            )
            self.planner_projection = nn.LayerNorm(dim)
            layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=contact_config.num_heads,
                dim_feedforward=contact_config.feedforward_dim,
                dropout=support_config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.candidate_set_encoder = nn.TransformerEncoder(
                layer,
                num_layers=self.transformer_layers,
                enable_nested_tensor=False,
            )
            # Each candidate predicts a bounded generated-to-achieved 8x8
            # map. Zero initialization makes the upgrade exactly identical to
            # its parent model until supervised optimization changes it.
            self.matrix_output = nn.Linear(dim, 8 * 8, bias=False)
            nn.init.zeros_(self.matrix_output.weight)

    def forward(
        self,
        context: AmortizedWorldContext,
        portfolio: AmortizedContactPortfolio,
        predictions: dict[str, Tensor],
        edge_mask: Tensor,
    ) -> dict[str, Tensor]:
        planner_token = context.planner_behavior_token
        batch, edges = edge_mask.shape
        if planner_token is None or planner_token.shape != (
            batch,
            portfolio.edge_condition.shape[-1],
        ):
            raise ValueError("direction transport requires one planner behavior token")
        if portfolio.edge_condition.shape[:2] != (batch, edges):
            raise ValueError("direction transport edge condition does not align")
        direction_probability = predictions["direction_probability"].float()
        geometry_probability = predictions["geometry_direction_probability"].float()
        if direction_probability.shape != (batch, edges, 8):
            raise ValueError("direction transport requires eight base directions")
        if geometry_probability.shape != (batch, edges, 8):
            raise ValueError("direction transport requires eight geometry directions")
        if self.transformer_layers == 0:
            assert self.transport_matrix is not None
            matrices = self.transport_matrix(planner_token).reshape(batch, 8, 8)
            raw_residual = torch.einsum(
                "bki,bij->bkj",
                geometry_probability.to(matrices.dtype),
                matrices,
            )
        else:
            assert self.candidate_projection is not None
            assert self.planner_projection is not None
            assert self.candidate_set_encoder is not None
            assert self.matrix_output is not None
            response_uncertainty = predictions["response_uncertainty"].float()
            if response_uncertainty.shape != (batch, edges):
                raise ValueError("direction transport response uncertainty does not align")
            candidate_features = torch.cat(
                (
                    portfolio.edge_condition,
                    direction_probability.to(portfolio.edge_condition.dtype),
                    geometry_probability.to(portfolio.edge_condition.dtype),
                    response_uncertainty[..., None].to(portfolio.edge_condition.dtype),
                ),
                dim=-1,
            )
            candidate_tokens = self.candidate_projection(candidate_features)
            set_tokens = torch.cat(
                (
                    self.planner_projection(planner_token)[:, None],
                    candidate_tokens,
                ),
                dim=1,
            )
            padding_mask = torch.cat(
                (
                    torch.zeros((batch, 1), dtype=torch.bool, device=edge_mask.device),
                    ~edge_mask,
                ),
                dim=1,
            )
            encoded = self.candidate_set_encoder(
                set_tokens,
                src_key_padding_mask=padding_mask,
            )[:, 1:]
            matrices = self.matrix_output(encoded).reshape(batch, edges, 8, 8)
            raw_residual = torch.einsum(
                "bki,bkij->bkj",
                geometry_probability.to(matrices.dtype),
                matrices,
            )
        residual = self.maximum_logit_residual * torch.tanh(raw_residual)
        residual = torch.where(
            edge_mask[..., None], residual, torch.zeros_like(residual)
        )
        if not self.training and not bool(torch.count_nonzero(residual)):
            output = dict(predictions)
            output["direction_transport_logit_residual"] = residual
            output["direction_transport_matrix"] = matrices
            return output
        # Add to the existing logits so the zero-initialized head is an exact
        # no-op, including for checkpoint migration.  The transport changes
        # only the conditional direction distribution, never collision.
        transported_logits = predictions["direction_logits"].float() + residual.float()
        transported_probability = torch.softmax(transported_logits, dim=-1)
        output = dict(predictions)
        output.update(
            {
                "direction_logits": transported_logits,
                "direction_probability": transported_probability,
                "collision_direction_probability": (
                    predictions["collision_probability"].float()[..., None]
                    * transported_probability
                ),
                "direction_transport_logit_residual": residual,
                "direction_transport_matrix": matrices,
            }
        )
        return output


class PlannerCandidateSetOutcomeTransformer(nn.Module):
    """Calibrate native candidate outcomes without changing generated paths.

    Per-candidate outcome features are contextualized jointly, together with
    the support-derived planner behavior token. The head predicts bounded
    residuals for collision, G8 direction, execution validity and off-road
    logits. Its output projection is zero initialized, making migration an
    exact functional identity before native supervision.
    """

    def __init__(
        self,
        contact_config: AmortizedContactFlowConfig,
        support_config: PlannerSupportSetConfig,
    ) -> None:
        super().__init__()
        dim = contact_config.model_dim
        self.maximum_logit_residual = (
            support_config.planner_set_outcome_max_logit_residual
        )
        self.includes_primitive_features = (
            support_config.planner_set_outcome_primitive_features
        )
        scalar_feature_dim = 26 if self.includes_primitive_features else 21
        self.candidate_projection = nn.Sequential(
            nn.LayerNorm(dim + scalar_feature_dim),
            nn.Linear(dim + scalar_feature_dim, dim),
        )
        self.planner_projection = nn.LayerNorm(dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=contact_config.num_heads,
            dim_feedforward=contact_config.feedforward_dim,
            dropout=support_config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.candidate_set_encoder = nn.TransformerEncoder(
            layer,
            num_layers=support_config.planner_set_outcome_transformer_layers,
            enable_nested_tensor=False,
        )
        self.outcome_residual = nn.Linear(dim, 11)
        nn.init.zeros_(self.outcome_residual.weight)
        nn.init.zeros_(self.outcome_residual.bias)

    def forward(
        self,
        context: AmortizedWorldContext,
        portfolio: AmortizedContactPortfolio,
        predictions: dict[str, Tensor],
        edge_mask: Tensor,
    ) -> dict[str, Tensor]:
        planner_token = context.planner_behavior_token
        batch, edges = edge_mask.shape
        dim = portfolio.edge_condition.shape[-1]
        if planner_token is None or planner_token.shape != (batch, dim):
            raise ValueError("set-outcome Transformer requires one planner token")
        if portfolio.edge_condition.shape[:2] != (batch, edges):
            raise ValueError("set-outcome candidate condition does not align")
        feature_parts = [
                portfolio.edge_condition,
                predictions["collision_probability"].float()[..., None].to(
                    portfolio.edge_condition.dtype
                ),
                predictions["direction_probability"].float().to(
                    portfolio.edge_condition.dtype
                ),
                predictions["geometry_direction_probability"].float().to(
                    portfolio.edge_condition.dtype
                ),
                predictions["validity_probability"].float()[..., None].to(
                    portfolio.edge_condition.dtype
                ),
                predictions["offroad_probability"].float()[..., None].to(
                    portfolio.edge_condition.dtype
                ),
                (predictions["ttc_mean_s"].float() / 3.0)[..., None].to(
                    portfolio.edge_condition.dtype
                ),
                predictions["response_uncertainty"].float()[..., None].to(
                    portfolio.edge_condition.dtype
                ),
        ]
        if self.includes_primitive_features:
            if portfolio.parameters.shape != (batch, edges, 5):
                raise ValueError(
                    "set-outcome primitive coordinates must have shape [B,K,5]"
                )
            feature_parts.append(
                portfolio.parameters.float().to(portfolio.edge_condition.dtype)
            )
        candidate_features = torch.cat(feature_parts, dim=-1)
        candidate_tokens = self.candidate_projection(candidate_features)
        set_tokens = torch.cat(
            (self.planner_projection(planner_token)[:, None], candidate_tokens),
            dim=1,
        )
        padding_mask = torch.cat(
            (
                torch.zeros((batch, 1), dtype=torch.bool, device=edge_mask.device),
                ~edge_mask,
            ),
            dim=1,
        )
        encoded = self.candidate_set_encoder(
            set_tokens, src_key_padding_mask=padding_mask
        )[:, 1:]
        residual = self.maximum_logit_residual * torch.tanh(
            self.outcome_residual(encoded).float()
        )
        residual = torch.where(
            edge_mask[..., None], residual, torch.zeros_like(residual)
        )
        if not self.training and not bool(torch.count_nonzero(residual)):
            output = dict(predictions)
            output["planner_set_outcome_logit_residual"] = residual
            return output
        collision_logit = predictions["collision_logit"].float() + residual[..., 0]
        direction_logits = predictions["direction_logits"].float() + residual[..., 1:9]
        validity_logit = predictions["validity_logit"].float() + residual[..., 9]
        offroad_logit = predictions["offroad_logit"].float() + residual[..., 10]
        collision_probability = torch.sigmoid(collision_logit)
        direction_probability = torch.softmax(direction_logits, dim=-1)
        output = dict(predictions)
        output.update(
            {
                "collision_logit": collision_logit,
                "collision_probability": collision_probability,
                "direction_logits": direction_logits,
                "direction_probability": direction_probability,
                "validity_logit": validity_logit,
                "validity_probability": torch.sigmoid(validity_logit),
                "offroad_logit": offroad_logit,
                "offroad_probability": torch.sigmoid(offroad_logit),
                "collision_direction_probability": (
                    collision_probability[..., None] * direction_probability
                ),
                "planner_set_outcome_logit_residual": residual,
            }
        )
        return output


class PlannerAdaptivePrimitiveRefiner(nn.Module):
    """Correct Flow coordinates using the predicted attacked-planner response.

    All proposed attack edges are processed as one set so the update retains
    coverage-game structure.  The zero-initialized last layer makes adding the
    module an exact identity transformation before it is trained.
    """

    def __init__(
        self,
        contact_config: AmortizedContactFlowConfig,
        support_config: PlannerSupportSetConfig,
    ) -> None:
        super().__init__()
        self.contact_config = contact_config
        dim = contact_config.model_dim
        self.router_temperature = support_config.planner_adaptive_router_temperature
        self.parameter_projection = nn.Linear(contact_config.primitive_dim, dim)
        self.response_projection = nn.Linear(dim, dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=contact_config.num_heads,
            dim_feedforward=contact_config.feedforward_dim,
            dropout=support_config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(
            layer, support_config.planner_adaptive_refinement_layers
        )
        interaction_layers = support_config.planner_interaction_refinement_layers
        self.interaction_input_projection = (
            nn.Linear(15, dim) if interaction_layers > 0 else None
        )
        self.interaction_position = (
            nn.Parameter(torch.empty(1, contact_config.horizon, dim))
            if interaction_layers > 0
            else None
        )
        if self.interaction_position is not None:
            nn.init.normal_(self.interaction_position, std=0.02)
        interaction_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=contact_config.num_heads,
            dim_feedforward=contact_config.feedforward_dim,
            dropout=support_config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.interaction_encoder = (
            nn.TransformerEncoder(interaction_layer, interaction_layers)
            if interaction_layers > 0
            else None
        )
        self.interaction_fusion = (
            nn.Sequential(
                nn.LayerNorm(2 * dim),
                nn.Linear(2 * dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            )
            if interaction_layers > 0
            else None
        )
        if self.interaction_fusion is not None:
            # The architecture migration is exactly function preserving.  On
            # the first update only this gate learns; subsequent updates then
            # train the temporal Transformer through the opened gradient path.
            final_fusion = cast(nn.Linear, self.interaction_fusion[-1])
            nn.init.zeros_(final_fusion.weight)
            nn.init.zeros_(final_fusion.bias)
        self.output = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, contact_config.feedforward_dim),
            nn.GELU(),
            nn.Linear(contact_config.feedforward_dim, contact_config.primitive_dim),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)
        self.expert_outputs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, contact_config.feedforward_dim),
                    nn.GELU(),
                    nn.Linear(
                        contact_config.feedforward_dim,
                        contact_config.primitive_dim,
                    ),
                )
                for _ in range(max(0, support_config.planner_adaptive_experts - 1))
            ]
        )
        for expert in self.expert_outputs:
            nn.init.zeros_(expert[-1].weight)
            nn.init.zeros_(expert[-1].bias)
        self.router = (
            nn.Sequential(
                nn.LayerNorm(2 * dim),
                nn.Linear(2 * dim, dim),
                nn.GELU(),
                nn.Linear(dim, support_config.planner_adaptive_experts - 1),
            )
            if support_config.planner_adaptive_experts > 1
            else None
        )

    def forward(
        self,
        parameters: Tensor,
        edge_condition: Tensor,
        response_features: Tensor,
        edge_mask: Tensor,
        planner_behavior_token: Tensor | None = None,
        *,
        attacker_trajectory: Tensor | None = None,
        predicted_response: Tensor | None = None,
        nominal_response: Tensor | None = None,
        contact_steps: Tensor | None = None,
    ) -> Tensor:
        residual, _weights = self.forward_with_routing(
            parameters,
            edge_condition,
            response_features,
            edge_mask,
            planner_behavior_token=planner_behavior_token,
            attacker_trajectory=attacker_trajectory,
            predicted_response=predicted_response,
            nominal_response=nominal_response,
            contact_steps=contact_steps,
        )
        return residual

    @staticmethod
    def _interaction_state_features(states: Tensor) -> Tensor:
        """Normalize one SE(2)-speed sequence without a learned identity code."""

        return torch.stack(
            (
                states[..., 0] / 50.0,
                states[..., 1] / 50.0,
                states[..., 2] / 15.0,
                torch.sin(states[..., 3]),
                torch.cos(states[..., 3]),
            ),
            dim=-1,
        )

    def _temporal_interaction_delta(
        self,
        edge_condition: Tensor,
        edge_mask: Tensor,
        *,
        attacker_trajectory: Tensor | None,
        predicted_response: Tensor | None,
        nominal_response: Tensor | None,
        contact_steps: Tensor | None,
    ) -> Tensor:
        """Encode the causal attacker--planner exchange at the requested event.

        This is the learned-planner path's material architecture change.  The
        older refiner saw only one pooled response vector per candidate.  Here
        each contact query sees the complete prefix of attacker motion,
        predicted attacked response and attack-independent nominal response.
        """

        if self.interaction_encoder is None:
            return torch.zeros_like(edge_condition)
        if (
            self.interaction_input_projection is None
            or self.interaction_position is None
            or self.interaction_fusion is None
        ):
            raise RuntimeError("temporal interaction refiner is incomplete")
        values = (attacker_trajectory, predicted_response, nominal_response)
        if any(value is None for value in values) or contact_steps is None:
            raise ValueError(
                "temporal interaction refiner requires attack, predicted/nominal "
                "response and contact steps"
            )
        assert attacker_trajectory is not None
        assert predicted_response is not None
        assert nominal_response is not None
        state_values = (
            attacker_trajectory,
            predicted_response,
            nominal_response,
        )
        batch, edges = edge_mask.shape
        horizon = self.contact_config.horizon
        expected = (batch, edges, horizon, 4)
        if (
            attacker_trajectory.shape != expected
            or predicted_response.shape != expected
            or nominal_response.shape != expected
        ):
            raise ValueError("temporal interaction states must have shape [B,K,T,4]")
        if contact_steps.shape != (batch, edges):
            raise ValueError("temporal interaction contact steps must have shape [B,K]")
        if any(
            value.device != edge_mask.device
            or not value.is_floating_point()
            or not torch.isfinite(value).all()
            for value in state_values
        ):
            raise ValueError("temporal interaction states must be finite on one device")
        active = torch.nonzero(edge_mask, as_tuple=False)
        output = torch.zeros_like(edge_condition)
        if active.numel() == 0:
            return output
        b, k = active[:, 0], active[:, 1]
        features = torch.cat(
            (
                self._interaction_state_features(attacker_trajectory[b, k]),
                self._interaction_state_features(predicted_response[b, k]),
                self._interaction_state_features(nominal_response[b, k]),
            ),
            dim=-1,
        )
        tokens = self.interaction_input_projection(features)
        tokens = tokens + self.interaction_position.to(dtype=tokens.dtype)
        causal_mask = torch.ones(
            (horizon, horizon),
            dtype=torch.bool,
            device=tokens.device,
        ).triu(1)
        encoded = self.interaction_encoder(tokens, mask=causal_mask)
        selected_step = contact_steps[b, k].clamp(0, horizon - 1).long()
        row = torch.arange(active.shape[0], device=tokens.device)
        event_token = encoded[row, selected_step]
        delta = self.interaction_fusion(
            torch.cat((edge_condition[b, k], event_token), dim=-1)
        )
        output[b, k] = delta.to(dtype=output.dtype)
        return output

    def forward_with_routing(
        self,
        parameters: Tensor,
        edge_condition: Tensor,
        response_features: Tensor,
        edge_mask: Tensor,
        *,
        planner_behavior_token: Tensor | None = None,
        attacker_trajectory: Tensor | None = None,
        predicted_response: Tensor | None = None,
        nominal_response: Tensor | None = None,
        contact_steps: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return the shared residual plus planner/direction-routed expert deltas."""
        if parameters.ndim != 3:
            raise ValueError("refiner parameters must have shape [B,K,P]")
        if edge_condition.shape != response_features.shape:
            raise ValueError("refiner edge and response features must align")
        if edge_condition.shape[:2] != parameters.shape[:2]:
            raise ValueError("refiner features and parameters must align")
        if edge_mask.shape != parameters.shape[:2] or edge_mask.dtype != torch.bool:
            raise ValueError("refiner edge mask must be boolean [B,K]")
        tokens = (
            edge_condition
            + self.parameter_projection(
                torch.logit(parameters.clamp(1.0e-4, 1.0 - 1.0e-4))
            )
            + self.response_projection(response_features)
        )
        tokens = tokens + self._temporal_interaction_delta(
            edge_condition,
            edge_mask,
            attacker_trajectory=attacker_trajectory,
            predicted_response=predicted_response,
            nominal_response=nominal_response,
            contact_steps=contact_steps,
        )
        # PyTorch attention returns NaNs when one batch row is entirely
        # padding. Acquisition batches legitimately contain zero-edge worlds;
        # expose one numerical sentinel for those rows and mask the complete
        # output back to zero below. Rows are independent in batch attention.
        safe_edge_mask = edge_mask.clone()
        empty_world = ~safe_edge_mask.any(-1)
        if bool(empty_world.any()):
            safe_edge_mask[empty_world, 0] = True
        encoded = self.set_encoder(tokens, src_key_padding_mask=~safe_edge_mask)
        residual = self.output(encoded)
        if self.router is None:
            weights = torch.ones(
                (*parameters.shape[:2], 1),
                dtype=parameters.dtype,
                device=parameters.device,
            )
        else:
            if planner_behavior_token is None:
                raise ValueError("directional expert routing requires a planner behavior token")
            if planner_behavior_token.shape != (parameters.shape[0], encoded.shape[-1]):
                raise ValueError("planner behavior token must have shape [B,D]")
            planner = planner_behavior_token[:, None].expand_as(encoded)
            logits = self.router(torch.cat((encoded, planner), dim=-1))
            logits = logits / self.router_temperature
            weights = torch.softmax(logits.float(), dim=-1).to(parameters.dtype)
            expert_residuals = torch.stack(
                [expert(encoded) for expert in self.expert_outputs],
                dim=-2,
            )
            residual = residual + (weights[..., None] * expert_residuals).sum(-2)
        residual = torch.where(edge_mask[..., None], residual, torch.zeros_like(residual))
        weights = torch.where(edge_mask[..., None], weights, torch.zeros_like(weights))
        return residual, weights


def constant_velocity_query_baseline(
    ego_history: Tensor,
    ego_history_mask: Tensor,
    *,
    horizon: int,
    dt_seconds: float,
) -> Tensor:
    """Build an attack-independent query baseline without calling the planner."""

    if ego_history.ndim != 3 or ego_history.shape[-1] != 4:
        raise ValueError("ego history must have shape [B,H,4]")
    if (
        ego_history_mask.shape != ego_history.shape[:-1]
        or ego_history_mask.dtype != torch.bool
    ):
        raise ValueError("ego history mask must be boolean [B,H]")
    if ego_history_mask.device != ego_history.device:
        raise ValueError("ego history and mask must share one device")
    if torch.any(ego_history_mask.sum(-1) < 2):
        raise ValueError("constant-velocity baseline needs two ego observations")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("query horizon must be a positive integer")
    if not math.isfinite(dt_seconds) or dt_seconds <= 0.0:
        raise ValueError("query timestep must be finite and positive")
    if not ego_history.is_floating_point() or not torch.isfinite(ego_history).all():
        raise ValueError("ego history must be finite floating point")

    steps = torch.arange(ego_history.shape[1], device=ego_history.device)[None]
    last_index = torch.where(ego_history_mask, steps, -1).amax(-1)
    rows = torch.arange(ego_history.shape[0], device=ego_history.device)
    last = ego_history[rows, last_index]
    future_time = torch.arange(
        1,
        horizon + 1,
        device=ego_history.device,
        dtype=ego_history.dtype,
    ) * dt_seconds
    distance = last[:, None, 2] * future_time[None]
    output = last[:, None].expand(-1, horizon, -1).clone()
    output[..., 0] = last[:, None, 0] + distance * last[:, None, 3].cos()
    output[..., 1] = last[:, None, 1] + distance * last[:, None, 3].sin()
    return output


def _last_observed_ego_controls(
    ego_history: Tensor,
    ego_history_mask: Tensor,
    *,
    dt_seconds: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the last ego state and its measured longitudinal/lateral control."""

    steps = torch.arange(ego_history.shape[1], device=ego_history.device)[None]
    last_index = torch.where(ego_history_mask, steps, -1).amax(-1)
    previous_index = torch.where(
        ego_history_mask & (steps < last_index[:, None]), steps, -1
    ).amax(-1)
    rows = torch.arange(ego_history.shape[0], device=ego_history.device)
    last = ego_history[rows, last_index]
    previous = ego_history[rows, previous_index]
    longitudinal = (last[:, 2] - previous[:, 2]) / dt_seconds
    yaw_delta = torch.atan2(
        torch.sin(last[:, 3] - previous[:, 3]),
        torch.cos(last[:, 3] - previous[:, 3]),
    )
    lateral = 0.5 * (last[:, 2] + previous[:, 2]) * yaw_delta / dt_seconds
    return last, longitudinal, lateral


def support_blind_enabled() -> bool:
    """No-behaviour ablation switch (default off): WF_SUPPORT_BLIND=1."""

    return os.environ.get("WF_SUPPORT_BLIND", "0") == "1"


def _blind_support_response(response: Tensor, mask: Tensor) -> Tensor:
    """Replace every support by the stationary trajectory at its first valid pose (speed 0).

    Used for training and evaluating the no-behaviour ablation: all six kinematic support
    features become zero, so the planner token depends on the support worlds only and no
    probe rollout of the planner under test reaches the network. Shapes and masks are kept,
    so architecture and capacity are unchanged.
    """

    horizon = response.shape[2]
    steps = torch.arange(horizon, device=response.device)[None, None]
    first = torch.where(mask, steps, horizon).amin(-1).clamp_max(horizon - 1)
    reference = torch.gather(
        response, 2, first[..., None, None].expand(-1, -1, 1, response.shape[-1])
    )
    blind = reference.expand_as(response).clone()
    blind[..., 2] = 0.0
    return blind


def _support_response_features(
    response: Tensor,
    mask: Tensor,
    *,
    dt_seconds: float,
    acceleration_scale_mps2: float,
    yaw_rate_scale_radps: float,
) -> Tensor:
    """Express support responses as local kinematics rather than map coordinates."""

    batch, supports, horizon, _ = response.shape
    steps = torch.arange(horizon, device=response.device)[None, None]
    first_index = torch.where(mask, steps, horizon).amin(-1)
    batch_index = torch.arange(batch, device=response.device)[:, None]
    support_index = torch.arange(supports, device=response.device)[None]
    reference = response[batch_index, support_index, first_index.clamp_max(horizon - 1)]
    delta = response[..., :2] - reference[..., None, :2]
    cosine = reference[..., None, 3].cos()
    sine = reference[..., None, 3].sin()
    longitudinal = delta[..., 0] * cosine + delta[..., 1] * sine
    lateral = -delta[..., 0] * sine + delta[..., 1] * cosine
    yaw_delta = torch.atan2(
        torch.sin(response[..., 3] - reference[..., None, 3]),
        torch.cos(response[..., 3] - reference[..., None, 3]),
    )

    previous_speed = torch.roll(response[..., 2], 1, dims=-1)
    previous_yaw = torch.roll(response[..., 3], 1, dims=-1)
    previous_mask = torch.roll(mask, 1, dims=-1)
    pair_valid = mask & previous_mask
    pair_valid[..., 0] = False
    acceleration = torch.where(
        pair_valid,
        (response[..., 2] - previous_speed) / dt_seconds,
        torch.zeros_like(previous_speed),
    )
    yaw_rate = torch.where(
        pair_valid,
        torch.atan2(
            torch.sin(response[..., 3] - previous_yaw),
            torch.cos(response[..., 3] - previous_yaw),
        )
        / dt_seconds,
        torch.zeros_like(previous_yaw),
    )
    return torch.stack(
        (
            longitudinal / 50.0,
            lateral / 50.0,
            response[..., 2] / 15.0,
            yaw_delta / math.pi,
            acceleration / acceleration_scale_mps2,
            yaw_rate / yaw_rate_scale_radps,
        ),
        dim=-1,
    )


class PlannerSupportSetEncoder(nn.Module):
    """Permutation-invariant characterization of one planner from real supports."""

    def __init__(
        self,
        contact_config: AmortizedContactFlowConfig,
        support_config: PlannerSupportSetConfig,
        *,
        dt_seconds: float,
    ) -> None:
        super().__init__()
        self.contact_config = contact_config
        self.support_config = support_config
        self.dt_seconds = dt_seconds
        self.response_projection = nn.Linear(6, contact_config.model_dim)
        self.time_position = nn.Parameter(
            torch.empty(1, contact_config.horizon, contact_config.model_dim)
        )
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=contact_config.model_dim,
            nhead=contact_config.num_heads,
            dim_feedforward=contact_config.feedforward_dim,
            dropout=support_config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            temporal_layer, support_config.temporal_layers
        )
        self.world_response_fusion = nn.Sequential(
            nn.LayerNorm(2 * contact_config.model_dim),
            nn.Linear(2 * contact_config.model_dim, contact_config.model_dim),
            nn.GELU(),
            nn.Linear(contact_config.model_dim, contact_config.model_dim),
        )
        set_layer = nn.TransformerEncoderLayer(
            d_model=contact_config.model_dim,
            nhead=contact_config.num_heads,
            dim_feedforward=contact_config.feedforward_dim,
            dropout=support_config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(set_layer, support_config.set_layers)
        self.output_norm = nn.LayerNorm(contact_config.model_dim)
        nn.init.normal_(self.time_position, std=0.02)

    def encode_supports(
        self,
        planner_response: Tensor,
        planner_response_mask: Tensor,
        support_mask: Tensor,
        support_world_tokens: Tensor,
    ) -> tuple[Tensor, Tensor]:
        cfg = self.contact_config
        if planner_response.ndim != 4 or planner_response.shape[2:] != (
            cfg.horizon,
            4,
        ):
            raise ValueError("planner supports must have shape [B,S,T,4]")
        batch, supports = planner_response.shape[:2]
        if (
            planner_response_mask.shape != (batch, supports, cfg.horizon)
            or planner_response_mask.dtype != torch.bool
        ):
            raise ValueError("planner support response mask must be boolean [B,S,T]")
        if support_mask.shape != (batch, supports) or support_mask.dtype != torch.bool:
            raise ValueError("planner support mask must be boolean [B,S]")
        if support_world_tokens.shape != (batch, supports, cfg.model_dim):
            raise ValueError("planner support world tokens must have shape [B,S,D]")
        if any(
            value.device != planner_response.device
            for value in (
                planner_response_mask,
                support_mask,
                support_world_tokens,
            )
        ):
            raise ValueError("planner support tensors must share one device")
        if (
            not planner_response.is_floating_point()
            or not torch.isfinite(planner_response).all()
        ):
            raise ValueError("planner support responses must be finite floating point")
        if torch.any(planner_response_mask & ~support_mask[..., None]):
            raise ValueError("padded planner supports cannot contain response evidence")
        if torch.any(
            support_mask.sum(-1) < self.support_config.minimum_supports
        ):
            raise ValueError("each planner lacks the configured number of supports")
        response_steps = planner_response_mask.sum(-1)
        if torch.any(support_mask & (response_steps < 2)):
            raise ValueError("every real planner support needs two response states")
        if support_blind_enabled():
            planner_response = _blind_support_response(
                planner_response, planner_response_mask
            )

        features = _support_response_features(
            planner_response,
            planner_response_mask,
            dt_seconds=self.dt_seconds,
            acceleration_scale_mps2=self.support_config.acceleration_scale_mps2,
            yaw_rate_scale_radps=self.support_config.yaw_rate_scale_radps,
        )
        active = support_mask.flatten()
        flat_mask = planner_response_mask.reshape(-1, cfg.horizon)[active]
        temporal = self.response_projection(
            features.reshape(-1, cfg.horizon, 6)[active]
        ) + self.time_position.to(dtype=planner_response.dtype)
        temporal = self.temporal_encoder(
            temporal.masked_fill(~flat_mask[..., None], 0.0),
            src_key_padding_mask=~flat_mask,
        )
        weights = flat_mask[..., None].to(temporal.dtype)
        support_tokens_active = (temporal * weights).sum(1) / weights.sum(1).clamp_min(1.0)
        support_tokens = temporal.new_zeros((batch * supports, cfg.model_dim))
        support_tokens[active] = support_tokens_active
        support_tokens = support_tokens.reshape(batch, supports, cfg.model_dim)
        support_tokens = self.world_response_fusion(
            torch.cat((support_world_tokens, support_tokens), dim=-1)
        )
        encoded = self.set_encoder(
            support_tokens.masked_fill(~support_mask[..., None], 0.0),
            src_key_padding_mask=~support_mask,
        )
        support_weights = support_mask[..., None].to(encoded.dtype)
        planner_token = (encoded * support_weights).sum(1) / support_weights.sum(
            1
        ).clamp_min(1.0)
        encoded = torch.where(
            support_mask[..., None], encoded, torch.zeros_like(encoded)
        )
        return encoded, self.output_norm(planner_token)

    def forward(
        self,
        planner_response: Tensor,
        planner_response_mask: Tensor,
        support_mask: Tensor,
        support_world_tokens: Tensor,
    ) -> Tensor:
        """Return the permutation-invariant planner summary token."""

        _support_tokens, planner_token = self.encode_supports(
            planner_response,
            planner_response_mask,
            support_mask,
            support_world_tokens,
        )
        return planner_token


class PlannerInterventionMemoryEncoder(nn.Module):
    """Encode previously executed attack/response pairs for online adaptation.

    Every memory item is an already paid native execution.  The encoder is
    permutation invariant across executions and causal at the runner boundary:
    an outcome can only affect worlds processed after that outcome returned.
    """

    FEATURE_DIM = 22

    def __init__(
        self,
        contact_config: AmortizedContactFlowConfig,
        support_config: PlannerSupportSetConfig,
        *,
        dt_seconds: float,
    ) -> None:
        super().__init__()
        self.contact_config = contact_config
        self.support_config = support_config
        self.dt_seconds = dt_seconds
        dim = contact_config.model_dim
        self.feature_projection = nn.Linear(self.FEATURE_DIM, dim)
        self.time_position = nn.Parameter(
            torch.empty(1, contact_config.horizon, dim)
        )
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=contact_config.num_heads,
            dim_feedforward=contact_config.feedforward_dim,
            dropout=support_config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            temporal_layer, support_config.intervention_memory_layers
        )
        self.world_interaction_fusion = nn.Sequential(
            nn.LayerNorm(2 * dim),
            nn.Linear(2 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        set_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=contact_config.num_heads,
            dim_feedforward=contact_config.feedforward_dim,
            dropout=support_config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(
            set_layer, support_config.intervention_memory_set_layers
        )
        self.output_norm = nn.LayerNorm(dim)
        nn.init.normal_(self.time_position, std=0.02)

    def encode_items(
        self,
        *,
        nominal_response: Tensor,
        attacker_trajectory: Tensor,
        attacked_response: Tensor,
        temporal_mask: Tensor,
        memory_mask: Tensor,
        world_tokens: Tensor,
        observed_outcomes: Tensor,
    ) -> tuple[Tensor, Tensor]:
        cfg = self.contact_config
        expected = (*memory_mask.shape, cfg.horizon, 4)
        for value, name in (
            (nominal_response, "nominal response"),
            (attacker_trajectory, "attacker trajectory"),
            (attacked_response, "attacked response"),
        ):
            if value.shape != expected:
                raise ValueError(f"intervention {name} must have shape [B,I,T,4]")
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f"intervention {name} must be finite floating point")
        if temporal_mask.shape != expected[:-1] or temporal_mask.dtype != torch.bool:
            raise ValueError("intervention temporal mask must be boolean [B,I,T]")
        if memory_mask.ndim != 2 or memory_mask.dtype != torch.bool:
            raise ValueError("intervention memory mask must be boolean [B,I]")
        batch, memories = memory_mask.shape
        if world_tokens.shape != (batch, memories, cfg.model_dim):
            raise ValueError("intervention world tokens must have shape [B,I,D]")
        if observed_outcomes.shape != (batch, memories, 6):
            raise ValueError("intervention outcomes must have shape [B,I,6]")
        tensors = (
            nominal_response,
            attacker_trajectory,
            attacked_response,
            temporal_mask,
            memory_mask,
            world_tokens,
            observed_outcomes,
        )
        if any(value.device != nominal_response.device for value in tensors[1:]):
            raise ValueError("intervention memory tensors must share one device")
        if not observed_outcomes.is_floating_point() or not torch.isfinite(
            observed_outcomes
        ).all():
            raise ValueError("intervention outcomes must be finite floating point")
        if torch.any(temporal_mask & ~memory_mask[..., None]):
            raise ValueError("padded interventions cannot contain temporal evidence")
        observed_steps = temporal_mask.sum(-1)
        if torch.any(memory_mask & (observed_steps < 2)):
            raise ValueError("every intervention memory needs at least two states")
        if torch.any(memory_mask.sum(-1) < 1):
            raise ValueError("each batch item needs one intervention memory")

        nominal_features = _support_response_features(
            nominal_response,
            temporal_mask,
            dt_seconds=self.dt_seconds,
            acceleration_scale_mps2=self.support_config.acceleration_scale_mps2,
            yaw_rate_scale_radps=self.support_config.yaw_rate_scale_radps,
        )
        response_features = _support_response_features(
            attacked_response,
            temporal_mask,
            dt_seconds=self.dt_seconds,
            acceleration_scale_mps2=self.support_config.acceleration_scale_mps2,
            yaw_rate_scale_radps=self.support_config.yaw_rate_scale_radps,
        )
        delta = attacker_trajectory[..., :2] - attacked_response[..., :2]
        cosine = attacked_response[..., 3].cos()
        sine = attacked_response[..., 3].sin()
        relative = torch.stack(
            (
                (delta[..., 0] * cosine + delta[..., 1] * sine) / 50.0,
                (-delta[..., 0] * sine + delta[..., 1] * cosine) / 20.0,
                (attacker_trajectory[..., 2] - attacked_response[..., 2]) / 15.0,
                torch.atan2(
                    torch.sin(attacker_trajectory[..., 3] - attacked_response[..., 3]),
                    torch.cos(attacker_trajectory[..., 3] - attacked_response[..., 3]),
                )
                / math.pi,
            ),
            dim=-1,
        )
        outcome_features = observed_outcomes[..., None, :].expand(
            -1, -1, cfg.horizon, -1
        )
        features = torch.cat(
            (nominal_features, response_features, relative, outcome_features), dim=-1
        )
        active = memory_mask.flatten()
        flat_mask = temporal_mask.reshape(-1, cfg.horizon)[active]
        tokens = self.feature_projection(
            features.reshape(-1, cfg.horizon, self.FEATURE_DIM)[active]
        ) + self.time_position.to(dtype=features.dtype)
        causal_mask = torch.ones(
            (cfg.horizon, cfg.horizon), dtype=torch.bool, device=features.device
        ).triu(1)
        tokens = self.temporal_encoder(
            tokens.masked_fill(~flat_mask[..., None], 0.0),
            mask=causal_mask,
            src_key_padding_mask=~flat_mask,
        )
        weights = flat_mask[..., None].to(tokens.dtype)
        pooled = (tokens * weights).sum(1) / weights.sum(1).clamp_min(1.0)
        memory_tokens = tokens.new_zeros((batch * memories, cfg.model_dim))
        memory_tokens[active] = pooled
        memory_tokens = memory_tokens.reshape(batch, memories, cfg.model_dim)
        memory_tokens = self.world_interaction_fusion(
            torch.cat((world_tokens, memory_tokens), dim=-1)
        )
        encoded = self.set_encoder(
            memory_tokens.masked_fill(~memory_mask[..., None], 0.0),
            src_key_padding_mask=~memory_mask,
        )
        encoded = torch.where(
            memory_mask[..., None], encoded, torch.zeros_like(encoded)
        )
        return encoded, memory_mask

    def forward(
        self,
        *,
        nominal_response: Tensor,
        attacker_trajectory: Tensor,
        attacked_response: Tensor,
        temporal_mask: Tensor,
        memory_mask: Tensor,
        world_tokens: Tensor,
        observed_outcomes: Tensor,
    ) -> Tensor:
        encoded, memory_mask = self.encode_items(
            nominal_response=nominal_response,
            attacker_trajectory=attacker_trajectory,
            attacked_response=attacked_response,
            temporal_mask=temporal_mask,
            memory_mask=memory_mask,
            world_tokens=world_tokens,
            observed_outcomes=observed_outcomes,
        )
        set_weights = memory_mask[..., None].to(encoded.dtype)
        planner_delta = (encoded * set_weights).sum(1) / set_weights.sum(1).clamp_min(1.0)
        return cast(Tensor, self.output_norm(planner_delta))


class ActorConditionedQueryResponseTransformer(nn.Module):
    """Predict one nominal planner response for every designated actor.

    Rich learned planners consume a role-aware observation in which one
    neighboring vehicle is explicitly designated as the adversary. A single
    nominal response therefore cannot be broadcast across candidates attached
    to different actors. This module contextualizes all actors jointly with
    the query world and few-shot planner token, then predicts a bounded control
    residual over the legacy query response. Its output projections are zero
    initialized, making checkpoint migration an exact functional no-op.
    """

    def __init__(
        self,
        contact_config: AmortizedContactFlowConfig,
        support_config: PlannerSupportSetConfig,
    ) -> None:
        super().__init__()
        dim = contact_config.model_dim
        self.maximum_control_residual = (
            support_config.actor_conditioned_query_max_control_residual
        )
        self.support_designation = nn.Sequential(
            nn.LayerNorm(2 * dim),
            nn.Linear(2 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.actor_projection = nn.Sequential(
            nn.LayerNorm(3 * dim),
            nn.Linear(3 * dim, dim),
        )
        self.world_projection = nn.LayerNorm(dim)
        self.planner_projection = nn.LayerNorm(dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=contact_config.num_heads,
            dim_feedforward=contact_config.feedforward_dim,
            dropout=support_config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.actor_set_encoder = nn.TransformerEncoder(
            layer,
            num_layers=support_config.actor_conditioned_query_response_layers,
            enable_nested_tensor=False,
        )
        self.future_position = nn.Parameter(
            torch.empty(1, 1, contact_config.horizon, dim)
        )
        self.control_residual = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 2),
        )
        nn.init.normal_(self.future_position, std=0.02)
        nn.init.zeros_(self.support_designation[-1].weight)
        nn.init.zeros_(self.support_designation[-1].bias)
        nn.init.zeros_(self.control_residual[-1].weight)
        nn.init.zeros_(self.control_residual[-1].bias)

    def designated_support_world_token(
        self,
        context: AmortizedWorldContext,
        designated_actor_indices: Tensor,
    ) -> Tensor:
        """Bind every support response to the actor that elicited it."""

        batch = context.batch_size
        if designated_actor_indices.shape != (batch,):
            raise ValueError("support designated actor indices must have shape [B]")
        missing = designated_actor_indices == -1
        if designated_actor_indices.is_floating_point() or bool(
            (
                (designated_actor_indices < -1)
                | (designated_actor_indices >= context.actor_count)
            ).any()
        ):
            raise ValueError("support designated actor index is invalid")
        rows = torch.arange(batch, device=designated_actor_indices.device)
        safe_indices = designated_actor_indices.clamp_min(0)
        if bool((~missing & ~context.actor_valid[rows, safe_indices]).any()):
            raise ValueError("support designated actor is padded or invalid")
        actor_token = context.actor_tokens[rows, safe_indices]
        delta = self.support_designation(
            torch.cat((context.world_token, actor_token), dim=-1)
        )
        conditioned = context.world_token + cast(Tensor, delta)
        return torch.where(missing[:, None], context.world_token, conditioned)

    def forward(
        self,
        context: AmortizedWorldContext,
        planner_token: Tensor,
        base_control_logits: Tensor,
    ) -> Tensor:
        """Return actor-specific controls with shape ``[B,A,T,2]``."""

        batch, actors = context.actor_valid.shape
        horizon = base_control_logits.shape[1]
        dim = context.world_token.shape[-1]
        if planner_token.shape != (batch, dim):
            raise ValueError("planner token does not align with query worlds")
        if base_control_logits.shape != (batch, horizon, 2):
            raise ValueError("base query controls must have shape [B,T,2]")
        if horizon != self.future_position.shape[2]:
            raise ValueError("base query-control horizon is incompatible")
        world = context.world_token[:, None].expand(-1, actors, -1)
        planner = planner_token[:, None].expand(-1, actors, -1)
        actor_tokens = self.actor_projection(
            torch.cat((context.actor_tokens, world, planner), dim=-1)
        )
        tokens = torch.cat(
            (
                self.world_projection(context.world_token)[:, None],
                self.planner_projection(planner_token)[:, None],
                actor_tokens,
            ),
            dim=1,
        )
        padding_mask = torch.cat(
            (
                torch.zeros((batch, 2), dtype=torch.bool, device=tokens.device),
                ~context.actor_valid,
            ),
            dim=1,
        )
        encoded_actor = self.actor_set_encoder(
            tokens, src_key_padding_mask=padding_mask
        )[:, 2:]
        temporal = encoded_actor[:, :, None] + self.future_position.to(
            dtype=encoded_actor.dtype
        )
        residual = self.maximum_control_residual * torch.tanh(
            self.control_residual(temporal).float()
        )
        residual = torch.where(
            context.actor_valid[..., None, None],
            residual,
            torch.zeros_like(residual),
        )
        return base_control_logits[:, None].float() + residual


class SupportConditionedContactFlowWorldModel(AmortizedContactFlowWorldModel):
    """One end-to-end Contact Flow network with zero real query probes."""

    CHECKPOINT_SCHEMA = SUPPORT_CONDITIONED_CONTACT_FLOW_SCHEMA

    def __init__(
        self,
        config: AmortizedContactFlowConfig | None = None,
        dynamics: G8DynamicsConfig | None = None,
        support_config: PlannerSupportSetConfig | None = None,
    ) -> None:
        super().__init__(config=config, dynamics=dynamics)
        self.support_config = support_config or PlannerSupportSetConfig()
        cfg = self.config
        if (
            self.support_config.interactive_response_closed_loop
            and not cfg.sequential_response
        ):
            raise ValueError(
                "interactive closed-loop response requires sequential response dynamics"
            )
        self.planner_support_encoder = PlannerSupportSetEncoder(
            cfg,
            self.support_config,
            dt_seconds=self.dynamics.dt_seconds,
        )
        self.query_to_support = nn.MultiheadAttention(
            cfg.model_dim,
            cfg.num_heads,
            dropout=self.support_config.dropout,
            batch_first=True,
        )
        self.query_response_fusion = nn.Sequential(
            nn.LayerNorm(3 * cfg.model_dim),
            nn.Linear(3 * cfg.model_dim, cfg.model_dim),
            nn.GELU(),
            nn.Linear(cfg.model_dim, cfg.model_dim),
        )
        self.query_future_position = nn.Parameter(
            torch.empty(1, cfg.horizon, cfg.model_dim)
        )
        query_response_layer = nn.TransformerEncoderLayer(
            d_model=cfg.model_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.feedforward_dim,
            dropout=self.support_config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.query_planner_response_decoder = nn.TransformerEncoder(
            query_response_layer,
            self.support_config.query_response_layers,
        )
        self.query_planner_control_head = nn.Linear(cfg.model_dim, 2)
        self.support_world_modulation = nn.Sequential(
            nn.LayerNorm(2 * cfg.model_dim),
            nn.Linear(2 * cfg.model_dim, cfg.model_dim),
            nn.GELU(),
            nn.Linear(cfg.model_dim, cfg.model_dim),
        )
        self.support_actor_modulation = nn.Sequential(
            nn.LayerNorm(2 * cfg.model_dim),
            nn.Linear(2 * cfg.model_dim, cfg.model_dim),
            nn.GELU(),
            nn.Linear(cfg.model_dim, cfg.model_dim),
        )
        self.support_modulation_scale = nn.Parameter(torch.tensor(0.1))
        self.planner_adaptive_refiner = (
            PlannerAdaptivePrimitiveRefiner(cfg, self.support_config)
            if self.support_config.planner_adaptive_refinement_layers > 0
            else None
        )
        self.planner_outcome_calibrator = (
            PlannerConditionedOutcomeCalibrator(cfg, self.support_config)
            if self.support_config.planner_outcome_calibration_enabled
            else None
        )
        self.planner_intervention_memory_encoder = (
            PlannerInterventionMemoryEncoder(
                cfg,
                self.support_config,
                dt_seconds=self.dynamics.dt_seconds,
            )
            if self.support_config.intervention_memory_layers > 0
            else None
        )
        self.planner_intervention_query_attention = (
            nn.MultiheadAttention(
                cfg.model_dim,
                cfg.num_heads,
                dropout=self.support_config.dropout,
                batch_first=True,
            )
            if self.planner_intervention_memory_encoder is not None
            and self.support_config.intervention_memory_query_attention
            else None
        )
        self.intervention_memory_fusion = (
            nn.Sequential(
                nn.LayerNorm(
                    (3 if self.support_config.intervention_memory_query_attention else 2)
                    * cfg.model_dim
                ),
                nn.Linear(
                    (3 if self.support_config.intervention_memory_query_attention else 2)
                    * cfg.model_dim,
                    cfg.model_dim,
                ),
                nn.GELU(),
                nn.Linear(cfg.model_dim, cfg.model_dim),
            )
            if self.planner_intervention_memory_encoder is not None
            else None
        )
        if self.intervention_memory_fusion is not None:
            final = cast(nn.Linear, self.intervention_memory_fusion[-1])
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
        self.learned_planner_response_decoder = (
            copy.deepcopy(self.response_decoder)
            if self.support_config.planner_family_response_experts >= 2
            else None
        )
        self.learned_planner_outcome_head = (
            copy.deepcopy(self.outcome_head)
            if self.support_config.planner_family_response_experts >= 2
            else None
        )
        self.interactive_planner_response_decoder = (
            SequentialPlannerResponseDecoder(
                cfg.response_config(), self.dynamics, closed_loop=True
            )
            if self.support_config.planner_family_response_experts == 3
            and self.support_config.interactive_response_closed_loop
            else copy.deepcopy(self.response_decoder)
            if self.support_config.planner_family_response_experts == 3
            else None
        )
        self.interactive_planner_outcome_head = (
            copy.deepcopy(self.outcome_head)
            if self.support_config.planner_family_response_experts == 3
            else None
        )
        self.learned_planner_primitive_flow = (
            copy.deepcopy(self.primitive_flow)
            if self.support_config.planner_family_flow_experts == 2
            else None
        )
        self.interactive_planner_primitive_flow = (
            copy.deepcopy(self.primitive_flow)
            if self.support_config.planner_family_flow_experts == 3
            else None
        )
        self.learned_planner_adaptive_refiner = (
            copy.deepcopy(self.planner_adaptive_refiner)
            if self.support_config.planner_family_refiner_experts >= 2
            else None
        )
        self.interactive_planner_adaptive_refiner = (
            copy.deepcopy(self.planner_adaptive_refiner)
            if self.support_config.planner_family_refiner_experts == 3
            else None
        )
        self.planner_flow_condition_adapter = (
            nn.Sequential(
                nn.LayerNorm(2 * cfg.model_dim),
                nn.Linear(2 * cfg.model_dim, cfg.model_dim),
                nn.GELU(),
                nn.Linear(cfg.model_dim, cfg.model_dim),
            )
            if self.support_config.planner_flow_condition_adapter_enabled
            else None
        )
        if self.planner_flow_condition_adapter is not None:
            final_adapter = cast(nn.Linear, self.planner_flow_condition_adapter[-1])
            nn.init.zeros_(final_adapter.weight)
            nn.init.zeros_(final_adapter.bias)
        self.planner_direction_transport = (
            PlannerDirectionTransportHead(cfg, self.support_config)
            if self.support_config.planner_direction_transport_enabled
            else None
        )
        self.planner_set_outcome_transformer = (
            PlannerCandidateSetOutcomeTransformer(cfg, self.support_config)
            if self.support_config.planner_set_outcome_transformer_enabled
            else None
        )
        self.actor_conditioned_query_response = (
            ActorConditionedQueryResponseTransformer(cfg, self.support_config)
            if self.support_config.actor_conditioned_query_response_enabled
            else None
        )
        nn.init.normal_(self.query_future_position, std=0.02)
        self.learned_planner_native_policy = (
            LearnedPlannerNativePolicy(
                model_dim=cfg.model_dim,
                num_heads=cfg.num_heads,
                feedforward_dim=cfg.feedforward_dim,
                layers=self.support_config.learned_planner_native_policy_layers,
                primitive_dim=cfg.primitive_dim,
                max_logit_residual=(
                    self.support_config.learned_planner_native_policy_max_logit_residual
                ),
                initial_std=self.support_config.learned_planner_native_policy_initial_std,
            )
            if self.support_config.learned_planner_native_policy_layers > 0
            else None
        )

    @property
    def planner_adaptive_refinement_enabled(self) -> bool:
        return self.planner_adaptive_refiner is not None

    @property
    def learned_planner_native_policy_enabled(self) -> bool:
        return self.learned_planner_native_policy is not None

    @property
    def planner_outcome_calibration_enabled(self) -> bool:
        return self.planner_outcome_calibrator is not None

    @property
    def planner_set_outcome_transformer_enabled(self) -> bool:
        return self.planner_set_outcome_transformer is not None

    @property
    def actor_conditioned_query_response_enabled(self) -> bool:
        return self.actor_conditioned_query_response is not None

    @property
    def physical_response_dynamics_enabled(self) -> bool:
        return self.config.physical_response_dynamics

    @property
    def intervention_memory_enabled(self) -> bool:
        return self.planner_intervention_memory_encoder is not None

    @property
    def planner_family_response_experts_enabled(self) -> bool:
        return self.learned_planner_response_decoder is not None

    @property
    def planner_family_flow_experts_enabled(self) -> bool:
        return self.support_config.planner_family_flow_experts > 1

    @property
    def planner_family_refiner_experts_enabled(self) -> bool:
        return self.learned_planner_adaptive_refiner is not None

    @property
    def planner_flow_condition_adapter_enabled(self) -> bool:
        return self.planner_flow_condition_adapter is not None

    @property
    def planner_direction_transport_enabled(self) -> bool:
        return self.planner_direction_transport is not None

    def _planner_family_route(self, context: AmortizedWorldContext) -> int:
        family = context.planner_family_id
        if family is None or family.shape != (context.batch_size,):
            raise ValueError(
                "planner-family experts require planner_family_id with shape [B]"
            )
        maximum_route = (
            2 if self.support_config.planner_family_response_experts == 3 else 1
        )
        if family.is_floating_point() or family.is_complex() or bool(
            ((family < 0) | (family > maximum_route)).any()
        ):
            raise ValueError(
                "planner family ids must be integer analytic=0, learned=1"
                + (", or interactive learned=2" if maximum_route == 2 else "")
            )
        if not bool((family == family[0]).all()):
            raise ValueError("one expert batch cannot mix planner families")
        return int(family[0].item())

    def _primitive_flow_module(
        self,
        context: AmortizedWorldContext,
    ) -> PrimitiveSetFlowVectorField:
        if not self.planner_family_flow_experts_enabled:
            return self.primitive_flow
        route = self._planner_family_route(context)
        if route == 0:
            return self.primitive_flow
        if route == 2:
            assert self.interactive_planner_primitive_flow is not None
            return self.interactive_planner_primitive_flow
        return (
            self.learned_planner_primitive_flow
            if self.learned_planner_primitive_flow is not None
            else self.primitive_flow
        )

    def condition_edges(
        self,
        context: AmortizedWorldContext,
        actor_indices: Tensor,
        direction_ids: Tensor,
        mechanism_ids: Tensor,
        contact_steps: Tensor,
        edge_mask: Tensor,
    ) -> Tensor:
        condition = super().condition_edges(
            context,
            actor_indices,
            direction_ids,
            mechanism_ids,
            contact_steps,
            edge_mask,
        )
        adapter = self.planner_flow_condition_adapter
        if adapter is None:
            return condition
        if (
            self.planner_family_flow_experts_enabled
            and self._planner_family_route(context) == 0
        ):
            return condition
        planner_token = context.planner_behavior_token
        if planner_token is None or planner_token.shape != (
            context.batch_size,
            self.config.model_dim,
        ):
            raise ValueError(
                "planner Flow condition adapter requires a planner behavior token"
            )
        planner_edges = planner_token[:, None].expand_as(condition)
        residual = self.support_config.planner_flow_condition_residual_cap * torch.tanh(
            adapter(torch.cat((condition, planner_edges), dim=-1))
        )
        return condition + residual

    def _planner_family_response_modules(
        self,
        context: AmortizedWorldContext,
    ) -> tuple[nn.Module, nn.Module]:
        if not self.planner_family_response_experts_enabled:
            return self.response_decoder, self.outcome_head
        if self._planner_family_route(context) == 0:
            return self.response_decoder, self.outcome_head
        if self._planner_family_route(context) == 2:
            assert self.interactive_planner_response_decoder is not None
            assert self.interactive_planner_outcome_head is not None
            return (
                self.interactive_planner_response_decoder,
                self.interactive_planner_outcome_head,
            )
        assert self.learned_planner_response_decoder is not None
        assert self.learned_planner_outcome_head is not None
        return (
            self.learned_planner_response_decoder,
            self.learned_planner_outcome_head,
        )

    def predict_responses(
        self,
        context: AmortizedWorldContext,
        portfolio: AmortizedContactPortfolio,
        *,
        actor_indices: Tensor,
        edge_mask: Tensor,
        freeze_decoder_parameters: bool = False,
        _response_decoder: nn.Module | None = None,
    ) -> dict[str, Tensor]:
        if _response_decoder is not None:
            raise ValueError("planner-family response decoder is selected internally")
        response_decoder, _outcome_head = self._planner_family_response_modules(context)
        return super().predict_responses(
            context,
            portfolio,
            actor_indices=actor_indices,
            edge_mask=edge_mask,
            freeze_decoder_parameters=freeze_decoder_parameters,
            _response_decoder=response_decoder,
        )

    def _planner_token_with_intervention_memory(
        self,
        planner_token: Tensor,
        *,
        query_world_token: Tensor | None,
        intervention_nominal_response: Tensor | None,
        intervention_attacker_trajectory: Tensor | None,
        intervention_attacked_response: Tensor | None,
        intervention_temporal_mask: Tensor | None,
        intervention_memory_mask: Tensor | None,
        intervention_world_tokens: Tensor | None,
        intervention_observed_outcomes: Tensor | None,
    ) -> Tensor:
        values = (
            intervention_nominal_response,
            intervention_attacker_trajectory,
            intervention_attacked_response,
            intervention_temporal_mask,
            intervention_memory_mask,
            intervention_world_tokens,
            intervention_observed_outcomes,
        )
        provided = tuple(value is not None for value in values)
        if not any(provided):
            return planner_token
        if not all(provided):
            raise ValueError("intervention memory must provide all seven tensors")
        if (
            self.planner_intervention_memory_encoder is None
            or self.intervention_memory_fusion is None
        ):
            raise ValueError("checkpoint does not enable planner intervention memory")
        assert intervention_nominal_response is not None
        assert intervention_attacker_trajectory is not None
        assert intervention_attacked_response is not None
        assert intervention_temporal_mask is not None
        assert intervention_memory_mask is not None
        assert intervention_world_tokens is not None
        assert intervention_observed_outcomes is not None
        memory_arguments = {
            "nominal_response": intervention_nominal_response,
            "attacker_trajectory": intervention_attacker_trajectory,
            "attacked_response": intervention_attacked_response,
            "temporal_mask": intervention_temporal_mask,
            "memory_mask": intervention_memory_mask,
            "world_tokens": intervention_world_tokens,
            "observed_outcomes": intervention_observed_outcomes,
        }
        fusion_inputs: tuple[Tensor, ...]
        if self.support_config.intervention_memory_query_attention:
            if query_world_token is None or query_world_token.shape != planner_token.shape:
                raise ValueError("query-aware intervention memory requires aligned world tokens")
            if self.planner_intervention_query_attention is None:
                raise ValueError("query-aware intervention attention is not initialized")
            memory_items, validated_mask = (
                self.planner_intervention_memory_encoder.encode_items(
                    **memory_arguments
                )
            )
            attended, _weights = self.planner_intervention_query_attention(
                (query_world_token + planner_token)[:, None],
                memory_items,
                memory_items,
                key_padding_mask=~validated_mask,
                need_weights=False,
            )
            memory_token = self.planner_intervention_memory_encoder.output_norm(
                attended[:, 0]
            )
            fusion_inputs = (planner_token, query_world_token, memory_token)
        else:
            memory_token = self.planner_intervention_memory_encoder(
                **memory_arguments
            )
            fusion_inputs = (planner_token, memory_token)
        if memory_token.shape != planner_token.shape:
            raise ValueError("intervention memory batch does not align with planner token")
        return planner_token + cast(
            Tensor,
            self.intervention_memory_fusion(
                torch.cat(fusion_inputs, dim=-1)
            ),
        )

    def predict_outcomes(
        self,
        context: AmortizedWorldContext,
        portfolio: AmortizedContactPortfolio,
        *,
        actor_indices: Tensor,
        edge_mask: Tensor,
        ego_size_m: Tensor,
        actor_size_m: Tensor,
        minimum_road_clearance_m: Tensor | None = None,
        precomputed_response: dict[str, Tensor] | None = None,
        _response_decoder: nn.Module | None = None,
        _outcome_head: nn.Module | None = None,
    ) -> dict[str, Tensor]:
        """Predict outcomes and optionally apply behavior-token calibration."""

        if _response_decoder is not None or _outcome_head is not None:
            raise ValueError("planner-family outcome modules are selected internally")
        response_decoder, outcome_head = self._planner_family_response_modules(context)

        predictions = super().predict_outcomes(
            context,
            portfolio,
            actor_indices=actor_indices,
            edge_mask=edge_mask,
            ego_size_m=ego_size_m,
            actor_size_m=actor_size_m,
            minimum_road_clearance_m=minimum_road_clearance_m,
            precomputed_response=precomputed_response,
            _response_decoder=response_decoder,
            _outcome_head=outcome_head,
        )
        if (
            self.planner_outcome_calibrator is not None
            and self.config.native_response_hypotheses == 1
        ):
            predictions = cast(
                dict[str, Tensor],
                self.planner_outcome_calibrator(
                    context,
                    portfolio,
                    predictions,
                    edge_mask,
                ),
            )
        if self.planner_direction_transport is not None and (
            not self.planner_family_response_experts_enabled
            or self._planner_family_route(context) != 0
        ):
            predictions = cast(
                dict[str, Tensor],
                self.planner_direction_transport(
                    context,
                    portfolio,
                    predictions,
                    edge_mask,
                ),
            )
        if self.planner_set_outcome_transformer is not None and (
            not self.planner_family_response_experts_enabled
            or self._planner_family_route(context) != 0
        ):
            predictions = cast(
                dict[str, Tensor],
                self.planner_set_outcome_transformer(
                    context,
                    portfolio,
                    predictions,
                    edge_mask,
                ),
            )
        return predictions

    def refine_contact_portfolio(
        self,
        context: AmortizedWorldContext,
        portfolio: AmortizedContactPortfolio,
        *,
        actor_indices: Tensor,
        direction_ids: Tensor,
        mechanism_ids: Tensor,
        contact_steps: Tensor,
        edge_mask: Tensor,
        ego_size_m: Tensor,
        actor_size_m: Tensor,
        decode_mask: Tensor | None = None,
    ) -> PlannerAdaptiveRefinementResult:
        """Apply one response-aware, bounded correction in primitive space.

        ``edge_mask`` defines the candidate set seen by attention. An optional
        ``decode_mask`` restricts differentiable physical decoding to edges
        with complete supervision; inference leaves it unset and decodes the
        whole generated set.
        """

        refiner = self.planner_adaptive_refiner
        response_decoder: nn.Module = self.response_decoder
        route = (
            self._planner_family_route(context)
            if self.planner_family_refiner_experts_enabled
            else 0
        )
        if self.support_config.planner_family_refiner_experts == 3 and route == 2:
            refiner = self.interactive_planner_adaptive_refiner
            response_decoder, _outcome_head = self._planner_family_response_modules(
                context
            )
        elif self.planner_family_refiner_experts_enabled and route != 0:
            refiner = self.learned_planner_adaptive_refiner
            response_decoder, _outcome_head = self._planner_family_response_modules(
                context
            )
        if refiner is None:
            return PlannerAdaptiveRefinementResult(
                portfolio=portfolio,
                parameter_logit_residual=torch.zeros_like(portfolio.parameters),
            )
        condition = self.condition_edges(
            context,
            actor_indices,
            direction_ids,
            mechanism_ids,
            contact_steps,
            edge_mask,
        )
        physical_decode_mask = edge_mask if decode_mask is None else decode_mask
        if (
            physical_decode_mask.shape != edge_mask.shape
            or physical_decode_mask.dtype != torch.bool
            or bool((physical_decode_mask & ~edge_mask).any())
        ):
            raise ValueError("decode mask must be a boolean subset of edge mask")
        active = torch.nonzero(edge_mask, as_tuple=False)
        b, k = active[:, 0], active[:, 1]
        actor = actor_indices[b, k]
        planner_probe, planner_probe_mask = _selected_actor_planner_probe(
            context, b, actor
        )
        response = response_decoder(
            self.response_conditions(context, actor_indices, condition)[b, k],
            planner_probe,
            portfolio.trajectories[b, k][:, None],
            planner_probe_mask[:, None],
            ego_anchor=context.ego_anchor[b],
            previous_longitudinal_acceleration_mps2=(
                context.ego_previous_longitudinal_acceleration_mps2[b]
            ),
            previous_lateral_acceleration_mps2=(
                context.ego_previous_lateral_acceleration_mps2[b]
            ),
            scene_speed_cap_mps=context.ego_scene_speed_cap_mps[b],
        )
        response_features = condition.new_zeros(condition.shape)
        predicted_response = portfolio.trajectories.new_zeros(
            portfolio.trajectories.shape
        )
        # Native response NLL owns the response model. Geometry supervision
        # cannot improve by changing response features instead of the attack.
        response_features[b, k] = response.interaction_features[:, 0].detach()
        if response.component_means is not None and response.component_logits is not None:
            active_index = torch.arange(
                response.component_means.shape[0],
                device=response.component_means.device,
            )
            map_component = response.component_logits[:, 0].argmax(dim=-1)
            map_response = response.component_means[
                active_index, 0, map_component
            ]
            predicted_response[b, k] = map_response.detach().to(
                predicted_response.dtype
            )
        else:
            predicted_response[b, k] = response.mean[:, 0].detach().to(
                predicted_response.dtype
            )
        nominal_response = context.planner_probe[:, None].expand(
            -1, portfolio.trajectories.shape[1], -1, -1
        )
        raw_residual, expert_weights = refiner.forward_with_routing(
            portfolio.parameters,
            condition,
            response_features,
            edge_mask,
            planner_behavior_token=context.planner_behavior_token,
            attacker_trajectory=portfolio.trajectories,
            predicted_response=predicted_response,
            nominal_response=nominal_response,
            contact_steps=contact_steps,
        )
        bounded_residual = (
            self.support_config.planner_adaptive_max_logit_residual
            * torch.tanh(raw_residual)
        )
        base_logit = torch.logit(
            portfolio.parameters.clamp(1.0e-4, 1.0 - 1.0e-4)
        )
        # Express the transformation as a delta from the same reparameterized
        # base.  This is exactly the input at zero residual (not merely close
        # after a sigmoid/logit round trip) while retaining its residual
        # gradient on the first optimization step.
        reparameterized_base = torch.sigmoid(base_logit)
        refined_parameters = torch.where(
            edge_mask[..., None],
            (
                portfolio.parameters
                + torch.sigmoid(base_logit + bounded_residual)
                - reparameterized_base
            ).clamp(0.0, 1.0),
            torch.zeros_like(portfolio.parameters),
        )
        trajectories, controls = decode_contact_motion_primitives(
            context,
            refined_parameters,
            actor_indices=actor_indices,
            direction_ids=direction_ids,
            mechanism_ids=mechanism_ids,
            contact_steps=contact_steps,
            edge_mask=physical_decode_mask,
            ego_size_m=ego_size_m,
            actor_size_m=actor_size_m,
            config=self.config,
            dynamics=self.dynamics,
        )
        return PlannerAdaptiveRefinementResult(
            portfolio=AmortizedContactPortfolio(
                parameters=refined_parameters,
                control_logits=controls,
                trajectories=trajectories,
                edge_condition=condition,
            ),
            parameter_logit_residual=bounded_residual,
            expert_weights=expert_weights,
            response_features=response_features,
        )

    def generate(
        self,
        context: AmortizedWorldContext,
        *,
        actor_indices: Tensor,
        direction_ids: Tensor,
        mechanism_ids: Tensor,
        contact_steps: Tensor,
        edge_mask: Tensor,
        ego_size_m: Tensor,
        actor_size_m: Tensor,
        steps: int | None = None,
        generator: torch.Generator | None = None,
        initial_noise: Tensor | None = None,
    ) -> AmortizedContactPortfolio:
        _base, refinement = self.generate_with_planner_adaptive_refinement(
            context,
            actor_indices=actor_indices,
            direction_ids=direction_ids,
            mechanism_ids=mechanism_ids,
            contact_steps=contact_steps,
            edge_mask=edge_mask,
            ego_size_m=ego_size_m,
            actor_size_m=actor_size_m,
            steps=steps,
            generator=generator,
            initial_noise=initial_noise,
        )
        return refinement.portfolio

    def generate_with_planner_adaptive_refinement(
        self,
        context: AmortizedWorldContext,
        *,
        actor_indices: Tensor,
        direction_ids: Tensor,
        mechanism_ids: Tensor,
        contact_steps: Tensor,
        edge_mask: Tensor,
        ego_size_m: Tensor,
        actor_size_m: Tensor,
        steps: int | None = None,
        generator: torch.Generator | None = None,
        initial_noise: Tensor | None = None,
    ) -> tuple[AmortizedContactPortfolio, PlannerAdaptiveRefinementResult]:
        """Generate once and expose the exact pre-refinement portfolio.

        Native on-policy acquisition needs both objects: the base parameters
        are the immutable model draw, while the refined portfolio is what the
        simulator executes.  Keeping both in one call prevents a second random
        draw from silently changing the set-attention context.
        """

        base, refinement, _step = self.generate_with_native_policy(
            context,
            actor_indices=actor_indices,
            direction_ids=direction_ids,
            mechanism_ids=mechanism_ids,
            contact_steps=contact_steps,
            edge_mask=edge_mask,
            ego_size_m=ego_size_m,
            actor_size_m=actor_size_m,
            steps=steps,
            generator=generator,
            initial_noise=initial_noise,
        )
        return base, refinement

    def generate_with_native_policy(
        self,
        context: AmortizedWorldContext,
        *,
        actor_indices: Tensor,
        direction_ids: Tensor,
        mechanism_ids: Tensor,
        contact_steps: Tensor,
        edge_mask: Tensor,
        ego_size_m: Tensor,
        actor_size_m: Tensor,
        steps: int | None = None,
        generator: torch.Generator | None = None,
        initial_noise: Tensor | None = None,
        policy_sample: bool = False,
        policy_generator: torch.Generator | None = None,
    ) -> tuple[
        AmortizedContactPortfolio,
        PlannerAdaptiveRefinementResult,
        NativePolicyStep | None,
    ]:
        """Flow draw, set refinement and the learned-route native policy.

        Deployment uses the deterministic policy mean.  Native on-policy
        acquisition samples the bounded Gaussian residual from a dedicated
        generator so the Flow latent stream is unchanged.
        """

        base = super().generate(
            context,
            actor_indices=actor_indices,
            direction_ids=direction_ids,
            mechanism_ids=mechanism_ids,
            contact_steps=contact_steps,
            edge_mask=edge_mask,
            ego_size_m=ego_size_m,
            actor_size_m=actor_size_m,
            steps=steps,
            generator=generator,
            initial_noise=initial_noise,
        )
        refinement = self.refine_contact_portfolio(
            context,
            base,
            actor_indices=actor_indices,
            direction_ids=direction_ids,
            mechanism_ids=mechanism_ids,
            contact_steps=contact_steps,
            edge_mask=edge_mask,
            ego_size_m=ego_size_m,
            actor_size_m=actor_size_m,
        )
        refinement, step = self.apply_learned_planner_native_policy(
            context,
            base,
            refinement,
            actor_indices=actor_indices,
            direction_ids=direction_ids,
            mechanism_ids=mechanism_ids,
            contact_steps=contact_steps,
            edge_mask=edge_mask,
            ego_size_m=ego_size_m,
            actor_size_m=actor_size_m,
            sample=policy_sample,
            generator=policy_generator,
        )
        return base, refinement, step

    def native_policy_inputs(
        self,
        context: AmortizedWorldContext,
        base: AmortizedContactPortfolio,
        refinement: PlannerAdaptiveRefinementResult,
        *,
        direction_ids: Tensor,
        mechanism_ids: Tensor,
        contact_steps: Tensor,
        edge_mask: Tensor,
    ) -> dict[str, Tensor]:
        """World, support, actor, direction and candidate-set policy inputs."""

        condition = refinement.portfolio.edge_condition.detach().float()
        response = (
            torch.zeros_like(condition)
            if refinement.response_features is None
            else refinement.response_features.detach().float()
        )
        planner = (
            condition.new_zeros((condition.shape[0], condition.shape[-1]))
            if context.planner_behavior_token is None
            else context.planner_behavior_token.detach().float()
        )
        return {
            "edge_condition": condition,
            "response_features": response,
            "planner_token": planner,
            "base_logits": primitive_logits(base.parameters.detach()),
            "refined_logits": primitive_logits(refinement.portfolio.parameters.detach()),
            "direction_ids": direction_ids.detach().long(),
            "mechanism_ids": mechanism_ids.detach().long(),
            "contact_fraction": contact_steps.detach().float() / float(self.config.horizon),
            "edge_mask": edge_mask.detach().bool(),
        }

    def apply_learned_planner_native_policy(
        self,
        context: AmortizedWorldContext,
        base: AmortizedContactPortfolio,
        refinement: PlannerAdaptiveRefinementResult,
        *,
        actor_indices: Tensor,
        direction_ids: Tensor,
        mechanism_ids: Tensor,
        contact_steps: Tensor,
        edge_mask: Tensor,
        ego_size_m: Tensor,
        actor_size_m: Tensor,
        sample: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[PlannerAdaptiveRefinementResult, NativePolicyStep | None]:
        """Apply the native-reward policy; the analytic route never evaluates it."""

        policy = self.learned_planner_native_policy
        if policy is None or self._planner_family_route(context) == 0:
            if sample:
                raise ValueError(
                    "stochastic native policy sampling requires a learned-planner route"
                )
            return refinement, None
        inputs = self.native_policy_inputs(
            context,
            base,
            refinement,
            direction_ids=direction_ids,
            mechanism_ids=mechanism_ids,
            contact_steps=contact_steps,
            edge_mask=edge_mask,
        )
        device_type = edge_mask.device.type
        mask = edge_mask[..., None]
        with torch.autocast(device_type=device_type, enabled=False):
            mean, log_std, value = policy(inputs)
            if sample:
                noise = torch.randn(
                    mean.shape,
                    generator=generator,
                    device=mean.device,
                    dtype=mean.dtype,
                )
                raw_action = mean + torch.exp(log_std) * noise
            else:
                raw_action = mean
            raw_action = torch.where(mask, raw_action, torch.zeros_like(raw_action))
            log_prob = torch.where(
                edge_mask,
                gaussian_log_prob(raw_action, mean, log_std),
                torch.zeros_like(value),
            )
            residual = torch.where(
                mask,
                bounded_logit_residual(raw_action, policy.max_logit_residual),
                torch.zeros_like(raw_action),
            )
        step = NativePolicyStep(
            inputs=inputs,
            raw_action=raw_action.detach(),
            log_prob=log_prob.detach(),
            value=value.detach(),
            mean=mean.detach(),
            log_std=log_std.detach(),
            logit_residual=residual.detach(),
            sampled=sample,
        )
        if not bool((residual != 0).any()):
            # Exact identity: an untrained branch cannot perturb decoding.
            return replace(refinement, native_policy_logit_residual=residual), step
        parameters = apply_primitive_logit_residual(
            refinement.portfolio.parameters, residual, edge_mask
        )
        with torch.autocast(device_type=device_type, enabled=False):
            trajectories, controls = decode_contact_motion_primitives(
                context,
                parameters,
                actor_indices=actor_indices,
                direction_ids=direction_ids,
                mechanism_ids=mechanism_ids,
                contact_steps=contact_steps,
                edge_mask=edge_mask,
                ego_size_m=ego_size_m.float(),
                actor_size_m=actor_size_m.float(),
                config=self.config,
                dynamics=self.dynamics,
            )
        return (
            replace(
                refinement,
                portfolio=AmortizedContactPortfolio(
                    parameters=parameters,
                    control_logits=controls,
                    trajectories=trajectories,
                    edge_condition=refinement.portfolio.edge_condition,
                ),
                native_policy_logit_residual=residual,
            ),
            step,
        )

    def _constant_velocity_context(
        self,
        query_world_inputs: dict[str, Tensor | None],
    ) -> tuple[AmortizedWorldContext, Tensor, Tensor, Tensor]:
        if "planner_probe" in query_world_inputs or "planner_probe_mask" in query_world_inputs:
            raise ValueError("support-conditioned queries cannot contain a planner probe")
        ego_history = query_world_inputs.get("ego_history")
        ego_history_mask = query_world_inputs.get("ego_history_mask")
        if not isinstance(ego_history, Tensor) or not isinstance(
            ego_history_mask, Tensor
        ):
            raise TypeError("query world lacks ego history or its mask")
        baseline = constant_velocity_query_baseline(
            ego_history,
            ego_history_mask,
            horizon=self.config.horizon,
            dt_seconds=self.dynamics.dt_seconds,
        )
        baseline_mask = torch.ones(
            baseline.shape[:-1], dtype=torch.bool, device=baseline.device
        )
        context = super().encode_world(
            **query_world_inputs,
            planner_probe=baseline,
            planner_probe_mask=baseline_mask,
        )
        anchor, previous_longitudinal, previous_lateral = (
            _last_observed_ego_controls(
                ego_history,
                ego_history_mask,
                dt_seconds=self.dynamics.dt_seconds,
            )
        )
        previous_longitudinal, previous_lateral = (
            project_g8_anchor_accelerations(
                anchor,
                previous_longitudinal,
                previous_lateral,
                config=self.dynamics,
            )
        )
        return context, anchor, previous_longitudinal, previous_lateral

    def encode_support_worlds(
        self,
        *,
        designated_actor_indices: Tensor | None = None,
        planner_family_id: int | None = None,
        **support_world_inputs: Tensor | None,
    ) -> Tensor:
        """Encode support contexts using no response from any query world."""

        context, _anchor, _previous_longitudinal, _previous_lateral = (
            self._constant_velocity_context(dict(support_world_inputs))
        )
        use_actor_conditioning = (
            self.actor_conditioned_query_response is not None
            and planner_family_id != 0
        )
        if use_actor_conditioning:
            if designated_actor_indices is None:
                raise ValueError(
                    "actor-conditioned support worlds require designated actors"
                )
            return self.actor_conditioned_query_response.designated_support_world_token(
                context, designated_actor_indices
            )
        return context.world_token

    def encode_world_and_response_from_support(
        self,
        *,
        support_planner_response: Tensor,
        support_planner_response_mask: Tensor,
        planner_support_mask: Tensor,
        support_world_tokens: Tensor,
        intervention_nominal_response: Tensor | None = None,
        intervention_attacker_trajectory: Tensor | None = None,
        intervention_attacked_response: Tensor | None = None,
        intervention_temporal_mask: Tensor | None = None,
        intervention_memory_mask: Tensor | None = None,
        intervention_world_tokens: Tensor | None = None,
        intervention_observed_outcomes: Tensor | None = None,
        query_designated_actor_indices: Tensor | None = None,
        query_planner_family_id: int | None = None,
        **query_world_inputs: Tensor | None,
    ) -> tuple[AmortizedWorldContext, Tensor]:
        """Predict a query response, then encode the shared Contact-Flow trunk."""

        preliminary, anchor, previous_longitudinal, previous_lateral = (
            self._constant_velocity_context(dict(query_world_inputs))
        )
        support_tokens, planner_token = self.planner_support_encoder.encode_supports(
            support_planner_response,
            support_planner_response_mask,
            planner_support_mask,
            support_world_tokens,
        )
        planner_token = self._planner_token_with_intervention_memory(
            planner_token,
            query_world_token=preliminary.world_token,
            intervention_nominal_response=intervention_nominal_response,
            intervention_attacker_trajectory=intervention_attacker_trajectory,
            intervention_attacked_response=intervention_attacked_response,
            intervention_temporal_mask=intervention_temporal_mask,
            intervention_memory_mask=intervention_memory_mask,
            intervention_world_tokens=intervention_world_tokens,
            intervention_observed_outcomes=intervention_observed_outcomes,
        )
        if planner_token.shape != preliminary.world_token.shape:
            raise ValueError("planner support batch does not align with query worlds")
        attended, _weights = self.query_to_support(
            preliminary.world_token[:, None],
            support_tokens,
            support_tokens,
            key_padding_mask=~planner_support_mask,
            need_weights=False,
        )
        query_token = self.query_response_fusion(
            torch.cat(
                (preliminary.world_token, attended[:, 0], planner_token),
                dim=-1,
            )
        )
        future_tokens = query_token[:, None] + self.query_future_position.to(
            dtype=query_token.dtype
        )
        decoded = self.query_planner_response_decoder(future_tokens)
        base_control_logits = self.query_planner_control_head(decoded)
        predicted_response = integrate_g8_control_logits(
            anchor,
            previous_longitudinal,
            previous_lateral,
            base_control_logits,
            config=self.dynamics,
        )
        actor_responses: Tensor | None = None
        actor_response_mask: Tensor | None = None
        use_actor_conditioning = (
            self.actor_conditioned_query_response is not None
            and query_planner_family_id != 0
        )
        if use_actor_conditioning:
            if query_designated_actor_indices is None:
                raise ValueError(
                    "actor-conditioned query response requires designated actors"
                )
            batch, actors = preliminary.actor_valid.shape
            if query_designated_actor_indices.shape != (batch,):
                raise ValueError(
                    "query designated actor indices must have shape [B]"
                )
            missing_actor = query_designated_actor_indices == -1
            if query_designated_actor_indices.is_floating_point() or bool(
                (
                    (query_designated_actor_indices < -1)
                    | (query_designated_actor_indices >= actors)
                ).any()
            ):
                raise ValueError("query designated actor index is invalid")
            rows = torch.arange(batch, device=anchor.device)
            safe_actor_indices = query_designated_actor_indices.clamp_min(0)
            if bool(
                (
                    ~missing_actor
                    & ~preliminary.actor_valid[rows, safe_actor_indices]
                ).any()
            ):
                raise ValueError("query designated actor is padded or invalid")
            actor_controls = self.actor_conditioned_query_response(
                preliminary, planner_token, base_control_logits
            )
            flat_response = integrate_g8_control_logits(
                anchor[:, None]
                .expand(-1, actors, -1)
                .reshape(batch * actors, 4),
                previous_longitudinal[:, None]
                .expand(-1, actors)
                .reshape(batch * actors),
                previous_lateral[:, None]
                .expand(-1, actors)
                .reshape(batch * actors),
                actor_controls.reshape(batch * actors, self.config.horizon, 2),
                config=self.dynamics,
            )
            actor_responses = flat_response.reshape(
                batch, actors, self.config.horizon, 4
            )
            actor_response_mask = preliminary.actor_valid[..., None].expand(
                -1, -1, self.config.horizon
            )
            designated_response = actor_responses[rows, safe_actor_indices]
            predicted_response = torch.where(
                missing_actor[:, None, None],
                predicted_response,
                designated_response,
            )
        predicted_mask = torch.ones(
            predicted_response.shape[:-1],
            dtype=torch.bool,
            device=predicted_response.device,
        )
        context = super().encode_world(
            **query_world_inputs,
            planner_probe=predicted_response,
            planner_probe_mask=predicted_mask,
        )
        context = self._modulate_context_with_support(context, planner_token)
        if actor_responses is not None:
            context = replace(
                context,
                actor_planner_probe=actor_responses,
                actor_planner_probe_mask=actor_response_mask,
            )
        return context, predicted_response

    def _modulate_context_with_support(
        self,
        context: AmortizedWorldContext,
        planner_token: Tensor,
    ) -> AmortizedWorldContext:
        """Inject one black-box planner token into generation/outcome context."""

        if planner_token.shape != context.world_token.shape:
            raise ValueError("planner support batch does not align with world context")
        scale = self.support_modulation_scale.to(dtype=context.world_token.dtype)
        world_delta = self.support_world_modulation(
            torch.cat((context.world_token, planner_token), dim=-1)
        )
        expanded_planner = planner_token[:, None].expand_as(context.actor_tokens)
        actor_delta = self.support_actor_modulation(
            torch.cat((context.actor_tokens, expanded_planner), dim=-1)
        )
        actor_tokens = context.actor_tokens + scale * actor_delta
        actor_tokens = torch.where(
            context.actor_valid[..., None],
            actor_tokens,
            torch.zeros_like(actor_tokens),
        )
        return replace(
            context,
            world_token=context.world_token + scale * world_delta,
            actor_tokens=actor_tokens,
            planner_behavior_token=planner_token,
        )

    def encode_world_with_exact_response_and_support(
        self,
        *,
        support_planner_response: Tensor,
        support_planner_response_mask: Tensor,
        planner_support_mask: Tensor,
        support_world_tokens: Tensor,
        planner_probe: Tensor,
        planner_probe_mask: Tensor,
        intervention_nominal_response: Tensor | None = None,
        intervention_attacker_trajectory: Tensor | None = None,
        intervention_attacked_response: Tensor | None = None,
        intervention_temporal_mask: Tensor | None = None,
        intervention_memory_mask: Tensor | None = None,
        intervention_world_tokens: Tensor | None = None,
        intervention_observed_outcomes: Tensor | None = None,
        **query_world_inputs: Tensor | None,
    ) -> AmortizedWorldContext:
        """Encode an exact query response without discarding planner identity.

        The exact nominal response supplies per-world dynamics.  The unordered
        support set supplies black-box planner identity.  Both condition the
        same Flow-generation and outcome context.
        """

        context = super().encode_world(
            **query_world_inputs,
            planner_probe=planner_probe,
            planner_probe_mask=planner_probe_mask,
        )
        _support_tokens, planner_token = self.planner_support_encoder.encode_supports(
            support_planner_response,
            support_planner_response_mask,
            planner_support_mask,
            support_world_tokens,
        )
        planner_token = self._planner_token_with_intervention_memory(
            planner_token,
            query_world_token=context.world_token,
            intervention_nominal_response=intervention_nominal_response,
            intervention_attacker_trajectory=intervention_attacker_trajectory,
            intervention_attacked_response=intervention_attacked_response,
            intervention_temporal_mask=intervention_temporal_mask,
            intervention_memory_mask=intervention_memory_mask,
            intervention_world_tokens=intervention_world_tokens,
            intervention_observed_outcomes=intervention_observed_outcomes,
        )
        return self._modulate_context_with_support(context, planner_token)

    def encode_world_from_support(
        self,
        *,
        support_planner_response: Tensor,
        support_planner_response_mask: Tensor,
        planner_support_mask: Tensor,
        support_world_tokens: Tensor,
        intervention_nominal_response: Tensor | None = None,
        intervention_attacker_trajectory: Tensor | None = None,
        intervention_attacked_response: Tensor | None = None,
        intervention_temporal_mask: Tensor | None = None,
        intervention_memory_mask: Tensor | None = None,
        intervention_world_tokens: Tensor | None = None,
        intervention_observed_outcomes: Tensor | None = None,
        query_designated_actor_indices: Tensor | None = None,
        query_planner_family_id: int | None = None,
        **query_world_inputs: Tensor | None,
    ) -> AmortizedWorldContext:
        """Encode a query world using supports, without a query planner rollout."""

        context, _predicted_response = self.encode_world_and_response_from_support(
            support_planner_response=support_planner_response,
            support_planner_response_mask=support_planner_response_mask,
            planner_support_mask=planner_support_mask,
            support_world_tokens=support_world_tokens,
            intervention_nominal_response=intervention_nominal_response,
            intervention_attacker_trajectory=intervention_attacker_trajectory,
            intervention_attacked_response=intervention_attacked_response,
            intervention_temporal_mask=intervention_temporal_mask,
            intervention_memory_mask=intervention_memory_mask,
            intervention_world_tokens=intervention_world_tokens,
            intervention_observed_outcomes=intervention_observed_outcomes,
            query_designated_actor_indices=query_designated_actor_indices,
            query_planner_family_id=query_planner_family_id,
            **query_world_inputs,
        )
        return context


def initialize_support_conditioned_from_v2(
    model: SupportConditionedContactFlowWorldModel,
    donor: AmortizedContactFlowWorldModel,
) -> dict[str, int | str]:
    """Warm-start every compatible v2 tensor without teacher supervision."""

    target = model.state_dict()
    source = donor.state_dict()
    incompatible = [
        name
        for name, value in source.items()
        if name not in target or target[name].shape != value.shape
    ]
    if incompatible:
        raise ValueError(f"v2 donor is incompatible with v3 base tensors: {incompatible}")
    for name, value in source.items():
        target[name] = value.detach().clone()
    model.load_state_dict(target, strict=True)
    return {
        "initialization_kind": "parameter_warm_start_not_teacher_distillation",
        "v2_tensors_copied": len(source),
        "support_conditioning_tensors_fresh": len(target) - len(source),
    }


def enable_planner_adaptive_refinement(
    model: SupportConditionedContactFlowWorldModel,
    *,
    layers: int = 2,
    maximum_logit_residual: float = 2.0,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | float | str]]:
    """Add an identity-initialized refiner while preserving every old tensor."""

    if model.planner_adaptive_refinement_enabled:
        raise ValueError("planner-adaptive refinement is already enabled")
    support_config = replace(
        model.support_config,
        planner_adaptive_refinement_layers=layers,
        planner_adaptive_max_logit_residual=maximum_logit_residual,
    )
    device = next(model.parameters()).device
    upgraded = SupportConditionedContactFlowWorldModel(
        model.config, model.dynamics, support_config
    ).to(device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    if incompatible.unexpected_keys or any(
        not name.startswith("planner_adaptive_refiner.")
        for name in incompatible.missing_keys
    ):
        raise ValueError("old model is not compatible with planner-adaptive refinement")
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": "identity_refiner_added_without_teacher_distillation",
        "copied_tensors": len(model.state_dict()),
        "new_refiner_tensors": len(incompatible.missing_keys),
        "refinement_layers": layers,
        "maximum_logit_residual": maximum_logit_residual,
    }


def enable_planner_temporal_interaction_refinement(
    model: SupportConditionedContactFlowWorldModel,
    *,
    layers: int = 2,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Add a causal time-level interaction Transformer to one existing refiner.

    The new temporal fusion ends in an exactly zero-initialized projection, so
    the migrated checkpoint initially produces the same trajectories as its
    parent.  Training uses native attack/response pairs; no teacher network or
    distilled target is introduced.
    """

    if not model.planner_adaptive_refinement_enabled:
        raise ValueError("temporal interaction requires an existing refiner")
    if model.support_config.planner_family_refiner_experts != 1:
        raise ValueError("temporal interaction donor must have one refiner route")
    if model.support_config.planner_interaction_refinement_layers > 0:
        raise ValueError("temporal interaction refinement is already enabled")
    if isinstance(layers, bool) or not isinstance(layers, int) or layers <= 0:
        raise ValueError("temporal interaction layer count must be positive")
    support_config = replace(
        model.support_config,
        planner_interaction_refinement_layers=layers,
    )
    upgraded = SupportConditionedContactFlowWorldModel(
        model.config, model.dynamics, support_config
    ).to(next(model.parameters()).device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    allowed = (
        "planner_adaptive_refiner.interaction_input_projection.",
        "planner_adaptive_refiner.interaction_position",
        "planner_adaptive_refiner.interaction_encoder.",
        "planner_adaptive_refiner.interaction_fusion.",
    )
    if incompatible.unexpected_keys or any(
        not name.startswith(allowed) for name in incompatible.missing_keys
    ):
        raise ValueError("refiner is incompatible with temporal interaction")
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": (
            "zero_delta_causal_interaction_transformer_not_distillation"
        ),
        "copied_tensors": len(model.state_dict()),
        "new_temporal_interaction_tensors": len(incompatible.missing_keys),
        "temporal_interaction_layers": layers,
    }


def enable_planner_directional_experts(
    model: SupportConditionedContactFlowWorldModel,
    *,
    experts: int = 4,
    router_temperature: float = 1.0,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | float | str]]:
    """Add zero-output soft-routed experts while preserving the inherited refiner."""

    if not model.planner_adaptive_refinement_enabled:
        raise ValueError("directional experts require an existing adaptive refiner")
    if isinstance(experts, bool) or not isinstance(experts, int) or experts < 2:
        raise ValueError("directional expert count must be at least two")
    if model.support_config.planner_adaptive_experts != 1:
        raise ValueError("planner directional experts are already enabled")
    if not math.isfinite(router_temperature) or router_temperature <= 0.0:
        raise ValueError("router temperature must be finite and positive")
    support_config = replace(
        model.support_config,
        planner_adaptive_experts=experts,
        planner_adaptive_router_temperature=router_temperature,
    )
    device = next(model.parameters()).device
    upgraded = SupportConditionedContactFlowWorldModel(
        model.config, model.dynamics, support_config
    ).to(device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    allowed_prefixes = (
        "planner_adaptive_refiner.expert_outputs.",
        "planner_adaptive_refiner.router.",
    )
    if incompatible.unexpected_keys or any(
        not name.startswith(allowed_prefixes) for name in incompatible.missing_keys
    ):
        raise ValueError("adaptive refiner is not compatible with directional experts")
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": (
            "zero_delta_planner_conditioned_directional_experts_not_distillation"
        ),
        "copied_tensors": len(model.state_dict()),
        "new_expert_router_tensors": len(incompatible.missing_keys),
        "experts": experts,
        "router_temperature": router_temperature,
    }


def enable_planner_outcome_calibration(
    model: SupportConditionedContactFlowWorldModel,
    *,
    maximum_logit_residual: float = 4.0,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | float | str]]:
    """Add a zero-delta behavior-conditioned native outcome calibrator."""

    if model.planner_outcome_calibration_enabled:
        raise ValueError("planner outcome calibration is already enabled")
    if not math.isfinite(maximum_logit_residual) or maximum_logit_residual <= 0.0:
        raise ValueError("outcome calibration residual bound must be finite and positive")
    support_config = replace(
        model.support_config,
        planner_outcome_calibration_enabled=True,
        planner_outcome_calibration_max_logit_residual=maximum_logit_residual,
    )
    device = next(model.parameters()).device
    upgraded = SupportConditionedContactFlowWorldModel(
        model.config, model.dynamics, support_config
    ).to(device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    if incompatible.unexpected_keys or any(
        not name.startswith("planner_outcome_calibrator.")
        for name in incompatible.missing_keys
    ):
        raise ValueError("old model is not compatible with outcome calibration")
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": (
            "zero_delta_behavior_conditioned_outcome_calibrator_not_distillation"
        ),
        "copied_tensors": len(model.state_dict()),
        "new_calibrator_tensors": len(incompatible.missing_keys),
        "maximum_logit_residual": maximum_logit_residual,
    }


def enable_planner_flow_condition_adapter(
    model: SupportConditionedContactFlowWorldModel,
    *,
    maximum_condition_residual: float = 0.5,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | float | str]]:
    """Add a zero-delta planner-behavior adapter to the Flow condition.

    The adapter consumes the continuous support-set behavior token, not a
    planner identity.  Its final layer is zero initialized, so migration is
    exactly function preserving until native multi-planner training updates it.
    """

    if model.planner_flow_condition_adapter_enabled:
        raise ValueError("planner Flow condition adapter is already enabled")
    if (
        not math.isfinite(maximum_condition_residual)
        or maximum_condition_residual <= 0.0
    ):
        raise ValueError("Flow condition residual cap must be finite and positive")
    support_config = replace(
        model.support_config,
        planner_flow_condition_adapter_enabled=True,
        planner_flow_condition_residual_cap=maximum_condition_residual,
    )
    upgraded = SupportConditionedContactFlowWorldModel(
        model.config, model.dynamics, support_config
    ).to(next(model.parameters()).device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    expected_missing = {
        name
        for name in upgraded.state_dict()
        if name.startswith("planner_flow_condition_adapter.")
    }
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != expected_missing:
        raise ValueError("model is incompatible with the Flow condition adapter")
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": (
            "zero_delta_continuous_planner_behavior_flow_condition_adapter"
        ),
        "copied_tensors": len(model.state_dict()),
        "new_adapter_tensors": len(expected_missing),
        "maximum_condition_residual": maximum_condition_residual,
    }


def enable_planner_direction_transport(
    model: SupportConditionedContactFlowWorldModel,
    *,
    maximum_logit_residual: float = 6.0,
    transformer_layers: int = 1,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | float | str]]:
    """Add a zero-delta candidate-set Transformer direction transport head."""

    if model.planner_direction_transport_enabled:
        raise ValueError("planner direction transport is already enabled")
    if not math.isfinite(maximum_logit_residual) or maximum_logit_residual <= 0.0:
        raise ValueError("direction transport residual bound must be finite and positive")
    if (
        isinstance(transformer_layers, bool)
        or not isinstance(transformer_layers, int)
        or transformer_layers <= 0
    ):
        raise ValueError("direction transport requires positive Transformer layers")
    support_config = replace(
        model.support_config,
        planner_direction_transport_enabled=True,
        planner_direction_transport_max_logit_residual=maximum_logit_residual,
        planner_direction_transport_layers=transformer_layers,
    )
    upgraded = SupportConditionedContactFlowWorldModel(
        model.config,
        model.dynamics,
        support_config,
    ).to(next(model.parameters()).device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    expected_missing = {
        name
        for name in upgraded.state_dict()
        if name.startswith("planner_direction_transport.")
    }
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != expected_missing:
        raise ValueError("model is incompatible with planner direction transport")
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": (
            "zero_delta_planner_conditioned_native_direction_transport"
        ),
        "copied_tensors": len(model.state_dict()),
        "new_transport_tensors": len(expected_missing),
        "maximum_logit_residual": maximum_logit_residual,
        "transformer_layers": transformer_layers,
        "architecture": "support_to_candidate_set_transformer_bounded_8x8",
    }


def enable_planner_set_outcome_transformer(
    model: SupportConditionedContactFlowWorldModel,
    *,
    maximum_logit_residual: float = 4.0,
    transformer_layers: int = 2,
    include_flow_primitive_coordinates: bool = True,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | float | str]]:
    """Add a zero-delta planner-conditioned candidate-set outcome head."""
    if model.planner_set_outcome_transformer_enabled:
        raise ValueError("planner set-outcome Transformer is already enabled")
    if not math.isfinite(maximum_logit_residual) or maximum_logit_residual <= 0.0:
        raise ValueError("set-outcome residual bound must be finite and positive")
    if (
        isinstance(transformer_layers, bool)
        or not isinstance(transformer_layers, int)
        or transformer_layers <= 0
    ):
        raise ValueError("set-outcome Transformer requires positive layers")
    if not isinstance(include_flow_primitive_coordinates, bool):
        raise TypeError("set-outcome primitive-coordinate flag must be boolean")
    support_config = replace(
        model.support_config,
        planner_set_outcome_transformer_enabled=True,
        planner_set_outcome_transformer_layers=transformer_layers,
        planner_set_outcome_max_logit_residual=maximum_logit_residual,
        planner_set_outcome_primitive_features=include_flow_primitive_coordinates,
    )
    upgraded = SupportConditionedContactFlowWorldModel(
        model.config, model.dynamics, support_config
    ).to(next(model.parameters()).device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    expected_missing = {
        name
        for name in upgraded.state_dict()
        if name.startswith("planner_set_outcome_transformer.")
    }
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != expected_missing:
        raise ValueError("model is incompatible with set-outcome Transformer")
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": (
            "zero_delta_planner_conditioned_candidate_set_outcome_transformer"
        ),
        "copied_tensors": len(model.state_dict()),
        "new_transformer_tensors": len(expected_missing),
        "maximum_logit_residual": maximum_logit_residual,
        "transformer_layers": transformer_layers,
        "architecture": (
            "support_flow_primitive_candidate_set_transformer_bounded_outcomes"
            if include_flow_primitive_coordinates
            else "support_plus_candidate_set_transformer_bounded_outcomes"
        ),
    }


def enable_actor_conditioned_query_response(
    model: SupportConditionedContactFlowWorldModel,
    *,
    transformer_layers: int = 2,
    maximum_control_residual: float = 3.0,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | float | str]]:
    """Add an actor-role-conditioned query-response Transformer.

    This is the learned-planner branch: the same fixed world is encoded once,
    but every candidate actor receives the nominal ego response corresponding
    to that actor being designated in the planner observation.  It does not
    add a second generator or a distilled student model.
    """

    if model.actor_conditioned_query_response_enabled:
        raise ValueError("actor-conditioned query response is already enabled")
    if (
        isinstance(transformer_layers, bool)
        or not isinstance(transformer_layers, int)
        or transformer_layers <= 0
    ):
        raise ValueError("actor-conditioned query response needs positive layers")
    if not math.isfinite(maximum_control_residual) or maximum_control_residual <= 0.0:
        raise ValueError("actor-conditioned control residual must be finite and positive")
    support_config = replace(
        model.support_config,
        actor_conditioned_query_response_enabled=True,
        actor_conditioned_query_response_layers=transformer_layers,
        actor_conditioned_query_max_control_residual=maximum_control_residual,
    )
    upgraded = SupportConditionedContactFlowWorldModel(
        model.config, model.dynamics, support_config
    ).to(next(model.parameters()).device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    expected_missing = {
        name
        for name in upgraded.state_dict()
        if name.startswith("actor_conditioned_query_response.")
    }
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != expected_missing:
        raise ValueError("model is incompatible with actor-conditioned query response")
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": (
            "zero_delta_actor_role_conditioned_query_response_transformer"
        ),
        "copied_tensors": len(model.state_dict()),
        "new_transformer_tensors": len(expected_missing),
        "transformer_layers": transformer_layers,
        "maximum_control_residual": maximum_control_residual,
        "architecture": "planner_world_actor_set_transformer_per_actor_nominal_response",
    }


def enable_learned_planner_flow_expert(
    model: SupportConditionedContactFlowWorldModel,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Fork only the Flow field used by learned planners.

    The world/map encoder, support encoder and analytic IDM path remain shared
    and byte-identical.  Routing uses the planner family declared before any
    attack is generated; it never reads an attacked outcome.
    """

    if model.support_config.planner_family_response_experts < 2:
        raise ValueError(
            "learned Flow expert requires an existing learned response branch"
        )
    if model.planner_family_flow_experts_enabled:
        raise ValueError("learned planner Flow expert is already enabled")
    support_config = replace(
        model.support_config,
        planner_family_flow_experts=2,
    )
    upgraded = SupportConditionedContactFlowWorldModel(
        model.config, model.dynamics, support_config
    ).to(next(model.parameters()).device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    expected_missing = {
        name
        for name in upgraded.state_dict()
        if name.startswith("learned_planner_primitive_flow.")
    }
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != expected_missing:
        raise ValueError("model is incompatible with a learned planner Flow expert")
    assert upgraded.learned_planner_primitive_flow is not None
    upgraded.learned_planner_primitive_flow.load_state_dict(
        model.primitive_flow.state_dict(), strict=True
    )
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": "copied_flow_then_learned_planner_only_optimization",
        "copied_shared_tensors": len(model.state_dict()),
        "learned_flow_tensors": len(expected_missing),
        "shared_world_encoder_copies": 1,
        "analytic_flow_preserved": 1,
        "attacked_outcomes_used_for_routing": 0,
    }


def enable_learned_planner_native_policy(
    model: SupportConditionedContactFlowWorldModel,
    *,
    layers: int = 2,
    max_logit_residual: float = 1.5,
    initial_std: float = 0.35,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Add the native-reward on-policy generator branch as an exact identity.

    Every existing tensor is copied unchanged.  The zero-initialized mean,
    log-std and critic heads make deterministic deployment identical to the
    source checkpoint before the first native-reward update.
    """

    if model.learned_planner_native_policy_enabled:
        raise ValueError("learned-planner native policy is already enabled")
    if not model.planner_family_response_experts_enabled:
        raise ValueError("native policy requires a separate learned-planner route")
    support_config = replace(
        model.support_config,
        learned_planner_native_policy_layers=layers,
        learned_planner_native_policy_max_logit_residual=max_logit_residual,
        learned_planner_native_policy_initial_std=initial_std,
    )
    upgraded = SupportConditionedContactFlowWorldModel(
        model.config, model.dynamics, support_config
    ).to(next(model.parameters()).device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    expected_missing = {
        name
        for name in upgraded.state_dict()
        if name.startswith("learned_planner_native_policy.")
    }
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != expected_missing:
        raise ValueError("model is incompatible with the learned-planner native policy")
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": "zero_mean_actor_critic_exact_identity_not_distillation",
        "copied_shared_tensors": len(model.state_dict()),
        "native_policy_tensors": len(expected_missing),
        "analytic_route_evaluates_policy": 0,
        "native_reward_is_only_policy_training_signal": 1,
    }


def enable_planner_family_response_experts(
    analytic_model: SupportConditionedContactFlowWorldModel,
    learned_model: SupportConditionedContactFlowWorldModel,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Merge two compatible heads behind an attack-independent family route.

    The Flow generator, encoders, support adapters and analytic head are copied
    from ``analytic_model``.  Only the learned planner response and outcome
    heads come from ``learned_model``.  Both source models must therefore be
    identical outside those heads; this prevents the artifact from silently
    becoming an ensemble of two generators.
    """

    if analytic_model.planner_family_response_experts_enabled:
        raise ValueError("analytic model already has planner-family experts")
    if learned_model.planner_family_response_experts_enabled:
        raise ValueError("learned model already has planner-family experts")
    if (
        analytic_model.config != learned_model.config
        or analytic_model.dynamics != learned_model.dynamics
        or analytic_model.support_config != learned_model.support_config
    ):
        raise ValueError("planner-family expert sources have incompatible architectures")
    allowed = ("response_decoder.", "outcome_head.")
    analytic_state = analytic_model.state_dict()
    learned_state = learned_model.state_dict()
    mismatched_shared = [
        name
        for name, value in analytic_state.items()
        if not name.startswith(allowed) and not torch.equal(value, learned_state[name])
    ]
    if mismatched_shared:
        raise ValueError(
            "planner-family expert sources differ outside response heads: "
            + ", ".join(mismatched_shared[:5])
        )
    support_config = replace(
        analytic_model.support_config,
        planner_family_response_experts=2,
    )
    device = next(analytic_model.parameters()).device
    upgraded = SupportConditionedContactFlowWorldModel(
        analytic_model.config,
        analytic_model.dynamics,
        support_config,
    ).to(device)
    incompatible = upgraded.load_state_dict(analytic_state, strict=False)
    expected_missing = {
        name
        for name in upgraded.state_dict()
        if name.startswith(
            ("learned_planner_response_decoder.", "learned_planner_outcome_head.")
        )
    }
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != expected_missing:
        raise ValueError("unexpected planner-family expert migration state")
    assert upgraded.learned_planner_response_decoder is not None
    assert upgraded.learned_planner_outcome_head is not None
    upgraded.learned_planner_response_decoder.load_state_dict(
        learned_model.response_decoder.state_dict(), strict=True
    )
    upgraded.learned_planner_outcome_head.load_state_dict(
        learned_model.outcome_head.state_dict(), strict=True
    )
    upgraded.train(analytic_model.training)
    return upgraded, {
        "initialization_kind": (
            "shared_generator_dual_planner_family_response_heads_not_ensemble"
        ),
        "shared_tensors_verified_equal": len(analytic_state)
        - sum(name.startswith(allowed) for name in analytic_state),
        "analytic_head_tensors": sum(name.startswith(allowed) for name in analytic_state),
        "learned_head_tensors": len(expected_missing),
    }


def enable_planner_family_flow_response_experts(
    analytic_model: SupportConditionedContactFlowWorldModel,
    learned_model: SupportConditionedContactFlowWorldModel,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Share world encoding while routing Flow and response by planner family.

    IDM and other declared analytic planners retain the complete analytic Flow
    and prediction path.  Learned planners use a separately trained Flow and
    prediction path, but not a second world/map encoder or support adapter.
    The route is the declared planner family and is available before attack
    generation; attacked outcomes never participate in it.
    """

    if (
        analytic_model.planner_family_response_experts_enabled
        or analytic_model.planner_family_flow_experts_enabled
    ):
        raise ValueError("analytic model already has planner-family experts")
    if (
        learned_model.planner_family_response_experts_enabled
        or learned_model.planner_family_flow_experts_enabled
    ):
        raise ValueError("learned model already has planner-family experts")
    learned_shared_config = replace(
        learned_model.support_config,
        planner_flow_condition_adapter_enabled=(
            analytic_model.support_config.planner_flow_condition_adapter_enabled
        ),
        planner_flow_condition_residual_cap=(
            analytic_model.support_config.planner_flow_condition_residual_cap
        ),
    )
    if (
        analytic_model.config != learned_model.config
        or analytic_model.dynamics != learned_model.dynamics
        or analytic_model.support_config != learned_shared_config
    ):
        raise ValueError("planner-family expert sources have incompatible architectures")
    routed_prefixes = ("primitive_flow.", "response_decoder.", "outcome_head.")
    analytic_state = analytic_model.state_dict()
    learned_state = learned_model.state_dict()
    mismatched_shared = [
        name
        for name, value in analytic_state.items()
        if not name.startswith(routed_prefixes)
        and not torch.equal(value, learned_state[name])
    ]
    if mismatched_shared:
        raise ValueError(
            "planner-family expert sources differ outside routed modules: "
            + ", ".join(mismatched_shared[:5])
        )
    support_config = replace(
        analytic_model.support_config,
        planner_family_response_experts=2,
        planner_family_flow_experts=2,
        planner_flow_condition_adapter_enabled=(
            learned_model.support_config.planner_flow_condition_adapter_enabled
        ),
        planner_flow_condition_residual_cap=(
            learned_model.support_config.planner_flow_condition_residual_cap
        ),
    )
    device = next(analytic_model.parameters()).device
    upgraded = SupportConditionedContactFlowWorldModel(
        analytic_model.config,
        analytic_model.dynamics,
        support_config,
    ).to(device)
    incompatible = upgraded.load_state_dict(analytic_state, strict=False)
    learned_prefixes = (
        "learned_planner_primitive_flow.",
        "learned_planner_response_decoder.",
        "learned_planner_outcome_head.",
        "planner_flow_condition_adapter.",
    )
    expected_missing = {
        name for name in upgraded.state_dict() if name.startswith(learned_prefixes)
    }
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != expected_missing:
        raise ValueError("unexpected planner-family Flow migration state")
    assert upgraded.learned_planner_primitive_flow is not None
    assert upgraded.learned_planner_response_decoder is not None
    assert upgraded.learned_planner_outcome_head is not None
    upgraded.learned_planner_primitive_flow.load_state_dict(
        learned_model.primitive_flow.state_dict(), strict=True
    )
    upgraded.learned_planner_response_decoder.load_state_dict(
        learned_model.response_decoder.state_dict(), strict=True
    )
    upgraded.learned_planner_outcome_head.load_state_dict(
        learned_model.outcome_head.state_dict(), strict=True
    )
    if learned_model.planner_flow_condition_adapter_enabled:
        assert upgraded.planner_flow_condition_adapter is not None
        assert learned_model.planner_flow_condition_adapter is not None
        upgraded.planner_flow_condition_adapter.load_state_dict(
            learned_model.planner_flow_condition_adapter.state_dict(), strict=True
        )
    upgraded.train(analytic_model.training)
    return upgraded, {
        "initialization_kind": (
            "shared_world_encoder_dual_planner_family_flow_and_response_branches"
        ),
        "shared_tensors_verified_equal": len(analytic_state)
        - sum(name.startswith(routed_prefixes) for name in analytic_state),
        "analytic_routed_tensors": sum(
            name.startswith(routed_prefixes) for name in analytic_state
        ),
        "learned_routed_tensors": len(expected_missing),
        "shared_world_encoder_copies": 1,
        "attacked_outcomes_used_for_routing": 0,
    }


def enable_planner_family_refiner_response_experts(
    analytic_model: SupportConditionedContactFlowWorldModel,
    learned_model: SupportConditionedContactFlowWorldModel,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Route response and set-level refinement while sharing one Flow/world trunk.

    The analytic branch is preserved exactly. Learned planners receive their
    own response/outcome heads and planner-behavior-routed physical refiner,
    while both branches retain one shared world/map encoder and one shared
    Flow generator. The declared planner family is known before generation;
    attacked outcomes never select a branch.
    """

    if (
        analytic_model.planner_family_response_experts_enabled
        or analytic_model.planner_family_flow_experts_enabled
        or analytic_model.planner_family_refiner_experts_enabled
    ):
        raise ValueError("analytic model already has planner-family experts")
    if (
        learned_model.planner_family_response_experts_enabled
        or learned_model.planner_family_flow_experts_enabled
        or learned_model.planner_family_refiner_experts_enabled
    ):
        raise ValueError("learned model already has planner-family experts")
    if not analytic_model.planner_adaptive_refinement_enabled:
        raise ValueError("planner-family refiner route requires an existing refiner")
    learned_shared_config = replace(
        learned_model.support_config,
        planner_direction_transport_enabled=(
            analytic_model.support_config.planner_direction_transport_enabled
        ),
        planner_direction_transport_max_logit_residual=(
            analytic_model.support_config.planner_direction_transport_max_logit_residual
        ),
        planner_direction_transport_layers=(
            analytic_model.support_config.planner_direction_transport_layers
        ),
    )
    if (
        analytic_model.config != learned_model.config
        or analytic_model.dynamics != learned_model.dynamics
        or analytic_model.support_config != learned_shared_config
    ):
        raise ValueError("planner-family expert sources have incompatible architectures")
    routed_prefixes = (
        "response_decoder.",
        "outcome_head.",
        "planner_adaptive_refiner.",
    )
    analytic_state = analytic_model.state_dict()
    learned_state = learned_model.state_dict()
    mismatched_shared = [
        name
        for name, value in analytic_state.items()
        if not name.startswith(routed_prefixes)
        and not torch.equal(value, learned_state[name])
    ]
    if mismatched_shared:
        raise ValueError(
            "planner-family expert sources differ outside routed modules: "
            + ", ".join(mismatched_shared[:5])
        )
    support_config = replace(
        analytic_model.support_config,
        planner_family_response_experts=2,
        planner_family_refiner_experts=2,
        planner_direction_transport_enabled=(
            learned_model.support_config.planner_direction_transport_enabled
        ),
        planner_direction_transport_max_logit_residual=(
            learned_model.support_config.planner_direction_transport_max_logit_residual
        ),
        planner_direction_transport_layers=(
            learned_model.support_config.planner_direction_transport_layers
        ),
    )
    device = next(analytic_model.parameters()).device
    upgraded = SupportConditionedContactFlowWorldModel(
        analytic_model.config,
        analytic_model.dynamics,
        support_config,
    ).to(device)
    incompatible = upgraded.load_state_dict(analytic_state, strict=False)
    learned_prefixes = (
        "learned_planner_response_decoder.",
        "learned_planner_outcome_head.",
        "learned_planner_adaptive_refiner.",
        "planner_direction_transport.",
    )
    expected_missing = {
        name for name in upgraded.state_dict() if name.startswith(learned_prefixes)
    }
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != expected_missing:
        raise ValueError("unexpected planner-family refiner migration state")
    assert upgraded.learned_planner_response_decoder is not None
    assert upgraded.learned_planner_outcome_head is not None
    assert upgraded.learned_planner_adaptive_refiner is not None
    assert learned_model.planner_adaptive_refiner is not None
    upgraded.learned_planner_response_decoder.load_state_dict(
        learned_model.response_decoder.state_dict(), strict=True
    )
    upgraded.learned_planner_outcome_head.load_state_dict(
        learned_model.outcome_head.state_dict(), strict=True
    )
    upgraded.learned_planner_adaptive_refiner.load_state_dict(
        learned_model.planner_adaptive_refiner.state_dict(), strict=True
    )
    if learned_model.planner_direction_transport_enabled:
        assert upgraded.planner_direction_transport is not None
        assert learned_model.planner_direction_transport is not None
        upgraded.planner_direction_transport.load_state_dict(
            learned_model.planner_direction_transport.state_dict(), strict=True
        )
    upgraded.train(analytic_model.training)
    return upgraded, {
        "initialization_kind": (
            "shared_world_flow_dual_planner_family_refiner_response_branches"
        ),
        "shared_tensors_verified_equal": len(analytic_state)
        - sum(name.startswith(routed_prefixes) for name in analytic_state),
        "analytic_routed_tensors": sum(
            name.startswith(routed_prefixes) for name in analytic_state
        ),
        "learned_routed_tensors": len(expected_missing),
        "shared_world_encoder_copies": 1,
        "shared_flow_generator_copies": 1,
        "attacked_outcomes_used_for_routing": 0,
    }


def enable_behavior_routed_interactive_response_expert(
    base_model: SupportConditionedContactFlowWorldModel,
    interactive_model: SupportConditionedContactFlowWorldModel,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Add one interactive learned-planner response Transformer to a dual model.

    ``base_model`` already owns the analytic and general learned response paths,
    their shared world/Flow trunk, and the learned physical refiner.  Only the
    response decoder and outcome head are imported from ``interactive_model``.
    Runtime routing must be determined from nominal planner supports before any
    attacked outcome is observed.
    """

    if base_model.support_config.planner_family_response_experts != 2:
        raise ValueError("interactive response migration requires a dual base model")
    if interactive_model.planner_family_response_experts_enabled:
        raise ValueError("interactive response donor must be a single-route model")
    normalized_base_support = replace(
        base_model.support_config,
        planner_family_response_experts=1,
        planner_family_refiner_experts=1,
    )
    normalized_interactive_config = replace(
        interactive_model.config,
        closed_loop_response=base_model.config.closed_loop_response,
    )
    if (
        base_model.config != normalized_interactive_config
        or base_model.dynamics != interactive_model.dynamics
        or normalized_base_support != interactive_model.support_config
    ):
        raise ValueError("interactive response donor has an incompatible architecture")
    support_config = replace(
        base_model.support_config,
        planner_family_response_experts=3,
        interactive_response_closed_loop=(
            interactive_model.config.closed_loop_response
            and not base_model.config.closed_loop_response
        ),
    )
    device = next(base_model.parameters()).device
    upgraded = SupportConditionedContactFlowWorldModel(
        base_model.config,
        base_model.dynamics,
        support_config,
    ).to(device)
    incompatible = upgraded.load_state_dict(base_model.state_dict(), strict=False)
    interactive_prefixes = (
        "interactive_planner_response_decoder.",
        "interactive_planner_outcome_head.",
    )
    expected_missing = {
        name
        for name in upgraded.state_dict()
        if name.startswith(interactive_prefixes)
    }
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != expected_missing:
        raise ValueError("unexpected interactive response migration state")
    assert upgraded.interactive_planner_response_decoder is not None
    assert upgraded.interactive_planner_outcome_head is not None
    upgraded.interactive_planner_response_decoder.load_state_dict(
        interactive_model.response_decoder.state_dict(), strict=True
    )
    upgraded.interactive_planner_outcome_head.load_state_dict(
        interactive_model.outcome_head.state_dict(), strict=True
    )
    upgraded.train(base_model.training)
    return upgraded, {
        "initialization_kind": (
            "shared_world_flow_behavior_routed_interactive_response_transformer"
        ),
        "base_tensors_copied": len(base_model.state_dict()),
        "interactive_response_tensors": len(expected_missing),
        "shared_world_encoder_copies": 1,
        "shared_flow_generator_copies": 1,
        "interactive_response_closed_loop": str(
            support_config.interactive_response_closed_loop
        ).lower(),
        "attacked_outcomes_used_for_routing": 0,
    }


def enable_behavior_routed_interactive_refiner_expert(
    base_model: SupportConditionedContactFlowWorldModel,
    interactive_model: SupportConditionedContactFlowWorldModel,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Attach a temporal Game-like refiner without changing other planners.

    The base owns analytic, general-learned and interactive response routes.
    The donor owns one causal temporal refiner trained only on the interactive
    learned planner.  Runtime routing remains a function of nominal support
    motion observed before attack generation.
    """

    if (
        base_model.support_config.planner_family_response_experts != 3
        or base_model.support_config.planner_family_refiner_experts != 2
        or base_model.support_config.planner_interaction_refinement_layers != 0
    ):
        raise ValueError(
            "interactive refiner migration requires a three-response/two-refiner base"
        )
    if (
        interactive_model.support_config.planner_family_response_experts != 1
        or interactive_model.support_config.planner_family_refiner_experts != 1
        or interactive_model.support_config.planner_interaction_refinement_layers <= 0
    ):
        raise ValueError(
            "interactive refiner donor must have one temporally enhanced route"
        )
    donor_refiner = interactive_model.planner_adaptive_refiner
    if donor_refiner is None:
        raise ValueError("interactive refiner donor has no adaptive refiner")
    normalized_base_support = replace(
        base_model.support_config,
        planner_family_response_experts=1,
        planner_family_refiner_experts=1,
        planner_interaction_refinement_layers=(
            interactive_model.support_config.planner_interaction_refinement_layers
        ),
    )
    if (
        base_model.config != interactive_model.config
        or base_model.dynamics != interactive_model.dynamics
        or normalized_base_support != interactive_model.support_config
    ):
        raise ValueError("interactive temporal refiner donor is incompatible")
    support_config = replace(
        base_model.support_config,
        planner_family_refiner_experts=3,
        planner_interaction_refinement_layers=(
            interactive_model.support_config.planner_interaction_refinement_layers
        ),
    )
    upgraded = SupportConditionedContactFlowWorldModel(
        base_model.config, base_model.dynamics, support_config
    ).to(next(base_model.parameters()).device)
    incompatible = upgraded.load_state_dict(base_model.state_dict(), strict=False)
    temporal_fragments = (
        ".interaction_input_projection.",
        ".interaction_position",
        ".interaction_encoder.",
        ".interaction_fusion.",
    )
    expected_missing = {
        name
        for name in upgraded.state_dict()
        if name.startswith("interactive_planner_adaptive_refiner.")
        or any(fragment in name for fragment in temporal_fragments)
    }
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != expected_missing:
        raise ValueError("unexpected interactive temporal-refiner migration state")
    assert upgraded.interactive_planner_adaptive_refiner is not None
    upgraded.interactive_planner_adaptive_refiner.load_state_dict(
        donor_refiner.state_dict(), strict=True
    )
    # The donor's response branch was frozen while the temporal refiner was
    # trained.  Bind the exact paired tensors instead of relying on that fact.
    assert upgraded.interactive_planner_response_decoder is not None
    assert upgraded.interactive_planner_outcome_head is not None
    upgraded.interactive_planner_response_decoder.load_state_dict(
        interactive_model.response_decoder.state_dict(), strict=True
    )
    upgraded.interactive_planner_outcome_head.load_state_dict(
        interactive_model.outcome_head.state_dict(), strict=True
    )
    upgraded.train(base_model.training)
    return upgraded, {
        "initialization_kind": (
            "behavior_routed_causal_temporal_then_candidate_set_transformer"
        ),
        "base_tensors_copied": len(base_model.state_dict()),
        "interactive_refiner_tensors": len(donor_refiner.state_dict()),
        "temporal_interaction_layers": (
            support_config.planner_interaction_refinement_layers
        ),
        "shared_world_map_encoder_copies": 1,
        "shared_flow_generator_copies": 1,
        "attacked_outcomes_used_for_routing": 0,
    }


def enable_behavior_routed_interactive_flow_response_expert(
    base_model: SupportConditionedContactFlowWorldModel,
    interactive_model: SupportConditionedContactFlowWorldModel,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Add Game-like Flow and response Transformers without changing other routes.

    The analytic and general learned planners continue to share the base Flow.
    Only the nominal-support route ``2`` uses the donor Flow and response path.
    The world/map encoder and learned set refiner remain single shared modules.
    """

    if (
        base_model.support_config.planner_family_response_experts != 2
        or base_model.support_config.planner_family_flow_experts != 1
    ):
        raise ValueError(
            "interactive Flow migration requires a dual-response shared-Flow base"
        )
    if (
        interactive_model.planner_family_response_experts_enabled
        or interactive_model.planner_family_flow_experts_enabled
    ):
        raise ValueError("interactive Flow donor must be a single-route model")
    normalized_base_support = replace(
        base_model.support_config,
        planner_family_response_experts=1,
        planner_family_refiner_experts=1,
    )
    if (
        base_model.config != interactive_model.config
        or base_model.dynamics != interactive_model.dynamics
        or normalized_base_support != interactive_model.support_config
    ):
        raise ValueError("interactive Flow donor has an incompatible architecture")
    support_config = replace(
        base_model.support_config,
        planner_family_response_experts=3,
        planner_family_flow_experts=3,
    )
    device = next(base_model.parameters()).device
    upgraded = SupportConditionedContactFlowWorldModel(
        base_model.config,
        base_model.dynamics,
        support_config,
    ).to(device)
    incompatible = upgraded.load_state_dict(base_model.state_dict(), strict=False)
    interactive_prefixes = (
        "interactive_planner_primitive_flow.",
        "interactive_planner_response_decoder.",
        "interactive_planner_outcome_head.",
    )
    expected_missing = {
        name
        for name in upgraded.state_dict()
        if name.startswith(interactive_prefixes)
    }
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != expected_missing:
        raise ValueError("unexpected interactive Flow-response migration state")
    assert upgraded.interactive_planner_primitive_flow is not None
    assert upgraded.interactive_planner_response_decoder is not None
    assert upgraded.interactive_planner_outcome_head is not None
    upgraded.interactive_planner_primitive_flow.load_state_dict(
        interactive_model.primitive_flow.state_dict(), strict=True
    )
    upgraded.interactive_planner_response_decoder.load_state_dict(
        interactive_model.response_decoder.state_dict(), strict=True
    )
    upgraded.interactive_planner_outcome_head.load_state_dict(
        interactive_model.outcome_head.state_dict(), strict=True
    )
    upgraded.train(base_model.training)
    return upgraded, {
        "initialization_kind": (
            "shared_world_behavior_routed_interactive_flow_response_transformers"
        ),
        "base_tensors_copied": len(base_model.state_dict()),
        "interactive_flow_response_tensors": len(expected_missing),
        "shared_world_encoder_copies": 1,
        "shared_flow_for_analytic_and_general_learned": 1,
        "interactive_flow_copies": 1,
        "attacked_outcomes_used_for_routing": 0,
    }


def enable_planner_intervention_memory(
    model: SupportConditionedContactFlowWorldModel,
    *,
    temporal_layers: int = 2,
    set_layers: int = 2,
    query_aware: bool = False,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Add causal execution memory while preserving the inherited function.

    The fusion output is initialized to zero, so a checkpoint with no observed
    interventions is bitwise-equivalent at the planner-token boundary.  This is
    an architecture migration trained from native executions, not distillation.
    """

    if model.intervention_memory_enabled:
        raise ValueError("planner intervention memory is already enabled")
    for value in (temporal_layers, set_layers):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("intervention-memory layer counts must be positive")
    support_config = replace(
        model.support_config,
        intervention_memory_layers=temporal_layers,
        intervention_memory_set_layers=set_layers,
        intervention_memory_query_attention=query_aware,
    )
    upgraded = SupportConditionedContactFlowWorldModel(
        model.config, model.dynamics, support_config
    ).to(next(model.parameters()).device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    prefixes = (
        "planner_intervention_memory_encoder.",
        "planner_intervention_query_attention.",
        "intervention_memory_fusion.",
    )
    if incompatible.unexpected_keys or any(
        not key.startswith(prefixes) for key in incompatible.missing_keys
    ):
        raise ValueError("initializer is incompatible with intervention memory")
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": "zero_delta_causal_native_intervention_memory",
        "copied_tensors": len(model.state_dict()),
        "new_tensors": len(incompatible.missing_keys),
        "temporal_layers": temporal_layers,
        "set_layers": set_layers,
        "query_aware": str(query_aware).lower(),
    }


def enable_physical_response_dynamics(
    model: SupportConditionedContactFlowWorldModel,
    *,
    maximum_control_logit_residual: float = 2.0,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | float | str]]:
    """Upgrade response poses to a hard-dynamics, control-residual rollout.

    Every inherited tensor is copied.  The old state-residual response remains
    the behavioral prior and is converted to controls; only the new bounded
    control correction is freshly initialized at zero.  This is warm-started
    architecture migration, not teacher/student distillation.
    """

    if model.physical_response_dynamics_enabled:
        raise ValueError("physical response dynamics is already enabled")
    if (
        not math.isfinite(maximum_control_logit_residual)
        or maximum_control_logit_residual <= 0.0
    ):
        raise ValueError("control-logit residual bound must be finite and positive")
    config = replace(
        model.config,
        physical_response_dynamics=True,
        response_control_logit_residual_cap=maximum_control_logit_residual,
    )
    device = next(model.parameters()).device
    upgraded = SupportConditionedContactFlowWorldModel(
        config, model.dynamics, model.support_config
    ).to(device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    if incompatible.unexpected_keys or any(
        not name.startswith("response_decoder.control_residual.")
        for name in incompatible.missing_keys
    ):
        raise ValueError("old model is not compatible with physical response dynamics")
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": (
            "inherited_response_prior_projected_through_hard_dynamics_not_distillation"
        ),
        "copied_tensors": len(model.state_dict()),
        "new_control_residual_tensors": len(incompatible.missing_keys),
        "maximum_control_logit_residual": maximum_control_logit_residual,
    }


def enable_native_response_dynamics(
    model: SupportConditionedContactFlowWorldModel,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Add identity-initialized native transition memory, retaining every old tensor."""
    if model.config.native_response_dynamics or model.physical_response_dynamics_enabled:
        raise ValueError("native response migration requires an unprojected state-response model")
    upgraded = SupportConditionedContactFlowWorldModel(
        replace(model.config, native_response_dynamics=True),
        model.dynamics,
        model.support_config,
    ).to(next(model.parameters()).device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    if incompatible.unexpected_keys or any(
        not key.startswith("response_decoder.native_transition.")
        for key in incompatible.missing_keys
    ):
        raise ValueError("initializer is incompatible with native response transition memory")
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": "native_transition_memory_zero_innovation_prior_preserved",
        "copied_tensors": len(model.state_dict()),
        "new_native_transition_tensors": len(incompatible.missing_keys),
    }


def enable_native_response_mixture(
    model: SupportConditionedContactFlowWorldModel, *, hypotheses: int = 4,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Upgrade one native response to trajectory-coherent hypotheses and joint events."""
    if not model.config.native_response_dynamics or model.config.native_response_hypotheses != 1:
        raise ValueError("response mixture migration requires a single native-response initializer")
    if isinstance(hypotheses, bool) or not 2 <= hypotheses <= 8:
        raise ValueError("response mixture requires 2..8 hypotheses")
    upgraded = SupportConditionedContactFlowWorldModel(
        replace(model.config, native_response_hypotheses=hypotheses),
        model.dynamics, model.support_config,
    ).to(next(model.parameters()).device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    prefixes = ("response_decoder.native_transition.modal_", "outcome_head.joint_contact.")
    if incompatible.unexpected_keys or any(not key.startswith(prefixes) for key in incompatible.missing_keys):
        raise ValueError("incompatible native response mixture initializer")
    upgraded.train(model.training)
    return upgraded, {"initialization_kind": "native_response_mixture_joint_first_contact",
                      "copied_tensors": len(model.state_dict()),
                      "new_tensors": len(incompatible.missing_keys), "hypotheses": hypotheses}


def enable_sequential_response(
    model: SupportConditionedContactFlowWorldModel,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Replace (not stack onto) the response branch; keep Flow/world/game weights.

    Old response tensors and the pooled-feature first-event head are deliberately
    reinitialized. This is a new architecture trial, not an identity migration.
    """
    if model.config.sequential_response or model.config.native_response_hypotheses < 2:
        raise ValueError("sequential migration requires an old native mixture")
    upgraded = SupportConditionedContactFlowWorldModel(
        replace(model.config, sequential_response=True), model.dynamics, model.support_config,
    ).to(next(model.parameters()).device)
    replaced = ("response_decoder.", "outcome_head.joint_contact.")
    inherited = {k: v for k, v in model.state_dict().items() if not k.startswith(replaced)}
    incompatible = upgraded.load_state_dict(inherited, strict=False)
    if incompatible.unexpected_keys or any(not k.startswith(replaced) for k in incompatible.missing_keys):
        raise ValueError("unexpected tensor changes in sequential response migration")
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": "replace_response_with_nonanticipatory_native_innovations",
        "copied_tensors": len(inherited), "new_response_event_tensors": len(incompatible.missing_keys),
        "removed_response_event_tensors": len(model.state_dict()) - len(inherited),
        "response_condition": "fixed_world_actor_support_without_generation_goals",
    }


def enable_closed_loop_response(
    model: SupportConditionedContactFlowWorldModel,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Reuse v34 weights while interleaving mode-specific state and memory updates."""
    if not model.config.sequential_response or model.config.closed_loop_response:
        raise ValueError("closed-loop migration requires a sequential response initializer")
    upgraded = SupportConditionedContactFlowWorldModel(
        replace(model.config, closed_loop_response=True), model.dynamics, model.support_config,
    ).to(next(model.parameters()).device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    expected = ["response_decoder.native_transition.state_input.weight"]
    if incompatible.unexpected_keys or incompatible.missing_keys != expected:
        raise ValueError("closed-loop initializer changed unexpected tensors")
    upgraded.train(model.training)
    return upgraded, {
        "initialization_kind": "interleaved_native_state_memory_with_zero_initial_state_input",
        "copied_tensors": len(model.state_dict()), "new_tensors": 1,
        "mode_state_feedback": "predicted_ego_not_teacher_forced",
    }


def enable_geometry_anchored_direction(
    model: SupportConditionedContactFlowWorldModel,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Replace unconstrained direction logits with geometry-centered precision.

    Preserve the shared event trunk and learned hazard, discard eight free
    categorical direction rows, and initialize one circular precision row to 0.
    This is a changed direction law, not functional identity of the parent.
    """
    if model.config.geometry_anchored_direction or model.config.native_response_hypotheses < 2:
        raise ValueError("direction migration requires an unconstrained joint mixture")
    upgraded = SupportConditionedContactFlowWorldModel(
        replace(model.config, geometry_anchored_direction=True), model.dynamics, model.support_config,
    ).to(next(model.parameters()).device)
    state = model.state_dict()
    prefix = 'outcome_head.joint_contact.event_residual.3.'
    for suffix in ('weight', 'bias'):
        old = state[prefix + suffix]
        new = old.new_zeros((2, *old.shape[1:]))
        new[0] = old[0]
        state[prefix + suffix] = new
    upgraded.load_state_dict(state, strict=True)
    return upgraded, {'initialization_kind': 'geometry_centered_direction_precision_inherited_hazard',
        'fully_copied_tensors': len(state) - 2, 'resized_output_tensors': 2,
        'discarded_free_direction_rows': 8, 'new_precision_rows': 1}


def enable_learned_event_precision(
    model: SupportConditionedContactFlowWorldModel,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, int | str]]:
    """Expand the joint head with unit-initialized conditional hazard precision."""
    if model.config.learned_event_precision or not model.config.geometry_anchored_direction:
        raise ValueError("event precision migration requires the geometry-anchored parent")
    upgraded = SupportConditionedContactFlowWorldModel(
        replace(model.config, learned_event_precision=True), model.dynamics, model.support_config,
    ).to(next(model.parameters()).device)
    state = model.state_dict()
    prefix = 'outcome_head.joint_contact.event_residual.3.'
    for suffix in ('weight', 'bias'):
        old = state[prefix + suffix]
        if old.shape[0] != 2:
            raise ValueError('unexpected parent event head shape')
        new = old.new_zeros((3, *old.shape[1:]))
        new[:2] = old
        state[prefix + suffix] = new
    upgraded.load_state_dict(state, strict=True)
    upgraded.train(model.training)
    return upgraded, {'initialization_kind': 'unit_conditional_hazard_precision_function_preserving',
        'fully_copied_tensors': len(state) - 2, 'resized_output_tensors': 2, 'new_precision_rows': 1}


def support_conditioned_checkpoint_payload(
    model: SupportConditionedContactFlowWorldModel,
    *,
    training_summary: dict[str, Any],
    initialized_from: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a development checkpoint with the zero-query-probe contract."""

    return {
        "schema": SUPPORT_CONDITIONED_CONTACT_FLOW_SCHEMA,
        "model_config": asdict(model.config),
        "dynamics_config": asdict(model.dynamics),
        "planner_support_config": asdict(model.support_config),
        "model_state_dict": model.state_dict(),
        "representation": {
            "real_query_planner_probes_per_support_screening_model_input": 0,
            "exact_query_response_supported_for_attack_generation": True,
            "planner_support_set_is_unordered": True,
            "planner_supports_are_real_attack_independent_nominal_responses": True,
            "planner_support_responses_are_paired_with_support_worlds": True,
            "query_response": (
                "support_world_response_cross_attention_then_bounded_control_rollout"
            ),
            "query_baseline": "deterministic_constant_velocity_internal_only",
            "query_planner_response_is_supervised_but_not_an_input": True,
            "actor_representation": "permutation_equivariant_multi_actor_set",
            "flow_variable": "five_dimensional_directional_contact_coordinates",
            "source_motion_primitive_fields": list(MOTION_PRIMITIVE_FIELDS),
            "flow_coordinate_fields": list(CONTACT_MANIFOLD_COORDINATE_FIELDS),
            "one_network_for_generation_response_outcome_and_game": True,
            "physical_response_dynamics_enabled": (
                model.physical_response_dynamics_enabled
            ),
            "native_response_dynamics_enabled": model.config.native_response_dynamics,
            "native_response_hypotheses": model.config.native_response_hypotheses,
            "sequential_response": model.config.sequential_response,
            "closed_loop_response": model.config.closed_loop_response,
            "interactive_response_closed_loop": (
                model.support_config.interactive_response_closed_loop
            ),
            "geometry_anchored_direction": model.config.geometry_anchored_direction,
            "learned_event_precision": model.config.learned_event_precision,
            "joint_first_contact_distribution": model.config.native_response_hypotheses > 1,
            "legacy_outcome_calibration_applied": (
                model.planner_outcome_calibration_enabled and model.config.native_response_hypotheses == 1
            ),
            "response_mean_representation": (
                "closed_loop_native_state_memory_hypothesis_events"
                if model.config.closed_loop_response
                else "nonanticipatory_native_mixture_time_local_events"
                if model.config.sequential_response
                else "native_trajectory_mixture_joint_first_contact"
                if model.config.native_response_hypotheses > 1
                else "native_se2_log_speed_transition_memory"
                if model.config.native_response_dynamics
                else "inherited_response_prior_plus_bounded_control_residual_hard_dynamics_rollout"
                if model.physical_response_dynamics_enabled
                else "independent_state_residual"
            ),
            "planner_adaptive_response_refinement": (
                model.planner_adaptive_refinement_enabled
            ),
            "planner_adaptive_directional_experts": (
                model.support_config.planner_adaptive_experts
            ),
            "planner_interaction_refinement_layers": (
                model.support_config.planner_interaction_refinement_layers
            ),
            "planner_interaction_refinement_architecture": (
                "causal_temporal_interaction_transformer_then_candidate_set_transformer"
                if model.support_config.planner_interaction_refinement_layers > 0
                else "pooled_response_candidate_set_transformer"
            ),
            "planner_outcome_calibration_enabled": (
                model.planner_outcome_calibration_enabled
            ),
            "planner_outcome_calibration_max_logit_residual": (
                model.support_config.planner_outcome_calibration_max_logit_residual
            ),
            "planner_intervention_memory_enabled": (
                model.intervention_memory_enabled
            ),
            "planner_intervention_memory_is_causal": (
                model.intervention_memory_enabled
            ),
            "planner_intervention_memory_uses_only_completed_native_executions": (
                model.intervention_memory_enabled
            ),
            "planner_intervention_memory_query_attention": (
                model.support_config.intervention_memory_query_attention
            ),
            "planner_family_response_experts": (
                model.support_config.planner_family_response_experts
            ),
            "planner_family_flow_experts": (
                model.support_config.planner_family_flow_experts
            ),
            "planner_family_refiner_experts": (
                model.support_config.planner_family_refiner_experts
            ),
            "planner_flow_condition_adapter_enabled": (
                model.planner_flow_condition_adapter_enabled
            ),
            "planner_flow_condition_residual_cap": (
                model.support_config.planner_flow_condition_residual_cap
            ),
            "planner_direction_transport_enabled": (
                model.planner_direction_transport_enabled
            ),
            "planner_direction_transport_max_logit_residual": (
                model.support_config.planner_direction_transport_max_logit_residual
            ),
            "planner_direction_transport_layers": (
                model.support_config.planner_direction_transport_layers
            ),
            "planner_direction_transport_architecture": (
                "support_to_candidate_set_transformer_bounded_8x8"
                if model.support_config.planner_direction_transport_layers > 0
                else "legacy_support_linear_bounded_8x8"
            ),
            "planner_set_outcome_transformer_enabled": (
                model.planner_set_outcome_transformer_enabled
            ),
            "planner_set_outcome_transformer_layers": (
                model.support_config.planner_set_outcome_transformer_layers
            ),
            "planner_set_outcome_max_logit_residual": (
                model.support_config.planner_set_outcome_max_logit_residual
            ),
            "planner_set_outcome_primitive_features": (
                model.support_config.planner_set_outcome_primitive_features
            ),
            "planner_set_outcome_architecture": (
                "support_flow_primitive_candidate_set_transformer_bounded_outcomes"
                if model.support_config.planner_set_outcome_primitive_features
                else "support_plus_candidate_set_transformer_bounded_outcomes"
                if model.planner_set_outcome_transformer_enabled
                else "disabled"
            ),
            "actor_conditioned_query_response_enabled": (
                model.actor_conditioned_query_response_enabled
            ),
            "actor_conditioned_query_response_layers": (
                model.support_config.actor_conditioned_query_response_layers
            ),
            "actor_conditioned_query_max_control_residual": (
                model.support_config.actor_conditioned_query_max_control_residual
            ),
            "actor_conditioned_query_response_architecture": (
                "planner_world_actor_set_transformer_per_actor_nominal_response"
                if model.actor_conditioned_query_response_enabled
                else "disabled"
            ),
            "learned_planner_native_policy_enabled": (
                model.learned_planner_native_policy_enabled
            ),
            "learned_planner_native_policy_layers": (
                model.support_config.learned_planner_native_policy_layers
            ),
            "learned_planner_native_policy_max_logit_residual": (
                model.support_config.learned_planner_native_policy_max_logit_residual
            ),
            "learned_planner_native_policy_architecture": (
                NATIVE_POLICY_ARCHITECTURE
                if model.learned_planner_native_policy_enabled
                else "disabled"
            ),
            "learned_planner_native_policy_training_signal": (
                NATIVE_POLICY_TRAINING_SIGNAL
                if model.learned_planner_native_policy_enabled
                else "disabled"
            ),
            "planner_family_route_is_attack_independent": (
                model.planner_family_response_experts_enabled
                or model.planner_family_flow_experts_enabled
                or model.planner_family_refiner_experts_enabled
            ),
        },
        "taxonomy": {
            "collision_directions": list(G8_CONTACT_DIRECTIONS),
            "attack_mechanisms": ["cut-in", "hard-brake"],
        },
        "training_summary": dict(training_summary),
        "initialized_from": initialized_from,
        "native_simulator_is_discovery_authority": True,
        "predictions_used_as_native_labels": False,
        "validation_split_accessed": False,
        "sealed_test_accessed": False,
        "scientific_claims_allowed": False,
    }


def load_support_conditioned_contact_checkpoint(
    path: str | Path,
    device: torch.device | str,
) -> tuple[SupportConditionedContactFlowWorldModel, dict[str, Any]]:
    """Strictly load a support-conditioned development checkpoint."""

    source = Path(path).expanduser().resolve(strict=True)
    payload = torch.load(source, map_location=device, weights_only=False)
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != SUPPORT_CONDITIONED_CONTACT_FLOW_SCHEMA
    ):
        raise ValueError("not a support-conditioned Contact Flow checkpoint")
    if any(
        payload.get(name) is not False
        for name in (
            "predictions_used_as_native_labels",
            "validation_split_accessed",
            "sealed_test_accessed",
            "scientific_claims_allowed",
        )
    ):
        raise ValueError("support-conditioned checkpoint violates development boundary")
    representation = payload.get("representation", {})
    support_config_values = cast(dict[str, Any], payload["planner_support_config"])
    refinement_enabled = (
        int(support_config_values.get("planner_adaptive_refinement_layers", 0)) > 0
    )
    interaction_refinement_layers = int(
        support_config_values.get("planner_interaction_refinement_layers", 0)
    )
    calibration_enabled = bool(
        support_config_values.get("planner_outcome_calibration_enabled", False)
    )
    intervention_memory_enabled = (
        int(support_config_values.get("intervention_memory_layers", 0)) > 0
    )
    intervention_query_attention = bool(
        support_config_values.get("intervention_memory_query_attention", False)
    )
    interactive_response_closed_loop = bool(
        support_config_values.get("interactive_response_closed_loop", False)
    )
    planner_family_response_experts = int(
        support_config_values.get("planner_family_response_experts", 1)
    )
    planner_family_flow_experts = int(
        support_config_values.get("planner_family_flow_experts", 1)
    )
    planner_family_refiner_experts = int(
        support_config_values.get("planner_family_refiner_experts", 1)
    )
    planner_flow_condition_adapter_enabled = bool(
        support_config_values.get("planner_flow_condition_adapter_enabled", False)
    )
    planner_direction_transport_enabled = bool(
        support_config_values.get("planner_direction_transport_enabled", False)
    )
    planner_direction_transport_layers = int(
        support_config_values.get("planner_direction_transport_layers", 0)
    )
    planner_direction_transport_architecture = (
        "support_to_candidate_set_transformer_bounded_8x8"
        if planner_direction_transport_layers > 0
        else "legacy_support_linear_bounded_8x8"
    )
    planner_set_outcome_enabled = bool(
        support_config_values.get("planner_set_outcome_transformer_enabled", False)
    )
    planner_set_outcome_layers = int(
        support_config_values.get("planner_set_outcome_transformer_layers", 0)
    )
    planner_set_outcome_primitive_features = bool(
        support_config_values.get("planner_set_outcome_primitive_features", False)
    )
    actor_conditioned_query_enabled = bool(
        support_config_values.get("actor_conditioned_query_response_enabled", False)
    )
    actor_conditioned_query_layers = int(
        support_config_values.get("actor_conditioned_query_response_layers", 0)
    )
    native_policy_layers = int(
        support_config_values.get("learned_planner_native_policy_layers", 0)
    )
    model_config_values = cast(dict[str, Any], payload["model_config"])
    physical_response_enabled = bool(
        model_config_values.get("physical_response_dynamics", False)
    )
    native_response_enabled = bool(model_config_values.get("native_response_dynamics", False))
    if (
        representation.get(
            "real_query_planner_probes_per_support_screening_model_input"
        )
        != 0
        or representation.get(
            "exact_query_response_supported_for_attack_generation"
        )
        is not True
        or representation.get("one_network_for_generation_response_outcome_and_game")
        is not True
        or representation.get(
            "planner_support_responses_are_paired_with_support_worlds"
        )
        is not True
        or representation.get("source_motion_primitive_fields")
        != list(MOTION_PRIMITIVE_FIELDS)
        or representation.get("flow_coordinate_fields")
        != list(CONTACT_MANIFOLD_COORDINATE_FIELDS)
        or bool(representation.get("physical_response_dynamics_enabled", False))
        != physical_response_enabled
        or bool(representation.get("native_response_dynamics_enabled", False))
        != native_response_enabled
        or (
            native_response_enabled
            and representation.get("response_mean_representation")
            != ("closed_loop_native_state_memory_hypothesis_events"
                if model_config_values.get("closed_loop_response", False)
                else "nonanticipatory_native_mixture_time_local_events"
                if model_config_values.get("sequential_response", False)
                else "native_trajectory_mixture_joint_first_contact"
                if model_config_values.get("native_response_hypotheses", 1) > 1
                else "native_se2_log_speed_transition_memory")
        )
        or representation.get("native_response_hypotheses", 1) != model_config_values.get("native_response_hypotheses", 1)
        or representation.get("sequential_response", False) != model_config_values.get("sequential_response", False)
        or representation.get("closed_loop_response", False) != model_config_values.get("closed_loop_response", False)
        or bool(representation.get("interactive_response_closed_loop", False))
        != interactive_response_closed_loop
        or representation.get("geometry_anchored_direction", False) != model_config_values.get("geometry_anchored_direction", False)
        or representation.get("learned_event_precision", False) != model_config_values.get("learned_event_precision", False)
        or bool(representation.get("joint_first_contact_distribution", False)) != (model_config_values.get("native_response_hypotheses", 1) > 1)
        or (
            physical_response_enabled
            and representation.get("response_mean_representation")
            != "inherited_response_prior_plus_bounded_control_residual_hard_dynamics_rollout"
        )
        or bool(representation.get("planner_adaptive_response_refinement", False))
        != refinement_enabled
        or int(representation.get("planner_adaptive_directional_experts", 1))
        != int(support_config_values.get("planner_adaptive_experts", 1))
        or int(representation.get("planner_interaction_refinement_layers", 0))
        != interaction_refinement_layers
        or representation.get(
            "planner_interaction_refinement_architecture",
            "pooled_response_candidate_set_transformer",
        )
        != (
            "causal_temporal_interaction_transformer_then_candidate_set_transformer"
            if interaction_refinement_layers > 0
            else "pooled_response_candidate_set_transformer"
        )
        or bool(representation.get("planner_outcome_calibration_enabled", False))
        != calibration_enabled
        or bool(
            representation.get("planner_intervention_memory_enabled", False)
        )
        != intervention_memory_enabled
        or bool(
            representation.get("planner_intervention_memory_is_causal", False)
        )
        != intervention_memory_enabled
        or bool(
            representation.get(
                "planner_intervention_memory_uses_only_completed_native_executions",
                False,
            )
        )
        != intervention_memory_enabled
        or bool(
            representation.get(
                "planner_intervention_memory_query_attention", False
            )
        )
        != intervention_query_attention
        or int(representation.get("planner_family_response_experts", 1))
        != planner_family_response_experts
        or int(representation.get("planner_family_flow_experts", 1))
        != planner_family_flow_experts
        or int(representation.get("planner_family_refiner_experts", 1))
        != planner_family_refiner_experts
        or bool(
            representation.get("planner_flow_condition_adapter_enabled", False)
        )
        != planner_flow_condition_adapter_enabled
        or float(representation.get("planner_flow_condition_residual_cap", 0.5))
        != float(support_config_values.get("planner_flow_condition_residual_cap", 0.5))
        or bool(representation.get("planner_direction_transport_enabled", False))
        != planner_direction_transport_enabled
        or float(
            representation.get(
                "planner_direction_transport_max_logit_residual", 6.0
            )
        )
        != float(
            support_config_values.get(
                "planner_direction_transport_max_logit_residual", 6.0
            )
        )
        or int(representation.get("planner_direction_transport_layers", 0))
        != planner_direction_transport_layers
        or representation.get(
            "planner_direction_transport_architecture",
            "legacy_support_linear_bounded_8x8",
        )
        != planner_direction_transport_architecture
        or bool(
            representation.get("planner_set_outcome_transformer_enabled", False)
        )
        != planner_set_outcome_enabled
        or int(representation.get("planner_set_outcome_transformer_layers", 0))
        != planner_set_outcome_layers
        or float(
            representation.get("planner_set_outcome_max_logit_residual", 4.0)
        )
        != float(
            support_config_values.get(
                "planner_set_outcome_max_logit_residual", 4.0
            )
        )
        or bool(
            representation.get("planner_set_outcome_primitive_features", False)
        )
        != planner_set_outcome_primitive_features
        or representation.get("planner_set_outcome_architecture", "disabled")
        != (
            "support_flow_primitive_candidate_set_transformer_bounded_outcomes"
            if planner_set_outcome_primitive_features
            else "support_plus_candidate_set_transformer_bounded_outcomes"
            if planner_set_outcome_enabled
            else "disabled"
        )
        or bool(
            representation.get("actor_conditioned_query_response_enabled", False)
        )
        != actor_conditioned_query_enabled
        or int(
            representation.get("actor_conditioned_query_response_layers", 0)
        )
        != actor_conditioned_query_layers
        or float(
            representation.get(
                "actor_conditioned_query_max_control_residual", 3.0
            )
        )
        != float(
            support_config_values.get(
                "actor_conditioned_query_max_control_residual", 3.0
            )
        )
        or representation.get(
            "actor_conditioned_query_response_architecture", "disabled"
        )
        != (
            "planner_world_actor_set_transformer_per_actor_nominal_response"
            if actor_conditioned_query_enabled
            else "disabled"
        )
        or bool(representation.get("learned_planner_native_policy_enabled", False))
        != (native_policy_layers > 0)
        or int(representation.get("learned_planner_native_policy_layers", 0))
        != native_policy_layers
        or float(
            representation.get("learned_planner_native_policy_max_logit_residual", 1.5)
        )
        != float(
            support_config_values.get(
                "learned_planner_native_policy_max_logit_residual", 1.5
            )
        )
        or representation.get("learned_planner_native_policy_architecture", "disabled")
        != (NATIVE_POLICY_ARCHITECTURE if native_policy_layers > 0 else "disabled")
        or representation.get(
            "learned_planner_native_policy_training_signal", "disabled"
        )
        != (NATIVE_POLICY_TRAINING_SIGNAL if native_policy_layers > 0 else "disabled")
        or bool(
            representation.get(
                "planner_family_route_is_attack_independent", False
            )
        )
        != (
            planner_family_response_experts > 1
            or planner_family_flow_experts > 1
            or planner_family_refiner_experts > 1
        )
        or (
            calibration_enabled
            and float(
                representation.get(
                    "planner_outcome_calibration_max_logit_residual", math.nan
                )
            )
            != float(
                support_config_values[
                    "planner_outcome_calibration_max_logit_residual"
                ]
            )
        )
    ):
        raise ValueError("support-conditioned checkpoint representation changed")
    model = SupportConditionedContactFlowWorldModel(
        AmortizedContactFlowConfig(**model_config_values),
        G8DynamicsConfig(**cast(dict[str, Any], payload["dynamics_config"])),
        PlannerSupportSetConfig(
            **support_config_values
        ),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.eval(), payload


__all__ = [
    "SUPPORT_CONDITIONED_CONTACT_FLOW_SCHEMA",
    "ActorConditionedQueryResponseTransformer",
    "PlannerAdaptivePrimitiveRefiner",
    "PlannerAdaptiveRefinementResult",
    "PlannerCandidateSetOutcomeTransformer",
    "PlannerConditionedOutcomeCalibrator",
    "PlannerDirectionTransportHead",
    "PlannerInterventionMemoryEncoder",
    "PlannerSupportSetConfig",
    "PlannerSupportSetEncoder",
    "SupportConditionedContactFlowWorldModel",
    "constant_velocity_query_baseline",
    "enable_actor_conditioned_query_response",
    "enable_behavior_routed_interactive_flow_response_expert",
    "enable_behavior_routed_interactive_refiner_expert",
    "enable_behavior_routed_interactive_response_expert",
    "enable_closed_loop_response",
    "enable_geometry_anchored_direction",
    "enable_learned_event_precision",
    "enable_learned_planner_flow_expert",
    "enable_learned_planner_native_policy",
    "enable_native_response_dynamics",
    "enable_native_response_mixture",
    "enable_physical_response_dynamics",
    "enable_planner_adaptive_refinement",
    "enable_planner_direction_transport",
    "enable_planner_directional_experts",
    "enable_planner_family_flow_response_experts",
    "enable_planner_family_refiner_response_experts",
    "enable_planner_family_response_experts",
    "enable_planner_flow_condition_adapter",
    "enable_planner_intervention_memory",
    "enable_planner_outcome_calibration",
    "enable_planner_set_outcome_transformer",
    "enable_planner_temporal_interaction_refinement",
    "enable_sequential_response",
    "initialize_support_conditioned_from_v2",
    "load_support_conditioned_contact_checkpoint",
    "support_conditioned_checkpoint_payload",
]
