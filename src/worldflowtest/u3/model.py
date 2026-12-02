"""U3 replaces the closest-overlap outcome head with a temporal first-event head."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ..g8.collision_geometry import g8_collision_geometry, g8_direction_geometry_logits
from ..g8.dynamics import G8DynamicsConfig
from ..g8.model import G8OutcomeHead, G8ResponsePrediction, WorldFlowG8Config
from ..g9.model import WorldFlowG9Config
from ..u2.model import WorldFlowU2, load_u2
from .events import credited_mode_mass, first_event_distribution

U3_SCHEMA = "worldflowtest.temporal_first_contact_joint_flow_u3_v1"
TRAINING_CONTRACT = "native_competing_first_contact_event_single_mass_v1"


class FirstContactOutcomeHead(G8OutcomeHead):
    def __init__(self, config: WorldFlowG8Config, minimum_response_s: float) -> None:
        super().__init__(config)
        # No separate, potentially contradictory lognormal TTC head in U3.
        del self.ttc
        self.minimum_response_s = minimum_response_s
        self.event_residual = nn.Sequential(
            nn.Linear(config.model_dim + 8, config.model_dim),
            nn.SiLU(),
            nn.Linear(config.model_dim, 9),
        )
        nn.init.zeros_(self.event_residual[-1].weight)
        nn.init.zeros_(self.event_residual[-1].bias)

    def forward(
        self,
        response: G8ResponsePrediction,
        attacks: Tensor,
        *,
        ego_size_m: Tensor,
        attacker_size_m: Tensor,
        minimum_road_clearance_m: Tensor | None,
        dt_seconds: float,
        time_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if attacks.shape != response.mean.shape or attacks.ndim != 4:
            raise ValueError("U3 response/attack trajectories must align [B,K,T,4]")
        b, k, t, _ = attacks.shape
        if ego_size_m.shape != (b, 2) or attacker_size_m.shape != (b, 2):
            raise ValueError("U3 vehicle sizes must be [B,2]")
        mask = (
            torch.ones((b, k, t), device=attacks.device, dtype=torch.bool)
            if time_mask is None
            else time_mask
        )
        ego, attack = response.mean.float(), attacks.float()
        geometry = g8_collision_geometry(
            ego,
            attack,
            ego_size_m=ego_size_m[:, None].expand(-1, k, -1),
            attacker_size_m=attacker_size_m[:, None].expand(-1, k, -1),
            time_mask=mask,
            dt_seconds=dt_seconds,
        )
        relative = attack[..., :2] - ego[..., :2]
        c, s = ego[..., 3].cos(), ego[..., 3].sin()
        size = 0.5 * (ego_size_m.float() + attacker_size_m.float())
        longitudinal = (relative[..., 0] * c + relative[..., 1] * s) / size[:, None, None, 0]
        lateral = (-relative[..., 0] * s + relative[..., 1] * c) / size[:, None, None, 1]
        yaw = attack[..., 3] - ego[..., 3]
        margin = geometry.collision_margin_by_step_m.float().masked_fill(~mask, 0.0)
        phase = (
            torch.arange(1, t + 1, device=attack.device).float()[None, None].expand(b, k, -1) / t
        )
        features = torch.stack(
            (
                longitudinal,
                lateral,
                yaw.sin(),
                yaw.cos(),
                (attack[..., 2] - ego[..., 2]) / 10.0,
                margin / self.config.collision_margin_scale_m,
                phase,
                mask.float(),
            ),
            -1,
        )
        learned = self.backbone(response.interaction_features)
        residual = self.event_residual(
            torch.cat((learned[:, :, None].expand(-1, -1, t, -1), features), -1)
        )
        hazard = (margin / self.config.collision_margin_scale_m).clamp(-30, 30)
        hazard = hazard + self.collision_residual(learned).float() + residual[..., 0].float()
        gain = self.direction_residual_gain.clamp(0, self.config.direction_residual_logit_cap)
        bearing_defined = longitudinal.square() + lateral.square() > 1e-8
        logits = g8_direction_geometry_logits(
            torch.where(bearing_defined, longitudinal, torch.ones_like(longitudinal)),
            torch.where(bearing_defined, lateral, torch.zeros_like(lateral)),
            temperature=self.config.direction_geometry_temperature,
        )
        logits = torch.where(bearing_defined[..., None], logits, torch.zeros_like(logits))
        logits = (
            logits
            + gain * torch.tanh(self.direction_residual(learned).float())[:, :, None]
            + residual[..., 1:].float()
        )
        output = self.event_distribution(hazard, logits, mask, margin, dt_seconds)
        validity = self.validity(learned).squeeze(-1).float()
        offroad = self.offroad_residual(learned).squeeze(-1).float()
        if minimum_road_clearance_m is not None:
            if minimum_road_clearance_m.shape != (b, k):
                raise ValueError("road clearance must be [B,K]")
            offroad = -self.config.geometry_logit_cap * torch.tanh(
                minimum_road_clearance_m.float() / self.config.road_clearance_scale_m
            ) + torch.tanh(offroad)
        output.update(
            validity_logit=validity,
            validity_probability=validity.sigmoid(),
            offroad_logit=offroad,
            offroad_probability=offroad.sigmoid(),
            geometry_collision=geometry.collision,
            geometry_first_contact_direction=geometry.first_contact_direction,
            geometry_ttc_s=geometry.time_to_first_contact_s,
            geometry_direction_reliable=geometry.direction_reliable,
            maximum_collision_margin_m=geometry.maximum_collision_margin_m,
            response_uncertainty=response.log_scale.exp().mean((-2, -1)),
        )
        return output

    def event_distribution(self, hazard, logits, mask, margin, dt_seconds):
        """Default U3/U5 semantics; separately versioned heads may override."""
        return first_event_distribution(
            hazard, logits, mask, dt_seconds=dt_seconds, minimum_response_s=self.minimum_response_s
        )


class WorldFlowU3(WorldFlowU2):
    def __init__(self, config: WorldFlowG9Config, dynamics: G8DynamicsConfig) -> None:
        super().__init__(config, dynamics)
        self.outcome_head = FirstContactOutcomeHead(
            self.outcome_head.config, config.minimum_response_time_s
        )

    @staticmethod
    def _new_mode_utility(
        predictions: dict[str, Tensor], discovered_direction_mask: Tensor
    ) -> Tensor:
        mass = credited_mode_mass(predictions)
        if discovered_direction_mask.dtype != torch.bool or discovered_direction_mask.shape != (
            mass.shape[0],
            8,
        ):
            raise ValueError("U3 discovered direction mask must be boolean [B,8]")
        return (mass * (~discovered_direction_mask)[:, None]).sum(-1)


def initialize(path: Path, device: torch.device) -> WorldFlowU3:
    donor, _ = load_u2(path, device)
    model = WorldFlowU3(donor.config, donor.dynamics).to(device)
    weights = {k: v for k, v in donor.state_dict().items() if not k.startswith("outcome_head.ttc.")}
    result = model.load_state_dict(weights, strict=False)
    if result.unexpected_keys or any(
        not k.startswith("outcome_head.event_residual.") for k in result.missing_keys
    ):
        raise ValueError("U3 migration changed unexpected model tensors")
    return model


def load_u3(path: Path, device: torch.device) -> tuple[WorldFlowU3, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if (
        payload.get("schema") != U3_SCHEMA
        or payload.get("trial_binding", {}).get("training_contract") != TRAINING_CONTRACT
    ):
        raise ValueError("not a native first-contact U3 checkpoint")
    if any(
        payload.get(k) is not False
        for k in ("validation_split_accessed", "sealed_test_accessed", "scientific_claims_allowed")
    ):
        raise ValueError("U3 accepts only train-development checkpoints")
    model = WorldFlowU3(
        WorldFlowG9Config(**payload["model_config"]), G8DynamicsConfig(**payload["dynamics_config"])
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.eval(), payload
