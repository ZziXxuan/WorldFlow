"""Collect coordinates through the exact decoder used by Contact Flow.

The search remains outcome-blind. The native adapter still decides whether
each already bounded proposal is executable and whether execution collides.
"""

from __future__ import annotations

import math
from dataclasses import asdict, replace
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray

from .amortized_contact_flow import decode_contact_motion_primitives

CONTACT_DECODER_CONTRACT = "worldflowtest.directional_contact_decoder_g8_acquisition_v1"
CONTACT_DECODER_MODEL_FIELDS = (
    "horizon",
    "state_dim",
    "primitive_dim",
    "num_attack_mechanisms",
    "minimum_contact_step",
    "contact_manifold_overlap_m",
)


class ContactDecoderAcquisitionAdapter:
    def __init__(
        self,
        delegate: Any,
        *,
        model: Any,
        context: Any,
        actor_index: int,
        direction_id: int,
        contact_step: int,
        ego_size_m: torch.Tensor,
        actor_size_m: torch.Tensor,
    ):
        self.delegate = delegate
        self.model = model
        self.context = context
        self.actor_index = actor_index
        self.direction_id = direction_id
        self.contact_step = contact_step
        self.ego_size_m = ego_size_m
        self.actor_size_m = actor_size_m
        self.device = context.world_token.device
        self.last_projected: torch.Tensor | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.delegate, name)

    def _anchor(self, scene_id: str) -> Any:
        anchor = self.delegate._anchor(scene_id)
        config = self.delegate.environment.config
        simulator_dt = float(config["physics_world_step_size"]) * int(config["decision_repeat"])
        if not math.isclose(
            simulator_dt, self.model.dynamics.dt_seconds, rel_tol=1e-6, abs_tol=1e-8
        ):
            raise ValueError("simulator decision clock differs from decoder clock")
        # Do not mutate the source timestamps or actual simulator configuration.
        return replace(anchor, observation=replace(anchor.observation, dt=simulator_dt))

    def _parameterized_proposals(
        self,
        parameters: NDArray[np.float64],
        *,
        risk_type: str,
        nominal_ego: NDArray[np.float64],
        nominal_attacker: NDArray[np.float64],
        dt: float,
    ) -> NDArray[np.float64]:
        if risk_type not in ("cut-in", "hard-brake"):
            raise ValueError("unknown acquisition mechanism")
        if not math.isclose(dt, self.model.dynamics.dt_seconds, rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(
                f"acquisition/decoder dt differs: {dt} vs {self.model.dynamics.dt_seconds}"
            )
        ego = torch.as_tensor(nominal_ego, device=self.device, dtype=torch.float32)
        actor = torch.as_tensor(nominal_attacker, device=self.device, dtype=torch.float32)
        if not torch.allclose(ego, self.context.planner_probe[0], atol=1e-5, rtol=0):
            raise ValueError("decoder planner context differs from acquisition probe")
        if not torch.allclose(
            actor, self.context.actor_nominal_future[0, self.actor_index], atol=1e-5, rtol=0
        ):
            raise ValueError("decoder actor future differs from acquisition context")
        size = (1, len(parameters))
        with torch.no_grad():
            states, _ = decode_contact_motion_primitives(
                self.context,
                torch.as_tensor(parameters, device=self.device, dtype=torch.float32)[None],
                actor_indices=torch.full(
                    size, self.actor_index, device=self.device, dtype=torch.long
                ),
                direction_ids=torch.full(
                    size, self.direction_id, device=self.device, dtype=torch.long
                ),
                mechanism_ids=torch.full(
                    size, int(risk_type == "hard-brake"), device=self.device, dtype=torch.long
                ),
                contact_steps=torch.full(
                    size, self.contact_step, device=self.device, dtype=torch.long
                ),
                edge_mask=torch.ones(size, device=self.device, dtype=torch.bool),
                ego_size_m=self.ego_size_m,
                actor_size_m=self.actor_size_m,
                config=self.model.config,
                dynamics=self.model.dynamics,
            )
        self.last_projected = states[0]
        return states[0].cpu().numpy().astype(np.float64)

    def project_model_attacks(self, scene_id: str, normalized: torch.Tensor) -> torch.Tensor:
        # The decoder above has already integrated the bounded G8 controls.
        # A second legacy projection would change their physical meaning.
        mean = torch.as_tensor(
            self.normalization.state_mean, device=normalized.device, dtype=torch.float32
        )
        std = torch.as_tensor(
            self.normalization.state_std, device=normalized.device, dtype=torch.float32
        )
        physical = normalized.float() * std + mean
        if (
            self.last_projected is None
            or physical.shape != self.last_projected.shape
            or not torch.allclose(physical, self.last_projected, atol=2e-5, rtol=0)
        ):
            raise ValueError("acquisition projection did not originate from this G8 decoder")
        return normalized

    def executable_model_attack_mask(self, scene_id: str, normalized: torch.Tensor) -> torch.Tensor:
        return cast(
            torch.Tensor,
            self.delegate.executable_model_attack_mask(scene_id, normalized),
        )


def contact_decoder_contract(model: Any) -> dict[str, Any]:
    # Preserve the v1 wire representation for existing native acquisition,
    # while excluding later response-only architecture fields.  The semantic
    # matcher below compares only fields that can change decoded attacks.
    model_config = asdict(model.config)
    model_config.pop("physical_response_dynamics", None)
    model_config.pop("native_response_dynamics", None)
    model_config.pop("native_response_hypotheses", None)
    model_config.pop("response_control_logit_residual_cap", None)
    return {
        "schema": CONTACT_DECODER_CONTRACT,
        "model_config": model_config,
        "dynamics_config": asdict(model.dynamics),
        "contact_steps_are_one_based": True,
        "second_legacy_projection_applied": False,
        "time_base": "verified_simulator_decision_clock_not_source_timestamp_median",
    }


def require_matching_contact_decoder(report: dict[str, Any], model: Any) -> None:
    """Fail closed on any field that can change decoded attack trajectories."""

    observed = report.get("decoder_contract")
    expected = contact_decoder_contract(model)
    if observed is None:
        raise ValueError("native coordinate supervision does not match the training decoder")
    if not isinstance(observed, dict):
        raise TypeError("native coordinate supervision decoder contract must be a mapping")

    def semantics(contract: dict[str, Any]) -> dict[str, Any] | None:
        config = contract.get("model_config")
        dynamics = contract.get("dynamics_config")
        if (
            contract.get("schema") != CONTACT_DECODER_CONTRACT
            or not isinstance(config, dict)
            or not isinstance(dynamics, dict)
        ):
            return None
        return {
            "schema": contract["schema"],
            "model_config": {name: config.get(name) for name in CONTACT_DECODER_MODEL_FIELDS},
            "dynamics_config": dynamics,
            "contact_steps_are_one_based": contract.get("contact_steps_are_one_based"),
            "second_legacy_projection_applied": contract.get(
                "second_legacy_projection_applied"
            ),
            "time_base": contract.get("time_base"),
        }

    if semantics(observed) != semantics(expected):
        raise ValueError("native coordinate supervision does not match the training decoder")
