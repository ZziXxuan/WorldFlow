"""Bridge trained PyTorch networks to the simulator-independent NumPy pipeline.

The research models operate on normalized tensors, whereas simulators exchange
``SceneObservation`` and ``VehicleTrajectory`` objects in physical units. The
adapters own this conversion so the falsification pipeline can also run with
dependency-light heuristic components.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..reactive import rollout_reactive_neighbors
from ..types import SceneObservation, VehicleTrajectory


@dataclass(frozen=True)
class Normalization:
    """Checkpoint-owned statistics for scene vectors and ``[x,y,v,yaw]`` states."""

    condition_mean: np.ndarray
    condition_std: np.ndarray
    trajectory_mean: np.ndarray
    trajectory_std: np.ndarray

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> Normalization:
        arrays = {key: np.asarray(item, dtype=np.float32) for key, item in value.items()}
        return cls(
            condition_mean=arrays["condition_mean"],
            condition_std=np.maximum(arrays["condition_std"], 1e-6),
            trajectory_mean=arrays["trajectory_mean"],
            trajectory_std=np.maximum(arrays["trajectory_std"], 1e-6),
        )

    def condition(self, value: np.ndarray) -> np.ndarray:
        return (np.asarray(value, dtype=np.float32) - self.condition_mean) / self.condition_std

    def trajectory(self, value: np.ndarray) -> np.ndarray:
        return (np.asarray(value, dtype=np.float32) - self.trajectory_mean) / self.trajectory_std

    def inverse_trajectory(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(value, dtype=np.float32) * self.trajectory_std + self.trajectory_mean


@dataclass(frozen=True)
class KinematicProjectionConfig:
    """Interior vehicle limits used to project Flow proposals into executable motion."""

    max_speed_mps: float = 44.0
    max_acceleration_mps2: float = 6.5
    max_deceleration_mps2: float = 9.0
    max_jerk_mps3: float = 14.0
    max_yaw_rate_rps: float = 1.1
    max_lateral_acceleration_mps2: float = 8.0
    max_lateral_jerk_mps3: float = 20.0
    control_limit_safety_factor: float = 0.98

    def __post_init__(self) -> None:
        values = (
            self.max_speed_mps,
            self.max_acceleration_mps2,
            self.max_deceleration_mps2,
            self.max_jerk_mps3,
            self.max_yaw_rate_rps,
            self.max_lateral_acceleration_mps2,
            self.max_lateral_jerk_mps3,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in values):
            raise ValueError("kinematic projection limits must be finite and positive")
        if (
            not np.isfinite(self.control_limit_safety_factor)
            or not 0.0 < self.control_limit_safety_factor < 1.0
        ):
            raise ValueError("control_limit_safety_factor must lie in (0,1)")


_DEFAULT_KINEMATIC_PROJECTION = KinematicProjectionConfig()


def _load_torch_checkpoint(path: str | Path, device: str) -> tuple[dict[str, Any], Any]:
    """Load and schema-check a checkpoint only when PyTorch is available."""
    try:
        import torch
    except ImportError as error:  # pragma: no cover - exercised on Linux model environment
        raise RuntimeError("PyTorch is required to load learned checkpoints") from error
    checkpoint = torch.load(Path(path), map_location=device)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("checkpoint must contain state_dict and model_config")
    if "checkpoint_metadata" in checkpoint:
        from .checkpointing import validate_checkpoint_metadata

        validate_checkpoint_metadata(checkpoint)
    return checkpoint, torch


def _anchor_physical_candidates(torch: Any, output: Any, anchor: Any) -> Any:
    """Sanitize future states without replacing ``t+1`` by the current anchor.

    Offline ``adv_future[0]`` is the first state *after* the observation anchor.
    Older runtime code translated the whole bank and then wrote the current
    ``t`` state into row zero, shifting every learned target by one frame.  The
    current state is now used solely as the integration initial condition in
    :func:`_project_kinematic_candidates`; generated rows remain aligned to
    ``t+1 .. t+T``.
    """

    del anchor
    output[..., 2] = output[..., 2].clamp_min(0.0)
    output[..., 3] = torch.atan2(output[..., 3].sin(), output[..., 3].cos())
    return output


def _project_kinematic_candidates(
    torch: Any,
    proposals: Any,
    anchor: Any,
    *,
    dt: float,
    previous_acceleration: Any,
    previous_lateral_acceleration: Any = 0.0,
    config: KinematicProjectionConfig,
) -> Any:
    """Project Flow states to outcome-blind, anchored executable controls.

    Projection is performed in float32 even when Flow sampling uses reduced
    precision.  The strict feasibility checker operates in physical units;
    projecting directly against a hard limit in bfloat16 can otherwise exceed
    that limit after dequantization.  Both longitudinal and lateral controls
    start from the observed pre-anchor motion rather than an invented zero.
    """

    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("trajectory dt must be finite and positive")
    candidate_count, horizon, _ = proposals.shape
    if horizon == 0:
        raise ValueError("Flow proposals must have a non-empty horizon")
    dtype = torch.float32
    device = proposals.device
    proposals = proposals.to(dtype=dtype)
    anchor = anchor.to(device=device, dtype=dtype)
    if tuple(anchor.shape) == (4,):
        candidate_anchor = anchor[None].expand(candidate_count, -1)
    elif tuple(anchor.shape) == (candidate_count, 4):
        candidate_anchor = anchor
    else:
        raise ValueError("anchor must have shape [4] or [N,4]")
    position = candidate_anchor[:, :2]
    speed = candidate_anchor[:, 2]
    yaw = candidate_anchor[:, 3]
    safety = float(config.control_limit_safety_factor)
    acceleration_limit = config.max_acceleration_mps2 * safety
    deceleration_limit = config.max_deceleration_mps2 * safety
    jerk_limit = config.max_jerk_mps3 * safety
    yaw_rate_limit_scalar = config.max_yaw_rate_rps * safety
    lateral_acceleration_limit = config.max_lateral_acceleration_mps2 * safety
    lateral_jerk_limit = config.max_lateral_jerk_mps3 * safety
    speed_limit = config.max_speed_mps * safety
    acceleration = torch.as_tensor(
        previous_acceleration, device=device, dtype=dtype
    )
    lateral_acceleration = torch.as_tensor(
        previous_lateral_acceleration, device=device, dtype=dtype
    )
    if acceleration.ndim == 0:
        acceleration = acceleration.expand(candidate_count)
    if lateral_acceleration.ndim == 0:
        lateral_acceleration = lateral_acceleration.expand(candidate_count)
    if tuple(acceleration.shape) != (candidate_count,) or tuple(
        lateral_acceleration.shape
    ) != (candidate_count,):
        raise ValueError("previous controls must be scalars or have shape [N]")
    acceleration = acceleration.clamp(-deceleration_limit, acceleration_limit)
    lateral_acceleration = lateral_acceleration.clamp(
        -lateral_acceleration_limit, lateral_acceleration_limit
    )
    states = []
    max_jerk_step = jerk_limit * float(dt)
    # ``proposals[step]`` represents the desired state at t + (step + 1).
    # Integrate exactly one bounded control interval for every returned row.
    for step in range(horizon):
        desired_acceleration = (proposals[:, step, 2] - speed) / float(dt)
        desired_acceleration = desired_acceleration.clamp(
            -deceleration_limit,
            acceleration_limit,
        )
        acceleration_lower = torch.maximum(
            torch.full_like(speed, -deceleration_limit),
            acceleration - max_jerk_step,
        )
        acceleration_upper = torch.minimum(
            torch.full_like(speed, acceleration_limit),
            acceleration + max_jerk_step,
        )
        # Preserve a feasible braking/acceleration interval at the next step.
        # This prevents a speed clamp from silently changing the realized
        # acceleration and therefore creating an unbounded jerk spike.
        if step + 1 < horizon:
            acceleration_lower = torch.maximum(
                acceleration_lower,
                -(speed + jerk_limit * float(dt) ** 2) / (2.0 * float(dt)),
            )
            acceleration_upper = torch.minimum(
                acceleration_upper,
                (
                    speed_limit
                    - speed
                    + jerk_limit * float(dt) ** 2
                )
                / (2.0 * float(dt)),
            )
        acceleration_lower = torch.maximum(
            acceleration_lower, -speed / float(dt)
        )
        acceleration_upper = torch.minimum(
            acceleration_upper, (speed_limit - speed) / float(dt)
        )
        next_acceleration = torch.maximum(
            torch.minimum(desired_acceleration, acceleration_upper),
            acceleration_lower,
        )
        next_speed = speed + next_acceleration * float(dt)
        desired_yaw_delta = proposals[:, step, 3] - yaw
        desired_yaw_delta = torch.atan2(desired_yaw_delta.sin(), desired_yaw_delta.cos())
        desired_yaw_rate = desired_yaw_delta / float(dt)
        midpoint_speed = 0.5 * (speed + next_speed)
        lateral_yaw_rate_limit = (
            lateral_acceleration_limit / midpoint_speed.clamp_min(0.5)
        )
        yaw_rate_limit = torch.minimum(
            torch.full_like(lateral_yaw_rate_limit, yaw_rate_limit_scalar),
            lateral_yaw_rate_limit,
        )
        desired_yaw_rate = torch.maximum(
            torch.minimum(desired_yaw_rate, yaw_rate_limit), -yaw_rate_limit
        )
        desired_lateral_acceleration = midpoint_speed * desired_yaw_rate
        maximum_lateral_jerk_step = lateral_jerk_limit * float(dt)
        current_lateral_limit = midpoint_speed * yaw_rate_limit
        lateral_lower = torch.maximum(
            -current_lateral_limit,
            lateral_acceleration - maximum_lateral_jerk_step,
        )
        lateral_upper = torch.minimum(
            current_lateral_limit,
            lateral_acceleration + maximum_lateral_jerk_step,
        )
        next_lateral_acceleration = torch.maximum(
            torch.minimum(desired_lateral_acceleration, lateral_upper),
            lateral_lower,
        )
        yaw_rate = next_lateral_acceleration / midpoint_speed.clamp_min(0.5)
        next_yaw_unwrapped = yaw + yaw_rate * float(dt)
        next_yaw = torch.atan2(next_yaw_unwrapped.sin(), next_yaw_unwrapped.cos())
        midpoint_yaw = yaw + 0.5 * yaw_rate * float(dt)
        distance = 0.5 * (speed + next_speed) * float(dt)
        next_position = position + torch.stack(
            (distance * midpoint_yaw.cos(), distance * midpoint_yaw.sin()), dim=-1
        )
        states.append(torch.cat((next_position, next_speed[:, None], next_yaw[:, None]), dim=-1))
        position = next_position
        speed = next_speed
        yaw = next_yaw
        acceleration = next_acceleration
        lateral_acceleration = next_lateral_acceleration
    return torch.stack(states, dim=1)


def project_kinematic_candidates(
    proposals: Any,
    anchor: Any,
    *,
    dt: float,
    previous_acceleration: float,
    previous_lateral_acceleration: float = 0.0,
    config: KinematicProjectionConfig | None = None,
) -> Any:
    """Public tensor wrapper for the outcome-blind executable-motion projection."""

    try:
        import torch
    except ImportError as error:  # pragma: no cover - model environments have torch
        raise RuntimeError("PyTorch is required for kinematic projection") from error
    return _project_kinematic_candidates(
        torch,
        proposals,
        anchor,
        dt=dt,
        previous_acceleration=previous_acceleration,
        previous_lateral_acceleration=previous_lateral_acceleration,
        config=config or _DEFAULT_KINEMATIC_PROJECTION,
    )


def project_batched_kinematic_candidates(
    proposals: Any,
    anchor: Any,
    *,
    dt: float,
    previous_acceleration: Any,
    previous_lateral_acceleration: Any,
    config: KinematicProjectionConfig | None = None,
) -> Any:
    """Project a ``[B,K,T,4]`` bank without per-context host synchronizations."""

    try:
        import torch
    except ImportError as error:  # pragma: no cover - model environments have torch
        raise RuntimeError("PyTorch is required for kinematic projection") from error
    if proposals.ndim != 4 or proposals.shape[-1] != 4:
        raise ValueError("proposals must have shape [B,K,T,4]")
    batch, candidates, horizon, dimensions = proposals.shape
    if tuple(anchor.shape) != (batch, 4):
        raise ValueError("anchor must have shape [B,4]")
    acceleration = torch.as_tensor(
        previous_acceleration, device=proposals.device, dtype=torch.float32
    )
    lateral = torch.as_tensor(
        previous_lateral_acceleration,
        device=proposals.device,
        dtype=torch.float32,
    )
    if tuple(acceleration.shape) != (batch,) or tuple(lateral.shape) != (batch,):
        raise ValueError("previous controls must have shape [B]")
    flat_count = batch * candidates
    flat_proposals = proposals.reshape(flat_count, horizon, dimensions)
    flat_anchor = (
        anchor[:, None, :].expand(batch, candidates, 4).reshape(flat_count, 4)
    )
    flat_acceleration = (
        acceleration[:, None].expand(batch, candidates).reshape(flat_count)
    )
    flat_lateral = lateral[:, None].expand(batch, candidates).reshape(flat_count)
    projected = _project_kinematic_candidates(
        torch,
        flat_proposals,
        flat_anchor,
        dt=dt,
        previous_acceleration=flat_acceleration,
        previous_lateral_acceleration=flat_lateral,
        config=config or _DEFAULT_KINEMATIC_PROJECTION,
    )
    return projected.reshape(batch, candidates, horizon, dimensions)


class TorchCandidateGenerator:
    """Expose a trained FM or DDPM as the pipeline candidate generator.

    ``generate`` always returns NumPy ``[N,T,4]`` trajectories in the current
    ego-local frame, irrespective of the checkpoint's generative backbone.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str = "cpu",
        flow_steps: int = 20,
        flow_method: Literal["euler", "heun"] = "heun",
        guidance_scale: float = 1.0,
        precision: Literal["float32", "float16", "bfloat16"] = "float32",
        kinematic_projection: KinematicProjectionConfig | None = _DEFAULT_KINEMATIC_PROJECTION,
    ) -> None:
        checkpoint, torch = _load_torch_checkpoint(checkpoint_path, device)
        from .diffusion import ConditionalTrajectoryDDPM
        from .flow_matching import ConditionalFlowMatchingTransformer

        model_type = checkpoint.get("model_type")
        model_config = dict(checkpoint.get("model_config", {}))
        model: Any
        if model_type == "flow":
            model = ConditionalFlowMatchingTransformer(**model_config)
        elif model_type == "diffusion":
            model = ConditionalTrajectoryDDPM(**model_config)
        else:
            raise ValueError(f"unsupported generator checkpoint type: {model_type!r}")
        model.load_state_dict(checkpoint["state_dict"])
        self.model = model.to(device).eval()
        self.torch = torch
        self.device = device
        self.model_type = str(model_type)
        self.normalization = Normalization.from_mapping(checkpoint["normalization"])
        self.risk_types = tuple(checkpoint.get("risk_types", ["cut_in", "hard_brake"]))
        self.flow_steps = flow_steps
        self.flow_method = flow_method
        self.guidance_scale = guidance_scale
        if precision not in {"float32", "float16", "bfloat16"}:
            raise ValueError("unsupported generator precision")
        if str(device).startswith("cpu") and precision == "float16":
            raise ValueError("float16 CPU generation is unsupported")
        self.precision = precision
        self.kinematic_projection = kinematic_projection
        self.horizon = int(model.horizon)

    def generate_tensor(
        self,
        observation: SceneObservation,
        nominal_intent: Any,
        risk_type: str,
        num_candidates: int,
        rng: np.random.Generator,
    ) -> Any:
        """Generate physical ego-local candidates without leaving the model device.

        This is the high-throughput interface used by the planner-world/game
        pipeline.  The established :meth:`generate` NumPy API wraps this method
        for backward compatibility.
        """

        if num_candidates <= 0:
            raise ValueError("num_candidates must be positive")
        requested_risk = risk_type.replace("_", "-").lower()
        normalized_risks = tuple(item.replace("_", "-").lower() for item in self.risk_types)
        if requested_risk not in normalized_risks:
            raise ValueError(f"risk type {risk_type!r} not present in checkpoint")
        torch = self.torch
        condition_value = torch.as_tensor(
            observation.condition, device=self.device, dtype=torch.float32
        )
        condition_mean = torch.as_tensor(
            self.normalization.condition_mean, device=self.device, dtype=torch.float32
        )
        condition_std = torch.as_tensor(
            self.normalization.condition_std, device=self.device, dtype=torch.float32
        )
        trajectory_mean = torch.as_tensor(
            self.normalization.trajectory_mean, device=self.device, dtype=torch.float32
        )
        trajectory_std = torch.as_tensor(
            self.normalization.trajectory_std, device=self.device, dtype=torch.float32
        )
        condition = ((condition_value - condition_mean) / condition_std).unsqueeze(0)
        condition = condition.expand(num_candidates, -1)
        if isinstance(nominal_intent, torch.Tensor):
            # PCWM preparation already returns a physical [T,4] tensor on the
            # inference accelerator.  Preserve that path without synchronizing
            # through NumPy/CPU merely to feed Flow Matching.
            intent_value = nominal_intent.to(device=self.device, dtype=torch.float32)
        elif isinstance(nominal_intent, VehicleTrajectory):
            intent_value = torch.as_tensor(
                nominal_intent.states, device=self.device, dtype=torch.float32
            )
        else:
            raise TypeError(
                "nominal_intent must be VehicleTrajectory or a physical torch.Tensor"
            )
        expected_intent_shape = (self.horizon, int(trajectory_mean.shape[0]))
        if tuple(intent_value.shape) != expected_intent_shape:
            raise ValueError(
                "nominal_intent must match the Flow trajectory shape "
                f"{expected_intent_shape}, got {tuple(intent_value.shape)}"
            )
        intent = ((intent_value - trajectory_mean) / trajectory_std).unsqueeze(0)
        intent = intent.expand(num_candidates, -1, -1)
        risk = torch.full(
            (num_candidates,),
            normalized_risks.index(requested_risk),
            device=self.device,
            dtype=torch.long,
        )
        seed = int(rng.integers(0, 2**31 - 1))
        generator = torch.Generator(device=self.device).manual_seed(seed)
        device_type = str(self.device).split(":", 1)[0]
        autocast = (
            nullcontext()
            if self.precision == "float32"
            else torch.autocast(
                device_type=device_type,
                dtype=(torch.bfloat16 if self.precision == "bfloat16" else torch.float16),
            )
        )
        with torch.inference_mode(), autocast:
            if self.model_type == "flow":
                generated = self.model.sample(
                    condition,
                    intent,
                    risk,
                    num_steps=self.flow_steps,
                    method=self.flow_method,
                    guidance_scale=self.guidance_scale,
                    generator=generator,
                )
            else:
                generated = self.model.sample(condition, intent, risk, generator=generator)
            output = generated * trajectory_std + trajectory_mean
            anchor = torch.as_tensor(
                observation.adversary_history[-1],
                device=self.device,
                dtype=output.dtype,
            )
            output = _anchor_physical_candidates(torch, output, anchor)
            if self.kinematic_projection is not None:
                previous_acceleration = 0.0
                previous_lateral_acceleration = 0.0
                if len(observation.adversary_history) >= 2:
                    previous_state = observation.adversary_history[-2]
                    anchor_state = observation.adversary_history[-1]
                    previous_acceleration = float(
                        (
                            anchor_state[2]
                            - previous_state[2]
                        )
                        / observation.dt
                    )
                    yaw_delta = float(anchor_state[3] - previous_state[3])
                    yaw_rate = float(np.arctan2(np.sin(yaw_delta), np.cos(yaw_delta))) / (
                        observation.dt
                    )
                    previous_lateral_acceleration = float(
                        0.5 * (anchor_state[2] + previous_state[2]) * yaw_rate
                    )
                output = _project_kinematic_candidates(
                    torch,
                    output,
                    anchor,
                    dt=observation.dt,
                    previous_acceleration=previous_acceleration,
                    previous_lateral_acceleration=(
                        previous_lateral_acceleration
                    ),
                    config=self.kinematic_projection,
                )
        return output

    def generate(
        self,
        observation: SceneObservation,
        nominal_intent: VehicleTrajectory,
        risk_type: str,
        num_candidates: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample, denormalize, and anchor ``N`` tester-agent candidates."""
        output = self.generate_tensor(observation, nominal_intent, risk_type, num_candidates, rng)
        return output.detach().cpu().numpy().astype(np.float64)


class TorchEgoResponseAdapter:
    """Expose one dual-head world model as intent estimator and candidate ranker."""

    def __init__(
        self, checkpoint_path: str | Path, *, device: str = "cpu", mc_samples: int = 8
    ) -> None:
        checkpoint, torch = _load_torch_checkpoint(checkpoint_path, device)
        if checkpoint.get("model_type") != "world":
            raise ValueError("expected a world-model checkpoint")
        from .world_model import EgoResponseWorldModel

        model = EgoResponseWorldModel(**dict(checkpoint["model_config"]))
        model.load_state_dict(checkpoint["state_dict"])
        self.model = model.to(device).eval()
        self.torch = torch
        self.device = device
        self.normalization = Normalization.from_mapping(checkpoint["normalization"])
        self.mc_samples = mc_samples

    def _condition(self, observation: SceneObservation) -> Any:
        value = self.normalization.condition(observation.condition)
        return self.torch.as_tensor(value, device=self.device).unsqueeze(0)

    def estimate_intent(self, observation: SceneObservation) -> VehicleTrajectory:
        """Estimate attack-agnostic nominal ego future in physical units."""
        with self.torch.no_grad():
            prediction = self.model.predict_intent(self._condition(observation))
        states = self.normalization.inverse_trajectory(prediction[0].cpu().numpy())
        return VehicleTrajectory(states, dt=observation.dt)

    def _predict_arrays(
        self, observation: SceneObservation, candidate: VehicleTrajectory
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        attack = self.normalization.trajectory(candidate.states)
        attack_tensor = self.torch.as_tensor(attack, device=self.device).unsqueeze(0)
        prediction = self.model.predict_with_uncertainty(
            self._condition(observation), attack_tensor, mc_samples=self.mc_samples
        )
        intent = self.normalization.inverse_trajectory(prediction["intent_mean"][0].cpu().numpy())
        response = self.normalization.inverse_trajectory(
            prediction["response_mean"][0].cpu().numpy()
        )
        # Keep uncertainty dimensionless in normalized trajectory coordinates;
        # averaging metre, m/s, and radian variances would be physically invalid.
        total = prediction["response_variance"][0].cpu().numpy()
        epistemic = prediction["response_epistemic_variance"][0].cpu().numpy()
        aleatoric = prediction["response_aleatoric_variance"][0].cpu().numpy()
        return intent, response, total, epistemic, aleatoric

    def imagine(
        self,
        observation: SceneObservation,
        candidate: VehicleTrajectory,
        nominal_intent: VehicleTrajectory,
    ) -> tuple[VehicleTrajectory, tuple[VehicleTrajectory, ...], float]:
        """Predict ego/neighbor response and scalar uncertainty for one candidate.

        The learned model computes its own attack-agnostic intent internally;
        the protocol argument is retained for a common heuristic/learned API.
        """
        del nominal_intent
        _, response, total, _, _ = self._predict_arrays(observation, candidate)
        uncertainty = float(np.mean(total))
        predicted_ego = VehicleTrajectory(response, dt=observation.dt)
        neighbors = rollout_reactive_neighbors(observation, predicted_ego, candidate)
        return predicted_ego, neighbors, uncertainty


class TorchEnsembleEgoResponseAdapter:
    """Runtime ensemble of independently seeded ego-response checkpoints.

    Member responses are averaged; within-member predictive variance and
    between-member disagreement are added in normalized trajectory space.
    """

    def __init__(
        self,
        checkpoint_paths: list[str | Path] | tuple[str | Path, ...],
        *,
        device: str = "cpu",
        mc_samples: int = 8,
    ) -> None:
        if len(checkpoint_paths) < 2:
            raise ValueError("a runtime ensemble requires at least two checkpoints")
        self.members = tuple(
            TorchEgoResponseAdapter(path, device=device, mc_samples=mc_samples)
            for path in checkpoint_paths
        )
        reference = self.members[0]
        for member in self.members[1:]:
            if (
                member.normalization.condition_mean.shape
                != reference.normalization.condition_mean.shape
            ):
                raise ValueError("ensemble members have incompatible condition dimensions")
            if (
                member.normalization.trajectory_mean.shape
                != reference.normalization.trajectory_mean.shape
            ):
                raise ValueError("ensemble members have incompatible trajectory dimensions")
            if not np.allclose(
                member.normalization.condition_mean,
                reference.normalization.condition_mean,
            ) or not np.allclose(
                member.normalization.condition_std,
                reference.normalization.condition_std,
            ):
                raise ValueError("ensemble members use different condition normalization")
            if not np.allclose(
                member.normalization.trajectory_mean,
                reference.normalization.trajectory_mean,
            ) or not np.allclose(
                member.normalization.trajectory_std,
                reference.normalization.trajectory_std,
            ):
                raise ValueError("ensemble members use different trajectory normalization")
        self.last_uncertainty_components: dict[str, float] = {}

    def estimate_intent(self, observation: SceneObservation) -> VehicleTrajectory:
        """Return the mean nominal intent across ensemble members."""
        states = np.stack(
            [member.estimate_intent(observation).states for member in self.members]
        ).mean(axis=0)
        return VehicleTrajectory(states, dt=observation.dt)

    def imagine(
        self,
        observation: SceneObservation,
        candidate: VehicleTrajectory,
        nominal_intent: VehicleTrajectory,
    ) -> tuple[VehicleTrajectory, tuple[VehicleTrajectory, ...], float]:
        """Return ensemble response, reactive neighbors, and total uncertainty."""
        del nominal_intent
        predictions = [member._predict_arrays(observation, candidate) for member in self.members]
        responses = np.stack([prediction[1] for prediction in predictions])
        within_total = np.stack([prediction[2] for prediction in predictions]).mean(axis=0)
        normalized_responses = np.stack(
            [self.members[0].normalization.trajectory(value) for value in responses]
        )
        between_member = normalized_responses.var(axis=0)
        total = within_total + between_member
        response = VehicleTrajectory(responses.mean(axis=0), dt=observation.dt)
        neighbors = rollout_reactive_neighbors(observation, response, candidate)
        self.last_uncertainty_components = {
            "within_member": float(np.mean(within_total)),
            "between_member": float(np.mean(between_member)),
            "total": float(np.mean(total)),
        }
        return response, neighbors, self.last_uncertainty_components["total"]
