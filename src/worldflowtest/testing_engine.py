"""Same-device orchestration for high-throughput planner test screening.

The engine keeps physical Flow-Matching candidates, feasibility signals,
planner-world predictions, and dense game scores on one accelerator.  Only the
small set of selected audit records is materialized on the CPU by
``BudgetedGameSelector``.  Simulator execution remains the authority for final
failure labels.

The current execution contract is deliberately single-device.  Public shard
planning uses the same candidate-dimension partitioning intended for a future
replicated-model multi-GPU coordinator, without introducing distributed
framework or cross-device activation dependencies here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .accelerator import (
    AcceleratorConfig,
    CandidateShard,
    autocast_context,
    candidate_shards,
    configure_torch_accelerator,
)
from .data.planner_world import StructuredNormalization
from .drivable_sdf import CachedDrivableSDF, query_sdf_footprints
from .game import BudgetedGameSelector, GameSelectionResult
from .gpu_feasibility import (
    GPUFeasibilityConfig,
    GPUFeasibilityResult,
    evaluate_anchored_gpu_feasibility,
)
from .vehicle_geometry import aligned_obb_sat


@dataclass(frozen=True)
class StructuredSceneTensors:
    """Physical, structured scene tensors consumed by the screening engine."""

    ego_history: Tensor
    attacker_history: Tensor
    neighbor_history: Tensor
    map_context: Tensor
    ego_history_mask: Tensor | None = None
    attacker_history_mask: Tensor | None = None
    neighbor_history_mask: Tensor | None = None
    map_mask: Tensor | None = None
    drivable_sdf: CachedDrivableSDF | None = None
    ego_size_m: Tensor | None = None
    attacker_size_m: Tensor | None = None
    ego_size_valid: Tensor | None = None
    attacker_size_valid: Tensor | None = None

    @property
    def batch_size(self) -> int:
        return int(self.ego_history.shape[0])

    @property
    def device(self) -> torch.device:
        return self.ego_history.device


@dataclass(frozen=True)
class PreparedTestingScene:
    """One normalized/cached scene plus attack-independent nominal intent.

    Preparing once lets Flow Matching consume the PCWM nominal prediction and
    lets response screening reuse the identical scene encoding.  The physical
    nominal tensors remain on the accelerator; no NumPy or CPU round trip is
    required on the high-throughput path.
    """

    source: StructuredSceneTensors
    normalized_scene: dict[str, Tensor]
    encoded_scene: Any
    nominal_ego_mean: Tensor
    nominal_ego_logvar: Tensor
    batch_size: int
    nominal_source: str = "scene_only_pcwm_nominal_head"


@dataclass(frozen=True)
class PrimaryFailureConfig:
    """Source and physical policy for the two primary screening objectives.

    ``geometry_surrogate`` consumes the PCWM ego trajectory response and uses
    only ego-attacker OBB collision plus ego-footprint off-road risk.  These are
    ranking signals, never simulator-verified failure labels.  ``learned_heads``
    is retained for checkpoints whose explicitly named failure heads have
    already been trained and calibrated on simulator observations.
    """

    mode: Literal["learned_heads", "geometry_surrogate"] = "learned_heads"
    learned_failure_indices: tuple[int, ...] | None = None
    learned_logit_temperatures: tuple[float, ...] | None = None
    require_drivable_sdf: bool = False
    attacker_must_remain_onroad: bool = False
    require_source_vehicle_dimensions: bool = False
    default_ego_length_m: float = 4.8
    default_ego_width_m: float = 2.0
    default_attacker_length_m: float = 4.8
    default_attacker_width_m: float = 2.0
    collision_temperature_m: float = 0.35
    offroad_temperature_m: float = 0.35
    road_boundary_tolerance_m: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in {"learned_heads", "geometry_surrogate"}:
            raise ValueError("primary failure mode must be learned_heads or geometry_surrogate")
        if self.learned_failure_indices is not None:
            indices = self.learned_failure_indices
            if not indices or len(indices) != len(set(indices)) or any(index < 0 for index in indices):
                raise ValueError("learned_failure_indices must contain unique non-negative values")
        if self.learned_logit_temperatures is not None:
            temperatures = self.learned_logit_temperatures
            if not temperatures or any(
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
                or float(value) <= 0.0
                for value in temperatures
            ):
                raise ValueError(
                    "learned_logit_temperatures must contain finite positive values"
                )
            if (
                self.learned_failure_indices is not None
                and len(temperatures) != len(self.learned_failure_indices)
            ):
                raise ValueError(
                    "learned_logit_temperatures must align with learned_failure_indices"
                )
        dimensions = {
            "default_ego_length_m": self.default_ego_length_m,
            "default_ego_width_m": self.default_ego_width_m,
            "default_attacker_length_m": self.default_attacker_length_m,
            "default_attacker_width_m": self.default_attacker_width_m,
            "collision_temperature_m": self.collision_temperature_m,
            "offroad_temperature_m": self.offroad_temperature_m,
        }
        for name, value in dimensions.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise ValueError(f"{name} must be a finite positive real number")
        tolerance = self.road_boundary_tolerance_m
        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, Real)
            or not math.isfinite(float(tolerance))
            or float(tolerance) < 0.0
        ):
            raise ValueError("road_boundary_tolerance_m must be finite and non-negative")


@dataclass(frozen=True)
class TestingEngineConfig:
    """Numerical and physical policy for one screening pass."""

    dt_seconds: float = 0.1
    realism_temperature: float = 1.0
    feasibility: GPUFeasibilityConfig = field(default_factory=GPUFeasibilityConfig)
    primary_failure: PrimaryFailureConfig = field(default_factory=PrimaryFailureConfig)

    def __post_init__(self) -> None:
        if (
            isinstance(self.dt_seconds, bool)
            or not isinstance(self.dt_seconds, Real)
            or not math.isfinite(float(self.dt_seconds))
            or float(self.dt_seconds) <= 0.0
        ):
            raise ValueError("dt_seconds must be a finite positive real number")
        if (
            isinstance(self.realism_temperature, bool)
            or not isinstance(self.realism_temperature, Real)
            or not math.isfinite(float(self.realism_temperature))
            or float(self.realism_temperature) <= 0.0
        ):
            raise ValueError("realism_temperature must be a finite positive real number")


@dataclass(frozen=True)
class TestingScreeningResult:
    """Device-resident dense evidence plus CPU-sized game selections."""

    candidates: Tensor
    attack_mask: Tensor
    failure_probability: Tensor
    learned_failure_probability: Tensor
    predicted_ego_mean: Tensor
    collision_probability: Tensor | None
    offroad_probability: Tensor | None
    uncertainty: Tensor
    novelty_embeddings: Tensor
    interaction_embeddings: Tensor | None
    interaction_sequences: Tensor | None
    realism: Tensor
    valid_mask: Tensor
    planner_valid_mask: Tensor
    attacker_map_valid: Tensor | None
    attacker_onroad: Tensor | None
    ego_minimum_road_clearance_m: Tensor | None
    risk_source: str
    feasibility: GPUFeasibilityResult
    selection: GameSelectionResult
    candidate_shards: tuple[CandidateShard, ...]

    @property
    def dense_scores(self) -> Tensor:
        """Return the selector's backend-native score surface."""

        scores = self.selection.scores
        if not isinstance(scores, Tensor):  # pragma: no cover - defensive contract check
            raise TypeError("tensor screening must produce tensor game scores")
        return scores

    @property
    def selected_indices(self) -> tuple[tuple[int, int | None, int], ...]:
        """Return small CPU/Python ``(batch, planner, candidate)`` indices."""

        return self.selection.selected_indices


def aggregate_failure_probability(
    failure_logits: Tensor,
    failure_indices: Sequence[int] | None = None,
    logit_temperatures: Sequence[float] | None = None,
) -> Tensor:
    """Compute a stable probability that any modeled failure type occurs.

    Failure heads are treated as independent Bernoulli events for screening:
    ``P(any) = 1 - product_f(1 - sigmoid(logit_f))``.  Log-space evaluation
    avoids cancellation and product underflow for confident or numerous heads.
    """

    if not isinstance(failure_logits, Tensor):
        raise TypeError("failure_logits must be a torch.Tensor")
    if failure_logits.ndim != 4 or failure_logits.shape[-1] <= 0:
        raise ValueError("failure_logits must have shape [B,P,K,F] with F > 0")
    logits = failure_logits.float()
    if failure_indices is not None:
        indices = tuple(int(index) for index in failure_indices)
        if not indices or len(indices) != len(set(indices)):
            raise ValueError("failure_indices must be non-empty and unique")
        if min(indices) < 0 or max(indices) >= logits.shape[-1]:
            raise ValueError("failure_indices lie outside the failure-head axis")
        logits = logits[..., list(indices)]
    if logit_temperatures is not None:
        values = tuple(float(value) for value in logit_temperatures)
        if len(values) != logits.shape[-1]:
            raise ValueError(
                "logit_temperatures must have one value per selected failure head"
            )
        if any(not math.isfinite(value) or value <= 0.0 for value in values):
            raise ValueError("logit_temperatures must contain finite positive values")
        temperatures = torch.as_tensor(values, device=logits.device, dtype=logits.dtype)
        logits = logits / temperatures
    log_no_failure = F.logsigmoid(-logits).sum(dim=-1)
    return (-torch.expm1(log_no_failure)).clamp_(0.0, 1.0)


def combine_primary_failure_scores(collision: Tensor, offroad: Tensor) -> Tensor:
    """Combine the only two primary event scores as a stable probability union."""

    if not isinstance(collision, Tensor) or not isinstance(offroad, Tensor):
        raise TypeError("collision and offroad must be torch.Tensor values")
    if collision.shape != offroad.shape:
        raise ValueError("collision and offroad scores must have identical shapes")
    if collision.device != offroad.device:
        raise ValueError("collision and offroad scores must share a device")
    first = collision.float()
    second = offroad.float()
    if not torch.isfinite(first).all() or not torch.isfinite(second).all():
        raise ValueError("primary scores must be finite")
    if torch.any((first < 0.0) | (first > 1.0)) or torch.any(
        (second < 0.0) | (second > 1.0)
    ):
        raise ValueError("primary scores must lie in [0,1]")
    return (first + second - first * second).clamp_(0.0, 1.0)


def aggregate_trajectory_uncertainty(
    ego_logvar: Tensor,
    attack_mask: Tensor,
) -> Tensor:
    """Average predictive variance over valid future steps and state axes."""

    if not isinstance(ego_logvar, Tensor) or ego_logvar.ndim != 5:
        raise ValueError("ego_logvar must have shape [B,P,K,T,D]")
    batch_size, _, candidate_count, horizon, state_dim = ego_logvar.shape
    expected_mask = (batch_size, candidate_count, horizon)
    if not isinstance(attack_mask, Tensor) or tuple(attack_mask.shape) != expected_mask:
        raise ValueError(f"attack_mask must have shape {expected_mask}")
    if attack_mask.dtype != torch.bool:
        raise TypeError("attack_mask must have boolean dtype")
    if attack_mask.device != ego_logvar.device:
        raise ValueError("attack_mask and ego_logvar must share a device")
    variance = torch.exp(ego_logvar.float())
    weights = attack_mask[:, None, :, :, None].to(dtype=variance.dtype)
    numerator = (variance * weights).sum(dim=(-2, -1))
    denominator = weights.sum(dim=(-2, -1)) * state_dim
    return (numerator / denominator.clamp_min(1.0)).clamp_min_(0.0)


class HighThroughputTestingEngine:
    """Run feasibility, planner-world inference, and game selection on one device."""

    def __init__(
        self,
        model: nn.Module,
        normalization: StructuredNormalization,
        selector: BudgetedGameSelector,
        *,
        planner_behavior_encoder: nn.Module | None = None,
        planner_conditioning: str = "planner_id",
        config: TestingEngineConfig | None = None,
        accelerator: AcceleratorConfig | None = None,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if not isinstance(normalization, StructuredNormalization):
            raise TypeError("normalization must be StructuredNormalization")
        if not isinstance(selector, BudgetedGameSelector):
            raise TypeError("selector must be BudgetedGameSelector")
        if planner_behavior_encoder is not None and not isinstance(
            planner_behavior_encoder, nn.Module
        ):
            raise TypeError("planner_behavior_encoder must be a torch module or None")
        if planner_conditioning not in {
            "planner_id",
            "behavior_context",
            "behavior_plus_id",
            "planner_agnostic",
        }:
            raise ValueError("unsupported planner conditioning mode")
        self._validate_normalization(normalization)
        self.model = model.eval()
        self.planner_behavior_encoder = (
            None
            if planner_behavior_encoder is None
            else planner_behavior_encoder.eval()
        )
        self.planner_conditioning = planner_conditioning
        self.normalization = normalization
        self.selector = selector
        self.config = config or TestingEngineConfig()
        if accelerator is None:
            try:
                model_device = next(model.parameters()).device
            except StopIteration:
                model_device = torch.device("cpu")
            accelerator = AcceleratorConfig(
                primary_device=str(model_device),
                inference_devices=(str(model_device),),
                precision=("float32" if model_device.type == "cpu" else "bfloat16"),
            )
        self.accelerator = accelerator
        configure_torch_accelerator(torch, accelerator)
        physical_fusions = {
            "behavior_physical_temporal_selection_v20",
            "behavior_physical_optimizer_isolated_temporal_selection_v21",
            "behavior_physical_failure_residual_temporal_selection_v22",
            "behavior_stable_union_physical_failure_residual_temporal_selection_v23",
            "behavior_explicit_geometry_failure_temporal_selection_v24",
            "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
            "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
            "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
        }
        if getattr(self.model, "behavior_interaction_fusion", None) in physical_fusions:
            bind_normalization = getattr(
                self.model, "set_physical_state_normalization", None
            )
            if not callable(bind_normalization):
                raise TypeError("physical PCWM lacks its normalization binding method")
            bind_normalization(
                torch.as_tensor(normalization.state_mean),
                torch.as_tensor(normalization.state_std),
            )
        self._compiled_model = (
            torch.compile(self.model, mode="reduce-overhead", fullgraph=False)
            if accelerator.compile_model
            else None
        )
        self._normalization_cache: dict[
            tuple[torch.device, torch.dtype], tuple[Tensor, Tensor, Tensor, Tensor]
        ] = {}

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        selector: BudgetedGameSelector,
        *,
        accelerator: AcceleratorConfig,
        config: TestingEngineConfig | None = None,
    ) -> HighThroughputTestingEngine:
        """Reconstruct an inference engine from one versioned PCWM checkpoint."""

        from .models.checkpointing import validate_checkpoint_metadata
        from .models.planner_world_model import PlannerConditionedWorldModel

        device = torch.device(accelerator.primary_device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("PCWM screening requests CUDA, but CUDA is unavailable")
        try:
            checkpoint = torch.load(
                Path(checkpoint_path),
                map_location=device,
                weights_only=False,
            )
        except TypeError:  # pragma: no cover - PyTorch before weights_only
            checkpoint = torch.load(Path(checkpoint_path), map_location=device)
        metadata = validate_checkpoint_metadata(checkpoint)
        if metadata["model_type"] != PlannerConditionedWorldModel.CHECKPOINT_MODEL_TYPE:
            raise ValueError("checkpoint is not a planner-conditioned world model")
        if metadata["model_version"] != PlannerConditionedWorldModel.CHECKPOINT_MODEL_VERSION:
            raise ValueError(
                "incompatible PCWM model_version "
                f"{metadata['model_version']!r}; expected "
                f"{PlannerConditionedWorldModel.CHECKPOINT_MODEL_VERSION!r}. "
                "The active runtime requires the map-conditioned v4 scene encoder; "
                "rebuild and retrain legacy checkpoints."
            )
        model = PlannerConditionedWorldModel(**dict(checkpoint["model_config"]))
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device=device).eval()
        normalization = StructuredNormalization.from_mapping(checkpoint["normalization"])
        conditioning = str(checkpoint.get("planner_conditioning", "planner_id"))
        behavior_encoder: nn.Module | None = None
        encoder_config = checkpoint.get("planner_behavior_encoder_config")
        encoder_state = checkpoint.get("planner_behavior_encoder_state_dict")
        if encoder_config is not None or encoder_state is not None:
            from .models.planner_behavior import PlannerBehaviorEncoder

            if not isinstance(encoder_config, dict) or not isinstance(
                encoder_state, dict
            ):
                raise ValueError(
                    "behavior-conditioned checkpoint has incomplete encoder state"
                )
            behavior_encoder = PlannerBehaviorEncoder(**encoder_config)
            behavior_encoder.load_state_dict(encoder_state)
            behavior_encoder.to(device=device).eval()
        if conditioning in {"behavior_context", "behavior_plus_id"} and (
            behavior_encoder is None
        ):
            raise ValueError(
                "behavior-conditioned checkpoint lacks its planner behavior encoder"
            )
        return cls(
            model,
            normalization,
            selector,
            planner_behavior_encoder=behavior_encoder,
            planner_conditioning=conditioning,
            config=config,
            accelerator=accelerator,
        )

    @staticmethod
    def _validate_normalization(normalization: StructuredNormalization) -> None:
        values = {
            "state_mean": (normalization.state_mean, (4,)),
            "state_std": (normalization.state_std, (4,)),
            "map_mean": (normalization.map_mean, (2,)),
            "map_std": (normalization.map_std, (2,)),
        }
        for name, (raw, expected_shape) in values.items():
            value = np.asarray(raw)
            if value.shape != expected_shape:
                raise ValueError(f"{name} must have shape {expected_shape}")
            if not np.isfinite(value).all():
                raise ValueError(f"{name} must contain only finite values")
            if name.endswith("std") and not np.all(value > 0.0):
                raise ValueError(f"{name} must be strictly positive")

    @staticmethod
    def plan_candidate_shards(
        candidate_count: int, devices: Sequence[str]
    ) -> tuple[CandidateShard, ...]:
        """Expose deterministic candidate sharding for a future coordinator."""

        return candidate_shards(candidate_count, devices)

    def configured_candidate_shards(self, candidate_count: int) -> tuple[CandidateShard, ...]:
        """Return the shard plan implied by the accelerator configuration."""

        return candidate_shards(candidate_count, self.accelerator.inference_devices)

    def _ensure_single_device(self, device: torch.device) -> None:
        if self.accelerator.multi_gpu:
            raise NotImplementedError(
                "this engine executes one replica on one device; use "
                "configured_candidate_shards() to partition candidates for a future "
                "multi-GPU coordinator"
            )
        primary = torch.device(self.accelerator.primary_device)
        if device != primary:
            raise ValueError(f"input tensors are on {device}, but primary_device is {primary}")
        parameter_devices = {parameter.device for parameter in self.model.parameters()}
        buffer_devices = {buffer.device for buffer in self.model.buffers()}
        if self.planner_behavior_encoder is not None:
            parameter_devices.update(
                parameter.device
                for parameter in self.planner_behavior_encoder.parameters()
            )
            buffer_devices.update(
                buffer.device for buffer in self.planner_behavior_encoder.buffers()
            )
        model_devices = parameter_devices | buffer_devices
        if model_devices and model_devices != {device}:
            raise ValueError(
                "single-device screening requires every model parameter and buffer "
                f"on {device}; found {sorted(map(str, model_devices))}"
            )

    def _planner_behavior_inputs(
        self,
        planner_ids: Tensor,
        *,
        batch_size: int,
        planner_behavior_probe: Tensor | None,
        planner_behavior_mask: Tensor | None,
        device: torch.device,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, bool]:
        """Prepare the exact conditioning path used during family-PCWM fitting."""

        if not isinstance(planner_ids, Tensor):
            raise TypeError("planner_ids must be a torch.Tensor")
        if planner_ids.device != device:
            raise ValueError("planner_ids and screening tensors must share a device")
        if planner_ids.ndim == 1:
            planner_count = int(planner_ids.numel())
        elif planner_ids.ndim == 2 and planner_ids.shape[0] == batch_size:
            planner_count = int(planner_ids.shape[1])
        else:
            raise ValueError("planner_ids must have shape [P] or [B,P]")
        if planner_count <= 0:
            raise ValueError("planner_ids must contain at least one planner")

        if self.planner_behavior_encoder is None:
            if planner_behavior_probe is not None or planner_behavior_mask is not None:
                raise ValueError(
                    "legacy PCWM cannot consume planner behavior probe tensors"
                )
            return planner_ids, None, None, None, True

        horizon = int(self.model.horizon)
        expected_probe = (batch_size, planner_count, horizon, 4)
        requires_observed_probe = self.planner_conditioning in {
            "behavior_context",
            "behavior_plus_id",
        }
        if planner_behavior_probe is None:
            if requires_observed_probe:
                raise ValueError(
                    "behavior-conditioned screening requires an attack-independent "
                    "planner behavior probe"
                )
            physical_probe = torch.zeros(
                expected_probe, device=device, dtype=torch.float32
            )
            checked_mask = torch.ones(
                expected_probe[:-1], device=device, dtype=torch.bool
            )
            normalized_probe = physical_probe
        else:
            self._checked_float_tensor(
                planner_behavior_probe, "planner_behavior_probe", 4
            )
            if tuple(planner_behavior_probe.shape) != expected_probe:
                raise ValueError(
                    f"planner_behavior_probe must have shape {expected_probe}"
                )
            if planner_behavior_probe.device != device:
                raise ValueError(
                    "planner_behavior_probe and screening tensors must share a device"
                )
            checked_mask = self._checked_mask(
                planner_behavior_mask,
                expected_probe[:-1],
                planner_behavior_probe,
                "planner_behavior_mask",
            )
            if not bool(checked_mask.any(dim=-1).all().item()):
                raise ValueError("every planner behavior probe must be non-empty")
            self._require_finite_valid(
                planner_behavior_probe,
                checked_mask,
                "planner_behavior_probe",
            )
            state_mean, state_std, _, _ = self._normalization_tensors(device)
            normalized_probe = self._masked_normalize(
                planner_behavior_probe,
                checked_mask,
                state_mean,
                state_std,
            )
        if self.planner_conditioning in {"planner_id", "planner_agnostic"}:
            # Capacity-matched controls saw this same canonical null sequence
            # during training, so observed behavior must not leak into them.
            normalized_probe = torch.zeros_like(normalized_probe)
            checked_mask = torch.ones_like(checked_mask, dtype=torch.bool)
        behavior_context = self.planner_behavior_encoder(
            normalized_probe,
            checked_mask,
        )
        use_planner_id = self.planner_conditioning in {
            "planner_id",
            "behavior_plus_id",
        }
        model_planner_ids = planner_ids if use_planner_id else None
        return (
            model_planner_ids,
            behavior_context,
            checked_mask,
            normalized_probe,
            use_planner_id,
        )

    @staticmethod
    def _attacker_boundary_kinematics(
        scene: StructuredSceneTensors,
        attacker_mask: Tensor,
        dt: float | Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Recover the last state and pre-anchor acceleration from history."""

        if isinstance(dt, Tensor):
            if dt.ndim != 0 or dt.device != scene.device or not dt.is_floating_point():
                raise ValueError(
                    "anchored screening requires one floating scalar dt on-device"
                )
            step = dt.float()
        elif isinstance(dt, Real) and not isinstance(dt, bool):
            step = torch.as_tensor(float(dt), device=scene.device)
        else:
            raise TypeError("anchored screening dt must be a positive scalar")
        if not bool(torch.isfinite(step) & step.gt(0.0)):
            raise ValueError("anchored screening dt must be finite and positive")
        if not bool(attacker_mask.any(dim=-1).all().item()):
            raise ValueError("attacker history must contain an anchor state")
        batch_size, history_steps = attacker_mask.shape
        indices = torch.arange(history_steps, device=scene.device)[None]
        last = torch.where(attacker_mask, indices, -1).amax(dim=-1)
        before_last = attacker_mask & (indices < last[:, None])
        previous = torch.where(before_last, indices, -1).amax(dim=-1)
        batch = torch.arange(batch_size, device=scene.device)
        anchor = scene.attacker_history[batch, last].float()
        has_previous = previous.ge(0)
        previous_state = scene.attacker_history[
            batch, previous.clamp_min(0)
        ].float()
        acceleration = torch.where(
            has_previous,
            (anchor[:, 2] - previous_state[:, 2]) / step,
            torch.zeros(batch_size, device=scene.device),
        )
        yaw_delta = anchor[:, 3] - previous_state[:, 3]
        yaw_rate = torch.atan2(yaw_delta.sin(), yaw_delta.cos()) / step
        lateral_acceleration = torch.where(
            has_previous,
            0.5 * (anchor[:, 2] + previous_state[:, 2]) * yaw_rate,
            torch.zeros(batch_size, device=scene.device),
        )
        return anchor, acceleration, lateral_acceleration

    @staticmethod
    def _checked_float_tensor(value: Tensor, name: str, rank: int) -> None:
        if not isinstance(value, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.ndim != rank:
            raise ValueError(f"{name} must have rank {rank}, got {tuple(value.shape)}")
        if not value.is_floating_point():
            raise TypeError(f"{name} must have floating-point dtype")

    @staticmethod
    def _checked_mask(
        value: Tensor | None,
        shape: tuple[int, ...],
        reference: Tensor,
        name: str,
    ) -> Tensor:
        if value is None:
            return torch.ones(shape, dtype=torch.bool, device=reference.device)
        if not isinstance(value, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tuple(value.shape) != shape:
            raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}")
        if value.dtype != torch.bool:
            raise TypeError(f"{name} must have boolean dtype")
        if value.device != reference.device:
            raise ValueError(f"{name} and its data tensor must share a device")
        return value

    def _normalization_tensors(
        self, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        key = (device, dtype)
        cached = self._normalization_cache.get(key)
        if cached is not None:
            return cached
        tensors = (
            torch.as_tensor(self.normalization.state_mean, device=device, dtype=dtype),
            torch.as_tensor(self.normalization.state_std, device=device, dtype=dtype),
            torch.as_tensor(self.normalization.map_mean, device=device, dtype=dtype),
            torch.as_tensor(self.normalization.map_std, device=device, dtype=dtype),
        )
        self._normalization_cache[key] = tensors
        return tensors

    @staticmethod
    def _require_finite_valid(value: Tensor, mask: Tensor, name: str) -> None:
        valid_components = mask.unsqueeze(-1)
        if not bool((torch.isfinite(value) | ~valid_components).all().item()):
            raise ValueError(f"{name} contains NaN or infinity at a valid position")

    @staticmethod
    def _masked_normalize(
        value: Tensor,
        mask: Tensor,
        mean: Tensor,
        std: Tensor,
    ) -> Tensor:
        normalized = (value.float() - mean) / std
        normalized = normalized.masked_fill(~mask.unsqueeze(-1), 0.0)
        return torch.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)

    def _normalize_scene(self, scene: StructuredSceneTensors) -> tuple[dict[str, Tensor], int]:
        self._checked_float_tensor(scene.ego_history, "ego_history", 3)
        self._checked_float_tensor(scene.attacker_history, "attacker_history", 3)
        self._checked_float_tensor(scene.neighbor_history, "neighbor_history", 4)
        self._checked_float_tensor(scene.map_context, "map_context", 3)
        batch_size = int(scene.ego_history.shape[0])
        if batch_size <= 0:
            raise ValueError("scene batch must be non-empty")
        history_steps = int(scene.ego_history.shape[1])
        if scene.ego_history.shape[-1] != 4:
            raise ValueError("ego_history must end in four physical state components")
        expected_agent = (batch_size, history_steps, 4)
        if tuple(scene.attacker_history.shape) != expected_agent:
            raise ValueError("attacker_history must match ego_history [B,H,4]")
        if tuple(scene.neighbor_history.shape[:1] + scene.neighbor_history.shape[2:]) != (
            batch_size,
            history_steps,
            4,
        ):
            raise ValueError("neighbor_history must have shape [B,N,H,4]")
        if scene.map_context.shape[0] != batch_size or scene.map_context.shape[-1] != 2:
            raise ValueError("map_context must have shape [B,M,2]")
        tensors = (
            scene.ego_history,
            scene.attacker_history,
            scene.neighbor_history,
            scene.map_context,
        )
        if any(value.device != scene.device for value in tensors):
            raise ValueError("all structured scene tensors must share a device")

        neighbor_count = int(scene.neighbor_history.shape[1])
        map_points = int(scene.map_context.shape[1])
        masks = {
            "ego_history_mask": self._checked_mask(
                scene.ego_history_mask,
                (batch_size, history_steps),
                scene.ego_history,
                "ego_history_mask",
            ),
            "attacker_history_mask": self._checked_mask(
                scene.attacker_history_mask,
                (batch_size, history_steps),
                scene.attacker_history,
                "attacker_history_mask",
            ),
            "neighbor_history_mask": self._checked_mask(
                scene.neighbor_history_mask,
                (batch_size, neighbor_count, history_steps),
                scene.neighbor_history,
                "neighbor_history_mask",
            ),
            "map_mask": self._checked_mask(
                scene.map_mask,
                (batch_size, map_points),
                scene.map_context,
                "map_mask",
            ),
        }
        self._require_finite_valid(scene.ego_history, masks["ego_history_mask"], "ego_history")
        self._require_finite_valid(
            scene.attacker_history,
            masks["attacker_history_mask"],
            "attacker_history",
        )
        self._require_finite_valid(
            scene.neighbor_history,
            masks["neighbor_history_mask"],
            "neighbor_history",
        )
        self._require_finite_valid(scene.map_context, masks["map_mask"], "map_context")
        state_mean, state_std, map_mean, map_std = self._normalization_tensors(scene.device)
        normalized = {
            "ego_history": self._masked_normalize(
                scene.ego_history, masks["ego_history_mask"], state_mean, state_std
            ),
            "attacker_history": self._masked_normalize(
                scene.attacker_history,
                masks["attacker_history_mask"],
                state_mean,
                state_std,
            ),
            "neighbor_history": self._masked_normalize(
                scene.neighbor_history,
                masks["neighbor_history_mask"],
                state_mean,
                state_std,
            ),
            "map_context": self._masked_normalize(
                scene.map_context, masks["map_mask"], map_mean, map_std
            ),
            **masks,
        }
        if bool(getattr(self.model, "use_drivable_sdf", False)):
            geometry = scene.drivable_sdf
            if geometry is None:
                raise ValueError(
                    "SDF-enabled planner-world model requires scene.drivable_sdf"
                )
            if geometry.device != scene.device or geometry.batch_size != batch_size:
                raise ValueError(
                    "scene.drivable_sdf must share the structured scene device and batch"
                )
            normalized["drivable_sdf_grid"] = geometry.grid[:, 0].float()
            normalized["drivable_geometry_valid"] = geometry.geometry_valid
            if getattr(self.model, "behavior_interaction_fusion", None) in {
                "behavior_explicit_geometry_failure_temporal_selection_v24",
                "behavior_nominal_residual_explicit_geometry_temporal_selection_v25",
                "behavior_nominal_residual_geometry_anchored_temporal_selection_v26",
                "behavior_nominal_residual_geometry_amplified_temporal_selection_v27",
            }:
                dimension_values = {
                    "ego_size_m": scene.ego_size_m,
                    "attacker_size_m": scene.attacker_size_m,
                }
                dimension_masks = {
                    "ego_size_valid": scene.ego_size_valid,
                    "attacker_size_valid": scene.attacker_size_valid,
                }
                for name, value in dimension_values.items():
                    if (
                        not isinstance(value, Tensor)
                        or tuple(value.shape) != (batch_size, 2)
                        or value.device != scene.device
                        or not value.is_floating_point()
                        or not torch.isfinite(value).all()
                        or not torch.all(value > 0.0)
                    ):
                        raise ValueError(
                            f"v24 requires source-valid {name} with shape [B,2]"
                        )
                for name, value in dimension_masks.items():
                    if (
                        not isinstance(value, Tensor)
                        or tuple(value.shape) != (batch_size,)
                        or value.device != scene.device
                        or value.dtype != torch.bool
                        or not torch.all(value)
                    ):
                        raise ValueError(
                            f"v24 requires all-true {name} with shape [B]"
                        )
                normalized.update(
                    {
                        "drivable_grid_origin_xy": geometry.origin_xy.float(),
                        "drivable_grid_resolution_m": geometry.resolution_m.float(),
                        "drivable_metric_metadata_valid": torch.ones(
                            batch_size,
                            dtype=torch.bool,
                            device=scene.device,
                        ),
                        "ego_size_m": scene.ego_size_m.float(),  # type: ignore[union-attr]
                        "ego_size_valid": scene.ego_size_valid,
                        "attacker_size_m": scene.attacker_size_m.float(),  # type: ignore[union-attr]
                        "attacker_size_valid": scene.attacker_size_valid,
                    }
                )
        return normalized, batch_size

    def prepare_scene(
        self,
        scene: StructuredSceneTensors,
        *,
        nominal_behavior_probe: Tensor | None = None,
    ) -> PreparedTestingScene:
        """Encode one scene and freeze the attack-independent nominal intent.

        Behavior-conditioned checkpoints require the actual black-box nominal
        probe.  This keeps Flow candidate generation and subsequent PCWM
        screening on one definition of planner intent instead of silently
        falling back to the legacy scene-only nominal head.
        """

        if not isinstance(scene, StructuredSceneTensors):
            raise TypeError("scene must be StructuredSceneTensors")
        self._ensure_single_device(scene.device)
        normalized_scene, batch_size = self._normalize_scene(scene)
        requires_probe = self.planner_conditioning in {
            "behavior_context",
            "behavior_plus_id",
        }
        if requires_probe and nominal_behavior_probe is None:
            raise ValueError(
                "behavior-conditioned scene preparation requires one attack-independent "
                "nominal behavior probe"
            )
        if nominal_behavior_probe is not None:
            self._checked_float_tensor(
                nominal_behavior_probe, "nominal_behavior_probe", 3
            )
            expected = (batch_size, int(self.model.horizon), 4)
            if tuple(nominal_behavior_probe.shape) != expected:
                raise ValueError(f"nominal_behavior_probe must have shape {expected}")
            if nominal_behavior_probe.device != scene.device:
                raise ValueError(
                    "nominal_behavior_probe and scene tensors must share a device"
                )
            if not torch.isfinite(nominal_behavior_probe).all():
                raise ValueError("nominal_behavior_probe contains NaN or infinity")
        nominal_method = getattr(self.model, "predict_nominal_from_scene", None)
        if not callable(nominal_method):
            raise TypeError(
                "planner-world model lacks the attack-independent nominal intent head"
            )
        with torch.inference_mode(), autocast_context(
            torch,
            self.accelerator.primary_device,
            self.accelerator.precision,
        ):
            encoded_scene = self.model.encode_scene(**normalized_scene)
            nominal = nominal_method(encoded_scene)
        required = {"nominal_ego_mean", "nominal_ego_logvar"}
        if not isinstance(nominal, dict) or required.difference(nominal):
            raise ValueError(
                "nominal head must return nominal_ego_mean and nominal_ego_logvar"
            )
        mean = nominal["nominal_ego_mean"]
        logvar = nominal["nominal_ego_logvar"]
        if (
            not isinstance(mean, Tensor)
            or not isinstance(logvar, Tensor)
            or mean.ndim != 3
            or tuple(logvar.shape) != tuple(mean.shape)
            or tuple(mean.shape[:1]) != (batch_size,)
            or mean.shape[-1] != 4
        ):
            raise ValueError("nominal head outputs must have matching shape [B,T,4]")
        if mean.device != scene.device or logvar.device != scene.device:
            raise ValueError("nominal head outputs must remain on the scene device")
        state_mean, state_std, _, _ = self._normalization_tensors(scene.device)
        physical_mean = mean.float() * state_std + state_mean
        physical_logvar = logvar.float() + 2.0 * torch.log(state_std)
        nominal_source = "scene_only_pcwm_nominal_head"
        if nominal_behavior_probe is not None:
            physical_mean = nominal_behavior_probe.float()
            nominal_source = "attack_independent_planner_behavior_probe"
        if not torch.isfinite(physical_mean).all() or not torch.isfinite(
            physical_logvar
        ).all():
            raise ValueError("nominal head produced NaN or infinity")
        return PreparedTestingScene(
            source=scene,
            normalized_scene=normalized_scene,
            encoded_scene=encoded_scene,
            nominal_ego_mean=physical_mean,
            nominal_ego_logvar=physical_logvar,
            batch_size=batch_size,
            nominal_source=nominal_source,
        )

    @staticmethod
    def _vehicle_sizes(
        scene: StructuredSceneTensors,
        reference: Tensor,
        config: PrimaryFailureConfig,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        batch_size = scene.batch_size

        if config.require_source_vehicle_dimensions:
            validity_values = {
                "ego_size_valid": scene.ego_size_valid,
                "attacker_size_valid": scene.attacker_size_valid,
            }
            for name, value in validity_values.items():
                if value is None:
                    raise ValueError(
                        "geometry_surrogate requires explicit source vehicle-size "
                        f"provenance; {name} is missing"
                    )
                if not isinstance(value, Tensor):
                    raise TypeError(f"{name} must be a torch.Tensor or None")
                if tuple(value.shape) != (batch_size,) or value.dtype != torch.bool:
                    raise ValueError(f"{name} must be boolean with shape [{batch_size}]")
                if value.device != reference.device:
                    raise ValueError(f"{name} and scene tensors must share a device")
                if not bool(value.all().item()):
                    raise ValueError(
                        "geometry_surrogate requires source vehicle dimensions for "
                        f"every scene; {name} contains invalid rows"
                    )

        def checked(
            value: Tensor | None,
            *,
            default_length: float,
            default_width: float,
            name: str,
        ) -> tuple[Tensor, Tensor]:
            if value is None:
                return (
                    torch.full(
                        (batch_size,),
                        float(default_length),
                        device=reference.device,
                        dtype=torch.float32,
                    ),
                    torch.full(
                        (batch_size,),
                        float(default_width),
                        device=reference.device,
                        dtype=torch.float32,
                    ),
                )
            if not isinstance(value, Tensor):
                raise TypeError(f"{name} must be a torch.Tensor or None")
            if tuple(value.shape) != (batch_size, 2):
                raise ValueError(f"{name} must have shape [{batch_size},2] as [length,width]")
            if not value.is_floating_point():
                raise TypeError(f"{name} must have floating-point dtype")
            if value.device != reference.device:
                raise ValueError(f"{name} and scene tensors must share a device")
            physical = value.float()
            if not torch.isfinite(physical).all() or torch.any(physical <= 0.0):
                raise ValueError(f"{name} must contain finite positive dimensions")
            return physical[:, 0], physical[:, 1]

        ego_length, ego_width = checked(
            scene.ego_size_m,
            default_length=config.default_ego_length_m,
            default_width=config.default_ego_width_m,
            name="ego_size_m",
        )
        attacker_length, attacker_width = checked(
            scene.attacker_size_m,
            default_length=config.default_attacker_length_m,
            default_width=config.default_attacker_width_m,
            name="attacker_size_m",
        )
        return ego_length, ego_width, attacker_length, attacker_width

    def _geometry_primary_scores(
        self,
        scene: StructuredSceneTensors,
        candidates: Tensor,
        predictions: dict[str, Tensor],
        attack_mask: Tensor,
        candidate_valid: Tensor,
        state_mean: Tensor,
        state_std: Tensor,
    ) -> tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor | None,
        Tensor | None,
        Tensor | None,
    ]:
        """Build collision/off-road screening scores in physical coordinates."""

        config = self.config.primary_failure
        if "ego_mean" not in predictions:
            raise ValueError("geometry_surrogate requires planner-world output ego_mean")
        ego_mean = predictions["ego_mean"]
        if ego_mean.ndim != 5 or ego_mean.shape[-1] != 4:
            raise ValueError("ego_mean must have shape [B,P,K,T,4]")
        expected_prefix = (
            candidates.shape[0],
            ego_mean.shape[1],
            candidates.shape[1],
            candidates.shape[2],
        )
        if tuple(ego_mean.shape[:4]) != tuple(expected_prefix):
            raise ValueError("ego_mean does not align with candidates [B,P,K,T]")
        physical_ego = ego_mean.float() * state_std + state_mean
        time_valid = attack_mask & candidate_valid[:, :, None]
        ego_finite = torch.isfinite(physical_ego).all(dim=-1)
        ego_length, ego_width, attacker_length, attacker_width = self._vehicle_sizes(
            scene, candidates, config
        )
        obb = aligned_obb_sat(
            physical_ego,
            candidates,
            ego_length=ego_length,
            ego_width=ego_width,
            attack_length=attacker_length,
            attack_width=attacker_width,
            ego_mask=ego_finite,
            attack_mask=time_valid,
        )
        expected_pair_time = time_valid[:, None].expand_as(obb.valid_mask)
        pair_complete = ((~expected_pair_time) | obb.valid_mask).all(dim=-1)
        pair_complete &= time_valid.any(dim=-1)[:, None]
        maximum_collision_margin = obb.collision_margin.amax(dim=-1)
        collision_score = torch.sigmoid(
            maximum_collision_margin / float(config.collision_temperature_m)
        )
        collision_score = torch.where(
            pair_complete, collision_score, torch.zeros_like(collision_score)
        )

        sdf = scene.drivable_sdf
        if sdf is not None:
            if sdf.device != candidates.device:
                raise ValueError("drivable_sdf and scene tensors must share a device")
            if sdf.batch_size != scene.batch_size:
                raise ValueError("drivable_sdf batch size must match the scene")
            attacker_query = query_sdf_footprints(
                sdf,
                candidates,
                length_m=attacker_length,
                width_m=attacker_width,
                boundary_tolerance_m=config.road_boundary_tolerance_m,
            )
            attacker_map_valid = ((~time_valid) | attacker_query.valid).all(dim=-1)
            attacker_map_valid &= time_valid.any(dim=-1)
            attacker_onroad = ((~time_valid) | attacker_query.onroad).all(dim=-1)
            attacker_onroad &= attacker_map_valid

            ego_query = query_sdf_footprints(
                sdf,
                physical_ego,
                length_m=ego_length,
                width_m=ego_width,
                boundary_tolerance_m=config.road_boundary_tolerance_m,
            )
            ego_map_complete = ((~expected_pair_time) | ego_query.valid).all(dim=-1)
            ego_map_complete &= time_valid.any(dim=-1)[:, None]
            clearance = torch.where(
                expected_pair_time,
                ego_query.minimum_signed_distance_m,
                torch.full_like(ego_query.minimum_signed_distance_m, torch.inf),
            ).amin(dim=-1)
            # Raster cells and lane-width geometry have a declared boundary
            # uncertainty.  Apply the same tolerance to the continuous score
            # that ``query_sdf_footprints`` uses for its on/off-road decision;
            # otherwise a tolerated footprint could still receive >0.5 risk.
            tolerated_clearance = clearance + float(
                config.road_boundary_tolerance_m
            )
            offroad_score = torch.sigmoid(
                -tolerated_clearance / float(config.offroad_temperature_m)
            )
            offroad_score = torch.where(
                ego_map_complete, offroad_score, torch.zeros_like(offroad_score)
            )
            planner_valid = pair_complete & ego_map_complete
            if config.attacker_must_remain_onroad:
                candidate_valid = candidate_valid & attacker_map_valid & attacker_onroad
            planner_valid &= candidate_valid[:, None]
        else:
            if config.require_drivable_sdf:
                raise ValueError(
                    "geometry_surrogate requires explicit drivable_sdf; legacy "
                    "map_context cannot establish off-road geometry"
                )
            offroad_score = torch.zeros_like(collision_score)
            planner_valid = pair_complete & candidate_valid[:, None]
            attacker_map_valid = None
            attacker_onroad = None
            clearance = None

        primary_score = combine_primary_failure_scores(collision_score, offroad_score)
        primary_score = primary_score.masked_fill(~planner_valid, 0.0)
        return (
            primary_score,
            collision_score,
            offroad_score,
            planner_valid,
            attacker_map_valid,
            attacker_onroad,
            clearance,
        )

    def screen(
        self,
        scene: StructuredSceneTensors,
        candidates: Tensor,
        planner_ids: Tensor,
        *,
        planner_behavior_probe: Tensor | None = None,
        planner_behavior_mask: Tensor | None = None,
        attack_mask: Tensor | None = None,
        dt: float | Tensor | None = None,
        batch_ids: Sequence[str] | None = None,
        planner_names: Sequence[str] | None = None,
        candidate_ids: Sequence[Sequence[str]] | None = None,
        prepared_scene: PreparedTestingScene | None = None,
    ) -> TestingScreeningResult:
        """Screen physical candidates without copying dense arrays to the CPU."""

        self._checked_float_tensor(candidates, "candidates", 4)
        if candidates.shape[-1] != 4 or candidates.shape[1] <= 0:
            raise ValueError("candidates must have shape [B,K,T,4] with K > 0")
        if candidates.device != scene.device:
            raise ValueError("scene and candidates must share a device")
        self._ensure_single_device(candidates.device)
        if prepared_scene is None:
            normalized_scene, batch_size = self._normalize_scene(scene)
        else:
            if not isinstance(prepared_scene, PreparedTestingScene):
                raise TypeError("prepared_scene must be PreparedTestingScene")
            if prepared_scene.source is not scene:
                raise ValueError("prepared_scene was built from a different scene object")
            if prepared_scene.nominal_ego_mean.device != scene.device:
                raise ValueError("prepared_scene and scene must share a device")
            normalized_scene = prepared_scene.normalized_scene
            batch_size = prepared_scene.batch_size
        if int(candidates.shape[0]) != batch_size:
            raise ValueError("candidate batch dimension must match the scene batch")
        if int(candidates.shape[2]) <= 0:
            raise ValueError("candidate horizon must be non-empty")
        checked_attack_mask = self._checked_mask(
            attack_mask,
            tuple(int(size) for size in candidates.shape[:3]),
            candidates,
            "attack_mask",
        )
        step_seconds = self.config.dt_seconds if dt is None else dt

        with torch.inference_mode():
            # Feasibility must include the observed history-to-candidate boundary
            # in physical units, before any learned-data scaling.
            (
                attacker_anchor,
                previous_acceleration,
                previous_lateral_acceleration,
            ) = self._attacker_boundary_kinematics(
                scene,
                normalized_scene["attacker_history_mask"],
                step_seconds,
            )
            feasibility = evaluate_anchored_gpu_feasibility(
                candidates,
                step_seconds,
                anchor_states=attacker_anchor,
                previous_acceleration_mps2=previous_acceleration,
                previous_lateral_acceleration_mps2=(
                    previous_lateral_acceleration
                ),
                time_mask=checked_attack_mask,
                config=self.config.feasibility,
            )
            state_mean, state_std, _, _ = self._normalization_tensors(candidates.device)
            normalized_candidates = self._masked_normalize(
                candidates, checked_attack_mask, state_mean, state_std
            )
            # Invalid candidates are still passed through one batched model call,
            # but sanitized so they cannot inject NaNs into otherwise valid scores.
            normalized_candidates = normalized_candidates.masked_fill(
                ~feasibility.valid[:, :, None, None], 0.0
            )
            model_attack_mask = checked_attack_mask & feasibility.valid[:, :, None]
            empty = ~model_attack_mask.any(dim=-1)
            if bool(empty.any().item()):
                model_attack_mask = model_attack_mask.clone()
                model_attack_mask[..., 0] |= empty

            (
                model_planner_ids,
                planner_behavior_context,
                checked_behavior_mask,
                normalized_behavior_probe,
                use_planner_id,
            ) = self._planner_behavior_inputs(
                planner_ids,
                batch_size=batch_size,
                planner_behavior_probe=planner_behavior_probe,
                planner_behavior_mask=planner_behavior_mask,
                device=candidates.device,
            )
            behavior_kwargs = (
                {}
                if self.planner_behavior_encoder is None
                else {
                    "planner_behavior_context": planner_behavior_context,
                    "planner_behavior_mask": checked_behavior_mask,
                    "planner_behavior_probe": normalized_behavior_probe,
                    "use_planner_id": use_planner_id,
                }
            )

            with autocast_context(
                torch,
                self.accelerator.primary_device,
                self.accelerator.precision,
            ):
                if self._compiled_model is None or prepared_scene is not None:
                    encoded_scene = (
                        prepared_scene.encoded_scene
                        if prepared_scene is not None
                        else self.model.encode_scene(**normalized_scene)
                    )
                    predictions = self.model.predict_from_scene(
                        encoded_scene,
                        normalized_candidates,
                        model_planner_ids,
                        attack_mask=model_attack_mask,
                        candidate_chunk_size=self.accelerator.candidate_chunk_size,
                        **behavior_kwargs,
                    )
                else:
                    predictions = self._compiled_model(
                        **normalized_scene,
                        attack_candidates=normalized_candidates,
                        planner_ids=model_planner_ids,
                        attack_mask=model_attack_mask,
                        candidate_chunk_size=self.accelerator.candidate_chunk_size,
                        **behavior_kwargs,
                    )

            required = {
                "failure_logits",
                "ego_mean",
                "ego_logvar",
                "novelty_embedding",
            }
            if self.config.primary_failure.mode == "geometry_surrogate":
                required.add("ego_mean")
            missing = required.difference(predictions)
            if missing:
                raise ValueError(f"planner-world output is missing {sorted(missing)}")
            output_devices = {predictions[name].device for name in required}
            if output_devices != {candidates.device}:
                raise ValueError(
                    "single-device screening requires planner-world heads to return "
                    f"on {candidates.device}; found {sorted(map(str, output_devices))}"
                )
            learned_failure_probability = aggregate_failure_probability(
                predictions["failure_logits"],
                self.config.primary_failure.learned_failure_indices,
                self.config.primary_failure.learned_logit_temperatures,
            )
            uncertainty = aggregate_trajectory_uncertainty(
                predictions["ego_logvar"], checked_attack_mask
            )
            predicted_ego_mean = predictions["ego_mean"].float() * state_std + state_mean
            novelty_embeddings = predictions["novelty_embedding"].float()
            interaction_embeddings = predictions.get("interaction_embedding")
            if interaction_embeddings is not None:
                interaction_embeddings = interaction_embeddings.float()
            interaction_sequences = predictions.get("interaction_sequence")
            if interaction_sequences is not None:
                interaction_sequences = interaction_sequences.float()
            candidate_valid = feasibility.valid
            planner_count = int(learned_failure_probability.shape[1])
            collision_probability = None
            offroad_probability = None
            attacker_map_valid = None
            attacker_onroad = None
            ego_minimum_road_clearance_m = None
            if self.config.primary_failure.mode == "geometry_surrogate":
                (
                    failure_probability,
                    collision_probability,
                    offroad_probability,
                    planner_valid_mask,
                    attacker_map_valid,
                    attacker_onroad,
                    ego_minimum_road_clearance_m,
                ) = self._geometry_primary_scores(
                    scene,
                    candidates,
                    predictions,
                    checked_attack_mask,
                    candidate_valid,
                    state_mean,
                    state_std,
                )
                if self.config.primary_failure.attacker_must_remain_onroad:
                    assert attacker_map_valid is not None and attacker_onroad is not None
                    candidate_valid = candidate_valid & attacker_map_valid & attacker_onroad
                risk_source = "pcwm_response_geometry_surrogate"
            else:
                failure_probability = learned_failure_probability
                sdf = scene.drivable_sdf
                if self.config.primary_failure.require_drivable_sdf and sdf is None:
                    raise ValueError(
                        "learned-head screening requires explicit drivable_sdf for "
                        "the physical attacker-road constraint"
                    )
                if sdf is not None:
                    if sdf.device != candidates.device:
                        raise ValueError("drivable_sdf and scene tensors must share a device")
                    if sdf.batch_size != scene.batch_size:
                        raise ValueError("drivable_sdf batch size must match the scene")
                    _, _, attacker_length, attacker_width = self._vehicle_sizes(
                        scene, candidates, self.config.primary_failure
                    )
                    time_valid = checked_attack_mask & candidate_valid[:, :, None]
                    attacker_query = query_sdf_footprints(
                        sdf,
                        candidates,
                        length_m=attacker_length,
                        width_m=attacker_width,
                        boundary_tolerance_m=(
                            self.config.primary_failure.road_boundary_tolerance_m
                        ),
                    )
                    attacker_map_valid = ((~time_valid) | attacker_query.valid).all(dim=-1)
                    attacker_map_valid &= time_valid.any(dim=-1)
                    attacker_onroad = ((~time_valid) | attacker_query.onroad).all(dim=-1)
                    attacker_onroad &= attacker_map_valid
                    if self.config.primary_failure.attacker_must_remain_onroad:
                        candidate_valid = (
                            candidate_valid & attacker_map_valid & attacker_onroad
                        )
                planner_valid_mask = candidate_valid[:, None].expand(
                    -1, planner_count, -1
                )
                risk_source = "learned_failure_heads"
            safe_cost = torch.nan_to_num(
                feasibility.cost.float(),
                nan=torch.inf,
                posinf=torch.inf,
                neginf=torch.inf,
            )
            realism = torch.exp(-safe_cost / float(self.config.realism_temperature)).masked_fill(
                ~candidate_valid, 0.0
            )
            selection = self.selector.select(
                failure_probability,
                uncertainty,
                novelty_embeddings,
                realism=realism,
                valid_mask=planner_valid_mask,
                batch_ids=batch_ids,
                planner_names=planner_names,
                candidate_ids=candidate_ids,
            )

        return TestingScreeningResult(
            candidates=candidates,
            attack_mask=checked_attack_mask,
            failure_probability=failure_probability,
            learned_failure_probability=learned_failure_probability,
            predicted_ego_mean=predicted_ego_mean,
            collision_probability=collision_probability,
            offroad_probability=offroad_probability,
            uncertainty=uncertainty,
            novelty_embeddings=novelty_embeddings,
            interaction_embeddings=interaction_embeddings,
            interaction_sequences=interaction_sequences,
            realism=realism,
            valid_mask=candidate_valid,
            planner_valid_mask=planner_valid_mask,
            attacker_map_valid=attacker_map_valid,
            attacker_onroad=attacker_onroad,
            ego_minimum_road_clearance_m=ego_minimum_road_clearance_m,
            risk_source=risk_source,
            feasibility=feasibility,
            selection=selection,
            candidate_shards=candidate_shards(int(candidates.shape[1]), (str(candidates.device),)),
        )

    def screen_generated(
        self,
        generator: Any,
        scene: StructuredSceneTensors,
        observation: Any,
        nominal_intent: Any,
        risk_type: str,
        num_candidates: int,
        rng: np.random.Generator,
        planner_ids: Tensor,
        **screen_kwargs: Any,
    ) -> TestingScreeningResult:
        """Thin Flow-generator bridge that preserves the returned device tensor."""

        generated = generator.generate_tensor(
            observation,
            nominal_intent,
            risk_type,
            num_candidates,
            rng,
        )
        if not isinstance(generated, Tensor):
            raise TypeError("generator.generate_tensor must return a torch.Tensor")
        if generated.ndim != 3:
            raise ValueError("generated candidates must have shape [K,T,4]")
        if scene.batch_size != 1:
            raise ValueError("screen_generated currently requires a single scene")
        return self.screen(
            scene,
            generated.unsqueeze(0),
            planner_ids,
            **screen_kwargs,
        )


__all__ = [
    "HighThroughputTestingEngine",
    "PreparedTestingScene",
    "PrimaryFailureConfig",
    "StructuredSceneTensors",
    "TestingEngineConfig",
    "TestingScreeningResult",
    "aggregate_failure_probability",
    "aggregate_trajectory_uncertainty",
    "combine_primary_failure_scores",
]
