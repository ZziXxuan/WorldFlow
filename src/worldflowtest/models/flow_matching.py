"""Conditional flow matching for short-horizon tester-agent trajectories.

The implementation uses the linear optimal-transport conditional path

    x_t = (1 - t) x_0 + t x_1,

whose target velocity is ``x_1 - x_0``.  The same conditioned Transformer
backbone is also reused by the DDPM baseline so that backbone capacity is not
confounded with the choice of generative process.

In the paper pipeline this is the *candidate generator*, not the safety judge:
it proposes ``[B, T, 4]`` trajectories in ``(x, y, speed, yaw)`` coordinates.
Feasibility filtering, response prediction, ranking, and simulator verification
are deliberately handled elsewhere.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .checkpointing import VersionedCheckpointMixin


def _masked_mse(
    prediction: Tensor,
    target: Tensor,
    mask: Optional[Tensor],
    reduction: Literal["mean", "sum", "none"],
) -> Tensor:
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target must share a shape, got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    if prediction.device != target.device or prediction.dtype != target.dtype:
        raise ValueError("prediction and target must share a device and dtype")
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")
    accumulation_dtype = (
        torch.float32
        if prediction.dtype in {torch.float16, torch.bfloat16}
        else prediction.dtype
    )
    squared = (prediction - target).to(dtype=accumulation_dtype).square()
    if mask is None:
        if reduction == "none":
            return squared
        return squared.sum() if reduction == "sum" else squared.mean()
    expected = prediction.shape[:2]
    if tuple(mask.shape) != tuple(expected):
        raise ValueError(f"mask must have shape {tuple(expected)}, got {tuple(mask.shape)}")
    if mask.device != prediction.device:
        raise ValueError("mask and prediction must share a device")
    if mask.is_complex():
        raise TypeError("mask must be boolean or real valued")
    weight = mask.to(dtype=accumulation_dtype)
    if not torch.all(torch.isfinite(weight)) or torch.any(weight < 0):
        raise ValueError("mask values must be finite and non-negative")
    weight = weight.unsqueeze(-1)
    masked = squared * weight
    if reduction == "none":
        return masked
    if reduction == "sum":
        return masked.sum()
    denominator = weight.sum() * prediction.shape[-1]
    # A fully masked batch returns a differentiable zero instead of NaN.
    return masked.sum() / denominator.clamp_min(1.0)


class _SinusoidalTimeEmbedding(nn.Module):
    """Embed continuous scalar times while preserving the input dtype/device."""

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        if embedding_dim < 2:
            raise ValueError("embedding_dim must be at least 2")
        self.embedding_dim = embedding_dim

    def forward(self, time: Tensor) -> Tensor:
        if time.ndim != 1:
            raise ValueError(f"time must have shape [B], got {tuple(time.shape)}")
        half_dim = self.embedding_dim // 2
        if half_dim == 1:
            frequencies = torch.ones(1, device=time.device, dtype=time.dtype)
        else:
            exponent = -math.log(10_000.0) / (half_dim - 1)
            frequencies = torch.exp(
                torch.arange(half_dim, device=time.device, dtype=time.dtype)
                * exponent
            )
        angles = time[:, None] * frequencies[None, :]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        if embedding.shape[-1] < self.embedding_dim:
            embedding = F.pad(embedding, (0, self.embedding_dim - embedding.shape[-1]))
        return embedding


class _ConditionedTrajectoryTransformer(nn.Module):
    """Map noisy trajectory tokens and global conditions to a trajectory field.

    ``trajectory`` and ``intent`` have shape ``[B, T, D]``. The already
    flattened scene representation has shape ``[B, C]`` and ``risk_type`` has
    shape ``[B]``. This is a temporal Transformer over the ``T`` trajectory
    tokens; it is not a raw agent/lane-token scene encoder.
    """

    def __init__(
        self,
        *,
        condition_dim: int,
        horizon: int,
        trajectory_dim: int = 4,
        num_risk_types: int = 2,
        model_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        feedforward_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if condition_dim <= 0:
            raise ValueError("condition_dim must be positive")
        if horizon <= 0 or trajectory_dim <= 0:
            raise ValueError("horizon and trajectory_dim must be positive")
        if num_risk_types <= 0:
            raise ValueError("num_risk_types must be positive")
        if model_dim <= 0 or model_dim % num_heads != 0:
            raise ValueError("model_dim must be positive and divisible by num_heads")
        if num_layers <= 0 or feedforward_dim <= 0:
            raise ValueError("num_layers and feedforward_dim must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.condition_dim = condition_dim
        self.horizon = horizon
        self.trajectory_dim = trajectory_dim
        self.num_risk_types = num_risk_types

        self.trajectory_projection = nn.Linear(trajectory_dim, model_dim)
        self.intent_projection = nn.Linear(trajectory_dim, model_dim)
        self.condition_projection = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, model_dim),
            nn.SiLU(),
            nn.Linear(model_dim, model_dim),
        )
        self.risk_embedding = nn.Embedding(num_risk_types, model_dim)
        self.time_embedding = nn.Sequential(
            _SinusoidalTimeEmbedding(model_dim),
            nn.Linear(model_dim, model_dim),
            nn.SiLU(),
            nn.Linear(model_dim, model_dim),
        )
        self.null_context = nn.Parameter(torch.zeros(model_dim))
        self.null_intent = nn.Parameter(torch.zeros(1, 1, model_dim))
        self.position_embedding = nn.Parameter(torch.zeros(1, horizon, model_dim))

        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(model_dim)
        self.output_projection = nn.Linear(model_dim, trajectory_dim)
        nn.init.normal_(self.position_embedding, std=0.02)

    def validate_conditions(
        self, condition: Tensor, intent: Tensor, risk_type: Tensor
    ) -> int:
        """Validate public conditioning shapes and return the batch size."""
        if condition.ndim != 2 or condition.shape[1] != self.condition_dim:
            raise ValueError(
                f"condition must have shape [B, {self.condition_dim}], "
                f"got {tuple(condition.shape)}"
            )
        batch_size = condition.shape[0]
        expected_intent = (batch_size, self.horizon, self.trajectory_dim)
        if tuple(intent.shape) != expected_intent:
            raise ValueError(
                f"intent must have shape {expected_intent}, got {tuple(intent.shape)}"
            )
        if tuple(risk_type.shape) != (batch_size,):
            raise ValueError(
                f"risk_type must have shape [{batch_size}], got {tuple(risk_type.shape)}"
            )
        if not condition.is_floating_point() or not intent.is_floating_point():
            raise TypeError("condition and intent must be floating-point tensors")
        if condition.device != intent.device:
            raise ValueError("condition and intent must be on the same device")
        if condition.dtype != intent.dtype:
            raise ValueError("condition and intent must have the same dtype")
        if risk_type.device != condition.device:
            raise ValueError("risk_type must be on the same device as condition")
        if risk_type.is_floating_point() or risk_type.is_complex():
            raise TypeError("risk_type must be an integer tensor")
        if batch_size and (
            int(risk_type.min()) < 0 or int(risk_type.max()) >= self.num_risk_types
        ):
            raise ValueError(
                f"risk_type values must be in [0, {self.num_risk_types - 1}]"
            )
        return batch_size

    @staticmethod
    def _validate_conditioning_mask(
        conditioning_mask: Optional[Tensor], batch_size: int, device: torch.device
    ) -> Optional[Tensor]:
        if conditioning_mask is None:
            return None
        if tuple(conditioning_mask.shape) != (batch_size,):
            raise ValueError(
                f"conditioning_mask must have shape [{batch_size}], "
                f"got {tuple(conditioning_mask.shape)}"
            )
        if conditioning_mask.device != device:
            raise ValueError("conditioning_mask must share the condition device")
        return conditioning_mask.bool()

    def forward(
        self,
        trajectory: Tensor,
        time: Tensor,
        condition: Tensor,
        intent: Tensor,
        risk_type: Tensor,
        conditioning_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Return one field/noise prediction with shape ``[B, T, D]``."""
        batch_size = self.validate_conditions(condition, intent, risk_type)
        conditioning_mask = self._validate_conditioning_mask(
            conditioning_mask, batch_size, condition.device
        )
        expected = (batch_size, self.horizon, self.trajectory_dim)
        if tuple(trajectory.shape) != expected:
            raise ValueError(
                f"trajectory must have shape {expected}, got {tuple(trajectory.shape)}"
            )
        if tuple(time.shape) != (batch_size,):
            raise ValueError(f"time must have shape [{batch_size}], got {tuple(time.shape)}")
        if trajectory.device != condition.device or time.device != condition.device:
            raise ValueError("trajectory, time, and conditions must share a device")
        if trajectory.dtype != condition.dtype or time.dtype != condition.dtype:
            raise ValueError("trajectory, time, and conditions must share a dtype")

        # Diffusion/flow time is never dropped; only semantic conditioning is.
        time_context = self.time_embedding(time)
        conditional_context = self.condition_projection(condition) + self.risk_embedding(
            risk_type.long()
        )
        intent_tokens = self.intent_projection(intent)
        if conditioning_mask is not None:
            keep = conditioning_mask.to(dtype=trajectory.dtype)[:, None]
            conditional_context = (
                keep * conditional_context
                + (1.0 - keep) * self.null_context.to(dtype=trajectory.dtype)[None, :]
            )
            keep_tokens = keep[:, :, None]
            intent_tokens = (
                keep_tokens * intent_tokens
                + (1.0 - keep_tokens) * self.null_intent.to(dtype=trajectory.dtype)
            )
        # Each future step is one token. Scene, risk, and time are broadcast
        # over the horizon, while intent and noisy trajectory vary per step.
        tokens = (
            self.trajectory_projection(trajectory)
            + intent_tokens
            + (conditional_context + time_context)[:, None, :]
            + self.position_embedding.to(dtype=trajectory.dtype)
        )
        encoded = self.transformer(tokens)
        return self.output_projection(self.output_norm(encoded))


class ConditionalFlowMatchingTransformer(VersionedCheckpointMixin, nn.Module):
    """Conditional flow-matching generator with Euler and Heun integration.

    This is the proposed paper backbone for producing diverse tester-agent
    candidates before ranking. Parameters use ``trajectory_dim=4`` by default, corresponding to
    ``(x, y, speed, yaw)``.  ``condition`` is an already encoded scene vector;
    ``intent`` is the estimated nominal ego trajectory; and ``risk_type`` is a
    batch of integer category ids.
    """

    CHECKPOINT_MODEL_TYPE = "flow"
    CHECKPOINT_MODEL_VERSION = "1.1.0"

    def __init__(
        self,
        *,
        condition_dim: int,
        horizon: int,
        trajectory_dim: int = 4,
        num_risk_types: int = 2,
        model_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        feedforward_dim: int = 256,
        dropout: float = 0.1,
        condition_dropout_prob: float = 0.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= condition_dropout_prob < 1.0:
            raise ValueError("condition_dropout_prob must be in [0, 1)")
        self.condition_dropout_prob = condition_dropout_prob
        self.vector_field = _ConditionedTrajectoryTransformer(
            condition_dim=condition_dim,
            horizon=horizon,
            trajectory_dim=trajectory_dim,
            num_risk_types=num_risk_types,
            model_dim=model_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            feedforward_dim=feedforward_dim,
            dropout=dropout,
        )

    @property
    def condition_dim(self) -> int:
        return self.vector_field.condition_dim

    @property
    def horizon(self) -> int:
        return self.vector_field.horizon

    @property
    def trajectory_dim(self) -> int:
        return self.vector_field.trajectory_dim

    def forward(
        self,
        trajectory: Tensor,
        time: Tensor,
        condition: Tensor,
        intent: Tensor,
        risk_type: Tensor,
        conditioning_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Predict ``dx/dt`` for ``trajectory`` at continuous ``time``."""
        return self.vector_field(
            trajectory,
            time,
            condition,
            intent,
            risk_type,
            conditioning_mask=conditioning_mask,
        )

    def training_loss(
        self,
        target: Tensor,
        condition: Tensor,
        intent: Tensor,
        risk_type: Tensor,
        *,
        noise: Optional[Tensor] = None,
        time: Optional[Tensor] = None,
        generator: Optional[torch.Generator] = None,
        mask: Optional[Tensor] = None,
        condition_dropout_prob: Optional[float] = None,
        conditioning_mask: Optional[Tensor] = None,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ) -> Tensor:
        """Return the masked linear-OT velocity-regression objective.

        ``target`` is a real tester trajectory ``x_1`` and ``noise`` is the
        base sample ``x_0``. A random scalar time is drawn per batch element,
        yielding ``x_t=(1-t)x_0+t x_1`` and target velocity ``x_1-x_0``.
        """
        batch_size = self.vector_field.validate_conditions(condition, intent, risk_type)
        expected = (batch_size, self.horizon, self.trajectory_dim)
        if tuple(target.shape) != expected:
            raise ValueError(f"target must have shape {expected}, got {tuple(target.shape)}")
        if target.device != condition.device or target.dtype != condition.dtype:
            raise ValueError("target and condition must share a device and dtype")

        if noise is None:
            noise = torch.randn(
                target.shape,
                device=target.device,
                dtype=target.dtype,
                generator=generator,
            )
        elif tuple(noise.shape) != expected:
            raise ValueError(f"noise must have shape {expected}, got {tuple(noise.shape)}")
        elif noise.device != target.device or noise.dtype != target.dtype:
            raise ValueError("noise and target must share a device and dtype")

        if time is None:
            time = torch.rand(
                (batch_size,),
                device=target.device,
                dtype=target.dtype,
                generator=generator,
            )
        elif tuple(time.shape) != (batch_size,):
            raise ValueError(f"time must have shape [{batch_size}], got {tuple(time.shape)}")
        elif time.device != target.device or time.dtype != target.dtype:
            raise ValueError("time and target must share a device and dtype")
        if torch.any((time < 0) | (time > 1)):
            raise ValueError("time values must lie in [0, 1]")

        dropout_probability = (
            self.condition_dropout_prob
            if condition_dropout_prob is None
            else condition_dropout_prob
        )
        if not 0.0 <= dropout_probability < 1.0:
            raise ValueError("condition_dropout_prob must be in [0, 1)")
        if conditioning_mask is None and dropout_probability > 0:
            conditioning_mask = (
                torch.rand(
                    (batch_size,),
                    device=target.device,
                    dtype=target.dtype,
                    generator=generator,
                )
                >= dropout_probability
            )
        else:
            conditioning_mask = self.vector_field._validate_conditioning_mask(
                conditioning_mask, batch_size, target.device
            )

        # Expanding [B] to [B, 1, 1] applies one continuous flow time to every
        # state dimension and future step in the corresponding trajectory.
        interpolation = time[:, None, None]
        trajectory_t = (1.0 - interpolation) * noise + interpolation * target
        target_velocity = target - noise
        predicted_velocity = self(
            trajectory_t,
            time,
            condition,
            intent,
            risk_type,
            conditioning_mask=conditioning_mask,
        )
        return _masked_mse(predicted_velocity, target_velocity, mask, reduction)

    @torch.no_grad()
    def sample(
        self,
        condition: Tensor,
        intent: Tensor,
        risk_type: Tensor,
        *,
        num_steps: int = 20,
        method: Literal["euler", "heun"] = "heun",
        noise: Optional[Tensor] = None,
        generator: Optional[torch.Generator] = None,
        guidance_scale: float = 1.0,
    ) -> Tensor:
        """Integrate the learned field from noise at ``t=0`` to data at ``t=1``.

        Euler is the inexpensive first-order option; Heun performs a predictor
        and corrector evaluation. The result has shape ``[B, T, D]`` and still
        requires inverse normalization and anchoring by the runtime adapter.
        """
        batch_size = self.vector_field.validate_conditions(condition, intent, risk_type)
        if num_steps <= 0:
            raise ValueError("num_steps must be positive")
        if method not in {"euler", "heun"}:
            raise ValueError("method must be 'euler' or 'heun'")
        if guidance_scale < 0 or not math.isfinite(guidance_scale):
            raise ValueError("guidance_scale must be finite and non-negative")
        expected = (batch_size, self.horizon, self.trajectory_dim)
        if noise is None:
            trajectory = torch.randn(
                expected,
                device=condition.device,
                dtype=condition.dtype,
                generator=generator,
            )
        else:
            if tuple(noise.shape) != expected:
                raise ValueError(f"noise must have shape {expected}, got {tuple(noise.shape)}")
            if noise.device != condition.device or noise.dtype != condition.dtype:
                raise ValueError("noise and condition must share a device and dtype")
            trajectory = noise.clone()

        was_training = self.training
        self.eval()
        try:
            step_size = 1.0 / num_steps
            for step in range(num_steps):
                time = torch.full(
                    (batch_size,),
                    step * step_size,
                    device=condition.device,
                    dtype=condition.dtype,
                )
                velocity = self._guided_velocity(
                    trajectory,
                    time,
                    condition,
                    intent,
                    risk_type,
                    guidance_scale,
                )
                if method == "euler":
                    trajectory = trajectory + step_size * velocity
                else:
                    predictor = trajectory + step_size * velocity
                    next_time = torch.full_like(time, (step + 1) * step_size)
                    next_velocity = self._guided_velocity(
                        predictor,
                        next_time,
                        condition,
                        intent,
                        risk_type,
                        guidance_scale,
                    )
                    trajectory = trajectory + 0.5 * step_size * (
                        velocity + next_velocity
                    )
        finally:
            self.train(was_training)
        return trajectory

    def _guided_velocity(
        self,
        trajectory: Tensor,
        time: Tensor,
        condition: Tensor,
        intent: Tensor,
        risk_type: Tensor,
        guidance_scale: float,
    ) -> Tensor:
        """Apply classifier-free guidance; scale 1 is the legacy conditional path."""
        conditional = self(trajectory, time, condition, intent, risk_type)
        if guidance_scale == 1.0:
            return conditional
        unconditional = self(
            trajectory,
            time,
            condition,
            intent,
            risk_type,
            conditioning_mask=torch.zeros(
                condition.shape[0], device=condition.device, dtype=torch.bool
            ),
        )
        return unconditional + guidance_scale * (conditional - unconditional)


__all__ = ["ConditionalFlowMatchingTransformer"]
