"""Conditional DDPM baseline for tester-agent trajectory generation.

Unlike the legacy one-shot denoising regressor, this module trains an
epsilon-prediction network with explicit diffusion timesteps and samples from
the exact ancestral DDPM posterior over every configured reverse step.

This module is a defensive paper baseline, not a second proposed method. It
reuses the Flow Matching temporal Transformer so the ablation changes the
generative process rather than silently changing model capacity. Inputs are
``condition [B,C]``, ``intent [B,T,4]``, and ``risk_type [B]``; output is a
tester trajectory ``[B,T,4]``.
"""

from __future__ import annotations

import math
from typing import Literal, Optional, Tuple

import torch
from torch import Tensor, nn

from .checkpointing import VersionedCheckpointMixin
from .flow_matching import _ConditionedTrajectoryTransformer, _masked_mse


def _make_beta_schedule(
    schedule: Literal["linear", "cosine"],
    num_steps: int,
    beta_start: float,
    beta_end: float,
) -> Tensor:
    """Construct the fixed forward-noise variance schedule ``beta[0:S]``."""
    if num_steps < 2:
        raise ValueError("num_diffusion_steps must be at least 2")
    if schedule == "linear":
        if not 0.0 < beta_start < beta_end < 1.0:
            raise ValueError("linear betas must satisfy 0 < beta_start < beta_end < 1")
        return torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float32)
    if schedule == "cosine":
        offset = 0.008
        steps = torch.arange(num_steps + 1, dtype=torch.float64)
        alpha_bar = torch.cos(
            ((steps / num_steps + offset) / (1.0 + offset)) * math.pi / 2.0
        ).square()
        alpha_bar = alpha_bar / alpha_bar[0]
        betas = 1.0 - alpha_bar[1:] / alpha_bar[:-1]
        return betas.clamp(min=1e-8, max=0.999).float()
    raise ValueError("beta_schedule must be 'linear' or 'cosine'")


class ConditionalTrajectoryDDPM(VersionedCheckpointMixin, nn.Module):
    """Epsilon-prediction DDPM used as the matched generator baseline.

    Training predicts added Gaussian noise; inference removes it over ``S``
    reverse steps using ancestral sampling.
    """

    betas: Tensor
    alphas: Tensor
    alpha_bars: Tensor
    alpha_bars_previous: Tensor
    sqrt_alpha_bars: Tensor
    sqrt_one_minus_alpha_bars: Tensor
    posterior_variance: Tensor
    posterior_mean_coef_x0: Tensor
    posterior_mean_coef_xt: Tensor

    CHECKPOINT_MODEL_TYPE = "diffusion"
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
        num_diffusion_steps: int = 100,
        beta_schedule: Literal["linear", "cosine"] = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        clip_denoised: Optional[float] = None,
    ) -> None:
        super().__init__()
        if clip_denoised is not None and clip_denoised <= 0:
            raise ValueError("clip_denoised must be positive or None")
        self.noise_predictor = _ConditionedTrajectoryTransformer(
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
        self.num_diffusion_steps = num_diffusion_steps
        self.clip_denoised = clip_denoised

        betas = _make_beta_schedule(
            beta_schedule, num_diffusion_steps, beta_start, beta_end
        )
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        alpha_bars_previous = torch.cat(
            (torch.ones(1, dtype=alpha_bars.dtype), alpha_bars[:-1]), dim=0
        )

        posterior_variance = (
            betas * (1.0 - alpha_bars_previous) / (1.0 - alpha_bars)
        )
        posterior_mean_coef_x0 = (
            betas * alpha_bars_previous.sqrt() / (1.0 - alpha_bars)
        )
        posterior_mean_coef_xt = (
            (1.0 - alpha_bars_previous) * alphas.sqrt() / (1.0 - alpha_bars)
        )

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("alpha_bars_previous", alpha_bars_previous)
        self.register_buffer("sqrt_alpha_bars", alpha_bars.sqrt())
        self.register_buffer(
            "sqrt_one_minus_alpha_bars", (1.0 - alpha_bars).sqrt()
        )
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_mean_coef_x0", posterior_mean_coef_x0)
        self.register_buffer("posterior_mean_coef_xt", posterior_mean_coef_xt)

    @property
    def condition_dim(self) -> int:
        return self.noise_predictor.condition_dim

    @property
    def horizon(self) -> int:
        return self.noise_predictor.horizon

    @property
    def trajectory_dim(self) -> int:
        return self.noise_predictor.trajectory_dim

    @staticmethod
    def _extract(values: Tensor, timestep: Tensor, reference: Tensor) -> Tensor:
        extracted = values.gather(0, timestep)
        return extracted.reshape(timestep.shape[0], *([1] * (reference.ndim - 1)))

    def _validate_timestep(self, timestep: Tensor, batch_size: int, device: torch.device) -> None:
        if tuple(timestep.shape) != (batch_size,):
            raise ValueError(
                f"timestep must have shape [{batch_size}], got {tuple(timestep.shape)}"
            )
        if timestep.device != device:
            raise ValueError("timestep must be on the same device as the trajectories")
        if timestep.is_floating_point() or timestep.is_complex():
            raise TypeError("timestep must be an integer tensor")
        if batch_size and (
            int(timestep.min()) < 0
            or int(timestep.max()) >= self.num_diffusion_steps
        ):
            raise ValueError(
                f"timestep values must be in [0, {self.num_diffusion_steps - 1}]"
            )

    def forward(
        self,
        noisy_trajectory: Tensor,
        timestep: Tensor,
        condition: Tensor,
        intent: Tensor,
        risk_type: Tensor,
    ) -> Tensor:
        """Predict Gaussian noise ``epsilon`` with shape ``[B,T,D]``."""
        batch_size = self.noise_predictor.validate_conditions(
            condition, intent, risk_type
        )
        expected = (batch_size, self.horizon, self.trajectory_dim)
        if tuple(noisy_trajectory.shape) != expected:
            raise ValueError(
                f"noisy_trajectory must have shape {expected}, "
                f"got {tuple(noisy_trajectory.shape)}"
            )
        if (
            noisy_trajectory.device != condition.device
            or noisy_trajectory.dtype != condition.dtype
        ):
            raise ValueError(
                "noisy_trajectory and condition must share a device and dtype"
            )
        self._validate_timestep(timestep, batch_size, noisy_trajectory.device)
        normalized_time = timestep.to(dtype=noisy_trajectory.dtype) / max(
            self.num_diffusion_steps - 1, 1
        )
        return self.noise_predictor(
            noisy_trajectory, normalized_time, condition, intent, risk_type
        )

    def q_sample(self, target: Tensor, timestep: Tensor, noise: Tensor) -> Tensor:
        """Apply the closed-form forward process to real trajectories.

        Here ``target`` denotes clean trajectory data (the conventional DDPM
        ``x_0``), not the Flow Matching base-noise notation.
        """
        batch_size = target.shape[0] if target.ndim else 0
        expected = (batch_size, self.horizon, self.trajectory_dim)
        if tuple(target.shape) != expected:
            raise ValueError(f"target must have shape {expected}, got {tuple(target.shape)}")
        if tuple(noise.shape) != expected:
            raise ValueError(f"noise must have shape {expected}, got {tuple(noise.shape)}")
        if target.device != noise.device or target.dtype != noise.dtype:
            raise ValueError("target and noise must share a device and dtype")
        self._validate_timestep(timestep, batch_size, target.device)
        return (
            self._extract(self.sqrt_alpha_bars, timestep, target) * target
            + self._extract(self.sqrt_one_minus_alpha_bars, timestep, target) * noise
        )

    def training_loss(
        self,
        target: Tensor,
        condition: Tensor,
        intent: Tensor,
        risk_type: Tensor,
        *,
        noise: Optional[Tensor] = None,
        timestep: Optional[Tensor] = None,
        generator: Optional[torch.Generator] = None,
        mask: Optional[Tensor] = None,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ) -> Tensor:
        """Return masked MSE between sampled and predicted Gaussian noise."""
        batch_size = self.noise_predictor.validate_conditions(
            condition, intent, risk_type
        )
        expected = (batch_size, self.horizon, self.trajectory_dim)
        if tuple(target.shape) != expected:
            raise ValueError(f"target must have shape {expected}, got {tuple(target.shape)}")
        if target.device != condition.device or target.dtype != condition.dtype:
            raise ValueError("target and condition must share a device and dtype")

        if noise is None:
            noise = torch.randn(
                expected,
                device=target.device,
                dtype=target.dtype,
                generator=generator,
            )
        elif tuple(noise.shape) != expected:
            raise ValueError(f"noise must have shape {expected}, got {tuple(noise.shape)}")
        elif noise.device != target.device or noise.dtype != target.dtype:
            raise ValueError("noise and target must share a device and dtype")

        if timestep is None:
            timestep = torch.randint(
                self.num_diffusion_steps,
                (batch_size,),
                device=target.device,
                generator=generator,
            )
        else:
            self._validate_timestep(timestep, batch_size, target.device)

        noisy_trajectory = self.q_sample(target, timestep, noise)
        predicted_noise = self(
            noisy_trajectory, timestep, condition, intent, risk_type
        )
        return _masked_mse(predicted_noise, noise, mask, reduction)

    def p_mean_variance(
        self,
        noisy_trajectory: Tensor,
        timestep: Tensor,
        condition: Tensor,
        intent: Tensor,
        risk_type: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Return one reverse-step mean, variance, and reconstructed clean sample."""
        predicted_noise = self(
            noisy_trajectory, timestep, condition, intent, risk_type
        )
        alpha_bar = self._extract(self.alpha_bars, timestep, noisy_trajectory)
        predicted_x0 = (
            noisy_trajectory
            - (1.0 - alpha_bar).sqrt() * predicted_noise
        ) / alpha_bar.sqrt().clamp_min(torch.finfo(noisy_trajectory.dtype).eps)
        if self.clip_denoised is not None:
            predicted_x0 = predicted_x0.clamp(
                min=-self.clip_denoised, max=self.clip_denoised
            )

        posterior_mean = (
            self._extract(self.posterior_mean_coef_x0, timestep, noisy_trajectory)
            * predicted_x0
            + self._extract(
                self.posterior_mean_coef_xt, timestep, noisy_trajectory
            )
            * noisy_trajectory
        )
        posterior_variance = self._extract(
            self.posterior_variance, timestep, noisy_trajectory
        )
        return posterior_mean, posterior_variance, predicted_x0

    @torch.no_grad()
    def sample(
        self,
        condition: Tensor,
        intent: Tensor,
        risk_type: Tensor,
        *,
        noise: Optional[Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tensor:
        """Draw ``[B,T,D]`` trajectories with ancestral reverse diffusion.

        Unlike the FM integrator, this evaluates every configured discrete
        diffusion step; generation speed is therefore measured rather than
        assumed in the backbone ablation.
        """
        batch_size = self.noise_predictor.validate_conditions(
            condition, intent, risk_type
        )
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
            for step in reversed(range(self.num_diffusion_steps)):
                timestep = torch.full(
                    (batch_size,),
                    step,
                    device=condition.device,
                    dtype=torch.long,
                )
                posterior_mean, posterior_variance, _ = self.p_mean_variance(
                    trajectory, timestep, condition, intent, risk_type
                )
                if step > 0:
                    step_noise = torch.randn(
                        expected,
                        device=condition.device,
                        dtype=condition.dtype,
                        generator=generator,
                    )
                    trajectory = posterior_mean + posterior_variance.clamp_min(0).sqrt() * step_noise
                else:
                    trajectory = posterior_mean
        finally:
            self.train(was_training)
        return trajectory


__all__ = ["ConditionalTrajectoryDDPM"]
