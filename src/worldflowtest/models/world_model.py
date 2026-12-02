"""Black-box ego-response surrogate used to rank tester-agent candidates.

The world model is an imagination engine, not the final failure oracle. Its
attack-agnostic head estimates nominal ego intent from observable history; its
attack-conditioned head predicts the ego response to one proposed tester
trajectory. Only the real closed-loop simulator can verify a paper failure.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .checkpointing import VersionedCheckpointMixin
from .flow_matching import _masked_mse


def _masked_gaussian_nll(
    mean: Tensor,
    target: Tensor,
    log_variance: Tensor,
    mask: Tensor | None,
) -> Tensor:
    """Numerically stable diagonal Gaussian NLL with an optional [B, T] mask."""
    if mean.shape != target.shape or mean.shape != log_variance.shape:
        raise ValueError("mean, target, and log_variance must have identical shapes")
    if mean.device != target.device or mean.device != log_variance.device:
        raise ValueError("Gaussian NLL tensors must share a device")
    if mean.dtype != target.dtype or mean.dtype != log_variance.dtype:
        raise ValueError("Gaussian NLL tensors must share a dtype")
    accumulation_dtype = (
        torch.float32 if mean.dtype in {torch.float16, torch.bfloat16} else mean.dtype
    )
    residual = (mean - target).to(dtype=accumulation_dtype)
    stable_log_variance = log_variance.to(dtype=accumulation_dtype).clamp(-20.0, 10.0)
    values = 0.5 * (residual.square() * torch.exp(-stable_log_variance) + stable_log_variance)
    if mask is None:
        return values.mean()
    expected = mean.shape[:2]
    if tuple(mask.shape) != tuple(expected):
        raise ValueError(f"mask must have shape {tuple(expected)}, got {tuple(mask.shape)}")
    if mask.device != mean.device:
        raise ValueError("mask and prediction must share a device")
    if mask.is_complex():
        raise TypeError("mask must be boolean or real valued")
    weight = mask.to(dtype=accumulation_dtype)
    if not torch.all(torch.isfinite(weight)) or torch.any(weight < 0):
        raise ValueError("mask values must be finite and non-negative")
    weight = weight.unsqueeze(-1)
    denominator = weight.sum() * mean.shape[-1]
    return (values * weight).sum() / denominator.clamp_min(1.0)


class EgoResponseWorldModel(VersionedCheckpointMixin, nn.Module):
    """Shared scene encoder with nominal-intent and attack-response heads.

    ``condition`` is a flattened scene tensor ``[B,C]``. The intent head is
    deliberately attack agnostic and returns ``[B,T,D]``. Given one candidate
    ``attack [B,T,D]``, the response head emits a mean trajectory and,
    optionally, a diagonal aleatoric variance. MC dropout
    supplies epistemic uncertainty without changing the established mean-output
    keys used by the runtime adapter.
    """

    CHECKPOINT_MODEL_TYPE = "world"
    CHECKPOINT_MODEL_VERSION = "1.1.0"

    def __init__(
        self,
        *,
        condition_dim: int,
        horizon: int,
        trajectory_dim: int = 4,
        latent_dim: int = 128,
        model_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        feedforward_dim: int = 256,
        dropout: float = 0.1,
        predict_aleatoric: bool = True,
        min_log_variance: float = -10.0,
        max_log_variance: float = 5.0,
    ) -> None:
        super().__init__()
        if condition_dim <= 0:
            raise ValueError("condition_dim must be positive")
        if horizon <= 0 or trajectory_dim <= 0:
            raise ValueError("horizon and trajectory_dim must be positive")
        if latent_dim <= 0 or model_dim <= 0 or model_dim % num_heads != 0:
            raise ValueError(
                "latent_dim/model_dim must be positive and model_dim divisible by num_heads"
            )
        if num_layers <= 0 or feedforward_dim <= 0:
            raise ValueError("num_layers and feedforward_dim must be positive")
        if not 0.0 < dropout < 1.0:
            raise ValueError("dropout must be in (0, 1) so MC-dropout uncertainty is meaningful")
        if min_log_variance >= max_log_variance:
            raise ValueError("min_log_variance must be smaller than max_log_variance")

        self.condition_dim = condition_dim
        self.horizon = horizon
        self.trajectory_dim = trajectory_dim
        self.latent_dim = latent_dim
        self.predict_aleatoric = predict_aleatoric
        self.min_log_variance = min_log_variance
        self.max_log_variance = max_log_variance

        self.condition_encoder = nn.Sequential(
            nn.LayerNorm(condition_dim),
            nn.Linear(condition_dim, latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.intent_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, horizon * trajectory_dim),
        )

        self.response_context_projection = nn.Linear(latent_dim, model_dim)
        self.attack_projection = nn.Linear(trajectory_dim, model_dim)
        self.intent_projection = nn.Linear(trajectory_dim, model_dim)
        self.position_embedding = nn.Parameter(torch.zeros(1, horizon, model_dim))
        response_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.response_transformer = nn.TransformerEncoder(response_layer, num_layers=num_layers)
        self.response_norm = nn.LayerNorm(model_dim)
        self.response_projection = nn.Linear(model_dim, trajectory_dim)
        self.response_log_variance_projection = nn.Linear(model_dim, trajectory_dim)
        nn.init.normal_(self.position_embedding, std=0.02)
        nn.init.zeros_(self.response_log_variance_projection.weight)
        nn.init.constant_(self.response_log_variance_projection.bias, -4.0)

    def _validate_condition(self, condition: Tensor) -> int:
        if condition.ndim != 2 or condition.shape[1] != self.condition_dim:
            raise ValueError(
                f"condition must have shape [B, {self.condition_dim}], got {tuple(condition.shape)}"
            )
        if not condition.is_floating_point():
            raise TypeError("condition must be a floating-point tensor")
        return condition.shape[0]

    def _validate_trajectory(
        self, trajectory: Tensor, batch_size: int, name: str, condition: Tensor
    ) -> None:
        expected = (batch_size, self.horizon, self.trajectory_dim)
        if tuple(trajectory.shape) != expected:
            raise ValueError(f"{name} must have shape {expected}, got {tuple(trajectory.shape)}")
        if not trajectory.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor")
        if trajectory.device != condition.device or trajectory.dtype != condition.dtype:
            raise ValueError(f"{name} and condition must share a device and dtype")

    def encode_condition(self, condition: Tensor) -> Tensor:
        """Encode observable scene history ``[B,C]`` into latent ``[B,L]``."""
        self._validate_condition(condition)
        return self.condition_encoder(condition)

    def predict_intent_from_latent(self, latent: Tensor) -> Tensor:
        """Predict nominal ego intent ``[B,T,D]`` without seeing an attack."""
        if latent.ndim != 2 or latent.shape[1] != self.latent_dim:
            raise ValueError(
                f"latent must have shape [B, {self.latent_dim}], got {tuple(latent.shape)}"
            )
        if not latent.is_floating_point():
            raise TypeError("latent must be a floating-point tensor")
        intent = self.intent_head(latent)
        return intent.reshape(latent.shape[0], self.horizon, self.trajectory_dim)

    def predict_intent(self, condition: Tensor) -> Tensor:
        """Convenience wrapper for attack-agnostic nominal-intent prediction."""
        return self.predict_intent_from_latent(self.encode_condition(condition))

    def _response_distribution_from_latent(
        self, latent: Tensor, nominal_intent: Tensor, attack: Tensor, condition: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Decode one attack-conditioned response mean and diagonal uncertainty."""
        batch_size = condition.shape[0]
        if tuple(latent.shape) != (batch_size, self.latent_dim):
            raise ValueError(
                f"latent must have shape [{batch_size}, {self.latent_dim}], "
                f"got {tuple(latent.shape)}"
            )
        if latent.device != condition.device or latent.dtype != condition.dtype:
            raise ValueError("latent and condition must share a device and dtype")
        self._validate_trajectory(nominal_intent, batch_size, "nominal_intent", condition)
        self._validate_trajectory(attack, batch_size, "attack", condition)
        # Attack and nominal intent form aligned temporal tokens; the shared
        # scene latent is broadcast over the complete prediction horizon.
        tokens = (
            self.attack_projection(attack)
            + self.intent_projection(nominal_intent)
            + self.response_context_projection(latent)[:, None, :]
            + self.position_embedding.to(dtype=condition.dtype)
        )
        features = self.response_norm(self.response_transformer(tokens))
        response = self.response_projection(features)
        if self.predict_aleatoric:
            log_variance = self.response_log_variance_projection(features).clamp(
                self.min_log_variance, self.max_log_variance
            )
            aleatoric_variance = log_variance.exp()
        else:
            log_variance = torch.full_like(response, self.min_log_variance)
            aleatoric_variance = torch.zeros_like(response)
        return response, log_variance, aleatoric_variance

    def predict_response_from_latent(
        self, latent: Tensor, nominal_intent: Tensor, attack: Tensor, condition: Tensor
    ) -> Tensor:
        """Preserved mean-response API for one proposed tester trajectory."""
        response, _, _ = self._response_distribution_from_latent(
            latent, nominal_intent, attack, condition
        )
        return response

    def forward(self, condition: Tensor, attack: Tensor | None = None) -> dict[str, Tensor]:
        """Return intent and, when ``attack`` is supplied, response distribution.

        All trajectory-valued dictionary entries use shape ``[B,T,D]``.
        """
        batch_size = self._validate_condition(condition)
        latent = self.condition_encoder(condition)
        intent = self.predict_intent_from_latent(latent)
        output = {"intent": intent}
        if attack is not None:
            self._validate_trajectory(attack, batch_size, "attack", condition)
            response, log_variance, aleatoric_variance = self._response_distribution_from_latent(
                latent, intent, attack, condition
            )
            output.update(
                {
                    "response": response,
                    "response_log_variance": log_variance,
                    "response_aleatoric_variance": aleatoric_variance,
                }
            )
        return output

    def training_loss(
        self,
        condition: Tensor,
        target_intent: Tensor,
        attack: Tensor,
        target_response: Tensor,
        *,
        intent_weight: float = 1.0,
        response_weight: float = 1.0,
        intent_mask: Tensor | None = None,
        response_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Joint masked objective for log pretraining or VUT adaptation.

        Intent uses MSE. Response uses diagonal Gaussian NLL when aleatoric
        prediction is enabled. Setting ``intent_weight=0`` supports adapting
        only the response branch while preserving the nominal-intent prior.
        """
        if intent_weight < 0 or response_weight < 0:
            raise ValueError("loss weights must be non-negative")
        if intent_weight == 0 and response_weight == 0:
            raise ValueError("at least one loss weight must be positive")
        batch_size = self._validate_condition(condition)
        self._validate_trajectory(target_intent, batch_size, "target_intent", condition)
        self._validate_trajectory(attack, batch_size, "attack", condition)
        self._validate_trajectory(target_response, batch_size, "target_response", condition)

        predictions = self(condition, attack)
        intent_loss = _masked_mse(predictions["intent"], target_intent, intent_mask, "mean")
        if self.predict_aleatoric:
            response_loss = _masked_gaussian_nll(
                predictions["response"],
                target_response,
                predictions["response_log_variance"],
                response_mask,
            )
        else:
            response_loss = _masked_mse(
                predictions["response"], target_response, response_mask, "mean"
            )
        total = intent_weight * intent_loss + response_weight * response_loss
        return {
            "loss": total,
            "intent_loss": intent_loss,
            "response_loss": response_loss,
        }

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        condition: Tensor,
        attack: Tensor,
        *,
        mc_samples: int = 16,
    ) -> dict[str, Tensor]:
        """Estimate means and uncertainty using MC dropout.

        Epistemic variance is variation across stochastic forward passes;
        aleatoric variance is the mean learned observation variance. Their sum
        is the total variance consumed by candidate ranking.
        """
        if mc_samples < 2:
            raise ValueError("mc_samples must be at least 2")
        batch_size = self._validate_condition(condition)
        self._validate_trajectory(attack, batch_size, "attack", condition)

        was_training = self.training
        self.eval()
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.train()

        intent_samples = []
        response_samples = []
        aleatoric_samples = []
        try:
            for _ in range(mc_samples):
                prediction = self(condition, attack)
                intent_samples.append(prediction["intent"])
                response_samples.append(prediction["response"])
                aleatoric_samples.append(prediction["response_aleatoric_variance"])
        finally:
            self.train(was_training)

        intents = torch.stack(intent_samples, dim=0)
        responses = torch.stack(response_samples, dim=0)
        intent_epistemic = intents.var(dim=0, unbiased=False)
        response_epistemic = responses.var(dim=0, unbiased=False)
        response_aleatoric = torch.stack(aleatoric_samples, dim=0).mean(dim=0)
        response_total = response_epistemic + response_aleatoric
        return {
            "intent_mean": intents.mean(dim=0),
            "intent_variance": intent_epistemic,
            "intent_std": intent_epistemic.clamp_min(0).sqrt(),
            "response_mean": responses.mean(dim=0),
            "response_variance": response_total,
            "response_std": response_total.clamp_min(0).sqrt(),
            "response_epistemic_variance": response_epistemic,
            "response_aleatoric_variance": response_aleatoric,
        }


class DeepEnsembleEgoResponseWorldModel(VersionedCheckpointMixin, nn.Module):
    """Optional deep ensemble with law-of-total-variance decomposition.

    Members should be trained with independent seeds and preferably bootstrap
    resampling.  ``training_loss`` is provided for convenience, while callers
    remain responsible for supplying different member batches when strict deep
    ensemble independence is required.
    """

    CHECKPOINT_MODEL_TYPE = "world_ensemble"
    CHECKPOINT_MODEL_VERSION = "1.0.0"

    def __init__(self, members: Sequence[EgoResponseWorldModel]) -> None:
        super().__init__()
        member_list = list(members)
        if not member_list:
            raise ValueError("a deep ensemble requires at least one member")
        if not all(isinstance(member, EgoResponseWorldModel) for member in member_list):
            raise TypeError("all ensemble members must be EgoResponseWorldModel instances")
        reference = member_list[0]
        dimensions = (
            reference.condition_dim,
            reference.horizon,
            reference.trajectory_dim,
        )
        if any(
            (member.condition_dim, member.horizon, member.trajectory_dim) != dimensions
            for member in member_list[1:]
        ):
            raise ValueError("all ensemble members must use identical input/output dimensions")
        self.members = nn.ModuleList(member_list)
        self.condition_dim, self.horizon, self.trajectory_dim = dimensions

    @classmethod
    def from_config(
        cls, ensemble_size: int = 5, **model_config: object
    ) -> DeepEnsembleEgoResponseWorldModel:
        """Create independently initializable members with identical dimensions."""
        if ensemble_size <= 0:
            raise ValueError("ensemble_size must be positive")
        return cls(
            [
                EgoResponseWorldModel(**model_config)  # type: ignore[arg-type]
                for _ in range(ensemble_size)
            ]
        )

    def forward(self, condition: Tensor, attack: Tensor | None = None) -> dict[str, Tensor]:
        """Average member predictions and expose between-member variance."""
        predictions = [member(condition, attack) for member in self.members]
        intents = torch.stack([item["intent"] for item in predictions], dim=0)
        output = {
            "intent": intents.mean(dim=0),
            "intent_epistemic_variance": intents.var(dim=0, unbiased=False),
        }
        if attack is not None:
            responses = torch.stack([item["response"] for item in predictions], dim=0)
            aleatoric = torch.stack(
                [item["response_aleatoric_variance"] for item in predictions], dim=0
            ).mean(dim=0)
            epistemic = responses.var(dim=0, unbiased=False)
            total = aleatoric + epistemic
            output.update(
                {
                    "response": responses.mean(dim=0),
                    "response_variance": total,
                    "response_epistemic_variance": epistemic,
                    "response_aleatoric_variance": aleatoric,
                }
            )
        return output

    def training_loss(
        self,
        condition: Tensor,
        target_intent: Tensor,
        attack: Tensor,
        target_response: Tensor,
        **loss_kwargs: object,
    ) -> dict[str, Tensor]:
        """Return the mean loss while retaining per-member losses for auditing."""
        losses = [
            member.training_loss(
                condition,
                target_intent,
                attack,
                target_response,
                **loss_kwargs,
            )
            for member in self.members
        ]
        member_losses = torch.stack([item["loss"] for item in losses])
        return {
            "loss": member_losses.mean(),
            "intent_loss": torch.stack([item["intent_loss"] for item in losses]).mean(),
            "response_loss": torch.stack([item["response_loss"] for item in losses]).mean(),
            "member_losses": member_losses,
        }

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        condition: Tensor,
        attack: Tensor,
        *,
        mc_samples: int = 1,
    ) -> dict[str, Tensor]:
        """Combine within-member MC dropout and between-member uncertainty.

        This optional runtime is more expensive than one model but provides a
        stronger epistemic signal for uncertainty-discounted screening.
        """
        if mc_samples <= 0:
            raise ValueError("mc_samples must be positive")
        member_predictions = []
        for member in self.members:
            if mc_samples == 1:
                was_training = member.training
                member.eval()
                try:
                    deterministic = member(condition, attack)
                finally:
                    member.train(was_training)
                zeros = torch.zeros_like(deterministic["response"])
                member_predictions.append(
                    {
                        "intent_mean": deterministic["intent"],
                        "intent_variance": torch.zeros_like(deterministic["intent"]),
                        "response_mean": deterministic["response"],
                        "response_epistemic_variance": zeros,
                        "response_aleatoric_variance": deterministic["response_aleatoric_variance"],
                    }
                )
            else:
                member_predictions.append(
                    member.predict_with_uncertainty(condition, attack, mc_samples=mc_samples)
                )

        intent_means = torch.stack([item["intent_mean"] for item in member_predictions], dim=0)
        response_means = torch.stack([item["response_mean"] for item in member_predictions], dim=0)
        within_intent = torch.stack(
            [item["intent_variance"] for item in member_predictions], dim=0
        ).mean(dim=0)
        within_response = torch.stack(
            [item["response_epistemic_variance"] for item in member_predictions],
            dim=0,
        ).mean(dim=0)
        aleatoric = torch.stack(
            [item["response_aleatoric_variance"] for item in member_predictions],
            dim=0,
        ).mean(dim=0)
        intent_epistemic = within_intent + intent_means.var(dim=0, unbiased=False)
        response_epistemic = within_response + response_means.var(dim=0, unbiased=False)
        total = aleatoric + response_epistemic
        return {
            "intent_mean": intent_means.mean(dim=0),
            "intent_variance": intent_epistemic,
            "intent_std": intent_epistemic.clamp_min(0).sqrt(),
            "response_mean": response_means.mean(dim=0),
            "response_variance": total,
            "response_std": total.clamp_min(0).sqrt(),
            "response_epistemic_variance": response_epistemic,
            "response_aleatoric_variance": aleatoric,
            "member_response_means": response_means,
        }


__all__ = ["DeepEnsembleEgoResponseWorldModel", "EgoResponseWorldModel"]
