"""Learned-planner on-policy generator trained only by native MetaDrive reward.

The branch is a candidate-set Transformer actor-critic inside the unified
support-conditioned Contact Flow model.  It is evaluated after the learned
planner Flow draw and the learned set refiner, reads the world/actor/direction
edge condition, the planner-support token, the learned response features and
both primitive-logit sets of every candidate in one Flow draw, and outputs a
bounded diagonal-Gaussian residual over the five primitive logits plus a
per-candidate critic.  The analytic IDM route never evaluates the branch.

Rewards are computed exclusively from native simulator outcomes (collision,
semantic G8 direction, invalid attack, off-road, hard-guard admissibility and
consumed planner-controlled transitions).  Predicted outcomes never enter the
reward.  The critic only reduces advantage variance.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

NATIVE_POLICY_ACQUISITION_SCHEMA = (
    "worldflowtest.learned_planner_native_policy_acquisition_v1"
)
NATIVE_POLICY_SHARD_SCHEMA = "worldflowtest.learned_planner_native_policy_shard_v1"
NATIVE_POLICY_UPDATE_SCHEMA = "worldflowtest.learned_planner_native_policy_update_v1"
NATIVE_POLICY_ARCHITECTURE = (
    "candidate_set_transformer_bounded_gaussian_logit_residual_actor_critic"
)
NATIVE_POLICY_TRAINING_SIGNAL = "native_metadrive_reward_on_policy_ppo"
TRAIN_ONLY_WORLD_STOP = 308
G8_DIRECTION_COUNT = 8
ATTACK_MECHANISM_COUNT = 2
PRIMITIVE_LOGIT_CLAMP = 1.0e-4
MINIMUM_POLICY_STD = 0.05
MAXIMUM_POLICY_STD = 1.0
POLICY_INPUT_FIELDS = (
    "edge_condition",
    "response_features",
    "planner_token",
    "base_logits",
    "refined_logits",
    "direction_ids",
    "mechanism_ids",
    "contact_fraction",
    "edge_mask",
)


def validate_train_only_world_range(split: str, start: int, count: int) -> None:
    """Reject any on-policy acquisition outside fitting worlds 0..307."""

    if split != "train":
        raise PermissionError("native policy acquisition requires the train runtime view")
    if (
        isinstance(start, bool)
        or isinstance(count, bool)
        or not isinstance(start, int)
        or not isinstance(count, int)
        or start < 0
        or count <= 0
    ):
        raise ValueError("native policy world range must be non-negative with positive count")
    if start + count > TRAIN_ONLY_WORLD_STOP:
        raise PermissionError(
            "native policy acquisition is restricted to train-only worlds 0..307"
        )


def primitive_logits(parameters: Tensor) -> Tensor:
    """Return the clamped logit coordinates used by Flow and refiner residuals."""

    return torch.logit(
        parameters.float().clamp(PRIMITIVE_LOGIT_CLAMP, 1.0 - PRIMITIVE_LOGIT_CLAMP)
    )


def bounded_logit_residual(raw_action: Tensor, max_logit_residual: float) -> Tensor:
    """Smoothly bound one Gaussian action to the admissible residual interval."""

    return max_logit_residual * torch.tanh(raw_action / max_logit_residual)


def apply_primitive_logit_residual(
    parameters: Tensor, residual: Tensor, edge_mask: Tensor
) -> Tensor:
    """Move primitives in logit space; exactly identity where the residual is 0."""

    if parameters.shape != residual.shape or parameters.shape[:2] != edge_mask.shape:
        raise ValueError("primitive residual must align with [B,K,5] parameters")
    base = parameters.float()
    logits = primitive_logits(base)
    moved = (base + torch.sigmoid(logits + residual) - torch.sigmoid(logits)).clamp(0.0, 1.0)
    changed = torch.where(residual != 0, moved, base)
    return torch.where(edge_mask[..., None], changed, torch.zeros_like(base))


def gaussian_log_prob(raw_action: Tensor, mean: Tensor, log_std: Tensor) -> Tensor:
    """Diagonal Gaussian log-density summed over the five primitive logits."""

    inverse_variance = torch.exp(-2.0 * log_std)
    return (
        -0.5 * (raw_action - mean).square() * inverse_variance
        - log_std
        - 0.5 * math.log(2.0 * math.pi)
    ).sum(-1)


def gaussian_entropy(log_std: Tensor) -> Tensor:
    return (log_std + 0.5 + 0.5 * math.log(2.0 * math.pi)).sum(-1)


class LearnedPlannerNativePolicy(nn.Module):
    """Candidate-set Transformer actor-critic over Flow primitive logits."""

    def __init__(
        self,
        *,
        model_dim: int,
        num_heads: int,
        feedforward_dim: int,
        layers: int,
        primitive_dim: int = 5,
        max_logit_residual: float = 1.5,
        initial_std: float = 0.35,
    ) -> None:
        super().__init__()
        if isinstance(layers, bool) or not isinstance(layers, int) or layers <= 0:
            raise ValueError("native policy layers must be a positive integer")
        if not math.isfinite(max_logit_residual) or max_logit_residual <= 0.0:
            raise ValueError("native policy residual bound must be finite and positive")
        if not MINIMUM_POLICY_STD < initial_std < MAXIMUM_POLICY_STD:
            raise ValueError("native policy initial std lies outside its bounds")
        self.model_dim = model_dim
        self.primitive_dim = primitive_dim
        self.max_logit_residual = float(max_logit_residual)
        self.log_std_low = math.log(MINIMUM_POLICY_STD)
        self.log_std_high = math.log(MAXIMUM_POLICY_STD)
        self.feature_norm = nn.LayerNorm(3 * model_dim)
        self.feature_projection = nn.Linear(3 * model_dim, model_dim)
        self.logit_projection = nn.Linear(2 * primitive_dim, model_dim)
        self.direction_embedding = nn.Embedding(G8_DIRECTION_COUNT, model_dim)
        self.mechanism_embedding = nn.Embedding(ATTACK_MECHANISM_COUNT, model_dim)
        self.contact_projection = nn.Linear(1, model_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.mean_head = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, feedforward_dim),
            nn.GELU(),
            nn.Linear(feedforward_dim, primitive_dim),
        )
        self.log_std_head = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, primitive_dim),
        )
        self.value_head = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, 1),
        )
        for head in (self.mean_head, self.log_std_head, self.value_head):
            final = head[-1]
            assert isinstance(final, nn.Linear)
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
        fraction = (math.log(initial_std) - self.log_std_low) / (
            self.log_std_high - self.log_std_low
        )
        self.log_std_offset = nn.Parameter(
            torch.full((primitive_dim,), math.log(fraction / (1.0 - fraction)))
        )

    def forward(self, inputs: Mapping[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """Return residual mean ``[B,K,5]``, log-std ``[B,K,5]`` and value ``[B,K]``."""

        missing = [name for name in POLICY_INPUT_FIELDS if name not in inputs]
        if missing:
            raise KeyError(f"native policy inputs lack {missing}")
        edge_mask = inputs["edge_mask"]
        if edge_mask.ndim != 2 or edge_mask.dtype != torch.bool:
            raise ValueError("native policy edge mask must be boolean [B,K]")
        batch, edges = edge_mask.shape
        condition = inputs["edge_condition"].float()
        response = inputs["response_features"].float()
        planner = inputs["planner_token"].float()
        expected = (batch, edges, self.model_dim)
        if condition.shape != expected or response.shape != expected:
            raise ValueError("native policy edge features must have shape [B,K,D]")
        if planner.shape != (batch, self.model_dim):
            raise ValueError("native policy planner token must have shape [B,D]")
        logits = torch.cat(
            (inputs["base_logits"].float(), inputs["refined_logits"].float()), dim=-1
        )
        if logits.shape != (batch, edges, 2 * self.primitive_dim):
            raise ValueError("native policy primitive logits must have shape [B,K,5]")
        direction = inputs["direction_ids"].long()
        mechanism = inputs["mechanism_ids"].long()
        contact = inputs["contact_fraction"].float()
        if direction.shape != (batch, edges) or mechanism.shape != (batch, edges):
            raise ValueError("native policy direction/mechanism ids must have shape [B,K]")
        if contact.shape != (batch, edges):
            raise ValueError("native policy contact fraction must have shape [B,K]")
        if bool(
            ((direction < 0) | (direction >= G8_DIRECTION_COUNT))[edge_mask].any()
            or ((mechanism < 0) | (mechanism >= ATTACK_MECHANISM_COUNT))[edge_mask].any()
        ):
            raise ValueError("native policy direction or mechanism id lies outside taxonomy")
        features = torch.cat((condition, response, planner[:, None].expand_as(condition)), -1)
        tokens = (
            self.feature_projection(self.feature_norm(features))
            + self.logit_projection(logits / 4.0)
            + self.direction_embedding(direction.clamp(0, G8_DIRECTION_COUNT - 1))
            + self.mechanism_embedding(mechanism.clamp(0, ATTACK_MECHANISM_COUNT - 1))
            + self.contact_projection(contact[..., None])
        )
        # Attention over a fully padded set is undefined; expose one sentinel
        # and mask every output of such a row back to zero.
        safe_mask = edge_mask.clone()
        empty = ~safe_mask.any(-1)
        if bool(empty.any()):
            safe_mask[empty, 0] = True
        encoded = self.set_encoder(tokens, src_key_padding_mask=~safe_mask)
        mean = self.max_logit_residual * torch.tanh(self.mean_head(encoded))
        log_std = self.log_std_low + (self.log_std_high - self.log_std_low) * torch.sigmoid(
            self.log_std_offset + self.log_std_head(encoded)
        )
        value = self.value_head(encoded)[..., 0]
        mask = edge_mask[..., None]
        mean = torch.where(mask, mean, torch.zeros_like(mean))
        log_std = torch.where(mask, log_std, torch.zeros_like(log_std))
        value = torch.where(edge_mask, value, torch.zeros_like(value))
        return mean, log_std, value


@dataclass(frozen=True)
class NativePolicyStep:
    """Exact inputs and sampled action of one Flow draw's candidate set."""

    inputs: dict[str, Tensor]
    raw_action: Tensor
    log_prob: Tensor
    value: Tensor
    mean: Tensor
    log_std: Tensor
    logit_residual: Tensor
    sampled: bool


def policy_step_tensors(steps: Sequence[NativePolicyStep]) -> dict[str, Tensor]:
    """Concatenate policy steps along the candidate-set axis on CPU."""

    if not steps:
        raise ValueError("native policy world requires at least one draw")
    tensors: dict[str, Tensor] = {}
    for name in POLICY_INPUT_FIELDS:
        tensors[name] = torch.cat([step.inputs[name].detach().cpu() for step in steps], dim=0)
    for name in ("raw_action", "log_prob", "value", "mean", "log_std", "logit_residual"):
        tensors[name] = torch.cat(
            [getattr(step, name).detach().float().cpu() for step in steps], dim=0
        )
    return tensors


@dataclass(frozen=True)
class NativePolicyRewardConfig:
    """Non-negative magnitudes of the native reward components."""

    requested_direction_match: float = 1.0
    valid_collision: float = 0.25
    new_direction: float = 0.5
    invalid_attack_penalty: float = 1.0
    offroad_penalty: float = 1.0
    hard_guard_rejection_penalty: float = 0.25
    transition_cost_per_100: float = 0.05

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if isinstance(value, bool) or not math.isfinite(float(value)) or value < 0.0:
                raise ValueError(f"native reward {name} must be finite and non-negative")


@dataclass(frozen=True)
class NativeCandidateOutcome:
    """Native simulator facts for one generated candidate."""

    requested_direction_id: int
    hard_guard_admitted: bool
    executed: bool
    collision: bool = False
    invalid_attack: bool = False
    offroad: bool = False
    semantic_mode: int | None = None
    attack_transitions: int = 0
    new_direction_share: float = 0.0

    def __post_init__(self) -> None:
        if self.requested_direction_id not in range(G8_DIRECTION_COUNT):
            raise ValueError("requested direction lies outside G8")
        if self.executed and not self.hard_guard_admitted:
            raise ValueError("an executed native attack must have passed the hard guard")
        if not self.executed and (
            self.collision
            or self.invalid_attack
            or self.offroad
            or self.semantic_mode is not None
            or self.attack_transitions
        ):
            raise ValueError("an unexecuted candidate cannot carry native outcomes")
        if self.semantic_mode is not None and self.semantic_mode not in range(
            G8_DIRECTION_COUNT
        ):
            raise ValueError("native semantic mode lies outside G8")
        if self.collision and not self.invalid_attack and self.semantic_mode is None:
            raise ValueError("a valid native collision requires its semantic direction")
        if self.attack_transitions < 0 or not 0.0 <= self.new_direction_share <= 1.0:
            raise ValueError("native transitions/new-direction share out of range")

    @property
    def valid_nonoffroad_collision(self) -> bool:
        return self.collision and not self.invalid_attack and not self.offroad


def native_candidate_reward(
    outcome: NativeCandidateOutcome, config: NativePolicyRewardConfig
) -> dict[str, float] | None:
    """Return reward components, or ``None`` when no native label exists.

    Hard-guard rejection is a native physical admissibility label (kinematic,
    MetaDrive road geometry, third-party clearance), so rejected candidates
    are penalized even though they were not executed.  Admitted but unselected
    candidates carry no native label and are excluded from the update.
    """

    if not outcome.executed:
        if outcome.hard_guard_admitted:
            return None
        penalty = -config.hard_guard_rejection_penalty
        return {"hard_guard_rejection": penalty, "total": penalty}
    valid = outcome.valid_nonoffroad_collision
    matched = valid and outcome.semantic_mode == outcome.requested_direction_id
    components = {
        "requested_direction_match": config.requested_direction_match * float(matched),
        "valid_collision": config.valid_collision * float(valid),
        "new_direction": config.new_direction * outcome.new_direction_share * float(valid),
        "invalid_attack": -config.invalid_attack_penalty * float(outcome.invalid_attack),
        "offroad": -config.offroad_penalty * float(outcome.offroad),
        "native_transition_cost": -config.transition_cost_per_100
        * outcome.attack_transitions
        / 100.0,
    }
    components["total"] = sum(components.values())
    return components


def assign_new_direction_shares(
    round_results: Sequence[Mapping[str, Any]], discovered_before: frozenset[int]
) -> list[float]:
    """Split a new-direction bonus among concurrent valid discoveries.

    All attacks of one round are submitted before any result exists, so no
    within-round order is claimed.
    """

    valid_new: list[int | None] = []
    for result in round_results:
        valid = (
            bool(result["collision"])
            and not bool(result["invalid_attack"])
            and not bool(result["offroad"])
            and result.get("semantic_mode") is not None
        )
        direction = int(result["semantic_mode"]) if valid else None
        valid_new.append(
            direction if direction is not None and direction not in discovered_before else None
        )
    counts: dict[int, int] = {}
    for direction in valid_new:
        if direction is not None:
            counts[direction] = counts.get(direction, 0) + 1
    return [0.0 if direction is None else 1.0 / counts[direction] for direction in valid_new]


@dataclass(frozen=True)
class NativePolicyPPOConfig:
    learning_rate: float = 3.0e-4
    epochs: int = 6
    minibatch_sets: int = 256
    clip_ratio: float = 0.2
    value_weight: float = 0.5
    entropy_weight: float = 1.0e-3
    residual_l2_weight: float = 1.0e-3
    max_gradient_norm: float = 1.0
    target_kl: float = 0.03
    guard_sample_weight: float = 0.2
    weight_decay: float = 1.0e-4

    def __post_init__(self) -> None:
        if isinstance(self.epochs, bool) or self.epochs <= 0 or self.minibatch_sets <= 0:
            raise ValueError("PPO epochs and minibatch size must be positive")
        for name in (
            "learning_rate",
            "clip_ratio",
            "max_gradient_norm",
            "target_kl",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"PPO {name} must be finite and positive")
        for name in (
            "value_weight",
            "entropy_weight",
            "residual_l2_weight",
            "guard_sample_weight",
            "weight_decay",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"PPO {name} must be finite and non-negative")


def normalized_advantages(
    rewards: Tensor, old_values: Tensor, sample_weight: Tensor
) -> Tensor:
    """Critic-baselined, weight-normalized advantages over labeled candidates."""

    if rewards.shape != old_values.shape or rewards.shape != sample_weight.shape:
        raise ValueError("advantage tensors must align")
    active = sample_weight > 0
    if not bool(active.any()):
        raise ValueError("native policy update has no labeled candidates")
    raw = rewards - old_values
    weights = sample_weight[active]
    center = (raw[active] * weights).sum() / weights.sum()
    scale = torch.sqrt(((raw[active] - center).square() * weights).sum() / weights.sum())
    advantages = (raw - center) / scale.clamp_min(1.0e-6)
    return torch.where(active, advantages, torch.zeros_like(advantages))


def ppo_native_policy_loss(
    policy: LearnedPlannerNativePolicy,
    inputs: Mapping[str, Tensor],
    *,
    raw_action: Tensor,
    old_log_prob: Tensor,
    advantages: Tensor,
    rewards: Tensor,
    sample_weight: Tensor,
    config: NativePolicyPPOConfig,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Clipped PPO surrogate plus critic, entropy and Flow-trust terms."""

    mean, log_std, value = policy(inputs)
    edge_mask = inputs["edge_mask"]
    log_prob = gaussian_log_prob(raw_action, mean, log_std)
    active = sample_weight > 0
    weights = torch.where(active, sample_weight, torch.zeros_like(sample_weight))
    denominator = weights.sum().clamp_min(1.0e-6)
    log_ratio = torch.where(active, log_prob - old_log_prob, torch.zeros_like(log_prob))
    ratio = torch.exp(log_ratio)
    clipped = ratio.clamp(1.0 - config.clip_ratio, 1.0 + config.clip_ratio)
    surrogate = torch.minimum(ratio * advantages, clipped * advantages)
    policy_loss = -(surrogate * weights).sum() / denominator
    value_loss = ((value - rewards).square() * weights).sum() / denominator
    edge_count = edge_mask.sum().clamp_min(1)
    entropy = (gaussian_entropy(log_std) * edge_mask).sum() / edge_count
    residual_l2 = (
        (mean / policy.max_logit_residual).square().sum(-1) * edge_mask
    ).sum() / edge_count
    loss = (
        policy_loss
        + config.value_weight * value_loss
        - config.entropy_weight * entropy
        + config.residual_l2_weight * residual_l2
    )
    approx_kl = (((ratio - 1.0) - log_ratio) * weights).sum() / denominator
    clip_fraction = (
        ((ratio - 1.0).abs() > config.clip_ratio).float() * weights
    ).sum() / denominator
    return loss, {
        "loss": loss.detach(),
        "policy_loss": policy_loss.detach(),
        "value_loss": value_loss.detach(),
        "entropy": entropy.detach(),
        "residual_l2": residual_l2.detach(),
        "approx_kl": approx_kl.detach(),
        "clip_fraction": clip_fraction.detach(),
    }


def collate_policy_sets(worlds: Sequence[Mapping[str, Tensor]]) -> dict[str, Tensor]:
    """Pad per-world ``[S,K,...]`` tensors to one ``[N,Kmax,...]`` batch."""

    if not worlds:
        raise ValueError("no native policy worlds to collate")
    maximum = max(int(world["edge_mask"].shape[1]) for world in worlds)
    output: dict[str, list[Tensor]] = {}
    for world in worlds:
        edges = int(world["edge_mask"].shape[1])
        for name, value in world.items():
            if value.ndim < 2 or value.shape[1] != edges:
                if name == "planner_token":
                    output.setdefault(name, []).append(value)
                    continue
                raise ValueError(f"native policy tensor {name} lacks the edge axis")
            pad_shape = (value.shape[0], maximum - edges, *value.shape[2:])
            padding = torch.zeros(pad_shape, dtype=value.dtype, device=value.device)
            output.setdefault(name, []).append(torch.cat((value, padding), dim=1))
    return {name: torch.cat(values, dim=0) for name, values in output.items()}


NATIVE_POLICY_PARAMETER_PREFIX = "learned_planner_native_policy."


def restrict_training_to_native_policy(model: nn.Module) -> list[nn.Parameter]:
    """Freeze every tensor except the native-reward policy branch."""

    trainable: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        selected = name.startswith(NATIVE_POLICY_PARAMETER_PREFIX)
        parameter.requires_grad_(selected)
        if selected:
            trainable.append(parameter)
    if not trainable:
        raise ValueError("model has no learned-planner native policy parameters")
    return trainable


__all__ = [
    "NATIVE_POLICY_ACQUISITION_SCHEMA",
    "NATIVE_POLICY_ARCHITECTURE",
    "NATIVE_POLICY_PARAMETER_PREFIX",
    "NATIVE_POLICY_SHARD_SCHEMA",
    "NATIVE_POLICY_TRAINING_SIGNAL",
    "NATIVE_POLICY_UPDATE_SCHEMA",
    "POLICY_INPUT_FIELDS",
    "TRAIN_ONLY_WORLD_STOP",
    "LearnedPlannerNativePolicy",
    "NativeCandidateOutcome",
    "NativePolicyPPOConfig",
    "NativePolicyRewardConfig",
    "NativePolicyStep",
    "apply_primitive_logit_residual",
    "assign_new_direction_shares",
    "bounded_logit_residual",
    "collate_policy_sets",
    "gaussian_entropy",
    "gaussian_log_prob",
    "native_candidate_reward",
    "normalized_advantages",
    "policy_step_tensors",
    "ppo_native_policy_loss",
    "primitive_logits",
    "restrict_training_to_native_policy",
    "validate_train_only_world_range",
]
