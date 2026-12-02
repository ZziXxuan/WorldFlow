"""Independent PPO+BC driving planner (WorldFlow planner id 7).

This module defines a planner family that has never participated in WorldFlow
world-model development or in any attack-outcome tuning.  It reuses only the
public MetaDrive observation/action contract and the generic
:class:`~worldflowtest.rl.normalization.RunningMeanStd` normaliser; no policy weights are
inherited from Vector-IL, Game-IL, the historical PPO checkpoints or SAC.

Architecture identity ``ppo_bc_history_route_gated_actor_critic_v1``:

* the native 161-dimensional MetaDrive observation is split into an
  ego/route/road-border block (``[0:41]``) and a neighbour lidar block
  (``[41:161]``);
* ``history_length`` frames are stacked, and the first-order differences of the
  ego/route block plus the previously executed actions form an explicit motion
  history branch;
* three independent encoders feed a shared trunk; actor and critic use
  structurally identical but parameter-disjoint networks;
* actions are tanh-squashed into the MetaDrive ``[-1, 1]^2`` box and the exact
  tanh log-determinant is used so the PPO ratio stays exact.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from ..provenance import canonical_sha256, file_sha256
from ..rl.normalization import RunningMeanStd

PPO_BC_PLANNER_ID = 7
PPO_BC_PLANNER_NAME = "ppo_bc_route_history_planner"
PPO_BC_ARCHITECTURE = "ppo_bc_history_route_gated_actor_critic_v1"
PPO_BC_IDENTITY_SCHEMA = "worldflowtest.ppo_bc_planner_identity_v1"
PPO_BC_CHECKPOINT_SCHEMA = "worldflowtest.ppo_bc_planner"
PPO_BC_CHECKPOINT_VERSION = 1

NATIVE_OBSERVATION_DIM = 161
NATIVE_STATE_DIM = 41
NATIVE_LIDAR_DIM = NATIVE_OBSERVATION_DIM - NATIVE_STATE_DIM
ACTION_DIM = 2

LOG_STD_MINIMUM = -5.0
LOG_STD_MAXIMUM = 1.0

CHECKPOINT_STATUS_COMPLETE = "complete"
CHECKPOINT_STATUS_IN_PROGRESS = "in_progress"

_CHECKPOINT_KEYS = frozenset(
    {
        "checkpoint_metadata",
        "model_config",
        "action_bounds",
        "state_dict",
        "normalization",
        "provenance",
        "training_summary",
    }
)


@dataclass(frozen=True)
class PPOBCPlannerConfig:
    """Frozen architecture description stored inside every checkpoint."""

    history_length: int = 4
    ego_hidden: int = 128
    neighbor_hidden: int = 128
    motion_hidden: int = 64
    trunk_sizes: tuple[int, ...] = (256, 256)
    initial_log_std: float = -0.5

    def __post_init__(self) -> None:
        if self.history_length < 2:
            raise ValueError("ppo_bc planner requires history_length >= 2")
        for label, value in (
            ("ego_hidden", self.ego_hidden),
            ("neighbor_hidden", self.neighbor_hidden),
            ("motion_hidden", self.motion_hidden),
        ):
            if value <= 0:
                raise ValueError(f"ppo_bc planner {label} must be positive")
        if not self.trunk_sizes or any(value <= 0 for value in self.trunk_sizes):
            raise ValueError("ppo_bc planner trunk_sizes must be positive")
        if not math.isfinite(self.initial_log_std):
            raise ValueError("ppo_bc planner initial_log_std must be finite")
        if not LOG_STD_MINIMUM <= self.initial_log_std <= LOG_STD_MAXIMUM:
            raise ValueError("ppo_bc planner initial_log_std is outside the clamp range")

    @property
    def ego_input_dim(self) -> int:
        return self.history_length * NATIVE_STATE_DIM

    @property
    def neighbor_input_dim(self) -> int:
        return self.history_length * NATIVE_LIDAR_DIM

    @property
    def motion_input_dim(self) -> int:
        return (self.history_length - 1) * (NATIVE_STATE_DIM + ACTION_DIM)

    @property
    def observation_dim(self) -> int:
        """Full flattened policy observation width."""

        return (
            self.history_length * NATIVE_OBSERVATION_DIM
            + (self.history_length - 1) * ACTION_DIM
        )

    def to_mapping(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["trunk_sizes"] = list(self.trunk_sizes)
        payload["architecture"] = PPO_BC_ARCHITECTURE
        payload["native_observation_dim"] = NATIVE_OBSERVATION_DIM
        payload["native_state_dim"] = NATIVE_STATE_DIM
        payload["action_dim"] = ACTION_DIM
        payload["observation_dim"] = self.observation_dim
        return payload

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PPOBCPlannerConfig":
        if str(value.get("architecture", PPO_BC_ARCHITECTURE)) != PPO_BC_ARCHITECTURE:
            raise ValueError("ppo_bc planner checkpoint declares a foreign architecture")
        if int(value.get("native_observation_dim", NATIVE_OBSERVATION_DIM)) != (
            NATIVE_OBSERVATION_DIM
        ):
            raise ValueError("ppo_bc planner native observation contract changed")
        if int(value.get("action_dim", ACTION_DIM)) != ACTION_DIM:
            raise ValueError("ppo_bc planner action contract changed")
        config = cls(
            history_length=int(value["history_length"]),
            ego_hidden=int(value["ego_hidden"]),
            neighbor_hidden=int(value["neighbor_hidden"]),
            motion_hidden=int(value["motion_hidden"]),
            trunk_sizes=tuple(int(item) for item in value["trunk_sizes"]),
            initial_log_std=float(value["initial_log_std"]),
        )
        declared = value.get("observation_dim")
        if declared is not None and int(declared) != config.observation_dim:
            raise ValueError("ppo_bc planner observation width is inconsistent")
        return config


def split_observation_blocks(
    observation: Tensor, config: PPOBCPlannerConfig
) -> tuple[Tensor, Tensor, Tensor]:
    """Split the flat policy observation into the three encoder inputs.

    The layout is ``[frame_0 ... frame_{H-1}, action_0 ... action_{H-2}]`` where
    ``frame_0`` is the oldest frame and ``frame_{H-1}`` the current one.
    """

    if observation.ndim != 2 or observation.shape[1] != config.observation_dim:
        raise ValueError(
            f"ppo_bc observation must have shape [N,{config.observation_dim}], "
            f"got {tuple(observation.shape)}"
        )
    horizon = config.history_length
    frame_width = horizon * NATIVE_OBSERVATION_DIM
    frames = observation[:, :frame_width].reshape(
        -1, horizon, NATIVE_OBSERVATION_DIM
    )
    actions = observation[:, frame_width:].reshape(-1, horizon - 1, ACTION_DIM)
    ego = frames[:, :, :NATIVE_STATE_DIM]
    neighbors = frames[:, :, NATIVE_STATE_DIM:]
    motion = torch.cat(
        (
            (ego[:, 1:, :] - ego[:, :-1, :]).reshape(observation.shape[0], -1),
            actions.reshape(observation.shape[0], -1),
        ),
        dim=1,
    )
    return (
        ego.reshape(observation.shape[0], -1),
        neighbors.reshape(observation.shape[0], -1),
        motion,
    )


def _orthogonal(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def _encoder(input_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        _orthogonal(nn.Linear(input_dim, output_dim), math.sqrt(2.0)),
        nn.Tanh(),
    )


class _Branch(nn.Module):
    """Three-branch encoder plus trunk shared by the actor and the critic."""

    def __init__(self, config: PPOBCPlannerConfig, output_dim: int, output_gain: float):
        super().__init__()
        self.config = config
        self.ego = _encoder(config.ego_input_dim, config.ego_hidden)
        self.neighbors = _encoder(config.neighbor_input_dim, config.neighbor_hidden)
        self.motion = _encoder(config.motion_input_dim, config.motion_hidden)
        width = config.ego_hidden + config.neighbor_hidden + config.motion_hidden
        layers: list[nn.Module] = []
        for size in config.trunk_sizes:
            layers.append(_orthogonal(nn.Linear(width, size), math.sqrt(2.0)))
            layers.append(nn.Tanh())
            width = size
        self.trunk = nn.Sequential(*layers)
        self.head = _orthogonal(nn.Linear(width, output_dim), output_gain)

    def forward(self, observation: Tensor) -> Tensor:
        ego, neighbors, motion = split_observation_blocks(observation, self.config)
        features = torch.cat(
            (self.ego(ego), self.neighbors(neighbors), self.motion(motion)), dim=1
        )
        return self.head(self.trunk(features))


def tanh_log_abs_det_jacobian(pre_tanh: Tensor) -> Tensor:
    """Numerically stable ``log|d tanh(x)/dx|`` summed over the action axis."""

    return (
        2.0 * (math.log(2.0) - pre_tanh - torch.nn.functional.softplus(-2.0 * pre_tanh))
    ).sum(dim=-1)


class PPOBCActorCritic(nn.Module):
    """Tanh-squashed Gaussian actor with a parameter-disjoint critic."""

    def __init__(self, config: PPOBCPlannerConfig | None = None) -> None:
        super().__init__()
        self.config = config or PPOBCPlannerConfig()
        self.actor = _Branch(self.config, ACTION_DIM, 0.01)
        self.critic = _Branch(self.config, 1, 1.0)
        self.log_std = nn.Parameter(
            torch.full((ACTION_DIM,), float(self.config.initial_log_std))
        )

    @property
    def observation_dim(self) -> int:
        return self.config.observation_dim

    def _check(self, observation: Tensor) -> None:
        if observation.ndim != 2 or observation.shape[1] != self.observation_dim:
            raise ValueError(
                f"ppo_bc observation must have shape [N,{self.observation_dim}], "
                f"got {tuple(observation.shape)}"
            )

    def clamped_log_std(self) -> Tensor:
        return self.log_std.clamp(LOG_STD_MINIMUM, LOG_STD_MAXIMUM)

    def value(self, observation: Tensor) -> Tensor:
        self._check(observation)
        return self.critic(observation).squeeze(-1)

    def action_mean(self, observation: Tensor) -> Tensor:
        """Deterministic squashed action used by BC and deterministic control."""

        self._check(observation)
        return torch.tanh(self.actor(observation))

    def log_probability(self, pre_tanh: Tensor, mean: Tensor, log_std: Tensor) -> Tensor:
        variance = torch.exp(2.0 * log_std)
        gaussian = -0.5 * (
            ((pre_tanh - mean) ** 2) / variance
            + 2.0 * log_std
            + math.log(2.0 * math.pi)
        )
        return gaussian.sum(dim=-1) - tanh_log_abs_det_jacobian(pre_tanh)

    def entropy(self, log_std: Tensor) -> Tensor:
        """Entropy of the pre-squash Gaussian (a standard PPO surrogate)."""

        return (log_std + 0.5 * math.log(2.0 * math.pi * math.e)).sum(dim=-1)

    def act(
        self,
        observation: Tensor,
        *,
        generator: torch.Generator | None = None,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return ``(action, pre_tanh, log_probability, value)``."""

        self._check(observation)
        mean = self.actor(observation)
        log_std = self.clamped_log_std().expand_as(mean)
        if deterministic:
            pre_tanh = mean
        else:
            noise = torch.randn(
                mean.shape, generator=generator, device=mean.device, dtype=mean.dtype
            )
            pre_tanh = mean + noise * torch.exp(log_std)
        action = torch.tanh(pre_tanh)
        return (
            action,
            pre_tanh,
            self.log_probability(pre_tanh, mean, log_std),
            self.value(observation),
        )

    def evaluate(
        self, observation: Tensor, pre_tanh: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(log_probability, entropy, value)`` for stored pre-tanh actions."""

        self._check(observation)
        if pre_tanh.shape != (observation.shape[0], ACTION_DIM):
            raise ValueError("ppo_bc pre-tanh batch shape does not match observations")
        mean = self.actor(observation)
        log_std = self.clamped_log_std().expand_as(mean)
        return (
            self.log_probability(pre_tanh, mean, log_std),
            self.entropy(log_std),
            self.value(observation),
        )

    def actor_parameter_vector(self) -> Tensor:
        """Flat actor-only parameter vector broadcast to rollout workers."""

        return torch.cat(
            [value.detach().reshape(-1) for value in self._actor_parameters()]
        )

    def load_actor_parameter_vector(self, vector: Tensor) -> None:
        offset = 0
        with torch.no_grad():
            for parameter in self._actor_parameters():
                count = parameter.numel()
                parameter.copy_(
                    vector[offset : offset + count].reshape(parameter.shape)
                )
                offset += count
        if offset != vector.numel():
            raise ValueError("ppo_bc actor parameter vector has the wrong width")

    def _actor_parameters(self) -> list[Tensor]:
        return [*self.actor.parameters(), self.log_std]


class ObservationHistory:
    """Per-episode frame/action history used by both training and inference."""

    def __init__(self, config: PPOBCPlannerConfig) -> None:
        self.config = config
        self._frames = np.zeros(
            (config.history_length, NATIVE_OBSERVATION_DIM), dtype=np.float32
        )
        self._actions = np.zeros(
            (max(config.history_length - 1, 1), ACTION_DIM), dtype=np.float32
        )
        self._started = False

    def reset(self, observation: np.ndarray) -> np.ndarray:
        frame = _validated_frame(observation)
        self._frames[:] = frame
        self._actions[:] = 0.0
        self._started = True
        return self.vector()

    def push(self, observation: np.ndarray, previous_action: np.ndarray) -> np.ndarray:
        if not self._started:
            return self.reset(observation)
        frame = _validated_frame(observation)
        action = np.asarray(previous_action, dtype=np.float32).reshape(-1)
        if action.shape != (ACTION_DIM,) or not np.all(np.isfinite(action)):
            raise ValueError("ppo_bc history received an invalid previous action")
        self._frames[:-1] = self._frames[1:]
        self._frames[-1] = frame
        if self.config.history_length > 1:
            self._actions[:-1] = self._actions[1:]
            self._actions[-1] = np.clip(action, -1.0, 1.0)
        return self.vector()

    def vector(self) -> np.ndarray:
        if not self._started:
            raise RuntimeError("ppo_bc history must be reset before use")
        return np.concatenate(
            (
                self._frames.reshape(-1),
                self._actions[: self.config.history_length - 1].reshape(-1),
            )
        ).astype(np.float32)


def _validated_frame(observation: Any) -> np.ndarray:
    frame = np.asarray(observation, dtype=np.float32).reshape(-1)
    if frame.shape != (NATIVE_OBSERVATION_DIM,):
        raise ValueError(
            "ppo_bc planner expects the native MetaDrive observation with shape "
            f"{(NATIVE_OBSERVATION_DIM,)}, got {frame.shape}"
        )
    if not np.all(np.isfinite(frame)):
        raise ValueError("ppo_bc planner observation contains NaN or infinity")
    return frame


def build_observation_matrix(
    frames: np.ndarray, actions: np.ndarray, config: PPOBCPlannerConfig
) -> np.ndarray:
    """Vectorised history stacking for one episode of raw frames/actions.

    ``frames`` has shape ``[T + 1, 161]`` (states ``s_0 .. s_T``) and ``actions``
    has shape ``[T, 2]`` (``a_0 .. a_{T-1}``).  The result has shape
    ``[T + 1, observation_dim]`` where row ``t`` is the policy observation seen
    before choosing ``a_t``.
    """

    frames = np.asarray(frames, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    if frames.ndim != 2 or frames.shape[1] != NATIVE_OBSERVATION_DIM:
        raise ValueError("ppo_bc frame matrix must have shape [T+1,161]")
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
        raise ValueError("ppo_bc action matrix must have shape [T,2]")
    if frames.shape[0] != actions.shape[0] + 1:
        raise ValueError("ppo_bc requires exactly one more frame than actions")
    horizon = config.history_length
    steps = frames.shape[0]
    indices = np.clip(
        np.arange(steps)[:, None] - np.arange(horizon - 1, -1, -1)[None, :], 0, None
    )
    stacked = frames[indices].reshape(steps, -1)
    if horizon == 1:
        return stacked.astype(np.float32)
    padded = np.concatenate(
        (np.zeros((horizon - 1, ACTION_DIM), dtype=np.float32), actions), axis=0
    )
    action_indices = (
        np.arange(steps)[:, None] + np.arange(horizon - 1)[None, :]
    )
    history_actions = padded[action_indices].reshape(steps, -1)
    return np.concatenate((stacked, history_actions), axis=1).astype(np.float32)


def planner_identity(
    checkpoint: str | Path,
    *,
    checkpoint_sha256: str | None = None,
    protocol_sha256: str | None = None,
) -> dict[str, object]:
    """Bind checkpoint, architecture and runtime source into one identity."""

    path = Path(checkpoint).expanduser().resolve(strict=True)
    digest = checkpoint_sha256 or file_sha256(path)
    if digest != file_sha256(path):
        raise ValueError("ppo_bc planner checkpoint SHA-256 mismatch")
    policy_source = Path(__file__).resolve(strict=True)
    trainer_source = policy_source.with_name("ppo_bc_trainer.py")
    payload: dict[str, object] = {
        "schema": PPO_BC_IDENTITY_SCHEMA,
        "planner_id": PPO_BC_PLANNER_ID,
        "planner_name": PPO_BC_PLANNER_NAME,
        "identity_kind": "checkpoint_and_source_sha256",
        "architecture": PPO_BC_ARCHITECTURE,
        "runtime_action_symbol": "worldflowtest.planners.ppo_bc_policy:act",
        "checkpoint_sha256": digest,
        "policy_source_sha256": file_sha256(policy_source),
        "trainer_source_sha256": (
            file_sha256(trainer_source) if trainer_source.exists() else None
        ),
        "training_protocol_sha256": protocol_sha256,
        "weight_lineage": (
            "independent_of_vector_il_game_il_sac_and_world_model_weights"
        ),
    }
    return {**payload, "logical_sha256": canonical_sha256(payload)}


def load_ppo_bc_checkpoint(
    checkpoint: str | Path,
    *,
    device: str | torch.device = "cpu",
    require_complete: bool = True,
) -> dict[str, Any]:
    """Load a checkpoint, refusing partial artifacts unless explicitly allowed."""

    path = Path(checkpoint).expanduser().resolve(strict=True)
    payload = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or set(payload) != set(_CHECKPOINT_KEYS):
        raise ValueError(f"ppo_bc planner checkpoint keys mismatch: {path}")
    metadata = payload["checkpoint_metadata"]
    if not isinstance(metadata, Mapping):
        raise TypeError("ppo_bc planner checkpoint metadata must be a mapping")
    if metadata.get("schema") != PPO_BC_CHECKPOINT_SCHEMA:
        raise ValueError("ppo_bc planner checkpoint schema mismatch")
    if int(metadata.get("version", -1)) != PPO_BC_CHECKPOINT_VERSION:
        raise ValueError("ppo_bc planner checkpoint version mismatch")
    status = str(metadata.get("status", ""))
    if status not in {CHECKPOINT_STATUS_COMPLETE, CHECKPOINT_STATUS_IN_PROGRESS}:
        raise ValueError("ppo_bc planner checkpoint has an unknown status")
    if require_complete and status != CHECKPOINT_STATUS_COMPLETE:
        raise ValueError(
            "refusing to use an unfinished ppo_bc planner checkpoint: "
            f"status={status!r}, path={path}"
        )
    state = payload["state_dict"]
    if not isinstance(state, Mapping) or not state:
        raise ValueError("ppo_bc planner checkpoint has no parameters")
    for name, value in state.items():
        if not isinstance(value, Tensor) or not bool(torch.isfinite(value).all()):
            raise ValueError(f"ppo_bc planner parameter {name!r} is not finite")
    bounds = payload["action_bounds"]
    if (
        not isinstance(bounds, Mapping)
        or [float(v) for v in bounds["low"]] != [-1.0] * ACTION_DIM
        or [float(v) for v in bounds["high"]] != [1.0] * ACTION_DIM
    ):
        raise ValueError("ppo_bc planner action bounds are not the MetaDrive contract")
    return payload


class FrozenPPOBCPolicy:
    """Inference-only deterministic planner with frozen observation statistics."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str | torch.device = "cpu",
        expected_sha256: str | None = None,
        require_complete: bool = True,
    ) -> None:
        self.checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        self.checkpoint_sha256 = file_sha256(self.checkpoint)
        if expected_sha256 and self.checkpoint_sha256 != expected_sha256.lower():
            raise ValueError(
                "ppo_bc planner checkpoint SHA-256 mismatch: expected "
                f"{expected_sha256.lower()}, observed {self.checkpoint_sha256}"
            )
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("ppo_bc planner requested CUDA but CUDA is unavailable")
        payload = load_ppo_bc_checkpoint(
            self.checkpoint, device=self.device, require_complete=require_complete
        )
        self.config = PPOBCPlannerConfig.from_mapping(payload["model_config"])
        self.model = PPOBCActorCritic(self.config).to(self.device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        normalization = payload["normalization"]
        self.normalize_observations = bool(normalization["enabled"])
        self.observation_clip = float(normalization["clip"])
        self.moments = RunningMeanStd.from_state_dict(
            {
                "mean": normalization["mean"],
                "variance": normalization["variance"],
                "count": normalization["count"],
                "epsilon": normalization["epsilon"],
            }
        )
        self.provenance = dict(payload["provenance"])
        self.training_summary = dict(payload["training_summary"])
        self._history = ObservationHistory(self.config)
        self._previous_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._episode_key: tuple[int, int] | None = None
        self._episode_step = -1

    def reset(self) -> None:
        """Forget the episode history; the next observation starts a new episode."""

        self._history = ObservationHistory(self.config)
        self._previous_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._episode_key = None
        self._episode_step = -1

    def normalize(self, vector: np.ndarray) -> np.ndarray:
        if not self.normalize_observations:
            return np.asarray(vector, dtype=np.float32)
        return self.moments.normalize(vector, clip=self.observation_clip).astype(
            np.float32
        )

    def act_from_history_vector(self, vector: np.ndarray) -> np.ndarray:
        tensor = torch.as_tensor(
            self.normalize(vector), dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.inference_mode():
            action = self.model.action_mean(tensor)
        output = action.squeeze(0).detach().cpu().numpy().astype(np.float32)
        if output.shape != (ACTION_DIM,) or not np.all(np.isfinite(output)):
            raise RuntimeError("ppo_bc planner produced an invalid action")
        return np.clip(output, -1.0, 1.0)

    def act(self, observation: Any, env: Any = None) -> np.ndarray:
        """Deterministic action for one native MetaDrive observation.

        Episode boundaries are detected from the environment when it is
        available, so callers that never reset the planner still get correct
        per-episode history.
        """

        if self._episode_boundary(env):
            vector = self._history.reset(observation)
        else:
            vector = self._history.push(observation, self._previous_action)
        action = self.act_from_history_vector(vector)
        self._previous_action = action
        return action

    def _episode_boundary(self, env: Any) -> bool:
        if env is None:
            return self._episode_key is None and self._episode_step < 0
        engine = getattr(env, "engine", None)
        seed = getattr(env, "current_seed", None)
        step = getattr(env, "episode_step", None)
        if not isinstance(step, (int, np.integer)) or isinstance(step, bool):
            return self._episode_key is None
        key = (id(engine), int(seed) if isinstance(seed, (int, np.integer)) else -1)
        boundary = (
            self._episode_key is None
            or key != self._episode_key
            or int(step) <= self._episode_step
        )
        self._episode_key = key
        self._episode_step = int(step)
        if boundary:
            self._previous_action = np.zeros(ACTION_DIM, dtype=np.float32)
        return boundary


_CACHED_POLICY: FrozenPPOBCPolicy | None = None
_CACHED_KEY: tuple[str, str, str | None] | None = None


def _configured_policy() -> FrozenPPOBCPolicy:
    global _CACHED_KEY, _CACHED_POLICY
    checkpoint = os.environ.get("WORLDFLOWTEST_PPO_BC_CHECKPOINT", "").strip()
    if not checkpoint:
        raise RuntimeError(
            "set WORLDFLOWTEST_PPO_BC_CHECKPOINT to the frozen ppo_bc planner checkpoint"
        )
    device = os.environ.get("WORLDFLOWTEST_PPO_BC_DEVICE", "cpu").strip().lower()
    expected = os.environ.get("WORLDFLOWTEST_PPO_BC_CHECKPOINT_SHA256")
    expected = expected.strip().lower() if expected else None
    key = (str(Path(checkpoint).expanduser().resolve()), device, expected)
    if _CACHED_POLICY is None or _CACHED_KEY != key:
        _CACHED_POLICY = FrozenPPOBCPolicy(
            checkpoint, device=device, expected_sha256=expected
        )
        _CACHED_KEY = key
    return _CACHED_POLICY


def act(observation: Any, env: Any) -> np.ndarray:
    """Runtime hook matching the ``observation, env -> action`` planner contract."""

    return _configured_policy().act(observation, env)


def reset_cached_policy() -> None:
    """Clear process-local runtime state between independent episodes."""

    global _CACHED_KEY, _CACHED_POLICY
    _CACHED_POLICY = None
    _CACHED_KEY = None


def reset_episode_state() -> None:
    """Reset only the episode history, keeping the loaded checkpoint cached."""

    if _CACHED_POLICY is not None:
        _CACHED_POLICY.reset()


def parameter_count(model: PPOBCActorCritic) -> int:
    return int(sum(value.numel() for value in model.parameters()))


def action_bounds() -> dict[str, Any]:
    """The MetaDrive continuous-action contract stored in every checkpoint."""

    return {
        "low": [-1.0] * ACTION_DIM,
        "high": [1.0] * ACTION_DIM,
        "order": ["steering", "throttle_or_brake"],
    }


__all__ = [
    "ACTION_DIM",
    "CHECKPOINT_STATUS_COMPLETE",
    "CHECKPOINT_STATUS_IN_PROGRESS",
    "FrozenPPOBCPolicy",
    "NATIVE_OBSERVATION_DIM",
    "NATIVE_STATE_DIM",
    "ObservationHistory",
    "PPOBCActorCritic",
    "PPOBCPlannerConfig",
    "PPO_BC_ARCHITECTURE",
    "PPO_BC_CHECKPOINT_SCHEMA",
    "PPO_BC_CHECKPOINT_VERSION",
    "PPO_BC_IDENTITY_SCHEMA",
    "PPO_BC_PLANNER_ID",
    "PPO_BC_PLANNER_NAME",
    "act",
    "action_bounds",
    "build_observation_matrix",
    "load_ppo_bc_checkpoint",
    "parameter_count",
    "planner_identity",
    "reset_cached_policy",
    "reset_episode_state",
    "split_observation_blocks",
    "tanh_log_abs_det_jacobian",
]
