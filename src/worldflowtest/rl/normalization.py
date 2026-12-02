"""Running observation normalizer used by the PPO-BC planner."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence
import numpy as np
import torch
from torch import Tensor

class RunningMeanStd:
    """Welford/parallel running moments used only on training observations."""

    def __init__(self, shape: int | Sequence[int], *, epsilon: float = 1e-4) -> None:
        normalized_shape = (shape,) if isinstance(shape, int) else tuple(shape)
        if not normalized_shape or any(int(value) <= 0 for value in normalized_shape):
            raise ValueError("running-stat shape must contain positive dimensions")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("running-stat epsilon must be finite and positive")
        self.mean = np.zeros(normalized_shape, dtype=np.float64)
        self.variance = np.ones(normalized_shape, dtype=np.float64)
        self.count = float(epsilon)
        self.epsilon = float(epsilon)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.mean.shape

    def update(self, values: np.ndarray) -> None:
        array = np.asarray(values, dtype=np.float64)
        if array.shape == self.shape:
            array = array.reshape((1, *self.shape))
        if array.ndim != len(self.shape) + 1 or array.shape[1:] != self.shape:
            raise ValueError(
                f"running-stat batch must have shape [N,{','.join(map(str, self.shape))}], "
                f"got {array.shape}"
            )
        if array.shape[0] == 0:
            return
        if not np.all(np.isfinite(array)):
            raise ValueError("running-stat update contains NaN or infinity")
        batch_mean = np.mean(array, axis=0)
        batch_variance = np.var(array, axis=0)
        self.update_from_moments(batch_mean, batch_variance, float(array.shape[0]))

    def update_from_moments(
        self,
        batch_mean: np.ndarray,
        batch_variance: np.ndarray,
        batch_count: float,
    ) -> None:
        mean = np.asarray(batch_mean, dtype=np.float64)
        variance = np.asarray(batch_variance, dtype=np.float64)
        if mean.shape != self.shape or variance.shape != self.shape:
            raise ValueError("running-stat moment shapes do not match")
        if not math.isfinite(batch_count) or batch_count <= 0:
            raise ValueError("running-stat batch_count must be finite and positive")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(variance)):
            raise ValueError("running-stat moments contain NaN or infinity")
        if np.any(variance < 0):
            raise ValueError("running-stat variance must be non-negative")

        delta = mean - self.mean
        total = self.count + batch_count
        combined_mean = self.mean + delta * batch_count / total
        first = self.variance * self.count
        second = variance * batch_count
        correction = np.square(delta) * self.count * batch_count / total
        self.mean = combined_mean
        self.variance = (first + second + correction) / total
        self.count = total

    def normalize(self, values: np.ndarray, *, clip: float = 10.0) -> np.ndarray:
        if not math.isfinite(clip) or clip <= 0:
            raise ValueError("observation clip must be finite and positive")
        array = np.asarray(values, dtype=np.float64)
        if array.shape[-len(self.shape) :] != self.shape:
            raise ValueError(
                f"observation trailing shape must be {self.shape}, got {array.shape}"
            )
        normalized = (array - self.mean) / np.sqrt(self.variance + self.epsilon)
        normalized = np.clip(normalized, -clip, clip)
        if not np.all(np.isfinite(normalized)):
            raise FloatingPointError("normalized observation contains NaN or infinity")
        return normalized.astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        """Return a ``torch.load(weights_only=True)`` compatible state."""

        return {
            "mean": torch.as_tensor(self.mean, dtype=torch.float64),
            "variance": torch.as_tensor(self.variance, dtype=torch.float64),
            "count": float(self.count),
            "epsilon": float(self.epsilon),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> RunningMeanStd:
        mean_value = state.get("mean")
        variance_value = state.get("variance")
        if isinstance(mean_value, Tensor):
            mean = mean_value.detach().cpu().numpy().astype(np.float64, copy=True)
        else:
            mean = np.asarray(mean_value, dtype=np.float64)
        if isinstance(variance_value, Tensor):
            variance = (
                variance_value.detach().cpu().numpy().astype(np.float64, copy=True)
            )
        else:
            variance = np.asarray(variance_value, dtype=np.float64)
        if mean.shape != variance.shape or mean.ndim < 1:
            raise ValueError("checkpoint observation moments have incompatible shapes")
        instance = cls(mean.shape, epsilon=float(state.get("epsilon", 1e-4)))
        instance.mean = mean
        instance.variance = variance
        instance.count = float(state.get("count", 0.0))
        if (
            not np.all(np.isfinite(instance.mean))
            or not np.all(np.isfinite(instance.variance))
            or np.any(instance.variance < 0)
            or not math.isfinite(instance.count)
            or instance.count <= 0
        ):
            raise ValueError("checkpoint observation moments are invalid")
        return instance


__all__ = ['RunningMeanStd']
