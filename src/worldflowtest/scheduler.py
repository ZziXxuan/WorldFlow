"""Allocate a finite episode budget across semantic attack families.

The scheduler chooses *which kind* of test to try next (for example cut-in or
hard-brake); it does not generate a trajectory. Round-robin is the transparent
control rule, while UCB adapts allocation from verified testing rewards.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RoundRobinScheduler:
    """Cycle through risk types uniformly, independent of observed outcomes."""

    arms: tuple[str, ...]
    _index: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not self.arms:
            raise ValueError("at least one risk type is required")

    def select(self) -> str:
        arm = self.arms[self._index % len(self.arms)]
        self._index += 1
        return arm

    def update(self, arm: str, reward: float) -> None:
        if arm not in self.arms:
            raise KeyError(arm)


@dataclass
class UCBScheduler:
    """UCB1 allocation balancing exploitation and under-tested risk types.

    The empirical mean reward favors attack families that discover useful
    outcomes; the square-root bonus preserves exploration of families with few
    trials. Duplicate failures should receive zero primary reward so the
    scheduler seeks new failure modes instead of repeatedly farming one event.
    Invalid attacks may receive a negative reward in the calling protocol.
    """

    arms: tuple[str, ...]
    exploration: float = 1.0
    seed: int = 0
    _counts: dict[str, int] = field(init=False)
    _rewards: dict[str, float] = field(init=False)
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.arms:
            raise ValueError("at least one risk type is required")
        if self.exploration < 0:
            raise ValueError("exploration must be non-negative")
        self._counts = {arm: 0 for arm in self.arms}
        self._rewards = {arm: 0.0 for arm in self.arms}
        self._rng = np.random.default_rng(self.seed)

    def select(self) -> str:
        """Choose an arm, trying every arm once before applying the UCB score."""

        unseen = [arm for arm in self.arms if self._counts[arm] == 0]
        if unseen:
            return unseen[int(self._rng.integers(len(unseen)))]
        total = sum(self._counts.values())
        scores = {
            arm: self._rewards[arm] / self._counts[arm]
            + self.exploration * np.sqrt(np.log(total) / self._counts[arm])
            for arm in self.arms
        }
        maximum = max(scores.values())
        tied = [arm for arm, value in scores.items() if np.isclose(value, maximum)]
        return tied[int(self._rng.integers(len(tied)))]

    def update(self, arm: str, reward: float) -> None:
        """Update one arm after the corresponding real VUT episode completes."""

        if arm not in self._counts:
            raise KeyError(arm)
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        self._counts[arm] += 1
        self._rewards[arm] += float(reward)

    def summary(self) -> dict[str, dict[str, float]]:
        return {
            arm: {
                "count": float(self._counts[arm]),
                "mean_reward": (
                    self._rewards[arm] / self._counts[arm]
                    if self._counts[arm]
                    else 0.0
                ),
            }
            for arm in self.arms
        }
