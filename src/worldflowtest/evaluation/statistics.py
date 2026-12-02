"""Small-sample statistical inference for paired multi-seed experiments.

Each seed is one statistical unit. Episodes within a seed are part of the same
adaptive testing run and must not be treated as independent samples. Methods
are compared with matching VUTs, scenario splits, budgets, and random seeds.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
from typing import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


Statistic = Callable[[NDArray[np.float64]], float]


@dataclass(frozen=True)
class ConfidenceInterval:
    estimate: float
    lower: float
    upper: float
    confidence: float
    resamples: int


@dataclass(frozen=True)
class PermutationTestResult:
    statistic: float
    pvalue: float
    permutations: int
    exact: bool
    alternative: str


def _finite_vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size < 1:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinity")
    return array


def bootstrap_ci(
    values: ArrayLike,
    *,
    statistic: Statistic = np.mean,
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 0,
) -> ConfidenceInterval:
    """Return a reproducible percentile interval across independent seeds.

    This quantifies uncertainty in an aggregate such as mean DVF@B; it does not
    turn episodes from one seed into extra independent observations.
    """

    array = _finite_vector(values, "values")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1)")
    if resamples < 1:
        raise ValueError("resamples must be positive")
    rng = np.random.default_rng(seed)
    estimates = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sample = array[rng.integers(0, array.size, size=array.size)]
        estimates[index] = float(statistic(sample))
    alpha = 0.5 * (1.0 - confidence)
    lower, upper = np.quantile(estimates, (alpha, 1.0 - alpha))
    return ConfidenceInterval(
        estimate=float(statistic(array)),
        lower=float(lower),
        upper=float(upper),
        confidence=confidence,
        resamples=resamples,
    )


def paired_permutation_test(
    first: ArrayLike,
    second: ArrayLike,
    *,
    alternative: str = "two-sided",
    permutations: int = 100_000,
    exact_max_pairs: int = 16,
    seed: int = 0,
) -> PermutationTestResult:
    """Paired sign-flip test on the mean per-seed method difference.

    Pairing must be by the same VUT, scenario split, and random seed.  For at
    most ``exact_max_pairs`` all sign assignments are enumerated; larger tests
    use Monte Carlo permutations with the standard plus-one correction. The
    test reports evidence about a paired difference; practical effect size and
    confidence intervals should still accompany its p-value.
    """

    first_array = _finite_vector(first, "first")
    second_array = _finite_vector(second, "second")
    if first_array.shape != second_array.shape:
        raise ValueError("paired samples must have identical shapes")
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be two-sided, greater, or less")
    if permutations < 1 or exact_max_pairs < 1:
        raise ValueError("permutation counts must be positive")
    differences = first_array - second_array
    observed = float(np.mean(differences))

    def extreme(statistics: NDArray[np.float64]) -> NDArray[np.bool_]:
        tolerance = np.finfo(np.float64).eps * 16
        if alternative == "greater":
            return statistics >= observed - tolerance
        if alternative == "less":
            return statistics <= observed + tolerance
        return np.abs(statistics) >= abs(observed) - tolerance

    pair_count = differences.size
    if pair_count <= exact_max_pairs:
        signs = np.asarray(list(product((-1.0, 1.0), repeat=pair_count)))
        statistics = np.mean(signs * differences[None, :], axis=1)
        pvalue = float(np.mean(extreme(statistics)))
        return PermutationTestResult(
            statistic=observed,
            pvalue=pvalue,
            permutations=int(statistics.size),
            exact=True,
            alternative=alternative,
        )

    rng = np.random.default_rng(seed)
    extreme_count = 0
    completed = 0
    batch_size = min(10_000, permutations)
    while completed < permutations:
        count = min(batch_size, permutations - completed)
        signs = rng.choice(np.asarray((-1.0, 1.0)), size=(count, pair_count))
        statistics = np.mean(signs * differences[None, :], axis=1)
        extreme_count += int(np.count_nonzero(extreme(statistics)))
        completed += count
    pvalue = (extreme_count + 1.0) / (permutations + 1.0)
    return PermutationTestResult(
        statistic=observed,
        pvalue=float(pvalue),
        permutations=permutations,
        exact=False,
        alternative=alternative,
    )


def paired_bootstrap_ci(
    first: ArrayLike,
    second: ArrayLike,
    *,
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 0,
) -> ConfidenceInterval:
    """Percentile CI for the mean paired per-seed difference ``first-second``."""

    first_array = _finite_vector(first, "first")
    second_array = _finite_vector(second, "second")
    if first_array.shape != second_array.shape:
        raise ValueError("paired samples must have identical shapes")
    return bootstrap_ci(
        first_array - second_array,
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )


def holm_adjusted_pvalues(pvalues: ArrayLike) -> NDArray[np.float64]:
    """Return family-wise-error-controlled Holm adjusted p-values."""

    values = _finite_vector(pvalues, "pvalues")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("pvalues must lie in [0, 1]")
    order = np.argsort(values, kind="stable")
    adjusted_sorted = np.empty(values.size, dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (values.size - rank) * values[index]
        running = max(running, float(candidate))
        adjusted_sorted[rank] = min(running, 1.0)
    adjusted = np.empty_like(values)
    adjusted[order] = adjusted_sorted
    return adjusted


def holm_rejections(
    pvalues: ArrayLike, *, alpha: float = 0.05
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Return Holm decisions and adjusted values in the original order."""

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    adjusted = holm_adjusted_pvalues(pvalues)
    return adjusted <= alpha, adjusted


def _restricted_mean(
    durations: NDArray[np.float64],
    observed: NDArray[np.bool_],
    tau: float,
) -> float:
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("RMST horizon tau must be finite and positive")
    if np.any(durations < 0) or np.any(durations > tau):
        raise ValueError("censored durations must lie in [0, tau]")
    at_risk = durations.size
    survival = 1.0
    previous = 0.0
    area = 0.0
    for time in np.unique(durations):
        area += survival * (float(time) - previous)
        tied = durations == time
        events = int(np.count_nonzero(tied & observed))
        censored = int(np.count_nonzero(tied & ~observed))
        if at_risk and events:
            survival *= 1.0 - events / at_risk
        at_risk -= events + censored
        previous = float(time)
    area += survival * (tau - previous)
    return float(area)


def paired_rmst_difference_ci(
    first: Sequence[tuple[float, bool]],
    second: Sequence[tuple[float, bool]],
    *,
    tau: float,
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 0,
) -> ConfidenceInterval:
    """Paired bootstrap CI for the RMST difference across matched seeds.

    Each tuple is ``(duration, event_observed)``. Positive estimates mean the
    first method has a larger restricted time to first failure.
    """

    if len(first) != len(second) or not first:
        raise ValueError("paired censored samples must have equal non-zero lengths")
    first_duration = np.asarray([value[0] for value in first], dtype=np.float64)
    second_duration = np.asarray([value[0] for value in second], dtype=np.float64)
    first_observed = np.asarray([value[1] for value in first], dtype=bool)
    second_observed = np.asarray([value[1] for value in second], dtype=bool)
    if not np.all(np.isfinite(first_duration)) or not np.all(
        np.isfinite(second_duration)
    ):
        raise ValueError("censored durations contain NaN or infinity")
    if not 0.0 < confidence < 1.0 or resamples < 1:
        raise ValueError("invalid confidence or resample count")

    def difference(indices: NDArray[np.int64]) -> float:
        return _restricted_mean(
            first_duration[indices], first_observed[indices], tau
        ) - _restricted_mean(second_duration[indices], second_observed[indices], tau)

    all_indices = np.arange(len(first), dtype=np.int64)
    estimate = difference(all_indices)
    rng = np.random.default_rng(seed)
    samples = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selected = rng.integers(0, len(first), size=len(first))
        samples[index] = difference(selected)
    alpha = 0.5 * (1.0 - confidence)
    lower, upper = np.quantile(samples, (alpha, 1.0 - alpha))
    return ConfidenceInterval(
        estimate=estimate,
        lower=float(lower),
        upper=float(upper),
        confidence=confidence,
        resamples=resamples,
    )


__all__ = [
    "ConfidenceInterval",
    "PermutationTestResult",
    "bootstrap_ci",
    "holm_adjusted_pvalues",
    "holm_rejections",
    "paired_bootstrap_ci",
    "paired_permutation_test",
    "paired_rmst_difference_ci",
]
