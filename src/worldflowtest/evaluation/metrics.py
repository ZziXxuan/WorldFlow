"""Budgeted-falsification outcomes, censoring, and multi-seed aggregation.

``DVF@B`` asks how many *different verified valid failures* were found within
the same VUT-interaction budget ``B``. ``TTFF`` asks how much of that budget was
spent before the first valid failure. These testing-efficiency outcomes are not
estimates of a real-world accident probability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from numpy.typing import NDArray

from .protocol import (
    DeduplicationThresholds,
    EpisodeEvaluation,
    FailureObservation,
    PreregisteredFailureDeduplicator,
)
from .statistics import ConfidenceInterval, bootstrap_ci


@dataclass(frozen=True)
class CensoredObservation:
    """Time/budget until first failure; ``event_observed=False`` is right censored.

    Right censoring means that no failure was observed *before the budget ran
    out*. It does not mean that the true time-to-failure is zero, infinite, or
    missing, so censored runs must remain in Kaplan--Meier analysis.
    """

    duration: float
    event_observed: bool

    def __post_init__(self) -> None:
        if not np.isfinite(self.duration) or self.duration < 0:
            raise ValueError("duration must be finite and non-negative")


@dataclass(frozen=True)
class RunMetrics:
    """Paper-facing outcomes for one seed under one fixed total budget.

    ``valid_failure_count`` counts all accepted events, whereas
    ``dvf_at_budget`` counts only the first leader of each preregistered failure
    cluster. The latter prevents repeated rediscovery of one behavior from
    looking like broad failure coverage.
    """

    seed: int
    budget: int
    episodes_observed: int
    vut_episodes_consumed: int
    dvf_at_budget: int
    valid_failure_count: int
    total_wall_time_s: float
    ttff_episodes: CensoredObservation
    ttff_wall_time_s: CensoredObservation
    wall_time_per_distinct_failure_s: float | None
    distinct_failures: tuple[FailureObservation, ...]


@dataclass(frozen=True)
class KaplanMeierEstimate:
    time: NDArray[np.float64]
    survival: NDArray[np.float64]
    at_risk: NDArray[np.int64]
    events: NDArray[np.int64]
    censored: NDArray[np.int64]
    median: float | None
    restricted_mean: float


@dataclass(frozen=True)
class MultiSeedSummary:
    seeds: tuple[int, ...]
    dvf: NDArray[np.float64]
    dvf_ci: ConfidenceInterval
    valid_failure_count: NDArray[np.float64]
    wall_time_per_distinct_failure_s: NDArray[np.float64]
    wall_time_per_failure_ci: ConfidenceInterval | None
    ttff_episode_survival: KaplanMeierEstimate
    ttff_wall_time_survival: KaplanMeierEstimate


def evaluate_budgeted_run(
    episodes: Sequence[EpisodeEvaluation],
    *,
    budget: int,
    seed: int | None = None,
    deduplication: DeduplicationThresholds | None = None,
    charge_controls: bool = True,
    control_sharing: Literal["global", "per_method"] | None = None,
    shared_control_episodes: int = 0,
    shared_control_wall_time_s: float = 0.0,
    prior_vut_episodes: int = 0,
    prior_wall_time_s: float = 0.0,
    require_full_budget: bool = True,
) -> RunMetrics:
    """Compute DVF@B and right-censored first-failure outcomes for one seed.

    By default, both the attacked episode and its matched control consume one
    VUT interaction and contribute wall-clock.  ``control_sharing='global'``
    denotes a preregistered control bank keyed by ``(scenario, seed, VUT)``.
    Its globally charged episode count and wall time are supplied once through
    ``shared_control_*`` and included in every method's common B/TTFF origin,
    while the controls are not executed or charged again per method.
    ``per_method`` retains the historical accounting behavior.
    ``prior_*`` carries already-audited adaptation/exploration/training phases
    that occurred before final testing in the same method budget timeline.

    A globally shared control is physically executed once, but its common
    episode/time overhead is still included in every method's reported budget
    origin. Thus sharing removes redundant simulator work without granting any
    method free counterfactual evidence.
    """

    if budget < 1:
        raise ValueError("budget must be positive")
    if shared_control_episodes < 0:
        raise ValueError("shared_control_episodes must be non-negative")
    if prior_vut_episodes < 0:
        raise ValueError("prior_vut_episodes must be non-negative")
    if not np.isfinite(shared_control_wall_time_s) or shared_control_wall_time_s < 0:
        raise ValueError("shared_control_wall_time_s must be finite and non-negative")
    if not np.isfinite(prior_wall_time_s) or prior_wall_time_s < 0:
        raise ValueError("prior_wall_time_s must be finite and non-negative")
    if control_sharing is not None:
        if control_sharing not in {"global", "per_method"}:
            raise ValueError("control_sharing must be 'global' or 'per_method'")
        charge_controls = control_sharing == "per_method"
    if shared_control_episodes and control_sharing != "global":
        raise ValueError("shared controls require control_sharing='global'")
    if prior_vut_episodes + shared_control_episodes > budget:
        raise ValueError("prior phases and shared controls cannot exceed total budget")
    ordered = sorted(episodes, key=lambda episode: episode.budget_index)
    selected: list[EpisodeEvaluation] = []
    consumed_budget = prior_vut_episodes + shared_control_episodes
    for episode in ordered:
        episode_cost = 1 + int(charge_controls and episode.control is not None)
        if consumed_budget + episode_cost > budget:
            break
        selected.append(episode)
        consumed_budget += episode_cost
    if not selected:
        raise ValueError("at least one evaluated episode is required")
    if require_full_budget and consumed_budget != budget:
        raise ValueError(
            f"run consumed {consumed_budget} of B={budget} VUT episodes; "
            "complete the budget or set require_full_budget=False"
        )
    indices = [episode.budget_index for episode in selected]
    if len(indices) != len(set(indices)):
        raise ValueError("budget_index values must be unique within a run")
    inferred_seed = selected[0].seed if seed is None else seed
    if any(episode.seed != inferred_seed for episode in selected):
        raise ValueError("all episodes in one run must share the same seed")

    # Discovery order matters: DVF@B is an online count under a budget, so the
    # fixed budget_index order is also the fixed greedy-leader clustering order.
    deduplicator = PreregisteredFailureDeduplicator(deduplication)
    valid_count = 0
    first_episode: int | None = None
    first_wall_time: float | None = None
    elapsed = float(prior_wall_time_s + shared_control_wall_time_s)
    consumed_so_far = prior_vut_episodes + shared_control_episodes
    for episode in selected:
        episode_cost = 1 + int(charge_controls and episode.control is not None)
        consumed_so_far += episode_cost
        elapsed += episode.attacked.wall_time_s
        if charge_controls and episode.control is not None:
            elapsed += episode.control.wall_time_s
        valid_events = [event for event in episode.failures if event.valid and event.attributable]
        if valid_events and first_episode is None:
            first_episode = consumed_so_far
            first_wall_time = elapsed
        valid_count += len(valid_events)
        for event in valid_events:
            deduplicator.register(event)

    observed = len(selected)
    ttff_episodes = CensoredObservation(
        duration=float(first_episode if first_episode is not None else consumed_budget),
        event_observed=first_episode is not None,
    )
    ttff_wall = CensoredObservation(
        duration=float(first_wall_time if first_wall_time is not None else elapsed),
        event_observed=first_wall_time is not None,
    )
    per_failure = elapsed / deduplicator.distinct_count if deduplicator.distinct_count else None
    return RunMetrics(
        seed=inferred_seed,
        budget=budget,
        episodes_observed=observed,
        vut_episodes_consumed=consumed_budget,
        dvf_at_budget=deduplicator.distinct_count,
        valid_failure_count=valid_count,
        total_wall_time_s=float(elapsed),
        ttff_episodes=ttff_episodes,
        ttff_wall_time_s=ttff_wall,
        wall_time_per_distinct_failure_s=per_failure,
        distinct_failures=deduplicator.representatives,
    )


def kaplan_meier(observations: Sequence[CensoredObservation]) -> KaplanMeierEstimate:
    """Estimate time-to-first-failure while retaining budget-exhausted runs.

    Tied events and right-censored observations are handled explicitly. This is
    preferable to dropping unsuccessful seeds or averaging the budget limit as
    though it were an observed failure time.
    """

    if not observations:
        raise ValueError("at least one survival observation is required")
    durations = np.asarray([item.duration for item in observations], dtype=np.float64)
    observed = np.asarray([item.event_observed for item in observations], dtype=bool)
    unique_times = np.unique(durations)
    survival_values = [1.0]
    output_times = [0.0]
    at_risk_values = [len(observations)]
    event_values = [0]
    censored_values = [0]
    at_risk = len(observations)
    survival = 1.0
    area = 0.0
    previous = 0.0
    median: float | None = None
    for time in unique_times:
        area += survival * float(time - previous)
        tied = durations == time
        events = int(np.count_nonzero(tied & observed))
        censored = int(np.count_nonzero(tied & ~observed))
        if at_risk and events:
            survival *= 1.0 - events / at_risk
        output_times.append(float(time))
        survival_values.append(float(survival))
        at_risk_values.append(at_risk)
        event_values.append(events)
        censored_values.append(censored)
        if median is None and survival <= 0.5:
            median = float(time)
        at_risk -= events + censored
        previous = float(time)
    return KaplanMeierEstimate(
        time=np.asarray(output_times, dtype=np.float64),
        survival=np.asarray(survival_values, dtype=np.float64),
        at_risk=np.asarray(at_risk_values, dtype=np.int64),
        events=np.asarray(event_values, dtype=np.int64),
        censored=np.asarray(censored_values, dtype=np.int64),
        median=median,
        restricted_mean=float(area),
    )


def aggregate_seed_runs(
    runs: Sequence[RunMetrics],
    *,
    confidence: float = 0.95,
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 0,
) -> MultiSeedSummary:
    """Aggregate independent seeds without treating episodes as independent samples."""

    if not runs:
        raise ValueError("at least one run is required")
    seeds = tuple(run.seed for run in runs)
    if len(set(seeds)) != len(seeds):
        raise ValueError("each aggregated run must have a unique seed")
    budgets = {run.budget for run in runs}
    if len(budgets) != 1:
        raise ValueError("DVF@B aggregation requires the same B for every seed")
    dvf = np.asarray([run.dvf_at_budget for run in runs], dtype=np.float64)
    valid = np.asarray([run.valid_failure_count for run in runs], dtype=np.float64)
    per_failure = np.asarray(
        [
            run.wall_time_per_distinct_failure_s
            for run in runs
            if run.wall_time_per_distinct_failure_s is not None
        ],
        dtype=np.float64,
    )
    wall_ci = (
        bootstrap_ci(
            per_failure,
            confidence=confidence,
            resamples=bootstrap_resamples,
            seed=bootstrap_seed + 1,
        )
        if per_failure.size
        else None
    )
    return MultiSeedSummary(
        seeds=seeds,
        dvf=dvf,
        dvf_ci=bootstrap_ci(
            dvf,
            confidence=confidence,
            resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        ),
        valid_failure_count=valid,
        wall_time_per_distinct_failure_s=per_failure,
        wall_time_per_failure_ci=wall_ci,
        ttff_episode_survival=kaplan_meier([run.ttff_episodes for run in runs]),
        ttff_wall_time_survival=kaplan_meier(
            [run.ttff_wall_time_s for run in runs]
        ),
    )


__all__ = [
    "CensoredObservation",
    "RunMetrics",
    "KaplanMeierEstimate",
    "MultiSeedSummary",
    "evaluate_budgeted_run",
    "kaplan_meier",
    "aggregate_seed_runs",
]
