"""Budget-aware game selection for multi-planner testing.

The module turns batched world-model predictions into a small, auditable set
of simulator calls.  All dense score construction stays on the input backend
(NumPy or PyTorch); only the selected indices and scalar audit fields are
materialized on the CPU.

Input layout is consistently ``[batch, planner, candidate]``.  Novelty
embeddings add a final feature dimension.  Planner-specific selection returns
candidate-planner pairs, while transferable, diagnostic, and coverage modes
return attacks shared by all planners.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, TypeAlias

import numpy as np

try:  # PyTorch is an optional project dependency.
    import torch
except ImportError:  # pragma: no cover - exercised in installations without models
    torch = None  # type: ignore[assignment]


SelectionMode: TypeAlias = Literal[
    "planner_specific",
    "outcome_coverage",
    "transferable",
    "diagnostic",
    "multi_planner_coverage",
]


@dataclass(frozen=True)
class ScoreWeights:
    """Weights used to combine predicted testing utility.

    The first three terms create the dense base score.  ``diversity`` is
    applied during greedy selection as the minimum cosine distance from tests
    already selected for the same batch element.
    """

    failure: float = 1.0
    uncertainty: float = 0.0
    realism: float = 0.0
    diversity: float = 0.0

    def __post_init__(self) -> None:
        values = (self.failure, self.uncertainty, self.realism, self.diversity)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("score weights must be finite")
        if any(value < 0.0 for value in values):
            raise ValueError("score weights must be non-negative")
        if self.failure + self.uncertainty + self.realism <= 0.0:
            raise ValueError("at least one base-score weight must be positive")


def _validate_budget(budget: int) -> None:
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("budget must be a positive integer")


def _validate_planner_weights(weights: tuple[float, ...] | None) -> None:
    if weights is None:
        return
    if not weights:
        raise ValueError("planner_weights cannot be empty")
    if not all(math.isfinite(value) for value in weights):
        raise ValueError("planner_weights must be finite")
    if any(value < 0.0 for value in weights):
        raise ValueError("planner_weights must be non-negative")
    if sum(weights) <= 0.0:
        raise ValueError("planner_weights must contain a positive value")


@dataclass(frozen=True)
class PlannerSpecificConfig:
    """Select candidate-planner pairs.

    With ``planner_index`` set, the complete budget targets that planner.  With
    it left as ``None``, the selector allocates the budget over all valid
    planner-candidate pairs.
    """

    budget: int
    planner_index: int | None = None
    weights: ScoreWeights = ScoreWeights()
    mode: ClassVar[SelectionMode] = "planner_specific"
    shared_attacks: ClassVar[bool] = False

    def __post_init__(self) -> None:
        _validate_budget(self.budget)
        if self.planner_index is not None and (
            isinstance(self.planner_index, bool)
            or not isinstance(self.planner_index, int)
            or self.planner_index < 0
        ):
            raise ValueError("planner_index must be a non-negative integer or None")


@dataclass(frozen=True)
class OutcomeCoverageConfig:
    """Select attacks against one planner with diminishing outcome coverage.

    This is the non-degenerate budgeted-game objective for the current
    single-planner development phase.  The ordinary predicted utility remains
    active at every rank, while ``coverage_weight`` rewards the marginal gain
    over already covered, physically interpretable outcome modes (for example
    attack family, contact sector, and collision-time bin).
    """

    budget: int
    planner_index: int = 0
    coverage_weight: float = 0.5
    weights: ScoreWeights = ScoreWeights()
    mode: ClassVar[SelectionMode] = "outcome_coverage"
    shared_attacks: ClassVar[bool] = False

    def __post_init__(self) -> None:
        _validate_budget(self.budget)
        if (
            isinstance(self.planner_index, bool)
            or not isinstance(self.planner_index, int)
            or self.planner_index < 0
        ):
            raise ValueError("planner_index must be a non-negative integer")
        if (
            isinstance(self.coverage_weight, bool)
            or not isinstance(self.coverage_weight, (int, float))
            or not math.isfinite(float(self.coverage_weight))
            or float(self.coverage_weight) < 0.0
        ):
            raise ValueError("coverage_weight must be finite and non-negative")


@dataclass(frozen=True)
class TransferableConfig:
    """Select shared attacks by their maximum worst-planner utility."""

    budget: int
    weights: ScoreWeights = ScoreWeights()
    planner_weights: tuple[float, ...] | None = None
    mode: ClassVar[SelectionMode] = "transferable"
    shared_attacks: ClassVar[bool] = True

    def __post_init__(self) -> None:
        _validate_budget(self.budget)
        _validate_planner_weights(self.planner_weights)


@dataclass(frozen=True)
class DiagnosticConfig:
    """Select shared attacks that maximize response differences across planners."""

    budget: int
    weights: ScoreWeights = ScoreWeights()
    planner_weights: tuple[float, ...] | None = None
    mode: ClassVar[SelectionMode] = "diagnostic"
    shared_attacks: ClassVar[bool] = True

    def __post_init__(self) -> None:
        _validate_budget(self.budget)
        _validate_planner_weights(self.planner_weights)


@dataclass(frozen=True)
class MultiPlannerCoverageConfig:
    """Greedily cover planner weaknesses with a compact shared attack set."""

    budget: int
    weights: ScoreWeights = ScoreWeights()
    planner_weights: tuple[float, ...] | None = None
    mode: ClassVar[SelectionMode] = "multi_planner_coverage"
    shared_attacks: ClassVar[bool] = True

    def __post_init__(self) -> None:
        _validate_budget(self.budget)
        _validate_planner_weights(self.planner_weights)


GameConfig: TypeAlias = (
    PlannerSpecificConfig
    | OutcomeCoverageConfig
    | TransferableConfig
    | DiagnosticConfig
    | MultiPlannerCoverageConfig
)


@dataclass(frozen=True)
class SelectionRecord:
    """JSON-compatible evidence for one selected simulator action."""

    mode: SelectionMode
    batch_index: int
    batch_id: str
    rank: int
    candidate_index: int
    candidate_id: str
    planner_index: int | None
    planner_name: str | None
    selected_planners: tuple[int, ...]
    failure_probabilities: tuple[float, ...]
    uncertainties: tuple[float, ...]
    realism_scores: tuple[float, ...]
    planner_scores: tuple[float, ...]
    base_score: float
    diversity_distance: float
    coverage_gain: float
    selection_score: float

    def as_dict(self) -> dict[str, Any]:
        """Return a serialization-friendly audit record."""

        return {
            "mode": self.mode,
            "batch_index": self.batch_index,
            "batch_id": self.batch_id,
            "rank": self.rank,
            "candidate_index": self.candidate_index,
            "candidate_id": self.candidate_id,
            "planner_index": self.planner_index,
            "planner_name": self.planner_name,
            "selected_planners": list(self.selected_planners),
            "failure_probabilities": list(self.failure_probabilities),
            "uncertainties": list(self.uncertainties),
            "realism_scores": list(self.realism_scores),
            "planner_scores": list(self.planner_scores),
            "base_score": self.base_score,
            "diversity_distance": self.diversity_distance,
            "coverage_gain": self.coverage_gain,
            "selection_score": self.selection_score,
        }


@dataclass(frozen=True)
class GameSelectionResult:
    """Selected tests plus the full backend-native static score surface."""

    mode: SelectionMode
    shared_attacks: bool
    budget_per_batch: int
    batch_size: int
    records: tuple[SelectionRecord, ...]
    scores: Any

    @property
    def selected_indices(self) -> tuple[tuple[int, int | None, int], ...]:
        """Return ``(batch, planner-or-None, candidate)`` indices."""

        return tuple(
            (record.batch_index, record.planner_index, record.candidate_index)
            for record in self.records
        )

    @property
    def counts_by_batch(self) -> tuple[int, ...]:
        counts = [0] * self.batch_size
        for record in self.records:
            counts[record.batch_index] += 1
        return tuple(counts)

    def audit_records(self) -> tuple[dict[str, Any], ...]:
        return tuple(record.as_dict() for record in self.records)


@dataclass(frozen=True)
class _PreparedInputs:
    failure: Any
    uncertainty: Any
    novelty: Any | None
    realism: Any
    valid: Any
    is_torch: bool
    batch_size: int
    planner_count: int
    candidate_count: int


def _is_torch_tensor(value: Any) -> bool:
    return torch is not None and isinstance(value, torch.Tensor)


def _torch_all(value: Any) -> bool:
    return bool(value.all().item())


def _validate_probability(name: str, value: Any, *, is_torch: bool) -> None:
    if is_torch:
        if not _torch_all(torch.isfinite(value)):
            raise ValueError(f"{name} must contain only finite values")
        if not _torch_all((value >= 0.0) & (value <= 1.0)):
            raise ValueError(f"{name} must lie in [0, 1]")
        return
    if not bool(np.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")
    if not bool(((value >= 0.0) & (value <= 1.0)).all()):
        raise ValueError(f"{name} must lie in [0, 1]")


def _expand_bpk(
    value: Any,
    *,
    name: str,
    shape: tuple[int, int, int],
    is_torch: bool,
    dtype: Any,
    device: Any = None,
) -> Any:
    batch_size, planner_count, candidate_count = shape
    result: Any
    if is_torch:
        result = torch.as_tensor(value, dtype=dtype, device=device)
        if tuple(result.shape) == (batch_size, candidate_count):
            result = result[:, None, :].expand(-1, planner_count, -1)
        elif tuple(result.shape) == (batch_size, 1, candidate_count):
            result = result.expand(-1, planner_count, -1)
        elif tuple(result.shape) != shape:
            raise ValueError(
                f"{name} must have shape [B,K], [B,1,K], or [B,P,K]; "
                f"got {tuple(result.shape)}"
            )
        return result

    result = np.asarray(value, dtype=dtype)
    if result.shape == (batch_size, candidate_count):
        result = np.broadcast_to(result[:, None, :], shape)
    elif result.shape == (batch_size, 1, candidate_count):
        result = np.broadcast_to(result, shape)
    elif result.shape != shape:
        raise ValueError(
            f"{name} must have shape [B,K], [B,1,K], or [B,P,K]; got {result.shape}"
        )
    return result


def _prepare_inputs(
    failure_probability: Any,
    uncertainty: Any,
    novelty_embeddings: Any | None,
    realism: Any | None,
    valid_mask: Any | None,
) -> _PreparedInputs:
    is_torch = _is_torch_tensor(failure_probability)
    failure: Any
    uncertainty_array: Any
    realism_array: Any
    valid_array: Any
    novelty_array: Any | None
    dtype: Any
    device: Any
    shape: tuple[int, int, int]
    if is_torch:
        if not failure_probability.is_floating_point():
            raise TypeError("failure_probability must be a floating-point tensor")
        failure = failure_probability.to(dtype=torch.float32)
        if failure.ndim != 3:
            raise ValueError(
                "failure_probability must have shape [B,P,K]; "
                f"got {tuple(failure.shape)}"
            )
        shape = (
            int(failure.shape[0]),
            int(failure.shape[1]),
            int(failure.shape[2]),
        )
        dtype = failure.dtype
        device = failure.device
        uncertainty_array = torch.as_tensor(uncertainty, dtype=dtype, device=device)
    else:
        failure = np.asarray(failure_probability)
        if not np.issubdtype(failure.dtype, np.floating):
            raise TypeError("failure_probability must have a floating-point dtype")
        failure = failure.astype(np.float64, copy=False)
        if failure.ndim != 3:
            raise ValueError(
                f"failure_probability must have shape [B,P,K]; got {failure.shape}"
            )
        shape = (
            int(failure.shape[0]),
            int(failure.shape[1]),
            int(failure.shape[2]),
        )
        dtype = np.float64
        device = None
        uncertainty_array = np.asarray(uncertainty, dtype=dtype)

    if any(size <= 0 for size in shape):
        raise ValueError("B, P, and K dimensions must all be positive")
    if tuple(uncertainty_array.shape) != shape:
        raise ValueError(
            f"uncertainty must have shape [B,P,K]={shape}; "
            f"got {tuple(uncertainty_array.shape)}"
        )

    _validate_probability("failure_probability", failure, is_torch=is_torch)
    if is_torch:
        if not _torch_all(torch.isfinite(uncertainty_array)):
            raise ValueError("uncertainty must contain only finite values")
        if not _torch_all(uncertainty_array >= 0.0):
            raise ValueError("uncertainty must be non-negative")
    else:
        if not bool(np.isfinite(uncertainty_array).all()):
            raise ValueError("uncertainty must contain only finite values")
        if not bool((uncertainty_array >= 0.0).all()):
            raise ValueError("uncertainty must be non-negative")

    if realism is None:
        if is_torch:
            realism_array = torch.ones(shape, dtype=dtype, device=device)
        else:
            realism_array = np.ones(shape, dtype=dtype)
    else:
        realism_array = _expand_bpk(
            realism,
            name="realism",
            shape=shape,
            is_torch=is_torch,
            dtype=dtype,
            device=device,
        )
        _validate_probability("realism", realism_array, is_torch=is_torch)

    if valid_mask is None:
        if is_torch:
            valid_array = torch.ones(shape, dtype=torch.bool, device=device)
        else:
            valid_array = np.ones(shape, dtype=bool)
    else:
        if is_torch:
            raw_valid = _expand_bpk(
                valid_mask,
                name="valid_mask",
                shape=shape,
                is_torch=True,
                dtype=torch.float32,
                device=device,
            )
            if not _torch_all(torch.isfinite(raw_valid)) or not _torch_all(
                (raw_valid == 0.0) | (raw_valid == 1.0)
            ):
                raise ValueError("valid_mask must contain only boolean or 0/1 values")
            valid_array = raw_valid.to(dtype=torch.bool)
        else:
            raw_valid = _expand_bpk(
                valid_mask,
                name="valid_mask",
                shape=shape,
                is_torch=False,
                dtype=np.float64,
            )
            if not bool(np.isfinite(raw_valid).all()) or not bool(
                ((raw_valid == 0.0) | (raw_valid == 1.0)).all()
            ):
                raise ValueError("valid_mask must contain only boolean or 0/1 values")
            valid_array = raw_valid.astype(bool, copy=False)

    novelty_array = None
    if novelty_embeddings is not None:
        if is_torch:
            novelty_array = torch.as_tensor(
                novelty_embeddings, dtype=dtype, device=device
            )
        else:
            novelty_array = np.asarray(novelty_embeddings, dtype=dtype)
        if novelty_array.ndim != 4 or tuple(novelty_array.shape[:3]) != shape:
            raise ValueError(
                "novelty_embeddings must have shape [B,P,K,E] with the same B,P,K; "
                f"got {tuple(novelty_array.shape)}"
            )
        if novelty_array.shape[3] <= 0:
            raise ValueError("novelty embedding dimension E must be positive")
        if is_torch:
            torch_novelty: Any = novelty_array
            if not _torch_all(torch.isfinite(torch_novelty)):
                raise ValueError("novelty_embeddings must contain only finite values")
        elif not bool(np.isfinite(novelty_array).all()):
            raise ValueError("novelty_embeddings must contain only finite values")

    return _PreparedInputs(
        failure=failure,
        uncertainty=uncertainty_array,
        novelty=novelty_array,
        realism=realism_array,
        valid=valid_array,
        is_torch=is_torch,
        batch_size=shape[0],
        planner_count=shape[1],
        candidate_count=shape[2],
    )


def _normalised_planner_weights(config: GameConfig, inputs: _PreparedInputs) -> Any:
    configured = getattr(config, "planner_weights", None)
    if configured is not None and len(configured) != inputs.planner_count:
        raise ValueError(
            f"planner_weights must have length P={inputs.planner_count}; got {len(configured)}"
        )
    values = configured or (1.0,) * inputs.planner_count
    result: Any
    if inputs.is_torch:
        result = torch.tensor(
            values, dtype=inputs.failure.dtype, device=inputs.failure.device
        )
        return result / result.sum()
    result = np.asarray(values, dtype=inputs.failure.dtype)
    return result / result.sum()


def _normalise_embeddings(value: Any, *, is_torch: bool) -> Any:
    if is_torch:
        return torch.nn.functional.normalize(value, p=2.0, dim=-1, eps=1e-12)
    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    return value / np.maximum(norm, 1e-12)


def _weighted_shared_embeddings(
    novelty: Any | None,
    planner_weights: Any,
    *,
    is_torch: bool,
) -> Any | None:
    if novelty is None:
        return None
    individual = _normalise_embeddings(novelty, is_torch=is_torch)
    shared: Any
    if is_torch:
        shared = (individual * planner_weights[None, :, None, None]).sum(dim=1)
    else:
        shared = (individual * planner_weights[None, :, None, None]).sum(axis=1)
    return _normalise_embeddings(shared, is_torch=is_torch)


def _mask_scores(scores: Any, valid: Any, *, is_torch: bool) -> Any:
    if is_torch:
        return scores.masked_fill(~valid, -torch.inf)
    return np.where(valid, scores, -np.inf)


def _to_cpu_numpy(value: Any, *, is_torch: bool) -> np.ndarray:
    if is_torch:
        return value.detach().cpu().numpy()
    return np.asarray(value)


@dataclass(frozen=True)
class _ActionSelection:
    batch_index: int
    rank: int
    action_index: int
    base_score: Any
    diversity_distance: Any
    coverage_gain: Any
    selection_score: Any


def _greedy_actions(
    *,
    base_scores: Any,
    valid: Any,
    embeddings: Any | None,
    budget: int,
    diversity_weight: float,
    is_torch: bool,
    pair_scores: Any | None = None,
    planner_weights: Any | None = None,
    outcome_features: Any | None = None,
    outcome_coverage_weight: float = 0.0,
) -> list[_ActionSelection]:
    """Select actions, optionally using marginal multi-planner coverage."""

    selections: list[_ActionSelection] = []
    batch_size, action_count = base_scores.shape
    for batch_index in range(batch_size):
        selected: Any
        minimum_distance: Any
        covered: Any
        if is_torch:
            selected = torch.zeros(action_count, dtype=torch.bool, device=base_scores.device)
            minimum_distance = torch.zeros_like(base_scores[batch_index])
            coverage_dimension = (
                pair_scores.shape[1]
                if pair_scores is not None
                else (outcome_features.shape[-1] if outcome_features is not None else 0)
            )
            covered = (
                torch.zeros(coverage_dimension, device=base_scores.device)
                if coverage_dimension
                else None
            )
        else:
            selected = np.zeros(action_count, dtype=bool)
            minimum_distance = np.zeros_like(base_scores[batch_index])
            coverage_dimension = (
                pair_scores.shape[1]
                if pair_scores is not None
                else (outcome_features.shape[-1] if outcome_features is not None else 0)
            )
            covered = (
                np.zeros(coverage_dimension, dtype=base_scores.dtype)
                if coverage_dimension
                else None
            )

        for rank in range(min(budget, action_count)):
            if pair_scores is not None:
                assert planner_weights is not None
                utilities = pair_scores[batch_index]
                gains: Any
                if is_torch:
                    gains = (
                        (torch.maximum(covered[:, None], utilities) - covered[:, None])
                        * planner_weights[:, None]
                    ).sum(dim=0)
                else:
                    gains = (
                        (np.maximum(covered[:, None], utilities) - covered[:, None])
                        * planner_weights[:, None]
                    ).sum(axis=0)
                dynamic_base = gains
            elif outcome_features is not None:
                utilities = outcome_features[batch_index].swapaxes(0, 1)
                if is_torch:
                    gains = (
                        torch.maximum(covered[:, None], utilities) - covered[:, None]
                    ).mean(dim=0)
                else:
                    gains = (
                        np.maximum(covered[:, None], utilities) - covered[:, None]
                    ).mean(axis=0)
                dynamic_base = (
                    base_scores[batch_index]
                    + float(outcome_coverage_weight) * gains
                )
            else:
                gains = None
                dynamic_base = base_scores[batch_index]

            score: Any = dynamic_base + diversity_weight * minimum_distance
            zero: Any
            if is_torch:
                selectable = valid[batch_index] & ~selected
                score = score.masked_fill(~selectable, -torch.inf)
                action_index = int(torch.argmax(score).item())
                if not bool(torch.isfinite(score[action_index]).item()):
                    break
                zero = torch.zeros((), dtype=score.dtype, device=score.device)
            else:
                selectable = valid[batch_index] & ~selected
                score = np.where(selectable, score, -np.inf)
                action_index = int(np.argmax(score))
                if not bool(np.isfinite(score[action_index])):
                    break
                zero = np.asarray(0.0, dtype=score.dtype)

            selections.append(
                _ActionSelection(
                    batch_index=batch_index,
                    rank=rank,
                    action_index=action_index,
                    base_score=base_scores[batch_index, action_index],
                    diversity_distance=minimum_distance[action_index],
                    coverage_gain=(gains[action_index] if gains is not None else zero),
                    selection_score=score[action_index],
                )
            )
            selected[action_index] = True
            if covered is not None:
                utilities = (
                    pair_scores[batch_index, :, action_index]
                    if pair_scores is not None
                    else outcome_features[batch_index, action_index]
                )
                if is_torch:
                    covered = torch.maximum(covered, utilities)
                else:
                    covered = np.maximum(covered, utilities)

            if embeddings is not None:
                chosen = embeddings[batch_index, action_index]
                distance: Any
                if is_torch:
                    distance = (1.0 - embeddings[batch_index] @ chosen).clamp(0.0, 2.0)
                    if rank == 0:
                        minimum_distance = distance
                    else:
                        minimum_distance = torch.minimum(minimum_distance, distance)
                else:
                    distance = np.clip(1.0 - embeddings[batch_index] @ chosen, 0.0, 2.0)
                    if rank == 0:
                        minimum_distance = distance
                    else:
                        minimum_distance = np.minimum(minimum_distance, distance)

    return selections


class BudgetedGameSelector:
    """Select a small test set from batched multi-planner predictions."""

    def __init__(self, config: GameConfig) -> None:
        if not isinstance(
            config,
            (
                PlannerSpecificConfig,
                OutcomeCoverageConfig,
                TransferableConfig,
                DiagnosticConfig,
                MultiPlannerCoverageConfig,
            ),
        ):
            raise TypeError("config must be one of the game selection config dataclasses")
        self.config = config

    def select(
        self,
        failure_probability: Any,
        uncertainty: Any,
        novelty_embeddings: Any | None = None,
        *,
        realism: Any | None = None,
        valid_mask: Any | None = None,
        outcome_features: Any | None = None,
        batch_ids: Sequence[str] | None = None,
        planner_names: Sequence[str] | None = None,
        candidate_ids: Sequence[Sequence[str]] | None = None,
    ) -> GameSelectionResult:
        """Score and select tests under the configured finite budget.

        ``failure_probability`` and ``uncertainty`` must have shape ``[B,P,K]``.
        ``novelty_embeddings``, when provided, must be ``[B,P,K,E]``.  Realism
        and validity may be shared per candidate (``[B,K]``) or planner-specific
        (``[B,P,K]``).
        """

        inputs = _prepare_inputs(
            failure_probability,
            uncertainty,
            novelty_embeddings,
            realism,
            valid_mask,
        )
        if self.config.weights.diversity > 0.0 and inputs.novelty is None:
            raise ValueError("novelty_embeddings are required when diversity weight is positive")
        self._validate_metadata(inputs, batch_ids, planner_names, candidate_ids)

        pair_scores = (
            self.config.weights.failure * inputs.failure
            + self.config.weights.uncertainty * inputs.uncertainty
            + self.config.weights.realism * inputs.realism
        )
        planner_weights = _normalised_planner_weights(self.config, inputs)

        if isinstance(self.config, (PlannerSpecificConfig, OutcomeCoverageConfig)):
            checked_outcomes = self._validate_outcome_features(inputs, outcome_features)
            if isinstance(self.config, OutcomeCoverageConfig) and checked_outcomes is None:
                raise ValueError("outcome_features are required for outcome_coverage")
            return self._select_planner_specific(
                inputs,
                pair_scores,
                outcome_features=checked_outcomes,
                batch_ids=batch_ids,
                planner_names=planner_names,
                candidate_ids=candidate_ids,
            )
        return self._select_shared(
            inputs,
            pair_scores,
            planner_weights,
            batch_ids=batch_ids,
            planner_names=planner_names,
            candidate_ids=candidate_ids,
        )

    @staticmethod
    def _validate_outcome_features(
        inputs: _PreparedInputs, outcome_features: Any | None
    ) -> Any | None:
        if outcome_features is None:
            return None
        expected_prefix = (
            inputs.batch_size,
            inputs.planner_count,
            inputs.candidate_count,
        )
        if inputs.is_torch:
            value = torch.as_tensor(
                outcome_features,
                dtype=inputs.failure.dtype,
                device=inputs.failure.device,
            )
        else:
            value = np.asarray(outcome_features, dtype=inputs.failure.dtype)
        if value.ndim != 4 or tuple(value.shape[:3]) != expected_prefix or value.shape[-1] <= 0:
            raise ValueError("outcome_features must have shape [B,P,K,M] with M > 0")
        if inputs.is_torch:
            if not _torch_all(torch.isfinite(value)) or not _torch_all(
                (value >= 0.0) & (value <= 1.0)
            ):
                raise ValueError("outcome_features must be finite and lie in [0, 1]")
        elif not bool(np.isfinite(value).all()) or not bool(
            ((value >= 0.0) & (value <= 1.0)).all()
        ):
            raise ValueError("outcome_features must be finite and lie in [0, 1]")
        return value

    @staticmethod
    def _validate_metadata(
        inputs: _PreparedInputs,
        batch_ids: Sequence[str] | None,
        planner_names: Sequence[str] | None,
        candidate_ids: Sequence[Sequence[str]] | None,
    ) -> None:
        if batch_ids is not None and (
            len(batch_ids) != inputs.batch_size or any(not str(item) for item in batch_ids)
        ):
            raise ValueError("batch_ids must contain one non-empty ID per batch element")
        if planner_names is not None:
            if len(planner_names) != inputs.planner_count or any(
                not str(item) for item in planner_names
            ):
                raise ValueError("planner_names must contain one non-empty name per planner")
            if len({str(item) for item in planner_names}) != inputs.planner_count:
                raise ValueError("planner_names must be unique")
        if candidate_ids is not None:
            if len(candidate_ids) != inputs.batch_size or any(
                len(row) != inputs.candidate_count for row in candidate_ids
            ):
                raise ValueError("candidate_ids must have shape [B,K]")
            if any(not str(item) for row in candidate_ids for item in row):
                raise ValueError("candidate_ids must be non-empty")

    def _select_planner_specific(
        self,
        inputs: _PreparedInputs,
        pair_scores: Any,
        outcome_features: Any | None,
        *,
        batch_ids: Sequence[str] | None,
        planner_names: Sequence[str] | None,
        candidate_ids: Sequence[Sequence[str]] | None,
    ) -> GameSelectionResult:
        config = self.config
        assert isinstance(config, (PlannerSpecificConfig, OutcomeCoverageConfig))
        planner_index = config.planner_index
        if planner_index is not None and planner_index >= inputs.planner_count:
            raise ValueError(
                f"planner_index {planner_index} is out of range for P={inputs.planner_count}"
            )

        if planner_index is None:
            base_scores = pair_scores.reshape(inputs.batch_size, -1)
            action_valid = inputs.valid.reshape(inputs.batch_size, -1)
            embeddings = (
                _normalise_embeddings(
                    inputs.novelty.reshape(
                        inputs.batch_size,
                        inputs.planner_count * inputs.candidate_count,
                        inputs.novelty.shape[-1],
                    ),
                    is_torch=inputs.is_torch,
                )
                if inputs.novelty is not None
                else None
            )
        else:
            base_scores = pair_scores[:, planner_index, :]
            action_valid = inputs.valid[:, planner_index, :]
            embeddings = (
                _normalise_embeddings(
                    inputs.novelty[:, planner_index, :, :], is_torch=inputs.is_torch
                )
                if inputs.novelty is not None
                else None
            )

        visible_scores = (
            _mask_scores(pair_scores, inputs.valid, is_torch=inputs.is_torch)
            if planner_index is None
            else _mask_scores(base_scores, action_valid, is_torch=inputs.is_torch)
        )
        selections = _greedy_actions(
            base_scores=base_scores,
            valid=action_valid,
            embeddings=embeddings,
            budget=config.budget,
            diversity_weight=config.weights.diversity,
            is_torch=inputs.is_torch,
            outcome_features=(
                None
                if not isinstance(config, OutcomeCoverageConfig)
                else outcome_features[:, planner_index]
            ),
            outcome_coverage_weight=(
                0.0
                if not isinstance(config, OutcomeCoverageConfig)
                else config.coverage_weight
            ),
        )
        action_pairs: list[tuple[int | None, int]] = []
        for selected in selections:
            if planner_index is None:
                selected_planner, selected_candidate = divmod(
                    selected.action_index, inputs.candidate_count
                )
            else:
                selected_planner = planner_index
                selected_candidate = selected.action_index
            action_pairs.append((selected_planner, selected_candidate))

        records = self._records(
            inputs,
            pair_scores,
            base_scores,
            selections,
            action_pairs,
            shared=False,
            batch_ids=batch_ids,
            planner_names=planner_names,
            candidate_ids=candidate_ids,
        )
        return GameSelectionResult(
            mode=config.mode,
            shared_attacks=False,
            budget_per_batch=config.budget,
            batch_size=inputs.batch_size,
            records=records,
            scores=visible_scores,
        )

    def _select_shared(
        self,
        inputs: _PreparedInputs,
        pair_scores: Any,
        planner_weights: Any,
        *,
        batch_ids: Sequence[str] | None,
        planner_names: Sequence[str] | None,
        candidate_ids: Sequence[Sequence[str]] | None,
    ) -> GameSelectionResult:
        config = self.config
        action_valid = inputs.valid.all(dim=1) if inputs.is_torch else inputs.valid.all(axis=1)
        shared_embeddings = _weighted_shared_embeddings(
            inputs.novelty, planner_weights, is_torch=inputs.is_torch
        )

        coverage_pair_scores = None
        if isinstance(config, TransferableConfig):
            positive_weights = planner_weights > 0.0
            if inputs.is_torch:
                active_count = positive_weights.sum().to(dtype=planner_weights.dtype)
                importance = planner_weights[positive_weights] * active_count
            else:
                active_count = float(positive_weights.sum())
                importance = planner_weights[positive_weights] * active_count
            weighted = pair_scores[:, positive_weights, :] * importance[None, :, None]
            base_scores = weighted.min(dim=1).values if inputs.is_torch else weighted.min(axis=1)
        elif isinstance(config, DiagnosticConfig):
            if inputs.planner_count < 2:
                raise ValueError("diagnostic selection requires at least two planners")
            weighted_mean = (
                (inputs.failure * planner_weights[None, :, None]).sum(dim=1)
                if inputs.is_torch
                else (inputs.failure * planner_weights[None, :, None]).sum(axis=1)
            )
            failure_variance = (
                (
                    (inputs.failure - weighted_mean[:, None, :]).square()
                    * planner_weights[None, :, None]
                ).sum(dim=1)
                if inputs.is_torch
                else (
                    (inputs.failure - weighted_mean[:, None, :]) ** 2
                    * planner_weights[None, :, None]
                ).sum(axis=1)
            )
            uncertainty_mean = (
                (inputs.uncertainty * planner_weights[None, :, None]).sum(dim=1)
                if inputs.is_torch
                else (inputs.uncertainty * planner_weights[None, :, None]).sum(axis=1)
            )
            realism_mean = (
                (inputs.realism * planner_weights[None, :, None]).sum(dim=1)
                if inputs.is_torch
                else (inputs.realism * planner_weights[None, :, None]).sum(axis=1)
            )
            base_scores = (
                config.weights.failure * failure_variance
                + config.weights.uncertainty * uncertainty_mean
                + config.weights.realism * realism_mean
            )
        else:
            assert isinstance(config, MultiPlannerCoverageConfig)
            base_scores = (
                (pair_scores * planner_weights[None, :, None]).sum(dim=1)
                if inputs.is_torch
                else (pair_scores * planner_weights[None, :, None]).sum(axis=1)
            )
            coverage_pair_scores = pair_scores

        visible_scores = _mask_scores(base_scores, action_valid, is_torch=inputs.is_torch)
        selections = _greedy_actions(
            base_scores=base_scores,
            valid=action_valid,
            embeddings=shared_embeddings,
            budget=config.budget,
            diversity_weight=config.weights.diversity,
            is_torch=inputs.is_torch,
            pair_scores=coverage_pair_scores,
            planner_weights=planner_weights if coverage_pair_scores is not None else None,
        )
        action_pairs: list[tuple[int | None, int]] = [
            (None, selected.action_index) for selected in selections
        ]
        records = self._records(
            inputs,
            pair_scores,
            base_scores,
            selections,
            action_pairs,
            shared=True,
            batch_ids=batch_ids,
            planner_names=planner_names,
            candidate_ids=candidate_ids,
        )
        return GameSelectionResult(
            mode=config.mode,
            shared_attacks=True,
            budget_per_batch=config.budget,
            batch_size=inputs.batch_size,
            records=records,
            scores=visible_scores,
        )

    def _records(
        self,
        inputs: _PreparedInputs,
        pair_scores: Any,
        base_scores: Any,
        selections: list[_ActionSelection],
        action_pairs: Sequence[tuple[int | None, int]],
        *,
        shared: bool,
        batch_ids: Sequence[str] | None,
        planner_names: Sequence[str] | None,
        candidate_ids: Sequence[Sequence[str]] | None,
    ) -> tuple[SelectionRecord, ...]:
        if not selections:
            return ()

        selected_batches = np.asarray(
            [selected.batch_index for selected in selections], dtype=np.int64
        )
        selected_candidates = np.asarray(
            [candidate for _, candidate in action_pairs], dtype=np.int64
        )
        if inputs.is_torch:
            batch_tensor = torch.as_tensor(
                selected_batches, dtype=torch.long, device=inputs.failure.device
            )
            candidate_tensor = torch.as_tensor(
                selected_candidates, dtype=torch.long, device=inputs.failure.device
            )
            failure = _to_cpu_numpy(
                inputs.failure[batch_tensor, :, candidate_tensor], is_torch=True
            )
            uncertainty = _to_cpu_numpy(
                inputs.uncertainty[batch_tensor, :, candidate_tensor], is_torch=True
            )
            realism = _to_cpu_numpy(
                inputs.realism[batch_tensor, :, candidate_tensor], is_torch=True
            )
            planner_score_values = _to_cpu_numpy(
                pair_scores[batch_tensor, :, candidate_tensor], is_torch=True
            )
            base_values = _to_cpu_numpy(
                torch.stack([selected.base_score for selected in selections]),
                is_torch=True,
            )
            diversity_values = _to_cpu_numpy(
                torch.stack([selected.diversity_distance for selected in selections]),
                is_torch=True,
            )
            coverage_values = _to_cpu_numpy(
                torch.stack([selected.coverage_gain for selected in selections]),
                is_torch=True,
            )
            selection_values = _to_cpu_numpy(
                torch.stack([selected.selection_score for selected in selections]),
                is_torch=True,
            )
        else:
            failure = inputs.failure[selected_batches, :, selected_candidates]
            uncertainty = inputs.uncertainty[selected_batches, :, selected_candidates]
            realism = inputs.realism[selected_batches, :, selected_candidates]
            planner_score_values = pair_scores[selected_batches, :, selected_candidates]
            base_values = np.asarray([selected.base_score for selected in selections])
            diversity_values = np.asarray(
                [selected.diversity_distance for selected in selections]
            )
            coverage_values = np.asarray([selected.coverage_gain for selected in selections])
            selection_values = np.asarray(
                [selected.selection_score for selected in selections]
            )

        records = []
        for index, (selected, action_pair) in enumerate(zip(selections, action_pairs)):
            selected_planner, selected_candidate = action_pair
            batch_index = selected.batch_index
            if shared:
                selected_planner_indices = tuple(range(inputs.planner_count))
            else:
                assert selected_planner is not None
                selected_planner_indices = (selected_planner,)
            records.append(
                SelectionRecord(
                    mode=self.config.mode,
                    batch_index=batch_index,
                    batch_id=(
                        str(batch_ids[batch_index])
                        if batch_ids is not None
                        else str(batch_index)
                    ),
                    rank=selected.rank,
                    candidate_index=selected_candidate,
                    candidate_id=(
                        str(candidate_ids[batch_index][selected_candidate])
                        if candidate_ids is not None
                        else str(selected_candidate)
                    ),
                    planner_index=selected_planner,
                    planner_name=(
                        str(planner_names[selected_planner])
                        if planner_names is not None and selected_planner is not None
                        else None
                    ),
                    selected_planners=selected_planner_indices,
                    failure_probabilities=tuple(float(value) for value in failure[index]),
                    uncertainties=tuple(float(value) for value in uncertainty[index]),
                    realism_scores=tuple(float(value) for value in realism[index]),
                    planner_scores=tuple(
                        float(value) for value in planner_score_values[index]
                    ),
                    base_score=float(base_values[index]),
                    diversity_distance=float(diversity_values[index]),
                    coverage_gain=float(coverage_values[index]),
                    selection_score=float(selection_values[index]),
                )
            )
        return tuple(records)


def select_budgeted_tests(
    config: GameConfig,
    failure_probability: Any,
    uncertainty: Any,
    novelty_embeddings: Any | None = None,
    **kwargs: Any,
) -> GameSelectionResult:
    """Functional wrapper around :class:`BudgetedGameSelector`."""

    return BudgetedGameSelector(config).select(
        failure_probability,
        uncertainty,
        novelty_embeddings,
        **kwargs,
    )


__all__ = [
    "BudgetedGameSelector",
    "DiagnosticConfig",
    "GameConfig",
    "GameSelectionResult",
    "MultiPlannerCoverageConfig",
    "OutcomeCoverageConfig",
    "PlannerSpecificConfig",
    "ScoreWeights",
    "SelectionRecord",
    "TransferableConfig",
    "select_budgeted_tests",
]
