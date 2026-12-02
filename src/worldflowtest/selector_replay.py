"""The v36 candidate-selection rule, as one pure function two callers share.

``WorldFlowValidator.validate`` chooses which frozen candidate to attack next;
an offline verifier has to decide whether the candidates a result *claims* were
attacked are the ones that rule would have chosen.  Writing that rule twice --
once to run and once to check -- means the check passes exactly when the copy
agrees with itself, which is the failure mode this module exists to remove.  The
validator imports :func:`candidate_priority` and the verifier imports
:func:`replay_method_selection`, so there is only one algorithm.

Everything here is pure: ``hashlib`` and ``numpy`` only.  No torch, no
simulator, no model.  That is what lets the verifier re-derive a selection
without a GPU, and what lets the replay be trusted as an independent check
rather than a re-run of the thing under test.

What the replay needs, and why each part is unforgeable by the result alone:

``records``
    the frozen candidate pool, loaded from the manifest the phase-A commitment
    pinned and re-hashed against it;
``selection_method``, ``seed``, ``uncertainty_weight``, ``per_scene_attack_cap``
    the frozen protocol's experiment block, not the result's own restatement;
``batch_sizes``
    the guard's append-only execution journal -- the *real* ``execute_attacks``
    boundaries, which no report can restate;
``outcome_modes``
    the simulator outcomes, which are the only thing the result legitimately
    contributes: the rule reads them, it does not predict them.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .v36_candidate_pool import FrozenCandidateRecord

__all__ = [
    "SELECTION_METHODS",
    "SelectionReplay",
    "candidate_priority",
    "replay_method_selection",
]

#: Every selector the v36 block compares.  A method outside this set has no
#: defined priority, so a replay of it is refused rather than defaulted.
SELECTION_METHODS: tuple[str, ...] = (
    "worldflow_mode_coverage",
    "collision_probability",
    "random",
)


def candidate_priority(
    *,
    selection_method: str,
    seed: int,
    uncertainty_weight: float,
    candidate_id: str,
    mode_mass: NDArray[np.float64],
    predicted_uncertainty: float,
    expected_covered: NDArray[np.float64],
) -> tuple[float, str]:
    """Rank one candidate under one selector.

    The returned tuple is the sort key: highest value wins, and the candidate id
    breaks ties.  Because ids are unique within a pool the key totally orders
    the eligible set, so the winner does not depend on iteration order -- which
    is what makes the rule replayable at all.

    ``random`` is seeded rather than stochastic: the same pool and seed give the
    same order, so the baseline is reproducible instead of merely arbitrary.
    """

    if selection_method == "random":
        digest = hashlib.sha256(f"{seed}:{candidate_id}".encode()).digest()
        value = int.from_bytes(digest[:8], "big") / float(2**64)
    elif selection_method == "collision_probability":
        value = float(mode_mass.sum())
    elif selection_method == "worldflow_mode_coverage":
        value = float(np.dot(mode_mass, 1.0 - expected_covered)) + (
            uncertainty_weight * predicted_uncertainty
        )
    else:
        raise ValueError(f"unknown v36 selection method: {selection_method!r}")
    return value, candidate_id


@dataclass(frozen=True)
class SelectionReplay:
    """What the rule would have chosen, batch by batch.

    ``complete`` is ``False`` whenever the replay could not be carried through
    -- an impossible batch size, an exhausted eligible set, a malformed pool.
    The caller records a failed check; it never substitutes a plausible order
    for one it could not derive.
    """

    candidate_ids: tuple[str, ...]
    batches: tuple[tuple[str, ...], ...]
    complete: bool
    failure: str | None = None


def replay_method_selection(
    *,
    records: Sequence[FrozenCandidateRecord],
    selection_method: str,
    seed: int,
    uncertainty_weight: float,
    per_scene_attack_cap: int,
    parallel_slots: int,
    batch_sizes: Sequence[int],
    outcome_modes: Mapping[str, int | None],
) -> SelectionReplay:
    """Re-derive one method's candidate order from the frozen pool.

    The selector is *adaptive*: ``worldflow_mode_coverage`` discounts collision
    modes already observed, so what it picks in round three depends on what the
    simulator returned in rounds one and two.  The replay therefore consumes
    ``outcome_modes`` -- the semantic mode of each already-executed valid
    collision -- and refreshes the covered-mode vector at each real batch
    boundary, exactly where the validator does.

    That is also why the batch boundaries must come from the guard's journal
    rather than from the report.  Re-segmenting the same rows into different
    batches moves those refresh points, which changes both the parallel-round
    endpoints and, for the adaptive selector, the order itself.
    """

    if selection_method not in SELECTION_METHODS:
        return SelectionReplay((), (), False, "unknown selection method")
    if not records:
        return SelectionReplay((), (), False, "the frozen pool is empty")
    if isinstance(parallel_slots, bool) or parallel_slots <= 0:
        return SelectionReplay((), (), False, "parallel_slots must be positive")
    if isinstance(per_scene_attack_cap, bool) or per_scene_attack_cap <= 0:
        return SelectionReplay((), (), False, "per_scene_attack_cap must be positive")
    mode_dimension = len(records[0].mode_mass)
    if mode_dimension <= 0 or any(
        len(record.mode_mass) != mode_dimension for record in records
    ):
        return SelectionReplay((), (), False, "pool mode dimension is inconsistent")

    mass = {
        record.candidate_id: np.asarray(record.mode_mass, dtype=np.float64)
        for record in records
    }
    selected: set[str] = set()
    scene_counts: Counter[str] = Counter()
    modes_observed: set[int] = set()
    batches: list[tuple[str, ...]] = []
    order: list[str] = []

    for size in batch_sizes:
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            return SelectionReplay(
                tuple(order), tuple(batches), False, "a batch size is not positive"
            )
        if size > parallel_slots:
            return SelectionReplay(
                tuple(order),
                tuple(batches),
                False,
                "a batch exceeded the frozen parallel_slots",
            )
        expected_covered = np.asarray(
            [1.0 if index in modes_observed else 0.0 for index in range(mode_dimension)],
            dtype=np.float64,
        )
        batch: list[str] = []
        for _ in range(size):
            eligible = [
                record
                for record in records
                if record.candidate_id not in selected
                and scene_counts[record.scene_id] < per_scene_attack_cap
            ]
            if not eligible:
                return SelectionReplay(
                    tuple(order),
                    tuple(batches),
                    False,
                    "the eligible set was exhausted before the batch closed",
                )
            chosen = max(
                eligible,
                key=lambda record: candidate_priority(
                    selection_method=selection_method,
                    seed=seed,
                    uncertainty_weight=uncertainty_weight,
                    candidate_id=record.candidate_id,
                    mode_mass=mass[record.candidate_id],
                    predicted_uncertainty=record.predicted_uncertainty,
                    expected_covered=expected_covered,
                ),
            )
            batch.append(chosen.candidate_id)
            order.append(chosen.candidate_id)
            selected.add(chosen.candidate_id)
            scene_counts[chosen.scene_id] += 1
            expected_covered = 1.0 - (1.0 - expected_covered) * (
                1.0 - mass[chosen.candidate_id]
            )
        batches.append(tuple(batch))
        # The covered-mode vector only advances on evidence the simulator
        # returned; a predicted mode never counts as an observed one.
        for candidate_id in batch:
            mode = outcome_modes.get(candidate_id)
            if mode is not None:
                modes_observed.add(int(mode))

    return SelectionReplay(tuple(order), tuple(batches), True, None)
