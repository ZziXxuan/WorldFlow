"""Uniform accounting for every VUT-in-the-loop episode.

The budget is measured in complete VUT rollouts, not generated candidates or
network calls. Adaptation, exploration, baseline training, search, controls,
and final testing therefore compete for the same finite resource.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
from collections.abc import Callable
from typing import Any, Generic, Literal, Mapping, TypeVar


class BudgetExhausted(RuntimeError):
    pass


ControlSharing = Literal["global", "per_method"]
ControlT = TypeVar("ControlT")


@dataclass(frozen=True)
class ControlKey:
    """Identity of one matched no-attack VUT control episode.

    A globally shared control is identified only by scenario, seed, and VUT.
    The tested method is deliberately absent from this key. A no-attack trace
    does not depend on which attack generator will later be compared with it.
    """

    scenario_id: str
    seed: int
    vut_id: str

    def __post_init__(self) -> None:
        if not self.scenario_id.strip() or not self.vut_id.strip():
            raise ValueError("scenario_id and vut_id must be non-empty")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")


class MatchedControlBank(Generic[ControlT]):
    """Run, cache, and audit matched controls under one sharing policy.

    ``global`` is the preregistered paper protocol: a control keyed by
    ``(scenario, seed, VUT)`` is executed once and shared by every method.
    ``per_method`` preserves the conventional alternative in which each
    method owns and pays for its own matched control.

    Global sharing improves efficiency without removing control cost from the
    scientific budget: the new rollout is charged once to the common
    ``evaluation_harness`` phase, then every method uses the identical evidence.
    """

    def __init__(self, sharing: ControlSharing = "global") -> None:
        if sharing not in {"global", "per_method"}:
            raise ValueError("control sharing must be 'global' or 'per_method'")
        self.sharing: ControlSharing = sharing
        self._controls: dict[tuple[str, ...], ControlT] = {}

    def _storage_key(self, key: ControlKey, method_id: str) -> tuple[str, ...]:
        base = (key.scenario_id, str(key.seed), key.vut_id)
        if self.sharing == "global":
            return base
        if not method_id.strip():
            raise ValueError("method_id must be non-empty for per_method controls")
        return (method_id, *base)

    def get_or_run(
        self,
        key: ControlKey,
        *,
        method_id: str,
        runner: Callable[[], ControlT],
        ledger: "BudgetLedger",
        load_cached: Callable[[ControlKey], ControlT | None] | None = None,
        save_cached: Callable[[ControlKey, ControlT], None] | None = None,
    ) -> tuple[ControlT, bool]:
        """Return ``(control, executed_now)`` and charge a new control once.

        Every new control is charged to ``evaluation_harness``.  This keeps
        matched-control cost outside method-specific testing phases while
        retaining a complete VUT-interaction audit trail.
        """

        storage_key = self._storage_key(key, method_id)
        cached = self._controls.get(storage_key)
        if cached is not None:
            return cached, False
        if self.sharing == "global" and load_cached is not None:
            cached = load_cached(key)
            if cached is not None:
                self._controls[storage_key] = cached
                return cached, False
        control = runner()
        identity = ":".join(storage_key)
        ledger.consume(
            "evaluation_harness",
            interaction_id=f"matched-control:{self.sharing}:{identity}",
            metadata={
                "control_sharing": self.sharing,
                "scenario_id": key.scenario_id,
                "seed": key.seed,
                "vut_id": key.vut_id,
                "method_id": method_id if self.sharing == "per_method" else None,
            },
        )
        self._controls[storage_key] = control
        if self.sharing == "global" and save_cached is not None:
            save_cached(key, control)
        return control, True

    @property
    def size(self) -> int:
        return len(self._controls)


@dataclass
class BudgetLedger:
    """Append-only counter and audit trail for VUT interactions.

    Unique ``interaction_id`` values prevent accidental double charging or
    silent reuse. Saving the audit makes baseline-training and adaptation costs
    visible instead of reporting only the final attack episodes.
    """

    total: int
    _counts: Counter[str] = field(default_factory=Counter, init=False)
    _records: list[dict[str, Any]] = field(default_factory=list, init=False)
    _interaction_ids: set[str] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        if self.total <= 0:
            raise ValueError("total budget must be positive")

    @property
    def used(self) -> int:
        return int(sum(self._counts.values()))

    @property
    def remaining(self) -> int:
        return self.total - self.used

    def consume(
        self,
        phase: str,
        count: int = 1,
        *,
        interaction_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Charge one or more VUT episodes to a named experimental phase."""

        if count <= 0:
            raise ValueError("count must be positive")
        if self.used + count > self.total:
            raise BudgetExhausted(
                f"VUT budget exhausted: requested {count}, remaining {self.remaining}"
            )
        if interaction_id is not None:
            if count != 1:
                raise ValueError("an interaction_id can only charge one episode")
            if interaction_id in self._interaction_ids:
                raise ValueError(f"VUT interaction already charged: {interaction_id}")
            self._interaction_ids.add(interaction_id)
        self._counts[str(phase)] += count
        self._records.append(
            {
                "index": len(self._records),
                "phase": str(phase),
                "count": count,
                "interaction_id": interaction_id,
                "metadata": dict(metadata or {}),
                "cumulative_used": self.used,
            }
        )

    def summary(self) -> dict[str, object]:
        return {
            "total": self.total,
            "used": self.used,
            "remaining": self.remaining,
            "by_phase": dict(sorted(self._counts.items())),
        }

    def audit_records(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(record) for record in self._records)

    def save_audit(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": self.summary(), "interactions": self._records}
        destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return destination
