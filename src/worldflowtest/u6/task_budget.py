"""Reserve whole native batches before dispatch; no mid-batch free discovery."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from ..simulators.attempt_status import IncompleteNominalControl

T = TypeVar("T")


class TaskBudgetStop(Exception):
    """Normal scheduler termination, not an unavailable world."""


class NativeTaskBudget:
    def __init__(self, limit: int) -> None:
        if type(limit) is not int or limit < 1:
            raise ValueError("positive integer native-call budget required")
        self.limit = limit
        self.conditioning = 0
        self.attacks = 0
        self.unresolved = 0
        self.incomplete_conditioning = 0
        self.incomplete_events = []
        self.stop_reason: str | None = None
        self.rejected_batch_size = 0

    @property
    def spent(self) -> int:
        return self.conditioning + self.attacks

    def run(self, kind: str, count: int, delegate: Callable[[], T]) -> T:
        if kind not in {"conditioning", "attacks"} or type(count) is not int or count < 0:
            raise ValueError("invalid execution reservation")
        if self.unresolved or self.stop_reason is not None:
            raise TaskBudgetStop(self.stop_reason or "unresolved_execution")
        if self.spent + count > self.limit:
            self.stop_reason = "next_batch_exceeds_remaining_budget"
            self.rejected_batch_size = count
            raise TaskBudgetStop(self.stop_reason)
        try:
            result = delegate()
        except IncompleteNominalControl as error:
            if kind != "conditioning":
                self.unresolved += count
                self.stop_reason = "unresolved_execution"
                raise
            self.incomplete_conditioning += error.incomplete_calls
            self.incomplete_events.append(
                {
                    "scene_id": error.scene_id,
                    "completed_calls_at_event": self.spent,
                    "incomplete_calls": error.incomplete_calls,
                }
            )
            raise
        except BaseException:
            # Some calls may have completed. Without returned outcomes their
            # completion status is unresolved, not zero-cost failure evidence.
            self.unresolved += count
            self.stop_reason = "unresolved_execution"
            raise
        if kind == "conditioning":
            incomplete = getattr(result, "metadata", {}).get("known_incomplete_attempts", 0)
            if incomplete:
                self.incomplete_conditioning += incomplete
                self.incomplete_events.append(
                    {
                        "scene_id": result.scene_id,
                        "completed_calls_at_event": self.spent,
                        "incomplete_calls": incomplete,
                    }
                )
            self.conditioning += count
        else:
            self.attacks += count
        return result

    def report(self) -> dict[str, object]:
        return {
            "budget": self.limit,
            "completed_conditioning": self.conditioning,
            "completed_attacks": self.attacks,
            "completed_calls": self.spent,
            "unresolved_calls": self.unresolved,
            "stop_reason": self.stop_reason,
            "rejected_batch_size": self.rejected_batch_size,
            "dispatch_budget_enforced": True,
            "budget_unit": "completed_full_horizon_calls",
            "known_incomplete_conditioning_calls": self.incomplete_conditioning,
            "incomplete_events": self.incomplete_events,
            "total_observed_postanchor_calls": self.spent + self.incomplete_conditioning,
        }
