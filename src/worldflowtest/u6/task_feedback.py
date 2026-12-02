"""Pre-execution tensor snapshots for native task-value training.

Capture only inputs available AFTER paid conditioning and BEFORE attacks. Raw
native outcomes are stored separately by the existing runner. This observer
does not change generation, enforce a dispatch budget, or produce value labels.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import Any

import numpy as np
import torch

from ..g8.model import G8WorldContext

SCHEMA = "worldflowtest.paid_preexecution_task_tensors_v1"


def capture_task_input(
    *,
    scene_id: str,
    planner_sha256: str,
    checkpoint_sha256: str,
    covered: Sequence[int],
    completed_calls_before_conditioning: int,
    completed_conditioning_calls: int,
    contexts: Mapping[str, G8WorldContext],
    requests: Sequence[Mapping[str, Any]],
    request_actor_ids: Sequence[str],
    budget: int = 164,
) -> dict[str, Any]:
    """Copy actual encoder tensors and committed trajectories without outcomes.

    The budget annotation is the generation budget, NOT evidence that this
    observing runner enforced a hard cap. Out-of-budget and post-K8 snapshots
    are explicitly unusable as task decision states. Do not fit from them.
    """
    for name, count in (
        ("before", completed_calls_before_conditioning),
        ("conditioning", completed_conditioning_calls),
        ("budget", budget),
    ):
        if type(count) is not int or count < 0 or (name == "budget" and count == 0):
            raise ValueError("call counts and budget must be valid integers")
    if not scene_id:
        raise ValueError("scene identity required")
    for digest in (planner_sha256, checkpoint_sha256):
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("planner and checkpoint SHA-256 identities required")
    covered = tuple(covered)
    if any(type(d) is not int or d not in range(8) for d in covered):
        raise ValueError("coverage must contain physical directions")
    if tuple(sorted(set(covered))) != covered:
        raise ValueError("coverage must be sorted and unique")
    if len(requests) != len(request_actor_ids):
        raise ValueError("request/actor binding lengths differ")
    copied = {}
    for actor_id, context in contexts.items():
        if not isinstance(actor_id, str) or not actor_id or context.batch_size != 1:
            raise ValueError("each actor needs exactly one identified context")
        if not torch.isfinite(context.condition).all():
            raise ValueError("nonfinite encoded context")
        copied[actor_id] = {
            field.name: (
                getattr(context, field.name).detach().cpu().clone()
                if isinstance(getattr(context, field.name), torch.Tensor)
                else None
            )
            for field in fields(G8WorldContext)
        }
    actions = []
    identities = set()
    for request, actor in zip(requests, request_actor_ids, strict=True):
        if actor not in copied or request["scene_id"] != scene_id:
            raise ValueError("request needs its own actor and scene context")
        candidate = request["candidate_id"]
        if not isinstance(candidate, str) or not candidate or candidate in identities:
            raise ValueError("distinct request identities required")
        identities.add(candidate)
        dtype = np.dtype(request["states_dtype"])
        if dtype.kind != "f" or dtype.itemsize not in (4, 8):
            raise ValueError("trajectory states must be float32 or float64")
        states = np.ascontiguousarray(request["states"], dtype=dtype)
        if states.ndim != 2 or states.shape[0] == 0 or states.shape[1] != 4:
            raise ValueError("trajectory states must be nonempty [T,4]")
        if not np.isfinite(states).all():
            raise ValueError("trajectory states must be finite")
        digest = hashlib.sha256(states.tobytes()).hexdigest()
        if digest != request["states_sha256"]:
            raise ValueError("committed trajectory digest does not match states")
        # Explicit whitelist: no predicted collision, predicted response or
        # eventual simulator outcomes enter the task's input tensors.
        actions.append(
            {
                "candidate_id": candidate,
                "actor_id": actor,
                "states": torch.from_numpy(states.astype(dtype.newbyteorder("="), copy=True)),
                "source_states_dtype": dtype.str,
                "source_states_sha256": digest,
            }
        )
    spent = completed_calls_before_conditioning + completed_conditioning_calls
    return {
        "schema": SCHEMA,
        "scene_id": scene_id,
        "planner_sha256": planner_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "phase": "after_paid_conditioning_before_native_attacks",
        "completed_calls_before_conditioning": completed_calls_before_conditioning,
        "completed_conditioning_calls": completed_conditioning_calls,
        "completed_calls_before_attacks": spent,
        "budget": budget,
        "covered": torch.tensor(covered, dtype=torch.int64),
        "remaining_budget": max(0, budget - spent),
        "decision_state_within_budget": spent < budget and len(covered) < 8,
        "whole_attack_batch_fits_budget": spent + len(actions) <= budget,
        "dispatch_budget_enforced": False,
        "actor_contexts": copied,
        "actions": actions,
        "native_outcomes_in_inputs": False,
        "complete_task_value_labels_available": False,
    }
