"""Bind guided commands without promoting them to primitive/teacher targets."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from numpy.typing import NDArray


def command_array(value: Any) -> NDArray[np.float64]:
    states = np.asarray(value, dtype=np.float64)
    if states.shape != (30, 4) or not np.isfinite(states).all():
        raise ValueError('guided command must contain 30 finite four-state transitions')
    return states


def command_digest(value: Any) -> str:
    return hashlib.sha256(command_array(value).tobytes(order='C')).hexdigest()


def guided_candidate_binding(before: Any, commanded: Any, accepted: bool) -> dict[str, Any]:
    if not isinstance(accepted, bool):
        raise TypeError('guidance acceptance must be boolean')
    previous, final = command_array(before), command_array(commanded)
    if not accepted and not np.array_equal(previous, final):
        raise ValueError('rejected guidance cannot change the executed command')
    return {'pre_guidance_states': previous.tolist(),
            'pre_guidance_states_sha256': command_digest(previous),
            'guidance_accepted': accepted,
            'primitive_density_supervision_allowed': False,
            'behavior_parameter_supervision_allowed': False}


def validate_guided_candidate(candidate: dict[str, Any]) -> str:
    accepted = candidate.get('guidance_accepted')
    if not isinstance(accepted, bool):
        raise ValueError('guided candidate acceptance must be boolean')
    expected = guided_candidate_binding(candidate.get('pre_guidance_states'), candidate.get('commanded_states'), accepted)
    for key in ('pre_guidance_states_sha256', 'primitive_density_supervision_allowed', 'behavior_parameter_supervision_allowed'):
        if candidate.get(key) != expected[key] or (isinstance(expected[key], bool) and candidate.get(key) is not expected[key]):
            raise ValueError('guided candidate binding mismatch: ' + key)
    digest = command_digest(candidate.get('commanded_states'))
    if candidate.get('commanded_states_sha256') != digest:
        raise ValueError('guided final command digest mismatch')
    return digest
