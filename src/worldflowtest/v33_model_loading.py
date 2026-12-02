"""Strict reusable loader for the frozen v33.3 planner-flow world model."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor

from .data.planner_world import StructuredNormalization
from .models.checkpointing import validate_checkpoint_metadata
from .models.planner_conditioned_flow_world_model import (
    PlannerConditionedFlowWorldModelV33,
    PlannerFlowWorldConfig,
)


def load_v33_3_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[
    PlannerConditionedFlowWorldModelV33,
    dict[str, Any],
    StructuredNormalization,
]:
    """Load weights only after validating model and normalization metadata."""

    raw: object = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    if not isinstance(raw, Mapping):
        raise TypeError("v33.3 checkpoint must be a mapping")
    checkpoint = dict(raw)
    metadata = validate_checkpoint_metadata(checkpoint)
    if (
        metadata["model_type"] != "planner_conditioned_flow_world_model"
        or metadata["model_version"] != "33.3.0"
    ):
        raise ValueError("expected the frozen planner-flow world model v33.3")
    raw_config = checkpoint.get("model_config")
    if not isinstance(raw_config, Mapping):
        raise TypeError("v33.3 checkpoint model_config must be a mapping")
    config = dict(raw_config)
    if isinstance(config.get("drivable_sdf_token_grid"), list):
        config["drivable_sdf_token_grid"] = tuple(
            config["drivable_sdf_token_grid"]
        )
    model = PlannerConditionedFlowWorldModelV33(
        PlannerFlowWorldConfig(**config)
    ).to(device)
    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise TypeError("v33.3 checkpoint state_dict must be a mapping")
    model.load_state_dict(cast(Mapping[str, Tensor], state_dict), strict=True)
    raw_normalization = checkpoint.get("normalization")
    if not isinstance(raw_normalization, Mapping):
        raise TypeError("v33.3 checkpoint normalization must be a mapping")
    normalization = StructuredNormalization.from_mapping(
        cast(Mapping[str, Any], raw_normalization)
    )
    model.set_physical_state_normalization(
        torch.as_tensor(normalization.state_mean, device=device),
        torch.as_tensor(normalization.state_std, device=device),
    )
    model.eval()
    return model, checkpoint, normalization


__all__ = ["load_v33_3_model"]
