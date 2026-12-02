"""Deterministic development audit for few-probe planner characterization.

The audit answers a narrower question than attack discovery: does the profile
model predict a planner's nominal closed-loop response on held-out Waymo train
scenes, and does it actually use the supplied planner responses?  Attack
outcomes are neither loaded nor accepted by this module.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .models.planner_profile_response import (
    PlannerProfileResponseModel,
)
from .planner_profile_physics import constant_velocity_baseline
from .provenance import atomic_json, canonical_sha256, file_sha256
from .planner_profile_data import (
    PlannerProfileArrays,
    PlannerProfileNormalization,
    _normalized,
    load_planner_profile_arrays,
)


@dataclass(frozen=True)
class PlannerProfileAuditConfig:
    """Frozen deterministic audit settings."""

    seed: int = 112_202
    support_scenes: int = 16
    query_batch_size: int = 128
    timestep_seconds: float = 0.1
    device: str = "cuda:0"

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("audit seed must be a non-negative integer")
        if self.support_scenes <= 0 or self.query_batch_size <= 0:
            raise ValueError("audit batch dimensions must be positive")
        if not math.isfinite(self.timestep_seconds) or self.timestep_seconds <= 0:
            raise ValueError("audit timestep must be finite and positive")


def _normalization_from_mapping(value: Any) -> PlannerProfileNormalization:
    if not isinstance(value, dict):
        raise TypeError("planner-profile normalization must be a mapping")

    def vector(name: str, length: int) -> NDArray[np.float32]:
        result = np.asarray(value.get(name), dtype=np.float32)
        if result.shape != (length,) or not np.all(np.isfinite(result)):
            raise ValueError(f"planner-profile {name} has the wrong shape")
        return result

    normalization = PlannerProfileNormalization(
        state_mean=vector("state_mean", 4),
        state_std=vector("state_std", 4),
        map_mean=vector("map_mean", 2),
        map_std=vector("map_std", 2),
    )
    if np.any(normalization.state_std <= 0) or np.any(normalization.map_std <= 0):
        raise ValueError("planner-profile normalization scales must be positive")
    return normalization


def load_planner_profile_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: torch.device,
) -> tuple[
    PlannerProfileResponseModel,
    PlannerProfileNormalization,
    dict[str, Any],
]:
    """Load a profile checkpoint after checking its architecture identity."""

    path = Path(checkpoint_path).expanduser().resolve(strict=True)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("planner-profile checkpoint must be a mapping")
    metadata = payload.get("checkpoint_metadata")
    if (
        not isinstance(metadata, dict)
        or metadata.get("model_type")
        != PlannerProfileResponseModel.CHECKPOINT_MODEL_TYPE
        or metadata.get("model_version")
        != PlannerProfileResponseModel.CHECKPOINT_MODEL_VERSION
        or metadata.get("development_only") is not True
    ):
        raise ValueError("planner-profile checkpoint identity differs")
    model = PlannerProfileResponseModel(
        PlannerProfileResponseModel.checkpoint_config(payload.get("model_config"))
    )
    state = payload.get("model_state_dict")
    if not isinstance(state, dict):
        raise TypeError("planner-profile checkpoint lacks model_state_dict")
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, _normalization_from_mapping(payload.get("normalization")), payload


def _ranked_scenes(
    scenes: set[str], *, seed: int, identity: str, donor: str
) -> list[str]:
    def key(scene: str) -> str:
        return hashlib.sha256(
            f"{seed}:{identity}:{donor}:{scene}".encode()
        ).hexdigest()

    return sorted(scenes, key=key)


def _first_row_by_scene(
    arrays: PlannerProfileArrays,
    indices: NDArray[np.int64],
) -> dict[str, int]:
    result: dict[str, int] = {}
    for index in sorted(
        map(int, indices), key=lambda item: str(arrays.content_sha256[item])
    ):
        result.setdefault(str(arrays.scene_id[index]), index)
    return result


def _tensor(
    value: NDArray[Any], index: NDArray[np.int64], device: torch.device
) -> Tensor:
    return torch.from_numpy(np.ascontiguousarray(value[index])).to(
        device=device, non_blocking=device.type == "cuda"
    )


def _model_inputs(
    arrays: PlannerProfileArrays,
    support_index: NDArray[np.int64],
    query_index: NDArray[np.int64],
    *,
    device: torch.device,
    query_response_baseline: NDArray[np.float32],
    response_index: NDArray[np.int64] | None = None,
    zero_response: bool = False,
) -> dict[str, Tensor]:
    support = support_index[None]
    query = query_index[None]
    response_rows = support_index if response_index is None else response_index
    response = _tensor(arrays.planner_response, response_rows[None], device)
    if zero_response:
        response = torch.zeros_like(response)
    return {
        "support_ego_history": _tensor(arrays.ego_history, support, device),
        "support_attacker_history": _tensor(
            arrays.attacker_history, support, device
        ),
        "support_map_context": _tensor(arrays.map_context, support, device),
        "support_ego_history_mask": _tensor(
            arrays.ego_history_mask, support, device
        ),
        "support_attacker_history_mask": _tensor(
            arrays.attacker_history_mask, support, device
        ),
        "support_map_mask": _tensor(arrays.map_mask, support, device),
        "support_planner_response": response,
        "support_planner_response_mask": _tensor(
            arrays.planner_response_mask, response_rows[None], device
        ),
        "support_mask": torch.ones(
            1, len(support_index), dtype=torch.bool, device=device
        ),
        "query_ego_history": _tensor(arrays.ego_history, query, device),
        "query_attacker_history": _tensor(
            arrays.attacker_history, query, device
        ),
        "query_map_context": _tensor(arrays.map_context, query, device),
        "query_ego_history_mask": _tensor(
            arrays.ego_history_mask, query, device
        ),
        "query_attacker_history_mask": _tensor(
            arrays.attacker_history_mask, query, device
        ),
        "query_map_mask": _tensor(arrays.map_mask, query, device),
        "query_response_baseline": _tensor(
            query_response_baseline, query, device
        ),
    }


def _physical_prediction(
    prediction: dict[str, Tensor],
    normalization: PlannerProfileNormalization,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    mean = prediction["planner_response_mean"].float()[0]
    log_variance = prediction["planner_response_log_variance"].float()[0]
    state_mean = torch.as_tensor(
        normalization.state_mean, device=mean.device, dtype=mean.dtype
    )
    state_std = torch.as_tensor(
        normalization.state_std, device=mean.device, dtype=mean.dtype
    )
    physical_mean = mean * state_std + state_mean
    physical_std = torch.exp(0.5 * log_variance) * state_std
    return (
        physical_mean.cpu().numpy().astype(np.float32),
        physical_std.cpu().numpy().astype(np.float32),
    )


def physical_response_metrics(
    prediction: NDArray[np.float32],
    target: NDArray[np.float32],
    mask: NDArray[np.bool_],
) -> dict[str, float | int]:
    """Return mask-aware physical metrics for one deterministic view."""

    if prediction.shape != target.shape or prediction.shape[:-1] != mask.shape:
        raise ValueError("response metric shapes differ")
    if not np.any(mask):
        raise ValueError("response metric view has no valid timestep")
    xy = np.linalg.norm(prediction[..., :2] - target[..., :2], axis=-1)
    speed = np.abs(prediction[..., 2] - target[..., 2])
    yaw = np.abs(
        np.arctan2(
            np.sin(prediction[..., 3] - target[..., 3]),
            np.cos(prediction[..., 3] - target[..., 3]),
        )
    )
    last = mask.sum(axis=-1).clip(min=1) - 1
    return {
        "record_count": len(target),
        "valid_timestep_count": int(mask.sum()),
        "ade_m": float(xy[mask].mean()),
        "fde_m": float(xy[np.arange(len(xy)), last].mean()),
        "speed_mae_mps": float(speed[mask].mean()),
        "yaw_mae_rad": float(yaw[mask].mean()),
    }


def predict_planner_profile_responses(
    model: PlannerProfileResponseModel,
    normalization: PlannerProfileNormalization,
    arrays: PlannerProfileArrays,
    support_index: NDArray[np.int64],
    query_index: NDArray[np.int64],
    *,
    device: torch.device,
    query_batch_size: int = 128,
    timestep_seconds: float = 0.1,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Predict query responses without reading their response targets.

    Only the support rows' ``planner_response`` values enter the network.
    Query response arrays exist solely because :class:`PlannerProfileArrays`
    is a shared storage contract; this function overwrites them with zeros
    before normalization so accidental query-target leakage is impossible.
    """

    if len(support_index) < 4 or not len(query_index):
        raise ValueError("profile inference needs support and query rows")
    if set(map(int, support_index)).intersection(map(int, query_index)):
        raise ValueError("profile inference support/query rows must be disjoint")
    if query_batch_size <= 0:
        raise ValueError("query_batch_size must be positive")
    target_free = PlannerProfileArrays(
        ego_history=arrays.ego_history,
        attacker_history=arrays.attacker_history,
        map_context=arrays.map_context,
        planner_response=np.zeros_like(arrays.planner_response),
        ego_history_mask=arrays.ego_history_mask,
        attacker_history_mask=arrays.attacker_history_mask,
        map_mask=arrays.map_mask,
        planner_response_mask=arrays.planner_response_mask,
        planner_identity=arrays.planner_identity,
        planner_id=arrays.planner_id,
        scene_id=arrays.scene_id,
        content_sha256=arrays.content_sha256,
    )
    # Restore support responses only; query response values stay identically
    # zero and are never passed by _model_inputs in any case.
    target_free.planner_response[support_index] = arrays.planner_response[
        support_index
    ]
    normalized = _normalized(target_free, normalization)
    physical_baseline = constant_velocity_baseline(
        arrays.ego_history,
        arrays.ego_history_mask,
        horizon=arrays.planner_response.shape[1],
        timestep_seconds=timestep_seconds,
    )
    normalized_baseline = (
        (physical_baseline - normalization.state_mean)
        / normalization.state_std
    ).astype(np.float32)
    predicted_mean: list[NDArray[np.float32]] = []
    predicted_std: list[NDArray[np.float32]] = []
    with torch.inference_mode():
        for start in range(0, len(query_index), query_batch_size):
            query = query_index[start : start + query_batch_size]
            prediction = model(
                **_model_inputs(
                    normalized,
                    support_index,
                    query,
                    device=device,
                    query_response_baseline=normalized_baseline,
                )
            )
            mean, standard_deviation = _physical_prediction(
                prediction, normalization
            )
            predicted_mean.append(mean)
            predicted_std.append(standard_deviation)
    return (
        np.concatenate(predicted_mean, axis=0).astype(np.float32, copy=False),
        np.concatenate(predicted_std, axis=0).astype(np.float32, copy=False),
    )


def _uncertainty_metrics(
    prediction: NDArray[np.float32],
    standard_deviation: NDArray[np.float32],
    target: NDArray[np.float32],
    mask: NDArray[np.bool_],
) -> dict[str, float]:
    valid = np.repeat(mask[..., None], 2, axis=-1)
    error = np.abs(prediction[..., :2] - target[..., :2])
    sigma = standard_deviation[..., :2]
    sigma_valid = sigma[valid]
    error_valid = error[valid]
    correlation = 0.0
    if np.std(sigma_valid) > 0 and np.std(error_valid) > 0:
        correlation = float(np.corrcoef(sigma_valid, error_valid)[0, 1])
    return {
        "xy_one_sigma_coverage": float((error_valid <= sigma_valid).mean()),
        "xy_two_sigma_coverage": float((error_valid <= 2.0 * sigma_valid).mean()),
        "xy_mean_predicted_sigma_m": float(sigma_valid.mean()),
        "xy_error_sigma_correlation": correlation,
    }


def _support_cross_validation(
    model: PlannerProfileResponseModel,
    arrays: PlannerProfileArrays,
    normalized: PlannerProfileArrays,
    normalization: PlannerProfileNormalization,
    support_index: NDArray[np.int64],
    query_response_baseline: NDArray[np.float32],
    *,
    device: torch.device,
    timestep_seconds: float,
) -> dict[str, Any]:
    """Choose neural or physics prediction using only the fixed support set."""

    if len(support_index) < 4:
        raise ValueError("planner-profile calibration requires four support scenes")
    learned_rows: list[NDArray[np.float32]] = []
    target_rows: list[NDArray[np.float32]] = []
    mask_rows: list[NDArray[np.bool_]] = []
    constant_rows: list[NDArray[np.float32]] = []
    positions = np.arange(len(support_index), dtype=np.int64)
    for validation_positions in np.array_split(positions, min(4, len(positions))):
        training_positions = np.setdiff1d(
            positions, validation_positions, assume_unique=True
        )
        training = support_index[training_positions]
        validation = support_index[validation_positions]
        prediction, _ = _physical_prediction(
            model(
                **_model_inputs(
                    normalized,
                    training,
                    validation,
                    device=device,
                    query_response_baseline=query_response_baseline,
                )
            ),
            normalization,
        )
        target = arrays.planner_response[validation]
        mask = arrays.planner_response_mask[validation]
        constant = constant_velocity_baseline(
            arrays.ego_history[validation],
            arrays.ego_history_mask[validation],
            horizon=target.shape[1],
            timestep_seconds=timestep_seconds,
        )
        learned_rows.append(prediction)
        target_rows.append(target)
        mask_rows.append(mask)
        constant_rows.append(constant)
    learned = np.concatenate(learned_rows, axis=0)
    target = np.concatenate(target_rows, axis=0)
    mask = np.concatenate(mask_rows, axis=0)
    constant = np.concatenate(constant_rows, axis=0)
    learned_metrics = physical_response_metrics(learned, target, mask)
    constant_metrics = physical_response_metrics(constant, target, mask)
    selected = (
        "learned"
        if float(learned_metrics["ade_m"])
        < float(constant_metrics["ade_m"])
        else "constant_velocity"
    )
    return {
        "fold_count": min(4, len(support_index)),
        "learned": learned_metrics,
        "constant_velocity": constant_metrics,
        "selected_predictor": selected,
        "attacked_outcomes_used": False,
        "additional_native_probes_used": 0,
    }


def evaluate_fixed_planner_profile_split(
    model: PlannerProfileResponseModel,
    normalization: PlannerProfileNormalization,
    arrays: PlannerProfileArrays,
    support_index: NDArray[np.int64],
    query_index: NDArray[np.int64],
    *,
    device: torch.device,
    query_batch_size: int = 128,
    timestep_seconds: float = 0.1,
) -> dict[str, Any]:
    """Evaluate one planner on an explicit support/query partition."""

    if len(support_index) < 4 or not len(query_index):
        raise ValueError("fixed planner-profile split needs support and query rows")
    if set(map(int, support_index)).intersection(map(int, query_index)):
        raise ValueError("planner-profile support and query rows must be disjoint")
    normalized = _normalized(arrays, normalization)
    physical_baseline = constant_velocity_baseline(
        arrays.ego_history,
        arrays.ego_history_mask,
        horizon=arrays.planner_response.shape[1],
        timestep_seconds=timestep_seconds,
    )
    normalized_baseline = (
        (physical_baseline - normalization.state_mean)
        / normalization.state_std
    ).astype(np.float32)
    normalized_baseline[~arrays.planner_response_mask] = 0.0
    predicted: dict[str, list[NDArray[np.float32]]] = {
        "learned": [],
        "learned_std": [],
        "zero_response_support": [],
    }
    with torch.inference_mode():
        for start in range(0, len(query_index), query_batch_size):
            query = query_index[start : start + query_batch_size]
            for name, zero_response in (
                ("learned", False),
                ("zero_response_support", True),
            ):
                prediction = model(
                    **_model_inputs(
                        normalized,
                        support_index,
                        query,
                        device=device,
                        query_response_baseline=normalized_baseline,
                        zero_response=zero_response,
                    )
                )
                mean, standard_deviation = _physical_prediction(
                    prediction, normalization
                )
                predicted[name].append(mean)
                if name == "learned":
                    predicted["learned_std"].append(standard_deviation)
        calibration = _support_cross_validation(
            model,
            arrays,
            normalized,
            normalization,
            support_index,
            normalized_baseline,
            device=device,
            timestep_seconds=timestep_seconds,
        )
    merged = {
        name: np.concatenate(rows, axis=0) for name, rows in predicted.items()
    }
    target = arrays.planner_response[query_index]
    mask = arrays.planner_response_mask[query_index]
    constant = physical_baseline[query_index]
    support_mean_row = arrays.planner_response[support_index].mean(
        axis=0, dtype=np.float32
    )
    support_mean = np.broadcast_to(support_mean_row, target.shape).copy()
    calibrated = (
        merged["learned"]
        if calibration["selected_predictor"] == "learned"
        else constant
    )
    result: dict[str, Any] = {
        name: physical_response_metrics(value, target, mask)
        for name, value in {
            "learned": merged["learned"],
            "zero_response_support": merged["zero_response_support"],
            "constant_velocity": constant,
            "support_mean": support_mean,
            "support_calibrated": calibrated,
        }.items()
    }
    result["uncertainty"] = _uncertainty_metrics(
        merged["learned"], merged["learned_std"], target, mask
    )
    result["support_cross_validation"] = calibration
    return result


def audit_planner_profile_response(
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    output_path: str | Path,
    *,
    config: PlannerProfileAuditConfig | None = None,
) -> dict[str, Any]:
    """Audit response quality and planner conditioning on a fixed view."""

    cfg = config or PlannerProfileAuditConfig()
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("planner-profile audit requested unavailable CUDA")
    checkpoint = Path(checkpoint_path).expanduser().resolve(strict=True)
    manifest_file = Path(manifest_path).expanduser().resolve(strict=True)
    model, normalization, checkpoint_payload = load_planner_profile_checkpoint(
        checkpoint, device=device
    )
    arrays, manifest = load_planner_profile_arrays(manifest_file)
    source = checkpoint_payload.get("source_manifest")
    if (
        not isinstance(source, dict)
        or source.get("file_sha256") != file_sha256(manifest_file)
        or source.get("logical_sha256") != manifest["logical_sha256"]
    ):
        raise ValueError("audit manifest differs from checkpoint training source")
    normalized = _normalized(arrays, normalization)
    physical_baseline = constant_velocity_baseline(
        arrays.ego_history,
        arrays.ego_history_mask,
        horizon=arrays.planner_response.shape[1],
        timestep_seconds=cfg.timestep_seconds,
    )
    normalized_baseline = (
        (physical_baseline - normalization.state_mean)
        / normalization.state_std
    ).astype(np.float32)
    normalized_baseline[~arrays.planner_response_mask] = 0.0
    training_scenes = set(map(str, manifest["group_split"]["training_scene_ids"]))
    holdout_scenes = set(
        map(str, manifest["group_split"]["development_holdout_scene_ids"])
    )
    identities = tuple(map(str, checkpoint_payload.get("planner_identities", ())))
    if len(identities) < 2:
        raise ValueError("planner-profile audit needs at least two identities")

    identity_indices = {
        identity: np.flatnonzero(arrays.planner_identity == identity).astype(np.int64)
        for identity in identities
    }
    first_rows = {
        identity: _first_row_by_scene(arrays, indices)
        for identity, indices in identity_indices.items()
    }
    plan: dict[str, Any] = {}
    collected: dict[str, list[NDArray[np.float32]]] = {
        name: []
        for name in (
            "target",
            "mask",
            "learned",
            "learned_std",
            "cross_planner_support",
            "zero_response_support",
            "constant_velocity",
            "support_mean",
            "support_calibrated",
        )
    }
    per_identity: dict[str, Any] = {}

    with torch.inference_mode():
        for identity in identities:
            target_scene_rows = first_rows[identity]
            target_training = set(target_scene_rows).intersection(training_scenes)
            donors = [item for item in identities if item != identity]
            donor = max(
                donors,
                key=lambda item: len(
                    target_training.intersection(first_rows[item], training_scenes)
                ),
            )
            common = target_training.intersection(first_rows[donor], training_scenes)
            if len(common) < cfg.support_scenes:
                raise ValueError(
                    f"identity {identity} has only {len(common)} matched donor scenes"
                )
            support_scene_ids = _ranked_scenes(
                common, seed=cfg.seed, identity=identity, donor=donor
            )[: cfg.support_scenes]
            support_index = np.asarray(
                [target_scene_rows[scene] for scene in support_scene_ids],
                dtype=np.int64,
            )
            donor_index = np.asarray(
                [first_rows[donor][scene] for scene in support_scene_ids],
                dtype=np.int64,
            )
            query_index = identity_indices[identity][
                np.isin(arrays.scene_id[identity_indices[identity]], list(holdout_scenes))
            ]
            if not len(query_index):
                raise ValueError(f"identity {identity} has no holdout query record")
            query_index = np.asarray(
                sorted(map(int, query_index), key=lambda i: str(arrays.content_sha256[i])),
                dtype=np.int64,
            )
            predictions: dict[str, list[NDArray[np.float32]]] = {
                "learned": [],
                "learned_std": [],
                "cross_planner_support": [],
                "zero_response_support": [],
            }
            for start in range(0, len(query_index), cfg.query_batch_size):
                query = query_index[start : start + cfg.query_batch_size]
                variants = {
                    "learned": _model_inputs(
                        normalized,
                        support_index,
                        query,
                        device=device,
                        query_response_baseline=normalized_baseline,
                    ),
                    "cross_planner_support": _model_inputs(
                        normalized,
                        support_index,
                        query,
                        device=device,
                        query_response_baseline=normalized_baseline,
                        response_index=donor_index,
                    ),
                    "zero_response_support": _model_inputs(
                        normalized,
                        support_index,
                        query,
                        device=device,
                        query_response_baseline=normalized_baseline,
                        zero_response=True,
                    ),
                }
                for name, inputs in variants.items():
                    mean, standard_deviation = _physical_prediction(
                        model(**inputs), normalization
                    )
                    predictions[name].append(mean)
                    if name == "learned":
                        predictions["learned_std"].append(standard_deviation)
            merged = {
                name: np.concatenate(rows, axis=0)
                for name, rows in predictions.items()
            }
            target = arrays.planner_response[query_index]
            mask = arrays.planner_response_mask[query_index]
            constant = constant_velocity_baseline(
                arrays.ego_history[query_index],
                arrays.ego_history_mask[query_index],
                horizon=target.shape[1],
                timestep_seconds=cfg.timestep_seconds,
            )
            support_mean_row = arrays.planner_response[support_index].mean(
                axis=0, dtype=np.float32
            )
            support_mean = np.broadcast_to(support_mean_row, target.shape).copy()
            calibration = _support_cross_validation(
                model,
                arrays,
                normalized,
                normalization,
                support_index,
                normalized_baseline,
                device=device,
                timestep_seconds=cfg.timestep_seconds,
            )
            support_calibrated = (
                merged["learned"]
                if calibration["selected_predictor"] == "learned"
                else constant
            )
            values: dict[str, NDArray[Any]] = {
                "target": target,
                "mask": mask,
                **merged,
                "constant_velocity": constant,
                "support_mean": support_mean,
                "support_calibrated": support_calibrated,
            }
            for name, value in values.items():
                collected[name].append(value)
            identity_metrics: dict[str, Any] = {
                name: physical_response_metrics(value, target, mask)
                for name, value in {
                    "learned": merged["learned"],
                    "cross_planner_support": merged["cross_planner_support"],
                    "zero_response_support": merged["zero_response_support"],
                    "constant_velocity": constant,
                    "support_mean": support_mean,
                    "support_calibrated": support_calibrated,
                }.items()
            }
            identity_metrics["uncertainty"] = _uncertainty_metrics(
                merged["learned"], merged["learned_std"], target, mask
            )
            identity_metrics["planner_ids"] = sorted(
                set(map(int, arrays.planner_id[query_index]))
            )
            identity_metrics["donor_identity"] = donor
            identity_metrics["support_cross_validation"] = calibration
            per_identity[identity] = identity_metrics
            plan[identity] = {
                "planner_ids": identity_metrics["planner_ids"],
                "donor_identity": donor,
                "support_scene_ids": support_scene_ids,
                "support_content_sha256": list(
                    map(str, arrays.content_sha256[support_index])
                ),
                "donor_content_sha256": list(
                    map(str, arrays.content_sha256[donor_index])
                ),
                "query_record_count": len(query_index),
                "query_content_sha256": list(
                    map(str, arrays.content_sha256[query_index])
                ),
                "support_cross_validation": calibration,
            }

    merged_all = {
        name: np.concatenate(rows, axis=0) for name, rows in collected.items()
    }
    target_all = merged_all["target"]
    mask_all = merged_all["mask"].astype(bool)
    aggregate = {
        name: physical_response_metrics(value, target_all, mask_all)
        for name, value in {
            "learned": merged_all["learned"],
            "cross_planner_support": merged_all["cross_planner_support"],
            "zero_response_support": merged_all["zero_response_support"],
            "constant_velocity": merged_all["constant_velocity"],
            "support_mean": merged_all["support_mean"],
            "support_calibrated": merged_all["support_calibrated"],
        }.items()
    }
    aggregate["uncertainty"] = _uncertainty_metrics(
        merged_all["learned"],
        merged_all["learned_std"],
        target_all,
        mask_all,
    )
    learned_ade = float(aggregate["learned"]["ade_m"])
    calibrated_ade = float(aggregate["support_calibrated"]["ade_m"])
    gates = {
        "support_calibrated_ade_at_least_10pct_better_than_constant_velocity": (
            calibrated_ade
            <= 0.90 * float(aggregate["constant_velocity"]["ade_m"])
        ),
        "support_calibrated_fde_better_than_constant_velocity": (
            float(aggregate["support_calibrated"]["fde_m"])
            < float(aggregate["constant_velocity"]["fde_m"])
        ),
        "support_calibrated_ade_at_least_10pct_better_than_support_mean": (
            calibrated_ade
            <= 0.90 * float(aggregate["support_mean"]["ade_m"])
        ),
        "correct_support_at_least_2pct_better_than_cross_planner_support": (
            learned_ade
            <= 0.98 * float(aggregate["cross_planner_support"]["ade_m"])
        ),
        "no_identity_is_worse_than_constant_velocity_after_support_calibration": all(
            float(value["support_calibrated"]["ade_m"])
            <= float(value["constant_velocity"]["ade_m"])
            for value in per_identity.values()
        ),
        "support_calibration_selects_the_learned_model_for_multiple_identities": (
            sum(
                value["support_cross_validation"]["selected_predictor"]
                == "learned"
                for value in per_identity.values()
            )
            >= 2
        ),
        "uncertainty_two_sigma_coverage_at_least_75pct": (
            float(aggregate["uncertainty"]["xy_two_sigma_coverage"]) >= 0.75
        ),
    }
    result: dict[str, Any] = {
        "schema": "worldflowtest.planner_profile_response_audit_v2",
        "status": (
            "planner_profile_gate_passed"
            if all(gates.values())
            else "planner_profile_gate_failed"
        ),
        "checkpoint": {
            "path": str(checkpoint),
            "file_sha256": file_sha256(checkpoint),
            "best_epoch": checkpoint_payload.get("best_epoch"),
            "reported_best_validation_ade_m": checkpoint_payload.get(
                "best_validation_ade_m"
            ),
        },
        "source_manifest": {
            "path": str(manifest_file),
            "file_sha256": file_sha256(manifest_file),
            "logical_sha256": manifest["logical_sha256"],
        },
        "audit_config": asdict(cfg),
        "fixed_evaluation_plan": plan,
        "fixed_evaluation_plan_logical_sha256": canonical_sha256(plan),
        "aggregate": aggregate,
        "per_identity": per_identity,
        "gates": gates,
        "gate_passed": all(gates.values()),
        "attacked_outcomes_accessed": False,
        "source_split": "train_development_holdout_only",
        "development_only": True,
        "scientific_claims_allowed": False,
        "claim_boundary": (
            "Passing this audit establishes only train-source planner-response "
            "competence. It does not establish unseen-planner competence, attack "
            "discovery acceleration, or an ICLR-level result."
        ),
    }
    result["logical_sha256"] = canonical_sha256(result)
    atomic_json(Path(output_path).expanduser().resolve(), result)
    return result


__all__ = [
    "PlannerProfileAuditConfig",
    "audit_planner_profile_response",
    "constant_velocity_baseline",
    "evaluate_fixed_planner_profile_split",
    "load_planner_profile_checkpoint",
    "physical_response_metrics",
]
