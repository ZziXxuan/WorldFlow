"""Deterministic development metrics for the WorldFlow-G8.1 objective.

The metrics in this module are descriptive train-only development diagnostics.
They do not execute a simulator and cannot establish an acceleration claim.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

G8_WARM_START_RETENTION_RULES = (
    ("collision_average_precision", "higher", 0.005),
    ("collision_direction_macro_f1", "higher", 0.020),
    ("collision_ttc_mae_s", "lower", 0.050),
    ("validity_balanced_accuracy", "higher", 0.020),
    ("offroad_balanced_accuracy", "higher", 0.020),
    ("response_position_ade_m", "lower", 0.050),
    ("generated_quality", "higher", 0.020),
)


def _coverage_endpoints(
    value: Mapping[str | int, int | None],
    *,
    mode_count: int,
    budget: int,
) -> tuple[int | None, ...]:
    """Validate cumulative native-interaction endpoints for K=1..mode_count."""

    if isinstance(mode_count, bool) or not isinstance(mode_count, int) or mode_count <= 0:
        raise ValueError("mode_count must be a positive integer")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("native interaction budget must be a positive integer")
    endpoints: list[int | None] = []
    previous = 0
    censored = False
    for target in range(1, mode_count + 1):
        raw = value.get(str(target), value.get(target))
        if raw is None:
            censored = True
            endpoints.append(None)
            continue
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError("coverage endpoints must be integer native-call counts")
        if censored or raw <= 0 or raw < previous or raw > budget:
            raise ValueError("coverage endpoints must be monotone and within budget")
        endpoints.append(raw)
        previous = raw
    return tuple(endpoints)


def native_interaction_cost_to_coverage(
    endpoints: Mapping[str | int, int | None],
    *,
    budget: int,
    mode_count: int = 8,
) -> dict[str, Any]:
    """Summarize the whole native-interaction/coverage curve.

    Every completed planner-conditioning or attacked simulator rollout costs one
    interaction.  An unreached K is right-censored at ``budget + 1``.  Averaging
    the K=1..mode_count costs prevents batch size or a single favorable target
    from becoming the definition of acceleration.
    """

    checked = _coverage_endpoints(endpoints, mode_count=mode_count, budget=budget)
    censored_costs = tuple(
        budget + 1 if endpoint is None else endpoint for endpoint in checked
    )
    coverage_by_interaction = tuple(
        sum(endpoint is not None and endpoint <= interaction for endpoint in checked)
        for interaction in range(1, budget + 1)
    )
    area = sum(coverage_by_interaction)
    return {
        "unit": "completed_planner_conditioning_or_attacked_native_simulator_rollout",
        "budget": budget,
        "mode_count": mode_count,
        "right_censoring_cost": budget + 1,
        "cost_to_k": {
            str(target): checked[target - 1]
            for target in range(1, mode_count + 1)
        },
        "right_censored_cost_to_k": {
            str(target): censored_costs[target - 1]
            for target in range(1, mode_count + 1)
        },
        "mean_right_censored_cost_to_coverage": sum(censored_costs) / mode_count,
        "terminal_coverage": sum(endpoint is not None for endpoint in checked),
        "coverage_curve_area": area,
        "normalized_coverage_curve_area": area / (budget * mode_count),
    }


def compare_native_interaction_acceleration(
    method_endpoints: Mapping[str | int, int | None],
    baseline_endpoints: Mapping[str | int, int | None],
    *,
    budget: int,
    mode_count: int = 8,
) -> dict[str, Any]:
    """Compare full cost-to-coverage curves under one predeclared budget."""

    method = native_interaction_cost_to_coverage(
        method_endpoints, budget=budget, mode_count=mode_count
    )
    baseline = native_interaction_cost_to_coverage(
        baseline_endpoints, budget=budget, mode_count=mode_count
    )
    per_target: dict[str, float | None] = {}
    for target in range(1, mode_count + 1):
        method_cost = method["cost_to_k"][str(target)]
        baseline_cost = baseline["cost_to_k"][str(target)]
        per_target[str(target)] = (
            None
            if method_cost is None or baseline_cost is None
            else baseline_cost / method_cost
        )
    method_mean = float(method["mean_right_censored_cost_to_coverage"])
    baseline_mean = float(baseline["mean_right_censored_cost_to_coverage"])
    method_area = int(method["coverage_curve_area"])
    baseline_area = int(baseline["coverage_curve_area"])
    method_coverage = int(method["terminal_coverage"])
    baseline_coverage = int(baseline["terminal_coverage"])
    coverage_retained = method_coverage >= baseline_coverage
    integrated_speedup = baseline_mean / method_mean
    return {
        "primary_metric": "integrated_native_interaction_cost_to_coverage",
        "speedup_definition": (
            "baseline_mean_right_censored_cost_divided_by_method_mean_right_censored_cost"
        ),
        "integrated_cost_speedup_baseline_over_method": integrated_speedup,
        "coverage_retention": {
            "method_terminal_coverage": method_coverage,
            "baseline_terminal_coverage": baseline_coverage,
            "retained_or_improved": coverage_retained,
            "coverage_retaining_integrated_speedup": (
                integrated_speedup if coverage_retained else None
            ),
            "speedup_claim_blocked_by_coverage_regression": not coverage_retained,
        },
        "coverage_curve_area_gain_method_over_baseline": (
            method_area / baseline_area if baseline_area else None
        ),
        "per_target_cost_speedup_baseline_over_method": per_target,
        "method": method,
        "baseline": baseline,
        "parallel_rounds_are_primary": False,
        "wall_clock_is_primary": False,
    }


def native_transition_cost_to_coverage(
    endpoints: Mapping[str | int, int | None],
    *,
    budget: int,
    mode_count: int = 8,
) -> dict[str, Any]:
    """Summarize coverage against actual planner-controlled simulator work.

    One unit is one planner-controlled MetaDrive transition, including anchor
    warm-up, nominal response, native hard-guard preparation and attacked
    execution when those operations are required by the method.  Unlike a
    rollout or parallel round, this unit is unchanged by batching or horizon
    aggregation.
    """

    result = native_interaction_cost_to_coverage(
        endpoints, budget=budget, mode_count=mode_count
    )
    result["unit"] = "one_planner_controlled_metadrive_transition"
    return result


def compare_native_transition_acceleration(
    method_endpoints: Mapping[str | int, int | None],
    baseline_endpoints: Mapping[str | int, int | None],
    *,
    budget: int,
    mode_count: int = 8,
) -> dict[str, Any]:
    """Compare full transition-cost/coverage curves at one fixed budget."""

    method = native_transition_cost_to_coverage(
        method_endpoints, budget=budget, mode_count=mode_count
    )
    baseline = native_transition_cost_to_coverage(
        baseline_endpoints, budget=budget, mode_count=mode_count
    )
    per_target: dict[str, float | None] = {}
    for target in range(1, mode_count + 1):
        method_cost = method["cost_to_k"][str(target)]
        baseline_cost = baseline["cost_to_k"][str(target)]
        per_target[str(target)] = (
            None
            if method_cost is None or baseline_cost is None
            else baseline_cost / method_cost
        )
    method_mean = float(method["mean_right_censored_cost_to_coverage"])
    baseline_mean = float(baseline["mean_right_censored_cost_to_coverage"])
    method_area = int(method["coverage_curve_area"])
    baseline_area = int(baseline["coverage_curve_area"])
    method_coverage = int(method["terminal_coverage"])
    baseline_coverage = int(baseline["terminal_coverage"])
    coverage_retained = method_coverage >= baseline_coverage
    integrated_speedup = baseline_mean / method_mean
    terminal_key = str(mode_count)
    method_terminal = method["cost_to_k"][terminal_key]
    baseline_terminal = baseline["cost_to_k"][terminal_key]
    method_terminal_censored = int(method["right_censored_cost_to_k"][terminal_key])
    baseline_terminal_censored = int(
        baseline["right_censored_cost_to_k"][terminal_key]
    )
    exact_terminal_speedup = (
        None
        if method_terminal is None or baseline_terminal is None
        else baseline_terminal / method_terminal
    )
    censored_terminal_speedup = (
        None
        if method_terminal is None
        else baseline_terminal_censored / method_terminal_censored
    )
    if method_terminal is None:
        terminal_interpretation = "method_did_not_reach_complete_taxonomy"
    elif baseline_terminal is None:
        terminal_interpretation = (
            "baseline_did_not_reach_complete_taxonomy_speedup_is_a_right_censored_"
            "lower_bound"
        )
    else:
        terminal_interpretation = "both_methods_reached_complete_taxonomy_exact_speedup"
    return {
        "primary_metric": "integrated_native_transition_cost_to_coverage",
        "speedup_definition": (
            "baseline_mean_right_censored_transition_cost_divided_by_"
            "method_mean_right_censored_transition_cost"
        ),
        "integrated_cost_speedup_baseline_over_method": integrated_speedup,
        "coverage_retention": {
            "method_terminal_coverage": method_coverage,
            "baseline_terminal_coverage": baseline_coverage,
            "retained_or_improved": coverage_retained,
            "coverage_retaining_integrated_speedup": (
                integrated_speedup if coverage_retained else None
            ),
            "speedup_claim_blocked_by_coverage_regression": not coverage_retained,
        },
        "coverage_curve_area_gain_method_over_baseline": (
            method_area / baseline_area if baseline_area else None
        ),
        "per_target_cost_speedup_baseline_over_method": per_target,
        "secondary_complete_taxonomy_metric": {
            "name": "native_transition_cost_to_reach_all_collision_directions",
            "mode_count": mode_count,
            "method_reached_complete_taxonomy": method_terminal is not None,
            "baseline_reached_complete_taxonomy": baseline_terminal is not None,
            "method_cost": method_terminal,
            "baseline_cost": baseline_terminal,
            "right_censoring_cost": budget + 1,
            "exact_cost_speedup_baseline_over_method": exact_terminal_speedup,
            "right_censored_cost_speedup_baseline_over_method": (
                censored_terminal_speedup
            ),
            "interpretation": terminal_interpretation,
            "is_primary_metric": False,
        },
        "method": method,
        "baseline": baseline,
        "rollouts_are_primary": False,
        "parallel_rounds_are_primary": False,
        "wall_clock_is_primary": False,
    }


def _masked_vector(value: Tensor, mask: Tensor, name: str) -> Tensor:
    if value.ndim != 1 or tuple(mask.shape) != tuple(value.shape):
        raise ValueError(f"{name} and its mask must be aligned one-dimensional tensors")
    if mask.dtype != torch.bool:
        raise TypeError(f"{name} mask must be boolean")
    selected = value.detach().float().cpu()[mask.detach().cpu()]
    if not torch.isfinite(selected).all():
        raise ValueError(f"{name} contains non-finite values")
    return selected


def _binary_metrics(
    probability: Tensor,
    target: Tensor,
    mask: Tensor,
    *,
    prefix: str,
    calibration_bins: int,
) -> dict[str, float]:
    probability = _masked_vector(probability, mask, f"{prefix} probability").clamp(0.0, 1.0)
    target = _masked_vector(target, mask, f"{prefix} target") > 0.5
    rows = int(target.numel())
    if rows == 0:
        raise ValueError(f"{prefix} metrics require at least one labeled row")
    prediction = probability >= 0.5
    true_positive = int((prediction & target).sum())
    true_negative = int((~prediction & ~target).sum())
    false_positive = int((prediction & ~target).sum())
    false_negative = int((~prediction & target).sum())
    positives = true_positive + false_negative
    negatives = true_negative + false_positive
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, positives)
    specificity = true_negative / max(1, negatives)
    defined_recalls = ([recall] if positives else []) + ([specificity] if negatives else [])
    balanced_accuracy = sum(defined_recalls) / len(defined_recalls)
    f1 = 2.0 * precision * recall / max(precision + recall, 1.0e-12)

    positive_scores = probability[target]
    negative_scores = probability[~target]
    if positives and negatives:
        pairwise = positive_scores[:, None] - negative_scores[None]
        auroc = float(((pairwise > 0).float() + 0.5 * (pairwise == 0).float()).mean())
    else:
        auroc = 0.5
    if positives:
        order = torch.argsort(probability, descending=True, stable=True)
        ordered_target = target[order].float()
        precision_at_rank = ordered_target.cumsum(0) / torch.arange(
            1, rows + 1, dtype=torch.float32
        )
        average_precision = float((precision_at_rank * ordered_target).sum() / ordered_target.sum())
    else:
        average_precision = 0.0

    target_float = target.float()
    brier = float((probability - target_float).square().mean())
    expected_calibration_error = 0.0
    for index in range(calibration_bins):
        lower = index / calibration_bins
        upper = (index + 1) / calibration_bins
        in_bin = (probability >= lower) & (
            probability <= upper if index + 1 == calibration_bins else probability < upper
        )
        count = int(in_bin.sum())
        if count:
            gap = abs(float(probability[in_bin].mean() - target_float[in_bin].mean()))
            expected_calibration_error += count / rows * gap
    return {
        f"{prefix}_rows": float(rows),
        f"{prefix}_positive_rows": float(positives),
        f"{prefix}_accuracy": (true_positive + true_negative) / rows,
        f"{prefix}_balanced_accuracy": balanced_accuracy,
        f"{prefix}_precision": precision,
        f"{prefix}_recall": recall,
        f"{prefix}_f1": f1,
        f"{prefix}_auroc": auroc,
        f"{prefix}_average_precision": average_precision,
        f"{prefix}_brier": brier,
        f"{prefix}_ece": expected_calibration_error,
    }


def _direction_metrics(
    logits: Tensor,
    target: Tensor,
    mask: Tensor,
    *,
    class_count: int,
) -> dict[str, float]:
    if logits.ndim != 2 or logits.shape[1] != class_count:
        raise ValueError("direction logits must have shape [N,class_count]")
    if tuple(target.shape) != (logits.shape[0],) or tuple(mask.shape) != tuple(target.shape):
        raise ValueError("direction targets and mask must align with logits")
    if mask.dtype != torch.bool:
        raise TypeError("direction mask must be boolean")
    selected_logits = logits.detach().float().cpu()[mask.detach().cpu()]
    selected_target = target.detach().long().cpu()[mask.detach().cpu()]
    if selected_target.numel() == 0:
        result = {
            "collision_direction_rows": 0.0,
            "collision_direction_supported_classes": 0.0,
            "collision_direction_accuracy": 0.0,
            "collision_direction_macro_precision": 0.0,
            "collision_direction_macro_recall": 0.0,
            "collision_direction_macro_f1": 0.0,
        }
        for actual in range(class_count):
            for predicted in range(class_count):
                result[f"collision_direction_confusion_{actual}_{predicted}"] = 0.0
        return result
    if torch.any((selected_target < 0) | (selected_target >= class_count)):
        raise ValueError("direction targets lie outside the configured taxonomy")
    prediction = selected_logits.argmax(dim=-1)
    confusion = torch.zeros(class_count, class_count, dtype=torch.int64)
    flat = selected_target * class_count + prediction
    confusion.view(-1).scatter_add_(0, flat, torch.ones_like(flat))
    f1_values: list[float] = []
    recalls: list[float] = []
    precisions: list[float] = []
    for index in range(class_count):
        support = int(confusion[index].sum())
        if not support:
            continue
        true_positive = int(confusion[index, index])
        predicted = int(confusion[:, index].sum())
        precision = true_positive / max(1, predicted)
        recall = true_positive / support
        f1 = 2.0 * precision * recall / max(precision + recall, 1.0e-12)
        precisions.append(precision)
        recalls.append(recall)
        f1_values.append(f1)
    result = {
        "collision_direction_rows": float(selected_target.numel()),
        "collision_direction_supported_classes": float(len(f1_values)),
        "collision_direction_accuracy": float((prediction == selected_target).float().mean()),
        "collision_direction_macro_precision": sum(precisions) / len(precisions),
        "collision_direction_macro_recall": sum(recalls) / len(recalls),
        "collision_direction_macro_f1": sum(f1_values) / len(f1_values),
    }
    for actual in range(class_count):
        for predicted in range(class_count):
            result[f"collision_direction_confusion_{actual}_{predicted}"] = float(
                confusion[actual, predicted]
            )
    return result


def g8_development_selection_score(metrics: Mapping[str, float]) -> float:
    """Bounded attack-relevant checkpoint score; larger is better.

    The fixed weights prioritize collision discovery and eight-direction
    recognition. TTC, execution validity, road feasibility and response ADE
    prevent a high collision score obtained through unusable trajectories.
    """

    required = (
        "collision_average_precision",
        "collision_direction_macro_f1",
        "collision_ttc_mae_s",
        "validity_balanced_accuracy",
        "offroad_balanced_accuracy",
        "response_position_ade_m",
        "generated_quality",
    )
    values = {name: float(metrics[name]) for name in required}
    if any(not math.isfinite(value) or value < 0.0 for value in values.values()):
        raise ValueError("G8 development metrics must be finite and non-negative")
    ttc_utility = (
        math.exp(-values["collision_ttc_mae_s"] / 1.0)
        if float(metrics.get("collision_ttc_rows", 0.0)) > 0.0
        else 0.0
    )
    response_utility = math.exp(-values["response_position_ade_m"] / 2.0)
    return (
        0.20 * values["collision_average_precision"]
        + 0.20 * values["collision_direction_macro_f1"]
        + 0.10 * ttc_utility
        + 0.10 * values["validity_balanced_accuracy"]
        + 0.10 * values["offroad_balanced_accuracy"]
        + 0.10 * response_utility
        + 0.20 * values["generated_quality"]
    )


def g8_warm_start_retention(
    baseline: Mapping[str, float], current: Mapping[str, float]
) -> dict[str, Any]:
    """Require every attack-relevant metric to retain the warm-start capability."""

    checks: dict[str, dict[str, float | str | bool]] = {}
    eligible = True
    for name, direction, tolerance in G8_WARM_START_RETENTION_RULES:
        baseline_value = float(baseline[name])
        current_value = float(current[name])
        if not math.isfinite(baseline_value) or not math.isfinite(current_value):
            raise ValueError(f"warm-start retention metric {name} must be finite")
        if direction == "higher":
            threshold = baseline_value - tolerance
            passed = current_value >= threshold
        else:
            threshold = baseline_value + tolerance
            passed = current_value <= threshold
        checks[name] = {
            "direction": direction,
            "tolerance": tolerance,
            "baseline": baseline_value,
            "threshold": threshold,
            "current": current_value,
            "passed": passed,
        }
        eligible = eligible and passed
    return {"eligible": eligible, "checks": checks}


def g8_development_metrics(
    *,
    collision_probability: Tensor,
    collision_target: Tensor,
    collision_mask: Tensor,
    direction_logits: Tensor,
    direction_target: Tensor,
    direction_mask: Tensor,
    validity_probability: Tensor,
    validity_target: Tensor,
    validity_mask: Tensor,
    offroad_probability: Tensor,
    offroad_target: Tensor,
    offroad_mask: Tensor,
    class_count: int = 8,
    calibration_bins: int = 10,
) -> dict[str, float]:
    """Compute calibrated binary and macro direction development metrics."""

    if calibration_bins <= 0:
        raise ValueError("calibration_bins must be positive")
    result: dict[str, float] = {}
    for prefix, probability, target, mask in (
        ("collision", collision_probability, collision_target, collision_mask),
        ("validity", validity_probability, validity_target, validity_mask),
        ("offroad", offroad_probability, offroad_target, offroad_mask),
    ):
        result.update(
            _binary_metrics(
                probability,
                target,
                mask,
                prefix=prefix,
                calibration_bins=calibration_bins,
            )
        )
    result.update(
        _direction_metrics(
            direction_logits,
            direction_target,
            direction_mask,
            class_count=class_count,
        )
    )
    return result


__all__ = [
    "G8_WARM_START_RETENTION_RULES",
    "compare_native_interaction_acceleration",
    "compare_native_transition_acceleration",
    "g8_development_metrics",
    "g8_development_selection_score",
    "g8_warm_start_retention",
    "native_interaction_cost_to_coverage",
    "native_transition_cost_to_coverage",
]
