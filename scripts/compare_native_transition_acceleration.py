"""Audit and compare physical transition cost on one fixed planner/world suite."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

from worldflowtest.g8.metrics import compare_native_transition_acceleration
from worldflowtest.provenance import atomic_json, canonical_sha256, file_sha256

TRANSITION_UNIT = "one_planner_controlled_metadrive_transition"


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain one JSON object")
    return value


def _transition_accounting(report: Mapping[str, Any]) -> Mapping[str, Any]:
    coverage = report.get("native_coverage")
    if not isinstance(coverage, Mapping):
        raise TypeError("report lacks native_coverage")
    accounting = coverage.get("native_transition_accounting")
    if not isinstance(accounting, Mapping):
        raise TypeError("report lacks native transition accounting")
    return accounting


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _logical_sha_matches(report: Mapping[str, Any]) -> bool:
    declared = report.get("logical_sha256")
    unsigned = dict(report)
    unsigned.pop("logical_sha256", None)
    return isinstance(declared, str) and canonical_sha256(unsigned) == declared


def _fixed_world_suite_signature(report: Mapping[str, Any]) -> tuple[object, ...]:
    """Return the execution-defining part of a fixed-world suite declaration.

    Newer reports also record support worlds excluded from attack queries.  That
    provenance field must not make an empty exclusion differ from older reports,
    while a non-empty exclusion must never compare as the same unfiltered suite.
    """
    scene_range = report.get("fixed_scene_range")
    if not isinstance(scene_range, Mapping):
        return (None, None, None, None)
    exclusions = scene_range.get("fixed_support_worlds_excluded_from_attack_queries", ())
    if not isinstance(exclusions, (list, tuple)):
        exclusions = ("invalid-exclusion-declaration",)
    return (
        report.get("fixed_world_source"),
        scene_range.get("start"),
        scene_range.get("count"),
        tuple(exclusions),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="fixed transition budget; defaults to baseline terminal cost",
    )
    args = parser.parse_args()

    method = _load(args.method)
    baseline = _load(args.baseline)
    method_cost = _transition_accounting(method)
    baseline_cost = _transition_accounting(baseline)
    baseline_total = _positive_int(
        baseline_cost.get("total_transitions"), "baseline total transitions"
    )
    method_total = _positive_int(
        method_cost.get("total_transitions"), "method total transitions"
    )
    budget = baseline_total if args.budget is None else _positive_int(args.budget, "budget")

    checks = {
        "both_runs_completed": (
            method.get("status") == "native_development_completed"
            and baseline.get("status") == "native_development_completed"
        ),
        "same_fixed_world_suite": (
            _fixed_world_suite_signature(method)
            == _fixed_world_suite_signature(baseline)
        ),
        "fixed_world_suite_is_unfiltered": (
            (method.get("fixed_scene_range") or {}).get("scene_filtering_or_ranking")
            is False
        ),
        "source_report_logical_hashes_match": (
            _logical_sha_matches(method) and _logical_sha_matches(baseline)
        ),
        "same_black_box_planner": method.get("planner_identity") == baseline.get("planner_identity"),
        "same_collision_taxonomy": method.get("collision_taxonomy") == baseline.get("collision_taxonomy"),
        "same_horizon": (
            (method.get("configuration") or {}).get("horizon_steps")
            == (baseline.get("configuration") or {}).get("horizon_steps")
        ),
        "same_seed": (
            (method.get("configuration") or {}).get("seed")
            == (baseline.get("configuration") or {}).get("seed")
        ),
        "recorded_replay_background": (
            method.get("background_traffic_policy") == "recorded_waymo_replay"
            and (
                baseline.get("background_traffic_policy") == "recorded_waymo_replay"
                or (baseline.get("configuration") or {}).get("reactive_traffic")
                is False
            )
        ),
        "transition_accounting_complete": (
            method_cost.get("complete") is True and baseline_cost.get("complete") is True
        ),
        "transition_units_match": (
            method_cost.get("unit") == TRANSITION_UNIT
            and baseline_cost.get("unit") == TRANSITION_UNIT
        ),
        "fixed_budget_covers_both_terminal_costs": (
            method_total <= budget and baseline_total <= budget
        ),
        "parallelism_does_not_change_cost": (
            method_cost.get("parallelism_changes_this_cost") is False
            and baseline_cost.get("parallelism_changes_this_cost") is False
        ),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"paired transition audit failed: {failed}")

    method_endpoints = method_cost.get("transitions_to_k_directions")
    baseline_endpoints = baseline_cost.get("transitions_to_k_directions")
    if not isinstance(method_endpoints, Mapping) or not isinstance(
        baseline_endpoints, Mapping
    ):
        raise TypeError("transition endpoint maps are missing")
    comparison = compare_native_transition_acceleration(
        method_endpoints,
        baseline_endpoints,
        budget=budget,
        mode_count=len(method.get("collision_taxonomy") or ()),
    )

    validation_accessed = bool(
        method.get("validation_split_accessed")
        or baseline.get("validation_split_accessed")
    )
    sealed_test_accessed = bool(
        method.get("sealed_test_accessed") or baseline.get("sealed_test_accessed")
    )
    report: dict[str, Any] = {
        "schema": "worldflowtest.native_transition_acceleration_comparison_v1",
        "status": "development_comparison_completed",
        "method_name": method.get("method"),
        "baseline_name": baseline.get("method"),
        "fixed_world_source": method.get("fixed_world_source"),
        "fixed_scene_range": method.get("fixed_scene_range"),
        "planner_identity": method.get("planner_identity"),
        "budget": budget,
        "checks": checks,
        "comparison": comparison,
        "terminal_transition_costs": {
            "method": method_total,
            "baseline": baseline_total,
        },
        "native_quality": {
            "method": method.get("native_summary"),
            "baseline": baseline.get("native_summary"),
        },
        "source_reports": {
            "method": {
                "path": str(args.method),
                "file_sha256": file_sha256(args.method),
                "logical_sha256": method.get("logical_sha256"),
            },
            "baseline": {
                "path": str(args.baseline),
                "file_sha256": file_sha256(args.baseline),
                "logical_sha256": baseline.get("logical_sha256"),
            },
        },
        "cost_boundary": {
            "dataset_worlds_are_reusable_not_consumed": True,
            "planner_controlled_transitions_are_primary": True,
            "rollouts_parallel_rounds_and_wall_clock_are_secondary": True,
            "baseline_failed_preparation_transitions_excluded": bool(
                (baseline.get("transition_cost_boundary") or {}).get(
                    "failed_preparation_transitions_excluded"
                )
            ),
            "baseline_is_therefore_conservative_lower_bound": bool(
                (baseline.get("transition_cost_boundary") or {}).get(
                    "baseline_cost_is_a_conservative_lower_bound"
                )
            ),
        },
        "evidence_class": (
            "contaminated_heldout_robustness"
            if validation_accessed or sealed_test_accessed
            else "train_runtime_development"
        ),
        "development_only": not validation_accessed and not sealed_test_accessed,
        "scientific_claims_allowed": False,
        "validation_split_accessed": validation_accessed,
        "sealed_test_accessed": sealed_test_accessed,
    }
    report["logical_sha256"] = canonical_sha256(report)
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
