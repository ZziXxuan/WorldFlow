"""Command-line entry points for preparing the scenario data."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="worldflowtest", description="WorldFlow scenario preparation")
    subparsers = parser.add_subparsers(dest="command", required=True)
    split_data = subparsers.add_parser("split-data", help="Create a deterministic group-disjoint split manifest")
    split_data.add_argument("--input", required=True, help="Prepared per-scenario NPZ directory")
    split_data.add_argument("--output", required=True, help="Output JSON manifest")
    split_data.add_argument("--train-fraction", type=float, default=0.7)
    split_data.add_argument("--val-fraction", type=float, default=0.15)
    split_data.add_argument("--group-field", default="scene_id")
    split_data.add_argument("--seed", type=int, default=0)
    prepare = subparsers.add_parser("prepare-scenarionet", help="Convert MetaDrive/ScenarioNet pickle files to NPZ")
    prepare.add_argument("--input", required=True, help="Directory containing scenario .pkl files")
    prepare.add_argument("--output", required=True, help="Output directory")
    prepare.add_argument("--history-steps", type=int, default=11)
    prepare.add_argument("--future-steps", type=int, default=30)
    prepare.add_argument("--neighbors", type=int, default=8)
    prepare.add_argument("--map-points", type=int, default=64)
    prepare.add_argument("--risk-type", default="unknown")
    prepare.add_argument("--no-infer-risk-type", action="store_true")
    return parser


def _split_data(args: argparse.Namespace) -> int:
    from .data.splits import SplitConfig, create_grouped_split_manifest

    manifest = create_grouped_split_manifest(
        args.input, args.output,
        SplitConfig(train_fraction=args.train_fraction, validation_fraction=args.val_fraction,
                    group_field=args.group_field, seed=args.seed),
    )
    print(json.dumps({"manifest": str(Path(args.output).resolve()),
                      "groups": {k: len(v) for k, v in manifest["groups"].items()},
                      "samples": {k: len(v) for k, v in manifest["splits"].items()}}, indent=2))
    return 0


def _prepare(args: argparse.Namespace) -> int:
    from .data.scenarionet import ConversionConfig, convert_directory

    config = ConversionConfig(history=args.history_steps, future=args.future_steps, neighbor_count=args.neighbors,
                              map_points=args.map_points, risk_type=args.risk_type,
                              infer_missing_risk_type=not args.no_infer_risk_type)
    print(json.dumps(convert_directory(args.input, args.output, config=config).to_dict(), ensure_ascii=False, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return {"split-data": _split_data, "prepare-scenarionet": _prepare}[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
