#!/usr/bin/env python3
"""Build deterministic train/val/test MetaDrive views from the split manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--prepared-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--no-verify-prepared-hashes",
        action="store_true",
        help="Development only; publication views must retain hash verification.",
    )
    parser.add_argument(
        "--no-reuse",
        action="store_true",
        help="Fail instead of validating and reusing an existing catalog.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source_root = Path(__file__).resolve().parents[1] / "src"
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    from worldflowtest.data.metadrive_runtime import build_runtime_views

    catalog = build_runtime_views(
        args.raw_dir,
        args.prepared_manifest,
        args.output,
        verify_prepared_hashes=not args.no_verify_prepared_hashes,
        reuse_existing=not args.no_reuse,
    )
    print(
        json.dumps(
            {
                "catalog": str((args.output / "runtime_catalog.json").resolve()),
                "catalog_sha256": catalog["catalog_sha256"],
                "split_counts": catalog["split_counts"],
                "split_scene_id_set_sha256": catalog[
                    "split_scene_id_set_sha256"
                ],
                "pairwise_disjoint": catalog["pairwise_disjoint"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
