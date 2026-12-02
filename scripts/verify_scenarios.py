#!/usr/bin/env python3
"""Check that locally built Waymo scenario views match the released scenario lists.

A scenario is identified by its scene ID, the SHA-256 of its raw ScenarioNet file, the adversary
vehicle, the anchor step and its split. Derived files (prepared NPZ, MetaDrive catalogs) are not
compared: their checksums depend on the converter version and on local paths.

Usage: python scripts/verify_scenarios.py [--views data/runtime_views/split_seed0]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
FIELDS = ("view_index", "scene_id", "raw_relpath", "raw_sha256", "adversary_id", "sdc_id",
          "anchor_index", "history_steps", "split")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, default=PROJECT / "data/runtime_views/split_seed0")
    parser.add_argument("--reference", type=Path, default=PROJECT / "scenarios/waymo")
    args = parser.parse_args()
    ok = True
    for split in ("train", "val", "test"):
        built = json.loads((args.views / split / "view_manifest.json").read_text())["entries"]
        ref = json.loads((args.reference / split / "view_manifest.json").read_text())["entries"]
        mismatched = [
            r["scene_id"] for b, r in zip(built, ref)
            if any(b.get(k) != r.get(k) for k in FIELDS)
        ]
        same = len(built) == len(ref) and not mismatched
        ok &= same
        print(f"{split:5s}: {len(built)} built, {len(ref)} expected, "
              f"{'identical' if same else f'{len(mismatched)} differ, e.g. {mismatched[:3]}'}")
    print("scenario set reproduced" if ok else "scenario set differs from the released lists")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
