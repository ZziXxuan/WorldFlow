#!/usr/bin/env python3
"""Write the SHA-256 of the planner checkpoints in checkpoints/vut into configs/planner_portfolio_development.yaml.

The planner registry pins every learned planner to its checkpoint hash. Run this once after placing
the Vector-IL, Game-IL and PPO-BC checkpoints.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REGISTRY = PROJECT / "configs/planner_portfolio_development.yaml"
CHECKPOINTS = ("checkpoints/vut/planner_route_v2.pt",       # Vector-IL
               "checkpoints/vut/planner_game_seed0.pt",     # Game-IL
               "checkpoints/vut/ppo_bc_planner_seed0.pt")   # PPO-BC


def main() -> int:
    text = REGISTRY.read_text(encoding="utf-8")
    for rel in CHECKPOINTS:
        digest = hashlib.sha256((PROJECT / rel).read_bytes()).hexdigest()
        pattern = re.compile(rf"(checkpoint: {re.escape(rel)}\n\s*checkpoint_sha256: )[0-9a-f]{{64}}")
        text, n = pattern.subn(rf"\g<1>{digest}", text)
        if n != 1:
            raise SystemExit(f"{rel}: registry entry not found")
        print(f"{rel}  {digest}")
    REGISTRY.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
