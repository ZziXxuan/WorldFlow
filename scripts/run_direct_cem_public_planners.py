#!/usr/bin/env python3
"""Run the unmodified Direct CEM baseline on the v130 public planners.

``run_idm_eight_direction_cem_development.py`` is frozen and must not be edited.
Its ``--planner`` option lists the four original planners.  This wrapper only
widens that list to the public planners registered in
``run_worldflow_g10_idm_development.PUBLIC_PLANNER_MODULES`` and then executes
the frozen script unchanged as ``__main__``.  The planner is built by the same
``_open_adapter`` the method uses, so the paired audit sees one planner
identity on both sides.
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "scripts/run_idm_eight_direction_cem_development.py"
PUBLIC = ("md_expert", "pdm_closed", "dplanner", "flow_planner")

_original_add_argument = argparse.ArgumentParser.add_argument


def _add_argument(self, *names, **kwargs):  # type: ignore[no-untyped-def]
    if "--planner" in names and "choices" in kwargs:
        kwargs["choices"] = tuple(kwargs["choices"]) + tuple(
            key for key in PUBLIC if key not in kwargs["choices"]
        )
    return _original_add_argument(self, *names, **kwargs)


if __name__ == "__main__":
    argparse.ArgumentParser.add_argument = _add_argument  # type: ignore[method-assign]
    sys.path.insert(0, str(ROOT))
    sys.argv[0] = str(FROZEN)
    runpy.run_path(str(FROZEN), run_name="__main__")
