#!/usr/bin/env bash
# Build the Waymo scenario set from the 500 raw ScenarioNet files in data/raw_scenes_500/train
# and check it against the released lists in scenarios/waymo.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PYTHON:-python}
export PYTHONPATH=$PWD/src${PYTHONPATH:+:$PYTHONPATH}

"$PY" -m worldflowtest prepare-scenarionet --input data/raw_scenes_500/train \
  --output data/prepared/raw_scenes_500_h11_f30 --history-steps 11 --future-steps 30
"$PY" -m worldflowtest split-data --input data/prepared/raw_scenes_500_h11_f30 \
  --output data/prepared/split_seed0.json --train-fraction 0.7 --val-fraction 0.15 --seed 0
"$PY" scripts/build_metadrive_runtime_views.py --raw-dir data/raw_scenes_500/train \
  --prepared-manifest data/prepared/split_seed0.json --output data/runtime_views/split_seed0
"$PY" scripts/verify_scenarios.py
