#!/usr/bin/env bash
# Evaluate WorldFlow against CEM-based search with the final configuration (K = 1).
# For each seed: CEM-based search runs first; its simulation steps set the step limit T for WorldFlow;
# the paired comparison ({planner}_vs_direct.json) reports coverage and the efficiency ratio.
#
# Usage: 01_evaluate.sh SPLIT PLANNER WORLD_MODEL_CHECKPOINT COLLISION_PREDICTION_CHECKPOINT [OUT]
#   SPLIT   val | test
#   PLANNER idm | ppo_bc | game_il | vector_il | pdm_closed | md_expert | dplanner | flow_planner
# Seeds default to the ten used in the paper; override with SEEDS="...". GPUs: GPU_LIST (default 0).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PYTHON:-python}
SPLIT=${1:?split}; PLANNER=${2:?planner}; DUAL=${3:?generative world model checkpoint}; SCHEDULER=${4:?collision prediction checkpoint}
OUT=${5:-runs/eval/${SPLIT}_${PLANNER}}
case $SPLIT in
  val)  COUNT=75; DEFAULT_SEEDS="29008 29009 29010 29011 29012 29013 29014 29015 29016 29017" ;;
  test) COUNT=74; DEFAULT_SEEDS="29009 29010 29011 29012 29013 29014 29015 29016 29017 29018" ;;
  *) echo "unknown split $SPLIT" >&2; exit 2 ;;
esac
SEEDS=${SEEDS:-$DEFAULT_SEEDS}
VIEW=data/runtime_views/split_seed0/$SPLIT/view_manifest.json
TAG="s0_n$COUNT"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1

# 1. CEM-based search (CPU).
case $PLANNER in
  idm|ppo_bc|game_il|vector_il) CEM=scripts/run_idm_eight_direction_cem_development.py ;;
  *) CEM=scripts/run_direct_cem_public_planners.py ;;
esac
for seed in $SEEDS; do
  out="$OUT/cem/seed_$seed/${PLANNER}_direct_$TAG.json"
  [ -e "$out" ] && continue
  mkdir -p "$(dirname "$out")"
  "$PY" "$CEM" --output "$out" --planner "$PLANNER" --device cpu --planner-device cpu --view-manifest "$VIEW" \
    --scene-start 0 --scene-count "$COUNT" --seed "$seed" --cpu-threads 3 --execution-workers 12 --execute-attacks \
    > "${out%.json}.log" 2>&1
done

# 2. WorldFlow with the final configuration, then the paired comparison.
FINAL=(PARAM_AIM=1 EXP_ARGMAX=1 CURV=1 EARLY=1 STEP_OFFSETS=0,8 OFFSET_FALLBACK=1 FALLBACK_MODE=after_first_pass
       ATTEMPT_CAP=3 SUPPORT_POOL=0 ROAD_SDF=lane WF_PURSUIT_MIN_TURNING_RADIUS_M=5.0 WF_PURSUIT_TURNING_STEP_SPEED=new)
case $PLANNER in
  game_il|vector_il)  # first pass ranked with the collision prediction model
    FINAL+=(WF_LEARNED_SCHEDULER="$SCHEDULER" WF_LEARNED_SCHEDULER_UNTIL_PASS=1 WF_LEARNED_SCHEDULER_RELATIVE_GAIN=0.70) ;;
  *)                  # feedback controller from the second pass
    FINAL+=(PURSUIT_FROM_PASS=1 WF_NEIGHBOR_COUNT=16) ;;
esac
env "${FINAL[@]}" WORLDFLOW_CHECKPOINT="$DUAL" WORLDFLOW_EXPECTED_SHA="$(sha256sum "$DUAL" | cut -d' ' -f1)" \
  WORLDFLOW_ROOT="$OUT/worldflow" DIRECT_ROOT="$OUT/cem" VIEW_MANIFEST_PATH="$VIEW" SCENE_START=0 SCENE_COUNT="$COUNT" \
  SEEDS="$SEEDS" PLANNERS="$PLANNER" JOBS=${JOBS:-1} GPU_LIST="${GPU_LIST:-0}" PYTHON="$PY" \
  bash scripts/run_clean_routed_eval_block_v124_pursuit_all.sh
echo "paired comparisons: $OUT/worldflow/seed_*/${PLANNER}_vs_direct.json"
