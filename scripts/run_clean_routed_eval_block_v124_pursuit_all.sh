#!/usr/bin/env bash
# v124 copy of run_clean_routed_eval_block_v111_stack.sh with one addition: PURSUIT_ALL=1 also routes idm and ppo_bc through closed-loop pursuit.
# The v109 routed evaluation, parameterised by runtime view and scene block so the
# frozen checkpoint can be confirmed on the held-out validation view. Per-run flags
# are identical to run_clean_routed_eval_v109_curvature_parallel.sh; only the view,
# the block and the Direct baseline root change.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/contact_mpl_block_eval
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=${PYTHON:-python}
CHECKPOINT=${WORLDFLOW_CHECKPOINT:?set WORLDFLOW_CHECKPOINT}
EXPECTED=${WORLDFLOW_EXPECTED_SHA:?set WORLDFLOW_EXPECTED_SHA}
ROOT=${WORLDFLOW_ROOT:?set WORLDFLOW_ROOT}
VIEW=${VIEW_MANIFEST_PATH:?set VIEW_MANIFEST_PATH}
DIRECT_ROOT=${DIRECT_ROOT:?set DIRECT_ROOT}
START=${SCENE_START:?set SCENE_START}
COUNT=${SCENE_COUNT:?set SCENE_COUNT}
SEEDS=${SEEDS:?set SEEDS}
JOBS=${JOBS:-6}
GPUS=(${GPU_LIST:-0})   # GPUs used in turn by the queued jobs
TAG="s${START}_n${COUNT}"
test "$(sha256sum "$CHECKPOINT" | cut -d' ' -f1)" = "$EXPECTED"
test ! -e "$ROOT"
mkdir -p "$ROOT"
progress() { echo "$(date '+%F %T') $*" | tee -a "$ROOT/progress.log"; }
trap 'progress "script_error line=$LINENO"' ERR
direct_path() { echo "$DIRECT_ROOT/seed_${2}/${1}_direct_${TAG}.json"; }
budget_of() { "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["native_coverage"]["native_transition_accounting"]["total_transitions"])' "$(direct_path "$1" "$2")"; }
run_native() {
  local planner="$1" seed="$2" gpu="$3" budget; budget=$(budget_of "$planner" "$seed")
  local extra=()
  case "$planner" in
    game_il) [ -n "${NO_PURSUIT:-}" ] || extra=(--closed-loop-pursuit-execution --defer-query-nominal-probe-until-selected) ;;
    idm|ppo_bc|md_expert|pdm_closed|dplanner|flow_planner) [ -z "${PURSUIT_ALL:-}" ] || extra=(--closed-loop-pursuit-execution); [ -z "${PURSUIT_FROM_PASS:-}" ] || extra=(--closed-loop-pursuit-from-pass "$PURSUIT_FROM_PASS") ;;
    vector_il) [ -n "${NO_PURSUIT:-}" ] || extra=(--closed-loop-pursuit-execution) ;;
  esac
  mkdir -p "$ROOT/seed_${seed}"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" scripts/run_amortized_contact_flow_idm_development_param.py ${PARAM_AIM:+--parametric-aim-point} ${CURV:+--curvature-consistent-dynamics} ${EARLY:+--direction-consistent-early-contact} --contact-step-offsets "${STEP_OFFSETS:-0}" --native-attempt-cap "${ATTEMPT_CAP:-0}" --support-candidate-pool "${SUPPORT_POOL:-0}" ${OFFSET_FALLBACK:+--contact-step-offset-fallback} --contact-step-offset-fallback-mode "${FALLBACK_MODE:-failed}" ${EXP_ARGMAX:+--exploration-argmax-consistency} --road-sdf "${ROAD_SDF:?set ROAD_SDF}" ${DIRECTION_GUARD:+--direction-guard} ${GUIDANCE_STEPS:+--response-guidance-steps "$GUIDANCE_STEPS"} \
    --checkpoint "$CHECKPOINT" --output "$ROOT/seed_${seed}/${planner}_${TAG}.json" \
    --planner "$planner" --device cuda:0 --view-manifest "$VIEW" \
    --scene-start "$START" --scene-count "$COUNT" \
    --seed "$seed" --cpu-threads 4 --execution-workers 14 \
    --actor-proposals-per-direction "${BASE_ACTORS:-3}" --samples-per-actor-mechanism "${BASE_SAMPLES:-4}" \
    --adaptive-candidate-width --wide-actor-proposals-per-direction 8 --wide-samples-per-actor-mechanism 8 \
    --coverage-exploration-budget 8 --parallel-attacks-per-round "${SLOTS:-8}" \
    --anytime-passes 8 --anytime-transition-budget "$budget" --fail-fast-nominal-controls \
    --record-attacked-traces \
    "${extra[@]}" --execute-attacks > "$ROOT/seed_${seed}/${planner}.log" 2>&1
}
QUEUE=()
for planner in ${PLANNERS:-game_il vector_il idm ppo_bc}; do
  for seed in $SEEDS; do QUEUE+=("${planner}:${seed}"); done
done
progress "queue ${#QUEUE[@]} jobs, ${JOBS} concurrent, view $VIEW block $TAG"
index=0; failed=0
for job in "${QUEUE[@]}"; do
  while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n || failed=1; done
  planner="${job%%:*}"; seed="${job##*:}"; gpu=${GPUS[$(( index % ${#GPUS[@]} ))]}
  run_native "$planner" "$seed" "$gpu" & progress "started $job gpu=$gpu"
  index=$(( index + 1 ))
done
while (( $(jobs -rp | wc -l) > 0 )); do wait -n || failed=1; done
(( failed == 0 )) || { progress "native_failed"; exit 1; }
progress "native_done"
for seed in $SEEDS; do
  for planner in ${PLANNERS:-idm vector_il game_il ppo_bc}; do
    "$PY" scripts/compare_native_transition_acceleration.py --method "$ROOT/seed_${seed}/${planner}_${TAG}.json" \
      --baseline "$(direct_path "$planner" "$seed")" --budget "$(budget_of "$planner" "$seed")" \
      --output "$ROOT/seed_${seed}/${planner}_vs_direct.json" \
      > "$ROOT/seed_${seed}/${planner}_vs_direct.log" 2>&1 || progress "comparison_failed seed=$seed planner=$planner"
  done
done
progress "all_done"
