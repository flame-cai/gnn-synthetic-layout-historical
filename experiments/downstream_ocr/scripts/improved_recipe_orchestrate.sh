#!/usr/bin/env bash
# Take the improved-recipe reruns to rendered paper outputs. Waits for both runs,
# reruns once (alone on its GPU) any that died of CUDA out-of-memory, then collects
# the improved_recipe_1 bundle and renders Figures 1-3 and Tables 1-4.
# Usage: RECIPE=improved_recipe_1 GPU=0 bash improved_recipe_orchestrate.sh
set -u
cd /mnt/ssd/kartik/gnn_layout_ECCV
PY=/home/kartik/.conda/envs/gnn_layout/bin/python
LOGDIR=app/tests/logs/_launch
: "${RECIPE:?set RECIPE}" "${GPU:?set GPU}"
log () { echo "[$(date -Is)] $*"; }
wait_finished () {  # prints the exit code of the latest FINISHED marker in a run's log
  local file=$LOGDIR/$1.log n=$2
  until [ "$(grep -c "$1 FINISHED exit=" "$file" 2>/dev/null)" -ge "$n" ]; do sleep 60; done
  grep -o "$1 FINISHED exit=[0-9]*" "$file" | tail -1 | sed 's/.*exit=//'
}
declare -A RUN_ARG=([oct2026_${RECIPE}_joint]=a [oct2026_${RECIPE}_ext24_joint]=b)
declare -A STATUS
for name in "${!RUN_ARG[@]}"; do STATUS[$name]=$(wait_finished $name 1); log "$name finished, exit=${STATUS[$name]}"; done
# both runs are done, so a rerun has the GPU to itself (apart from other users)
for name in oct2026_${RECIPE}_joint oct2026_${RECIPE}_ext24_joint; do
  [ "${STATUS[$name]}" = 0 ] && continue
  grep -q "out of memory\|OutOfMemoryError" $LOGDIR/$name.log || { log "STOP: $name failed (not out-of-memory)"; exit 1; }
  log "$name died of CUDA out-of-memory; rerunning it alone"
  tmux kill-session -t $name 2>/dev/null
  mv $LOGDIR/$name.log $LOGDIR/$name.oom_$(date +%Y%m%dT%H%M).log
  rm -rf app/tests/logs/${name}_5fold
  RECIPE=$RECIPE GPU_A=$GPU GPU_B=$GPU bash experiments/downstream_ocr/scripts/run_improved_recipe_october.sh ${RUN_ARG[$name]}
  STATUS[$name]=$(wait_finished $name 1)
  log "$name rerun finished, exit=${STATUS[$name]}"
  [ "${STATUS[$name]}" = 0 ] || { log "STOP: $name rerun failed"; exit 1; }
done
$PY experiments/downstream_ocr/scripts/collect_oct2026_results.py --recipe $RECIPE > $LOGDIR/${RECIPE}_collect.log 2>&1 \
  || { log "STOP: collection failed (see ${RECIPE}_collect.log)"; exit 1; }
log "bundle collected: experiments/downstream_ocr/results/oct2026_${RECIPE}"
$PY experiments/downstream_ocr/scripts/make_figures.py --run-set oct2026 --output-dir experiments/downstream_ocr/figures > $LOGDIR/${RECIPE}_render.log 2>&1 \
  && $PY experiments/downstream_ocr/scripts/make_ablation_tables.py --run-set oct2026 --output-dir experiments/downstream_ocr/tables >> $LOGDIR/${RECIPE}_render.log 2>&1 \
  || { log "STOP: rendering failed (see ${RECIPE}_render.log)"; exit 1; }
log "rendered: $(grep -c wrote $LOGDIR/${RECIPE}_render.log) files"
log "DONE"
