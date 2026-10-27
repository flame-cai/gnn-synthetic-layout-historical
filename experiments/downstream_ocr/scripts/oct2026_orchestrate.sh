#!/usr/bin/env bash
# Drive the October 2026 run from Experiment A to the collected results bundle,
# so progress does not depend on an interactive session. Each stage waits for the
# FINISHED marker of the stage before it and stops at the first failure.
# Specification: experiments/downstream_ocr/OCTOBER_2026_RUN.md.
#
#   1. joint A finished, exit 0  -> step 3.1: score the cached VLMs into the joint root
#   2. all three A runs exit 0   -> apply the Experiment B harness patch, run the unit
#                                   tests, launch the B runs two to a card on GPU 2
#   3. all three B runs exit 0   -> score the cached VLMs on B's folds, collect the bundle
#
# Rendering and reading the checks are left to a person (or the agent) on purpose.
# Usage: bash experiments/downstream_ocr/scripts/oct2026_orchestrate.sh
set -u
cd /mnt/ssd/kartik/gnn_layout_ECCV
PY=/home/kartik/.conda/envs/gnn_layout/bin/python
LOGDIR=app/tests/logs/_launch
CACHE=app/tests/logs/oct2026_vlm_cache
PATCH=$LOGDIR/oct2026_expB_harness.patch
RECIPE=experiments/downstream_ocr/configs/gnn_finetuning_no_deleted_nodes.yaml
log () { echo "[$(date -Is)] $*"; }

# exit code from a session log's FINISHED marker, after waiting for it
wait_finished () {
  local name=$1 file=$LOGDIR/$1.log
  until [ -f "$file" ] && grep -q "$name FINISHED exit=" "$file"; do sleep 60; done
  grep -o "$name FINISHED exit=[0-9]*" "$file" | tail -1 | sed 's/.*exit=//'
}

# VLM methods whose cache is complete (a terminal record for every page) for these manuscripts
complete_vlms () {
  local out=()
  for method in gemini_e2e openai_e2e claude_e2e sarvam_e2e; do
    local ok=1
    for ms in "$@"; do
      local pages expected
      pages=$(ls "$CACHE/$ms/$method/pages"/*/result.json 2>/dev/null | wc -l)
      expected=$(ls app/input_manuscripts/$ms/images_resized | wc -l)
      [ "$pages" -eq "$expected" ] || ok=0
    done
    [ $ok -eq 1 ] && out+=(--method-id "$method")
  done
  echo "${out[@]}"
}

A_MANUSCRIPTS=(circular_layout dense_layout moderate_layout mahavakyartha dvadasha_mahavakyartha_vicara)
A_ROOTS=()
for ms in "${A_MANUSCRIPTS[@]}"; do A_ROOTS+=(--manuscript-root app/input_manuscripts/$ms); done

# ---- 1. VLM scoring into the joint root (CPU only) ---------------------------
status=$(wait_finished oct2026_joint)
log "oct2026_joint finished, exit=$status"
[ "$status" = 0 ] || { log "STOP: joint run failed"; exit 1; }
vlms=$(complete_vlms "${A_MANUSCRIPTS[@]}")
log "step 3.1: scoring ${vlms:-no complete VLM cache} into oct2026_joint_5fold"
if [ -n "$vlms" ]; then
  # scoring rewrites reproducibility.json; keep the training run's own copy
  for ms in "${A_MANUSCRIPTS[@]}"; do
    cp -n app/tests/logs/oct2026_joint_5fold/$ms/reproducibility.json \
      app/tests/logs/oct2026_joint_5fold/$ms/reproducibility.training_run.json
  done
  echo "[$(date -Is)] oct2026_score_a STARTED" >> $LOGDIR/oct2026_score_a.log
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MPLBACKEND=Agg $PY -u -m experiments.downstream_ocr.cli run-methods \
    "${A_ROOTS[@]}" --output-root app/tests/logs/oct2026_joint_5fold \
    --gnn-finetuning-config $RECIPE \
    --vlm-predictions-root $CACHE $vlms >> $LOGDIR/oct2026_score_a.log 2>&1
  status=$?
  echo "[$(date -Is)] oct2026_score_a FINISHED exit=$status" >> $LOGDIR/oct2026_score_a.log
  [ "$status" = 0 ] || { log "STOP: step 3.1 scoring failed"; exit 1; }
fi

# ---- 2. Experiment B ----------------------------------------------------------
for run in oct2026_ocr_only oct2026_gnn_only; do
  status=$(wait_finished $run)
  log "$run finished, exit=$status"
  [ "$status" = 0 ] || { log "STOP: $run failed"; exit 1; }
done
log "all Experiment A runs finished; applying $PATCH"
if patch -p0 --forward --dry-run < $PATCH > /dev/null; then
  patch -p0 --forward < $PATCH || { log "STOP: patch failed"; exit 1; }
else
  log "STOP: patch does not apply cleanly"; exit 1
fi
find experiments/downstream_ocr -name "*.py" -not -path "*/tests/*" -not -path "*/__pycache__/*" \
  -not -path "*/results/*" | sort | xargs sha256sum > $LOGDIR/oct2026_harness_sha256_experimentB.txt
CUDA_VISIBLE_DEVICES="" $PY -m unittest discover -s experiments/downstream_ocr/tests -t . \
  > $LOGDIR/oct2026_expB_unittests.log 2>&1 || { log "STOP: unit tests fail after the patch"; exit 1; }
log "unit tests pass: $(tail -3 $LOGDIR/oct2026_expB_unittests.log | tr '\n' ' ')"
# Stacked two to a card, as Experiment A ended up (user decision 2026-10-25 15:45):
# B joint and B OCR-only together on GPU 2, B GNN-only once B joint finishes with
# exit 0 and no run has hit a CUDA out-of-memory error. All with expandable_segments.
until ! nvidia-smi --query-compute-apps=gpu_uuid,process_name --format=csv,noheader \
    | grep -v nvidia-cuda-mps-server | grep -q "$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 2)"; do
  log "waiting for GPU 2 to have no compute process"; sleep 60
done
tmux set-environment -g PYTORCH_CUDA_ALLOC_CONF expandable_segments:True
GPU_JOINT=2 GPU_OCR_ONLY=2 GPU_GNN_ONLY=2 bash experiments/downstream_ocr/scripts/run_ablations_october_ext24.sh joint ocr_only
tmux set-environment -gu PYTORCH_CUDA_ALLOC_CONF
log "Experiment B: joint and OCR-only launched on GPU 2 (OCR-only +240 s)"
b_oom () { grep -lE "CUDA out of memory|OutOfMemoryError" $LOGDIR/oct2026_ext24_*.log 2>/dev/null; }
status=$(wait_finished oct2026_ext24_joint)
log "oct2026_ext24_joint finished, exit=$status"
[ "$status" = 0 ] || { log "STOP: oct2026_ext24_joint failed"; exit 1; }
[ -z "$(b_oom)" ] || { log "STOP: out-of-memory in $(b_oom); GNN-only not stacked"; exit 1; }
tmux set-environment -g PYTORCH_CUDA_ALLOC_CONF expandable_segments:True
GPU_JOINT=2 GPU_OCR_ONLY=2 GPU_GNN_ONLY=2 bash experiments/downstream_ocr/scripts/run_ablations_october_ext24.sh gnn_only
tmux set-environment -gu PYTORCH_CUDA_ALLOC_CONF
log "Experiment B: GNN-only launched on GPU 2"

# ---- 3. B scoring and the bundle ---------------------------------------------
for run in oct2026_ext24_joint oct2026_ext24_ocr_only oct2026_ext24_gnn_only; do
  status=$(wait_finished $run)
  log "$run finished, exit=$status"
  [ "$status" = 0 ] || { log "STOP: $run failed"; exit 1; }
done
vlms=$(complete_vlms dvadasha_mahavakyartha_vicara)
log "B scoring: ${vlms:-no complete VLM cache} into oct2026_ext24_joint_5fold"
if [ -n "$vlms" ]; then
  cp -n app/tests/logs/oct2026_ext24_joint_5fold/reproducibility.json \
    app/tests/logs/oct2026_ext24_joint_5fold/reproducibility.training_run.json
  echo "[$(date -Is)] oct2026_score_b STARTED" >> $LOGDIR/oct2026_score_b.log
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MPLBACKEND=Agg $PY -u -m experiments.downstream_ocr.cli run-methods \
    --manuscript-root app/input_manuscripts/dvadasha_mahavakyartha_vicara \
    --output-root app/tests/logs/oct2026_ext24_joint_5fold --train-size 24 \
    --gnn-finetuning-config $RECIPE \
    --vlm-predictions-root $CACHE $vlms >> $LOGDIR/oct2026_score_b.log 2>&1
  status=$?
  echo "[$(date -Is)] oct2026_score_b FINISHED exit=$status" >> $LOGDIR/oct2026_score_b.log
  [ "$status" = 0 ] || { log "STOP: B scoring failed"; exit 1; }
fi
$PY experiments/downstream_ocr/scripts/collect_oct2026_results.py > $LOGDIR/oct2026_collect.log 2>&1 \
  || { log "STOP: bundle collection failed (see oct2026_collect.log)"; exit 1; }
log "bundle collected: experiments/downstream_ocr/results/oct2026"
log "DONE"
