#!/usr/bin/env bash
# Launch the October 2026 Experiment B runs (extended fine-tuning, 24-page folds,
# dvadasha_mahavakyartha_vicara only) in detached tmux sessions.
# Specification: experiments/downstream_ocr/OCTOBER_2026_RUN.md, "Experiment B".
# Needs the Experiment B harness patch (--train-size, depth 4-24 method ids).
#
# Usage:
#   GPU_JOINT=2 GPU_OCR_ONLY=2 GPU_GNN_ONLY=2 \
#     bash experiments/downstream_ocr/scripts/run_ablations_october_ext24.sh [joint] [ocr_only] [gnn_only]
# With no run names, all three launch, staggered 0 / 240 / 480 s.
set -u

REPO=/mnt/ssd/kartik/gnn_layout_ECCV
PY=/home/kartik/.conda/envs/gnn_layout/bin/python
LOGDIR=$REPO/app/tests/logs/_launch
RECIPE=experiments/downstream_ocr/configs/gnn_finetuning_no_deleted_nodes.yaml
mkdir -p "$LOGDIR"

: "${GPU_JOINT:?set GPU_JOINT}" "${GPU_OCR_ONLY:?set GPU_OCR_ONLY}" "${GPU_GNN_ONLY:?set GPU_GNN_ONLY}"

METHODS=(--method-id annotation_tool_e2e --method-id annotation_tool_gt_layout)
for n in 1 2 3 4 8 16 24; do
  METHODS+=(--method-id annotation_tool_pred_layout_ft_$n --method-id annotation_tool_gt_layout_ft_$n)
done

MANUSCRIPT=app/input_manuscripts/dvadasha_mahavakyartha_vicara

# name | gpu | start offset seconds | output root | ablation flag
launch () {
  local name=$1 gpu=$2 offset=$3 root=$4 flag=$5
  local log=$LOGDIR/$name.log
  tmux new-session -d -s "$name" bash -c "
    cd $REPO
    echo \"[\$(date -Is)] $name queued, GPU $gpu, starting in ${offset}s\" | tee -a $log
    sleep $offset
    export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
    echo \"[\$(date -Is)] $name STARTED on GPU $gpu -> $root\" | tee -a $log
    $PY -u -m experiments.downstream_ocr.cli run-methods \
      --manuscript-root $MANUSCRIPT \
      --output-root $root \
      --train-size 24 \
      ${METHODS[*]} \
      --gnn-finetuning-config $RECIPE \
      $flag 2>&1 | tee -a $log
    status=\${PIPESTATUS[0]}
    echo \"[\$(date -Is)] $name FINISHED exit=\$status\" | tee -a $log
    exec bash
  "
  echo "launched $name (GPU $gpu, +${offset}s) -> $root"
}

RUNS=("$@")
[ ${#RUNS[@]} -eq 0 ] && RUNS=(joint ocr_only gnn_only)
offset=0
for run in "${RUNS[@]}"; do
  case $run in
    joint)    launch oct2026_ext24_joint    "$GPU_JOINT"    $offset app/tests/logs/oct2026_ext24_joint_5fold    "" ;;
    ocr_only) launch oct2026_ext24_ocr_only "$GPU_OCR_ONLY" $offset app/tests/logs/oct2026_ext24_ocr_only_5fold "--no-gnn-finetuning" ;;
    gnn_only) launch oct2026_ext24_gnn_only "$GPU_GNN_ONLY" $offset app/tests/logs/oct2026_ext24_gnn_only_5fold "--no-ocr-finetuning" ;;
    *) echo "unknown run: $run" >&2; exit 2 ;;
  esac
  offset=$((offset + 240))
done

echo
tmux ls
