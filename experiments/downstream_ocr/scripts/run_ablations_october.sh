#!/usr/bin/env bash
# Launch the three October 2026 5-fold downstream-OCR runs (Experiment A) in
# detached tmux sessions. Specification: experiments/downstream_ocr/OCTOBER_2026_RUN.md.
#
# Same as run_ablations.sh (canonical recipe gnn_finetuning_no_deleted_nodes.yaml,
# 8 annotation-tool methods) but over 5 manuscripts, with the GPU of each run
# chosen at launch from the free cards.
#
# Usage:
#   GPU_JOINT=2 GPU_OCR_ONLY=2 GPU_GNN_ONLY=2 \
#     bash experiments/downstream_ocr/scripts/run_ablations_october.sh [joint] [ocr_only] [gnn_only]
# With no run names, all three launch, staggered 0 / 240 / 480 s.
set -u

REPO=/mnt/ssd/kartik/gnn_layout_ECCV
PY=/home/kartik/.conda/envs/gnn_layout/bin/python
LOGDIR=$REPO/app/tests/logs/_launch
RECIPE=experiments/downstream_ocr/configs/gnn_finetuning_no_deleted_nodes.yaml
mkdir -p "$LOGDIR"

: "${GPU_JOINT:?set GPU_JOINT}" "${GPU_OCR_ONLY:?set GPU_OCR_ONLY}" "${GPU_GNN_ONLY:?set GPU_GNN_ONLY}"

METHODS=(
  --method-id annotation_tool_e2e
  --method-id annotation_tool_gt_layout
  --method-id annotation_tool_pred_layout_ft_1
  --method-id annotation_tool_gt_layout_ft_1
  --method-id annotation_tool_pred_layout_ft_2
  --method-id annotation_tool_gt_layout_ft_2
  --method-id annotation_tool_pred_layout_ft_3
  --method-id annotation_tool_gt_layout_ft_3
)

MANUSCRIPTS=(
  --manuscript-root app/input_manuscripts/circular_layout
  --manuscript-root app/input_manuscripts/dense_layout
  --manuscript-root app/input_manuscripts/moderate_layout
  --manuscript-root app/input_manuscripts/mahavakyartha
  --manuscript-root app/input_manuscripts/dvadasha_mahavakyartha_vicara
)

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
      ${MANUSCRIPTS[*]} \
      --output-root $root \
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
    joint)    launch oct2026_joint    "$GPU_JOINT"    $offset app/tests/logs/oct2026_joint_5fold    "" ;;
    ocr_only) launch oct2026_ocr_only "$GPU_OCR_ONLY" $offset app/tests/logs/oct2026_ocr_only_5fold "--no-gnn-finetuning" ;;
    gnn_only) launch oct2026_gnn_only "$GPU_GNN_ONLY" $offset app/tests/logs/oct2026_gnn_only_5fold "--no-ocr-finetuning" ;;
    *) echo "unknown run: $run" >&2; exit 2 ;;
  esac
  offset=$((offset + 240))
done

echo
tmux ls
